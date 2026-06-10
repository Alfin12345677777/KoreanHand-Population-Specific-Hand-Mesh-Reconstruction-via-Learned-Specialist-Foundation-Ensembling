"""
preprocess_dexycb.py
====================
Extract 2D landmarks, 3D joints (wrist-relative mm), and MANO rotation matrices
from DexYCB subject tarballs, and save as .npy files for training.

DexYCB format (per labels_XXXXXX.npz):
  pose_m:   (1, 51) = global_orient(3) + hand_pose(45) + shape(3)
  joint_3d: (1, 21, 3) metres, wrist NOT at origin
  joint_2d: (1, 21, 2) pixels at 640×480

Strategy:
  - Use ONE camera serial per session (avoids 8× redundancy of same pose)
  - Extract all sessions from each subject tarball
  - Normalize 2D landmarks: wrist-relative, scale to [-1,1] range (same as FreiHAND)
  - joint_3d: subtract wrist, convert to mm
  - pose_m[3:48] -> axis_angle_to_matrix() -> (16, 3, 3) GT rotations

Output files:
  data/dexycb_landmarks.npy    (N, 42)    2D landmarks, wrist-relative normalized
  data/dexycb_joints_3d.npy   (N, 21, 3) 3D joints, wrist-relative mm
  data/dexycb_rotations.npy   (N, 16, 3, 3) GT MANO rotation matrices
  data/dexycb_has_rot.npy     (N,) bool   all True for DexYCB

Usage:
  my_venv/bin/python scripts/preprocess_dexycb.py \\
      --subject-tars data/20200709-subject-01.tar.gz \\
      --camera 932122060861 \\
      --out-dir data/

  # Multiple subjects:
  my_venv/bin/python scripts/preprocess_dexycb.py \\
      --subject-tars data/20200709-subject-01.tar.gz data/20200813-subject-02.tar.gz \\
      --camera 932122060861 \\
      --out-dir data/
"""

import os, sys, io, tarfile, yaml, argparse
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))

# MANO 16-joint order relative to MediaPipe 21 joints
# MANO:    [wrist, idx1,idx2,idx3, mid1,mid2,mid3, pnk1,pnk2,pnk3, rng1,rng2,rng3, th1,th2,th3]
# MP idx:  [0,     5,6,7,          9,10,11,         17,18,19,        13,14,15,        1,2,3      ]
MANO16_FROM_MP21 = [0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3]

# DexYCB pose_m[3:48] = 15 finger joints × 3 axis-angle
# MANO finger joint order: idx(1-3), mid(1-3), pnk(1-3), rng(1-3), th(1-3)
# These map to MANO joints 1-15 (joint 0 = wrist, covered by global_orient)
# pose_m[0:3]  = global_orient (wrist rotation)
# pose_m[3:48] = finger joints 1-15 (axis-angle, 3 per joint)
# pose_m[48:]  = shape betas (3 dims, not used here)

# Camera serial to use (one per session to avoid 8× redundancy)
DEFAULT_CAMERA = '932122060861'


# ---------------------------------------------------------------------------
# Rotation utilities
# ---------------------------------------------------------------------------

def axis_angle_to_matrix(aa):
    """
    Convert axis-angle to rotation matrix.
    aa: (N, 3) torch tensor
    Returns: (N, 3, 3)
    """
    angle = aa.norm(dim=-1).clamp(min=1e-8)          # (N,) — no keepdim, avoids broadcast bug
    axis  = aa / angle.unsqueeze(-1)                  # (N, 3)
    s = angle.sin()                                    # (N,)
    c = angle.cos()                                    # (N,)
    t = 1 - c                                          # (N,)
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]     # each (N,)
    R = torch.stack([
        t*x*x + c,   t*x*y - s*z, t*x*z + s*y,
        t*x*y + s*z, t*y*y + c,   t*y*z - s*x,
        t*x*z - s*y, t*y*z + s*x, t*z*z + c
    ], dim=-1).view(-1, 3, 3)                         # (N, 3, 3)
    return R


def pose_m_to_rotmats(pose_m):
    """
    Convert DexYCB pose_m (51,) to 16×3×3 rotation matrices.
    pose_m[0:3]  = global orient (wrist) -> MANO joint 0
    pose_m[3:48] = finger joints 1-15, each 3 axis-angle
    Returns: (16, 3, 3) matching MANO16 order: [wrist, idx1-3, mid1-3, pnk1-3, rng1-3, th1-3]
    """
    aa_wrist  = torch.from_numpy(pose_m[0:3]).float().unsqueeze(0)   # (1, 3)
    aa_finger = torch.from_numpy(pose_m[3:48]).float().view(15, 3)   # (15, 3)
    aa_all    = torch.cat([aa_wrist, aa_finger], dim=0)              # (16, 3)
    return axis_angle_to_matrix(aa_all)                               # (16, 3, 3)


def normalize_landmarks_2d(j2d_px):
    """
    Normalize 2D pixel landmarks to wrist-relative scale.
    j2d_px: (21, 2) pixel coordinates
    Returns: (42,) wrist-relative normalized landmarks
    Scale: divide by wrist→middle fingertip (joint 12) distance,
           matching FreiHAND/HO3D normalization.
    """
    lm = j2d_px.astype(np.float32).copy()
    lm -= lm[0]          # wrist-relative (wrist → origin)
    scale = np.linalg.norm(lm[12]).clip(min=1e-6)  # wrist → middle TIP
    lm /= scale
    return lm.reshape(42)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def extract_subject(tar_path, camera_serial, verbose=True):
    """
    Extract all annotated frames from one subject tarball.
    Uses only the specified camera serial (one view per session).

    Returns:
        landmarks:  (N, 42)
        joints_3d:  (N, 21, 3) mm wrist-relative
        rotations:  (N, 16, 3, 3)
        n_skipped:  int
    """
    landmarks_list, j3d_list, rot_list = [], [], []
    n_skipped = 0
    n_no_hand = 0

    subject_name = os.path.basename(tar_path).replace('.tar.gz', '')
    if verbose:
        print(f'\n  Subject: {subject_name}  camera: {camera_serial}')

    with tarfile.open(tar_path, 'r:gz') as tf:
        # Gather all members into a name-indexed dict for fast lookup
        # Only process labels_*.npz from the target camera
        members = tf.getmembers()
        label_members = [m for m in members
                         if f'/{camera_serial}/labels_' in m.name
                         and m.name.endswith('.npz')]
        if verbose:
            print(f'  Found {len(label_members)} label files')

        for m in label_members:
            try:
                f = tf.extractfile(m)
                if f is None:
                    n_skipped += 1
                    continue
                data = np.load(io.BytesIO(f.read()), allow_pickle=True)

                # Check annotation has hand data
                if 'joint_3d' not in data.files or 'pose_m' not in data.files:
                    n_skipped += 1
                    continue

                j3d_raw = data['joint_3d'][0]    # (21, 3) metres
                j2d_raw = data['joint_2d'][0]    # (21, 2) pixels
                pm      = data['pose_m'][0]      # (51,)

                # Skip frames with invalid data
                if np.isnan(j3d_raw).any() or np.isnan(pm).any():
                    n_skipped += 1
                    continue

                # 3D joints: subtract wrist, convert metres → mm
                j3d_wr = (j3d_raw - j3d_raw[0]) * 1000.0  # (21, 3) mm

                # Sanity: bone length check (index finger should be 40-100mm)
                idx_len = (np.linalg.norm(j3d_wr[6] - j3d_wr[5]) +
                           np.linalg.norm(j3d_wr[7] - j3d_wr[6]) +
                           np.linalg.norm(j3d_wr[8] - j3d_wr[7]))
                if idx_len < 30 or idx_len > 130:
                    n_skipped += 1
                    continue

                # 2D landmarks: wrist-relative normalized
                lm = normalize_landmarks_2d(j2d_raw)

                # MANO rotations
                rot = pose_m_to_rotmats(pm)  # (16, 3, 3)

                landmarks_list.append(lm)
                j3d_list.append(j3d_wr.astype(np.float32))
                rot_list.append(rot.numpy().astype(np.float32))

            except Exception as e:
                n_skipped += 1
                continue

    if verbose:
        print(f'  Extracted: {len(landmarks_list)}  Skipped: {n_skipped}')

    if len(landmarks_list) == 0:
        return None, None, None, n_skipped

    return (np.array(landmarks_list, dtype=np.float32),
            np.array(j3d_list,      dtype=np.float32),
            np.array(rot_list,      dtype=np.float32),
            n_skipped)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject-tars', nargs='+', required=True,
                        help='Path(s) to DexYCB subject tar.gz files')
    parser.add_argument('--camera', default=DEFAULT_CAMERA,
                        help=f'Camera serial to use (default: {DEFAULT_CAMERA})')
    parser.add_argument('--out-dir', default=os.path.join(PROJECT_ROOT, 'data'),
                        help='Output directory for .npy files')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    all_lm, all_j3d, all_rot = [], [], []

    for tar_path in args.subject_tars:
        if not os.path.exists(tar_path):
            print(f'WARNING: {tar_path} not found, skipping')
            continue
        lm, j3d, rot, n_skip = extract_subject(tar_path, args.camera)
        if lm is not None:
            all_lm.append(lm)
            all_j3d.append(j3d)
            all_rot.append(rot)

    if not all_lm:
        print('ERROR: No data extracted.')
        return

    lm_all  = np.concatenate(all_lm,  axis=0)
    j3d_all = np.concatenate(all_j3d, axis=0)
    rot_all = np.concatenate(all_rot, axis=0)
    N = len(lm_all)

    print(f'\n=== Final dataset ===')
    print(f'  Total samples: {N}')
    print(f'  landmarks:  {lm_all.shape}  range=[{lm_all.min():.3f}, {lm_all.max():.3f}]')
    print(f'  joints_3d:  {j3d_all.shape}  range=[{j3d_all.min():.1f}, {j3d_all.max():.1f}]mm')
    print(f'  rotations:  {rot_all.shape}')

    # Verify rotation matrices are valid
    sample_R = torch.from_numpy(rot_all[:100].reshape(-1, 3, 3))
    RRT = sample_R @ sample_R.transpose(-1, -2)
    eye = torch.eye(3).unsqueeze(0).expand_as(RRT)
    max_err = (RRT - eye).abs().max().item()
    print(f'  Rotation orthogonality error (max): {max_err:.6f}  (should be < 1e-4)')

    # Curl distribution
    def compute_curl(j3d):
        chains = [[5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20]]
        curls = np.zeros(len(j3d))
        for chain in chains:
            for i in range(len(chain)-2):
                a,b,c = chain[i],chain[i+1],chain[i+2]
                v1=j3d[:,b]-j3d[:,a]; v2=j3d[:,c]-j3d[:,b]
                v1n=v1/(np.linalg.norm(v1,axis=-1,keepdims=True)+1e-8)
                v2n=v2/(np.linalg.norm(v2,axis=-1,keepdims=True)+1e-8)
                curls += np.arccos(np.clip((v1n*v2n).sum(-1),-1,1))
        return curls
    curls = compute_curl(j3d_all)
    print(f'  Curl: mean={curls.mean():.2f}  p90={np.percentile(curls,90):.2f}  max={curls.max():.2f}')
    print(f'  "Fist" samples (curl > 5.0): {(curls > 5.0).sum()} ({100*(curls>5.0).mean():.1f}%)')

    # Save
    out_lm  = os.path.join(args.out_dir, 'dexycb_landmarks.npy')
    out_j3d = os.path.join(args.out_dir, 'dexycb_joints_3d.npy')
    out_rot = os.path.join(args.out_dir, 'dexycb_rotations.npy')

    np.save(out_lm,  lm_all)
    np.save(out_j3d, j3d_all)
    np.save(out_rot, rot_all)

    print(f'\nSaved:')
    print(f'  {out_lm}')
    print(f'  {out_j3d}')
    print(f'  {out_rot}')
    print(f'\nNext: add dexycb_landmarks.npy + dexycb_joints_3d.npy + dexycb_rotations.npy')
    print(f'      to train_semgcn_dualhead.py dataset loading section.')


if __name__ == '__main__':
    main()
