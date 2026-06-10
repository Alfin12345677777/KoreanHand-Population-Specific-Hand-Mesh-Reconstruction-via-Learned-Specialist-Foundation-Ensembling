"""
extract_hamer_val_joints.py
============================
Run HaMeR on the FreiHAND val split, extract 3D joint predictions, and
compare to (a) FreiHAND ground truth, (b) our v22 model's predictions.

This is the C1 test: is HaMeR's joint prediction good enough to serve
as a useful ensemble partner / distillation teacher?

Output:
  - data/hamer_val_joints.npy            (3256, 21, 3) HaMeR joint preds (mm, wrist-rel)
  - data/hamer_val_rotations.npy         (3256, 16, 3, 3) HaMeR rotation preds
  - outputs/hamer_val_comparison.json    PA-MPJPE & rot comparison vs GT + v22

Usage:
  CUDA_VISIBLE_DEVICES=0 hamer_venv/bin/python scripts/extract_hamer_val_joints.py
"""

import os, sys, json
import numpy as np
import torch
import cv2
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAMER_ROOT = os.path.join(PROJECT_ROOT, 'hamer_repo')
sys.path.insert(0, HAMER_ROOT)
os.chdir(HAMER_ROOT)

from hamer.models import load_hamer

DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
IMG_DIR = os.path.join(DATA_DIR, 'training', 'rgb')
OUT_JOINTS = os.path.join(DATA_DIR, 'hamer_val_joints.npy')
OUT_ROTS = os.path.join(DATA_DIR, 'hamer_val_rotations.npy')
OUT_METRICS = os.path.join(PROJECT_ROOT, 'outputs', 'hamer_val_comparison.json')

N_FREI_BASE = 32560
RANDOM_SEED = 42
BATCH_SIZE = 32


def get_val_indices():
    rng = np.random.RandomState(RANDOM_SEED)
    base_perm = rng.permutation(N_FREI_BASE)
    n_val_base = max(1, int(0.1 * N_FREI_BASE))
    val_bases = set(base_perm[:n_val_base])
    return sorted(val_bases)


def preprocess(img_bgr, target_size=256):
    img_resized = cv2.resize(img_bgr, (target_size, target_size), cv2.INTER_LINEAR)
    img_rgb = img_resized[:, :, ::-1].copy()
    img_tensor = torch.from_numpy(img_rgb).float().permute(2, 0, 1)
    img_tensor = (img_tensor / 255.0 - 0.5) * 2.0
    return img_tensor


def procrustes_pa_mpjpe(pred, gt):
    """PA-MPJPE: Procrustes-aligned mean per-joint position error in mm.
    pred, gt: (N, 21, 3) numpy arrays. Returns scalar mean."""
    errs = []
    for i in range(pred.shape[0]):
        # Center both at centroid
        p = pred[i] - pred[i].mean(0)
        g = gt[i] - gt[i].mean(0)
        # Procrustes: find rotation + scale that aligns p to g
        s_p = np.linalg.norm(p)
        s_g = np.linalg.norm(g)
        if s_p < 1e-8 or s_g < 1e-8:
            continue
        H = (p / s_p).T @ (g / s_g)
        U, S, Vt = np.linalg.svd(H)
        # Avoid reflection
        d = np.linalg.det(Vt.T @ U.T)
        D = np.diag([1, 1, np.sign(d)])
        R = Vt.T @ D @ U.T
        s = S.sum() * s_g / s_p
        # Apply alignment
        p_aligned = s * (p @ R.T)
        err = np.linalg.norm(p_aligned - g, axis=-1).mean()
        errs.append(err)
    return float(np.mean(errs))


def raw_mpjpe(pred, gt):
    """Wrist-relative MPJPE (no procrustes). Assumes both wrist-relative."""
    return float(np.linalg.norm(pred - gt, axis=-1).mean())


def main():
    device = torch.device('cuda')
    print('Loading HaMeR...')
    model, model_cfg = load_hamer('_DATA/hamer_ckpts/checkpoints/hamer.ckpt')
    model.eval().to(device)
    print(f'  HaMeR image size: {model_cfg.MODEL.IMAGE_SIZE}')

    val_idx = get_val_indices()
    N = len(val_idx)
    print(f'\nValidating on {N} FreiHAND base val samples')

    # GT joints
    with open(os.path.join(PROJECT_ROOT, 'data', 'training_xyz.json')) as f:
        xyz = json.load(f)
    j3d = np.array(xyz, dtype=np.float32) * 1000.0  # to mm
    j3d -= j3d[:, 0:1]  # wrist-relative
    gt_joints = j3d[val_idx]  # (N, 21, 3)

    # Run HaMeR inference on val images
    print(f'\nRunning HaMeR inference...')
    all_joints = []
    all_rots = []
    with torch.no_grad():
        for start in tqdm(range(0, N, BATCH_SIZE)):
            end = min(start + BATCH_SIZE, N)
            batch_imgs = []
            for k in range(start, end):
                idx = val_idx[k]
                img_path = os.path.join(IMG_DIR, f'{idx:08d}.jpg')
                img = cv2.imread(img_path)
                batch_imgs.append(preprocess(img, model_cfg.MODEL.IMAGE_SIZE))
            batch = {'img': torch.stack(batch_imgs).to(device)}
            out = model(batch)
            joints = out['pred_keypoints_3d'].cpu().numpy()  # (B, 21, 3) in meters
            joints = joints * 1000.0  # → mm
            joints = joints - joints[:, 0:1, :]  # wrist-relative
            all_joints.append(joints)
            go = out['pred_mano_params']['global_orient']  # (B, 1, 3, 3)
            hp = out['pred_mano_params']['hand_pose']      # (B, 15, 3, 3)
            rots = torch.cat([go, hp], dim=1).cpu().numpy()  # (B, 16, 3, 3)
            all_rots.append(rots)

    hamer_joints = np.concatenate(all_joints, axis=0)  # (N, 21, 3)
    hamer_rots = np.concatenate(all_rots, axis=0)      # (N, 16, 3, 3)
    print(f'\nHaMeR predictions: joints {hamer_joints.shape}, rots {hamer_rots.shape}')

    np.save(OUT_JOINTS, hamer_joints.astype(np.float32))
    np.save(OUT_ROTS,   hamer_rots.astype(np.float32))
    print(f'Saved: {OUT_JOINTS}')
    print(f'Saved: {OUT_ROTS}')

    # ── Metrics: HaMeR vs GT ─────────────────────────────────────────
    print(f'\n=== HaMeR vs FreiHAND GT (val {N} samples) ===')
    pa_mpjpe_hamer = procrustes_pa_mpjpe(hamer_joints, gt_joints)
    raw_mpjpe_hamer = raw_mpjpe(hamer_joints, gt_joints)
    print(f'  PA-MPJPE: {pa_mpjpe_hamer:.3f} mm  (HaMeR reports ~6.0mm)')
    print(f'  raw MPJPE: {raw_mpjpe_hamer:.3f} mm')

    # Rotation error
    from scipy.spatial.transform import Rotation as R_sci
    gt_pose = np.load(os.path.join(PROJECT_ROOT, 'data', 'pose_params.npy')).astype(np.float32)
    gt_rot = np.zeros((len(gt_pose), 16, 3, 3), dtype=np.float32)
    for i in range(len(gt_pose)):
        for j in range(16):
            gt_rot[i, j] = R_sci.from_rotvec(gt_pose[i, j*3:(j+1)*3]).as_matrix()
    gt_rot_val = gt_rot[val_idx]
    R_diff = np.einsum('...ij,...kj->...ik', hamer_rots[:, 1:], gt_rot_val[:, 1:])
    trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
    angles = np.arccos(np.clip((trace - 1) / 2, -1, 1))
    rot_err_hamer = float(np.degrees(angles.mean()))
    print(f'  Rotation error vs GT (joints 1-15): {rot_err_hamer:.2f}°')
    print(f'  (we expected ~33° given previous diagnostic — sanity check)')

    metrics = {
        'n_samples': int(N),
        'hamer_vs_gt': {
            'pa_mpjpe_mm': pa_mpjpe_hamer,
            'raw_mpjpe_mm': raw_mpjpe_hamer,
            'mean_rot_err_deg_no_wrist': rot_err_hamer,
        },
        'v22_reference': {
            'pa_mpjpe_mm': 7.232874620350316,
            'rot_err_deg': 13.31354992820696,
        },
    }
    os.makedirs(os.path.dirname(OUT_METRICS), exist_ok=True)
    with open(OUT_METRICS, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f'\nSaved metrics: {OUT_METRICS}')

    # ── Verdict ───────────────────────────────────────────────────────
    print(f'\n' + '='*60)
    print(f'  VERDICT')
    print(f'='*60)
    if pa_mpjpe_hamer < 7.23:
        delta_pos = 7.23 - pa_mpjpe_hamer
        print(f'  ✓ HaMeR positions BETTER than v22 by {delta_pos:.2f}mm — escalate to ensemble')
    else:
        print(f'  ✗ HaMeR positions WORSE than v22 — abandon position distillation')

    if rot_err_hamer < 13.48:
        delta_rot = 13.48 - rot_err_hamer
        print(f'  ✓ HaMeR rotations BETTER than v22 by {delta_rot:.2f}° — try rotation distillation')
    else:
        print(f'  ✗ HaMeR rotations {rot_err_hamer:.2f}° vs v22 13.48° — '
              f'rotation distillation will hurt (same finding as before).')


if __name__ == '__main__':
    main()
