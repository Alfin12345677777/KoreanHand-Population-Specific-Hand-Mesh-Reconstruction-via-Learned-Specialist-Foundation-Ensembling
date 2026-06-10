"""
extract_interhand_joints3d.py
==============================
Extracts wrist-relative 3D joint coordinates from InterHand2.6M annotations
and saves them as interhand_joints_3d.npy for use as L_lift supervision.

Uses IDENTICAL sample selection logic to preprocess_interhand.py so the
output array rows correspond 1-to-1 with interhand_landmarks.npy rows.

Output:
  data/interhand_joints_3d.npy  — (N, 21, 3) float32, mm, wrist-relative
                                   NaN rows where joints are invalid
  data/interhand_sample_keys.txt — cap_id/frame_id for each sample (for
                                   verification against preprocess_interhand.py)

Usage:
  my_venv/bin/python scripts/extract_interhand_joints3d.py
"""

import os
import sys
import json
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(PROJECT_ROOT, 'data')

INTERHAND_DIR    = os.path.expanduser('~/Downloads')
MANO_ANNOT       = os.path.join(INTERHAND_DIR, 'InterHand2.6M_train_MANO_NeuralAnnot.json')
JOINT_3D         = os.path.join(INTERHAND_DIR, 'InterHand2.6M_train_joint_3d.json')
CAMERA_JSON      = os.path.join(INTERHAND_DIR, 'InterHand2.6M_train_camera.json')

OUT_J3D   = os.path.join(DATA_DIR, 'interhand_joints_3d.npy')
OUT_KEYS  = os.path.join(DATA_DIR, 'interhand_sample_keys.txt')
EXIST_LM  = os.path.join(DATA_DIR, 'interhand_landmarks.npy')

MIN_VALID_JOINTS = 20


def main():
    # ── Sanity: check expected sample count ──────────────────────────────
    if os.path.exists(EXIST_LM):
        existing_N = np.load(EXIST_LM).shape[0]
        print(f'[0] Existing interhand_landmarks.npy: {existing_N} samples')
        print(f'    We must produce exactly {existing_N} rows to match.')
    else:
        existing_N = None
        print('[0] WARNING: interhand_landmarks.npy not found — cannot verify order.')

    # ── Load annotation files ─────────────────────────────────────────────
    print('[1] Loading camera params (721 KB) ...')
    with open(CAMERA_JSON) as f:
        cam_data = json.load(f)
    print(f'    {len(cam_data)} captures.')

    print('[2] Loading MANO NeuralAnnot (136 MB) ...')
    with open(MANO_ANNOT) as f:
        mano_annot = json.load(f)
    print(f'    {len(mano_annot)} captures.')

    print('[3] Loading joint_3d (176 MB) ...')
    with open(JOINT_3D) as f:
        joint_3d = json.load(f)
    print(f'    {len(joint_3d)} captures.')

    # ── Process — IDENTICAL loop/filter to preprocess_interhand.py ───────
    print('\n[4] Extracting 3D joints ...')
    joints_3d_all = []
    sample_keys   = []

    skipped_no_mano   = 0
    skipped_no_joints = 0
    skipped_invalid   = 0
    skipped_handtype  = 0
    skipped_depth     = 0

    for cap_id, cap_mano in mano_annot.items():
        if cap_id not in joint_3d:
            continue
        if cap_id not in cam_data:
            continue

        cap_joints = joint_3d[cap_id]
        cap_cams   = cam_data[cap_id]
        camera_ids = list(cap_cams['campos'].keys())

        for frame_id, frame_mano in cap_mano.items():
            # ── Filter 1: must have right-hand MANO params ────────────────
            if frame_mano is None or frame_mano.get('right') is None:
                skipped_no_mano += 1
                continue

            # ── Filter 2: must have 3D joint annotation ───────────────────
            if frame_id not in cap_joints:
                skipped_no_joints += 1
                continue

            frame_j3d = cap_joints[frame_id]

            # ── Filter 3: right or interacting hand ───────────────────────
            if frame_j3d['hand_type'] not in ('right', 'interacting'):
                skipped_handtype += 1
                continue

            coords = np.array(frame_j3d['world_coord'], dtype=np.float32)  # (42, 3)
            valid  = np.array(frame_j3d['joint_valid'],  dtype=np.float32).flatten()  # (42,)

            # Right hand = indices 21-41
            right_coords = coords[21:]   # (21, 3)
            right_valid  = valid[21:]    # (21,)

            # ── Filter 4: at least MIN_VALID_JOINTS valid ─────────────────
            if right_valid.sum() < MIN_VALID_JOINTS:
                skipped_invalid += 1
                continue

            # ── Filter 5: positive depth in first camera ──────────────────
            cam_id  = camera_ids[0]
            campos  = np.array(cap_cams['campos'][cam_id], dtype=np.float32)
            camrot  = np.array(cap_cams['camrot'][cam_id], dtype=np.float32)

            joints_cam = (camrot @ (right_coords - campos).T).T  # (21, 3)
            if joints_cam[right_valid > 0, 2].min() <= 0:
                skipped_depth += 1
                continue

            # ── Extract wrist-relative 3D joints ──────────────────────────
            # right_coords[0] is the wrist joint (MediaPipe order, index 0).
            # Subtract wrist to make wrist-relative; keep scale in mm.
            wrist = right_coords[0:1]                        # (1, 3)
            joints_wrel = right_coords - wrist               # (21, 3) mm, wrist=origin

            joints_3d_all.append(joints_wrel)
            sample_keys.append(f'{cap_id}/{frame_id}')

            n = len(joints_3d_all)
            if n % 5000 == 0:
                print(f'  {n:,} samples so far ...')

    # ── Final array ────────────────────────────────────────────────────────
    j3d_arr = np.array(joints_3d_all, dtype=np.float32)  # (N, 21, 3)
    N = len(j3d_arr)

    print(f'\n[5] Done: {N} samples extracted.')
    print(f'    Skipped — no MANO: {skipped_no_mano:,}  no joints: {skipped_no_joints:,}  '
          f'invalid: {skipped_invalid:,}  handtype: {skipped_handtype:,}  depth: {skipped_depth:,}')

    # ── Verify count matches existing landmarks ────────────────────────────
    if existing_N is not None:
        if N == existing_N:
            print(f'\n[OK] Count matches interhand_landmarks.npy ({N} == {existing_N})')
        else:
            print(f'\n[WARNING] Count MISMATCH: extracted {N} but landmarks has {existing_N}!')
            print('  The joint array will NOT line up with landmarks/poses.')
            print('  Check that preprocess_interhand.py was not changed between runs.')
            sys.exit(1)

    # ── Sanity check on joint magnitudes ──────────────────────────────────
    wrist_check = j3d_arr[:, 0, :]
    midtip_dist = np.linalg.norm(j3d_arr[:, 12, :], axis=1)
    print(f'\n[Sanity] Wrist (should be 0,0,0): mean abs = {np.abs(wrist_check).mean():.4f} mm')
    print(f'[Sanity] Wrist→midtip dist: mean={midtip_dist.mean():.1f} mm  '
          f'std={midtip_dist.std():.1f} mm  '
          f'range=[{midtip_dist.min():.1f}, {midtip_dist.max():.1f}] mm')
    print(f'[Sanity] Joint coord range: [{j3d_arr.min():.1f}, {j3d_arr.max():.1f}] mm')

    # ── Save ───────────────────────────────────────────────────────────────
    np.save(OUT_J3D, j3d_arr)
    print(f'\n[Saved] {OUT_J3D}')
    print(f'        shape={j3d_arr.shape}  ({j3d_arr.nbytes / 1e6:.1f} MB)')

    with open(OUT_KEYS, 'w') as f:
        f.write('\n'.join(sample_keys))
    print(f'[Saved] {OUT_KEYS}  ({N} keys)')

    print('\nNext: restart training — InterHandPoseDataset will auto-load the joints file.')


if __name__ == '__main__':
    main()
