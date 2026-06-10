"""
preprocess_ho3d.py
==================
Convert HO3D_v3 annotations → Martinez lifter training format.

HO3D provides per-frame .pkl files with:
  - handJoints3D: (21, 3) in meters, camera coords, MANO joint order
  - handPose: (48,) MANO axis-angle
  - camMat: (3, 3) camera intrinsics

This script:
  1. Loads all train pkl files
  2. Reorders joints from MANO → MediaPipe convention
  3. Makes wrist-relative, converts to mm
  4. Projects 3D → 2D using camera intrinsics
  5. Normalizes 2D landmarks (wrist-relative, scale by middle fingertip dist)
  6. Validates bone lengths against FreiHAND distribution
  7. Saves: ho3d_landmarks.npy, ho3d_joints_3d.npy

Usage:
  my_venv/bin/python scripts/preprocess_ho3d.py
"""

import os
import pickle
import numpy as np
from glob import glob

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
HO3D_DIR = os.path.join(DATA_DIR, 'ho3d', 'train')
OUT_LM = os.path.join(DATA_DIR, 'ho3d_landmarks.npy')
OUT_J3D = os.path.join(DATA_DIR, 'ho3d_joints_3d.npy')
OUT_POSE = os.path.join(DATA_DIR, 'ho3d_pose_params.npy')

# MANO 21-joint order → MediaPipe 21-joint order
# MANO: 0=wrist, 1-3=index(MCP,PIP,DIP), 4-6=middle, 7-9=pinky,
#        10-12=ring, 13-15=thumb(CMC,MCP,IP), 16-20=tips(I,M,P,R,T)
# MediaPipe: 0=wrist, 1-4=thumb, 5-8=index, 9-12=middle, 13-16=ring, 17-20=pinky
MANO_TO_MP = [
    0,      # MP 0: Wrist        ← MANO 0
    13,     # MP 1: Thumb CMC    ← MANO 13
    14,     # MP 2: Thumb MCP    ← MANO 14
    15,     # MP 3: Thumb IP     ← MANO 15
    20,     # MP 4: Thumb Tip    ← MANO 20
    1,      # MP 5: Index MCP    ← MANO 1
    2,      # MP 6: Index PIP    ← MANO 2
    3,      # MP 7: Index DIP    ← MANO 3
    16,     # MP 8: Index Tip    ← MANO 16
    4,      # MP 9: Middle MCP   ← MANO 4
    5,      # MP 10: Middle PIP  ← MANO 5
    6,      # MP 11: Middle DIP  ← MANO 6
    17,     # MP 12: Middle Tip  ← MANO 17
    10,     # MP 13: Ring MCP    ← MANO 10
    11,     # MP 14: Ring PIP    ← MANO 11
    12,     # MP 15: Ring DIP    ← MANO 12
    19,     # MP 16: Ring Tip    ← MANO 19
    7,      # MP 17: Pinky MCP   ← MANO 7
    8,      # MP 18: Pinky PIP   ← MANO 8
    9,      # MP 19: Pinky DIP   ← MANO 9
    18,     # MP 20: Pinky Tip   ← MANO 18
]

# Finger bones for validation (MediaPipe order)
FINGER_BONES = [
    (1,2),(2,3),(3,4),       # thumb
    (5,6),(6,7),(7,8),       # index
    (9,10),(10,11),(11,12),  # middle
    (13,14),(14,15),(15,16), # ring
    (17,18),(18,19),(19,20), # pinky
]


def main():
    # Find all pkl files
    pkl_files = sorted(glob(os.path.join(HO3D_DIR, '*/meta/*.pkl')))
    print(f'Found {len(pkl_files)} HO3D annotation files')

    if len(pkl_files) == 0:
        print(f'ERROR: No pkl files found in {HO3D_DIR}')
        print(f'  Expected: {HO3D_DIR}/*/meta/*.pkl')
        return

    # Load all annotations
    joints_3d_list = []
    landmarks_list = []
    pose_params_list = []
    skipped = 0
    objects = set()

    for i, pkl_path in enumerate(pkl_files):
        if (i + 1) % 10000 == 0:
            print(f'  Processing {i+1}/{len(pkl_files)}...')

        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)

        j3d_mano = np.array(data['handJoints3D'], dtype=np.float32)  # (21, 3) meters
        cam = np.array(data['camMat'], dtype=np.float32)           # (3, 3) intrinsics
        hand_pose = np.array(data['handPose'], dtype=np.float32)   # (48,) MANO axis-angle

        if 'objName' in data:
            objects.add(data['objName'])

        # Skip if joints contain NaN or extreme values
        if np.isnan(j3d_mano).any() or np.abs(j3d_mano).max() > 5.0:
            skipped += 1
            continue

        # Reorder MANO → MediaPipe
        j3d_mp = j3d_mano[MANO_TO_MP]  # (21, 3) meters, MediaPipe order

        # Wrist-relative
        j3d_mp = j3d_mp - j3d_mp[0:1]

        # Convert meters → mm
        j3d_mm = j3d_mp * 1000.0

        # Fix MANO tip joints: MANO extrapolates tips way past the fingertip.
        # Recompute tips by extending DIP→TIP to match FreiHAND proportions.
        # FreiHAND ratio: DIP→TIP / PIP→DIP ≈ 1.2 for most fingers.
        TIP_RATIO = 1.2  # DIP→TIP length = PIP→DIP length × ratio
        for dip, tip, pip in [(3,4,2), (7,8,6), (11,12,10), (15,16,14), (19,20,18)]:
            pip_dip = j3d_mm[dip] - j3d_mm[pip]
            pip_dip_len = np.linalg.norm(pip_dip)
            if pip_dip_len > 1e-3:
                dip_dir = pip_dip / pip_dip_len
                target_len = pip_dip_len * TIP_RATIO
                j3d_mm[tip] = j3d_mm[dip] + dip_dir * target_len

        # Validate bone lengths (skip samples with any finger bone > 60mm or < 1mm)
        bad = False
        for p, c in FINGER_BONES:
            bl = np.linalg.norm(j3d_mm[c] - j3d_mm[p])
            if bl > 60.0 or bl < 1.0:
                bad = True
                break
        if bad:
            skipped += 1
            continue

        # Project 3D → 2D using camera intrinsics (perspective projection)
        # cam @ p3d.T → [u*z, v*z, z] → divide by z → [u, v]
        j3d_cam = j3d_mano  # Use original camera-space coords for projection
        proj = (cam @ j3d_cam.T).T  # (21, 3)
        z = proj[:, 2:3].clip(min=1e-6)
        lm_2d = proj[:, :2] / z  # (21, 2) pixel coords

        # Normalize: wrist-relative, scale by middle fingertip distance (joint 12)
        # Reorder to MediaPipe first
        lm_2d_mp = lm_2d[MANO_TO_MP]
        lm_2d_mp = lm_2d_mp - lm_2d_mp[0:1]  # wrist-relative
        scale = np.linalg.norm(lm_2d_mp[12]).clip(min=1e-6)
        lm_norm = (lm_2d_mp / scale).reshape(-1)  # (42,)
        lm_norm = np.clip(lm_norm, -5.0, 5.0)

        joints_3d_list.append(j3d_mm)
        landmarks_list.append(lm_norm)
        pose_params_list.append(hand_pose)

    joints_3d = np.stack(joints_3d_list).astype(np.float32)
    landmarks = np.stack(landmarks_list).astype(np.float32)
    pose_params = np.stack(pose_params_list).astype(np.float32)

    print(f'\n{"="*60}')
    print(f'HO3D Preprocessing Results')
    print(f'{"="*60}')
    print(f'Total pkl files: {len(pkl_files)}')
    print(f'Skipped (NaN/outlier/bad bones): {skipped}')
    print(f'Valid samples: {len(joints_3d)}')
    print(f'Objects: {sorted(objects)}')

    # Stats
    print(f'\nJoints 3D (mm, wrist-relative):')
    print(f'  Range: [{joints_3d.min():.1f}, {joints_3d.max():.1f}]')
    print(f'  Mean abs: {np.abs(joints_3d).mean():.1f}')

    print(f'\nFinger bone lengths (mm):')
    for p, c in FINGER_BONES:
        bl = np.linalg.norm(joints_3d[:, c] - joints_3d[:, p], axis=-1)
        print(f'  {p:2d}->{c:2d}: mean={bl.mean():5.1f}  median={np.median(bl):5.1f}  max={bl.max():5.1f}')

    print(f'\n2D landmarks:')
    print(f'  Range: [{landmarks.min():.2f}, {landmarks.max():.2f}]')

    # Compare with FreiHAND
    import json
    frei_xyz_path = os.path.join(DATA_DIR, 'training_xyz.json')
    if os.path.exists(frei_xyz_path):
        with open(frei_xyz_path) as f:
            xyz = json.load(f)
        j3d_frei = np.array(xyz, dtype=np.float32) * 1000.0
        j3d_frei = j3d_frei - j3d_frei[:, 0:1]
        frei_mcp_pip = np.median(np.linalg.norm(
            j3d_frei[:, 10] - j3d_frei[:, 9], axis=-1))
        ho3d_mcp_pip = np.median(np.linalg.norm(
            joints_3d[:, 10] - joints_3d[:, 9], axis=-1))
        print(f'\nScale comparison (middle MCP→PIP median):')
        print(f'  FreiHAND: {frei_mcp_pip:.1f}mm')
        print(f'  HO3D:     {ho3d_mcp_pip:.1f}mm')
        print(f'  Ratio:    {ho3d_mcp_pip/frei_mcp_pip:.2f}x')

    # Save
    np.save(OUT_LM, landmarks)
    np.save(OUT_J3D, joints_3d)
    np.save(OUT_POSE, pose_params)
    print(f'\nSaved: {OUT_LM}')
    print(f'       ({landmarks.shape})')
    print(f'Saved: {OUT_J3D}')
    print(f'       ({joints_3d.shape})')
    print(f'Saved: {OUT_POSE}')
    print(f'       ({pose_params.shape})')
    print(f'  Pose range: [{pose_params.min():.3f}, {pose_params.max():.3f}]')


if __name__ == '__main__':
    main()
