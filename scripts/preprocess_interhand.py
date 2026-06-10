#!/usr/bin/env python3
"""
Preprocess InterHand2.6M for integration with Handpose training pipeline.

Steps:
  1. Load annotations (data.json, joint_3d.json, camera.json, MANO.json)
  2. Filter: right-hand only, valid joints, MANO fit exists
  3. Reorder joints: InterHand → MediaPipe ordering
  4. Process MANO: apply axis negation on [4,7,10,12], convert to rotation matrices
  5. Project 3D → 2D using camera params, normalize landmarks
  6. Wrist-center 3D joints
  7. Crop images to 224x224 squares
  8. Save .npy arrays + cropped images

Outputs:
  data/interhand_landmarks.npy      (N, 42)       float32
  data/interhand_joints_3d.npy      (N, 21, 3)    float32
  data/interhand_rotations.npy      (N, 16, 3, 3) float32
  data/interhand_capture_ids.npy    (N,)           int32   (for val split by capture)
  data/interhand_image_paths.json   list of N strings
  data/interhand_crops/             cropped 224x224 JPEGs

Usage:
  my_venv/bin/python scripts/preprocess_interhand.py
  my_venv/bin/python scripts/preprocess_interhand.py --skip-crops
  my_venv/bin/python scripts/preprocess_interhand.py --max-samples 1000
"""

import os
import sys
import json
import pickle
import argparse
import numpy as np
from pathlib import Path
from multiprocessing import Pool, cpu_count

# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────

# InterHand joint order → MediaPipe joint order
# InterHand right hand (0-20): tip-first per finger, wrist=20
#   0:thumb_tip 1:thumb_IP 2:thumb_MCP 3:thumb_CMC
#   4:index_tip 5:index_DIP 6:index_PIP 7:index_MCP
#   8:mid_tip 9:mid_DIP 10:mid_PIP 11:mid_MCP
#   12:ring_tip 13:ring_DIP 14:ring_PIP 15:ring_MCP
#   16:pinky_tip 17:pinky_DIP 18:pinky_PIP 19:pinky_MCP
#   20:wrist
#
# MediaPipe (0-20): wrist=0, MCP-first per finger
#   0:wrist
#   1:thumb_CMC 2:thumb_MCP 3:thumb_IP 4:thumb_tip
#   5:index_MCP 6:index_PIP 7:index_DIP 8:index_tip
#   9:mid_MCP 10:mid_PIP 11:mid_DIP 12:mid_tip
#   13:ring_MCP 14:ring_PIP 15:ring_DIP 16:ring_tip
#   17:pinky_MCP 18:pinky_PIP 19:pinky_DIP 20:pinky_tip
IH_TO_MP = [20, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16]

# MANO joint indices that need full axis-angle negation.
# Diagnostic (diagnose_interhand_rotations_v2.py) found these 4 joints have
# negative cosine similarity of mean rotation axis vs FreiHAND:
#   Middle_MCP(4), Pinky_MCP(7), Ring_MCP(10), Ring_DIP(12)
_FLIP_JOINTS = [4, 7, 10, 12]

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
IH_DIR = DATA_DIR / 'interhand'
ANNOT_DIR = IH_DIR / 'annotations' / 'train'
IMAGE_ROOT = IH_DIR / 'images' / 'InterHand2.6M_5fps_batch1' / 'images' / 'train'
CROP_DIR = DATA_DIR / 'interhand_crops'
MANO_PATH = PROJECT_ROOT / 'models' / 'MANO_RIGHT_numpy.pkl'


# ──────────────────────────────────────────────────────────────
# MANO utilities
# ──────────────────────────────────────────────────────────────

def load_hands_mean():
    """Load MANO hands_mean (45,) for finger joints."""
    with open(MANO_PATH, 'rb') as f:
        mano_model = pickle.load(f, encoding='latin1')
    return mano_model['hands_mean']  # (45,)


def axis_angle_to_matrix(axis_angle):
    """Convert axis-angle (N, 3) → rotation matrix (N, 3, 3) using Rodrigues."""
    theta = np.linalg.norm(axis_angle, axis=-1, keepdims=True)  # (N, 1)
    # Handle near-zero rotations → identity
    small = (theta.squeeze(-1) < 1e-8)
    theta_safe = np.clip(theta, 1e-8, None)
    k = axis_angle / theta_safe  # unit axis, (N, 3)

    K = np.zeros((*k.shape[:-1], 3, 3))
    K[..., 0, 1] = -k[..., 2]
    K[..., 0, 2] = k[..., 1]
    K[..., 1, 0] = k[..., 2]
    K[..., 1, 2] = -k[..., 0]
    K[..., 2, 0] = -k[..., 1]
    K[..., 2, 1] = k[..., 0]

    theta_exp = theta_safe[..., np.newaxis]  # (N, 1, 1)
    I = np.eye(3)
    R = I + np.sin(theta_exp) * K + (1 - np.cos(theta_exp)) * (K @ K)

    # Set near-zero rotations to identity
    R[small] = np.eye(3)
    return R  # (N, 3, 3)


def process_mano_pose(pose_48):
    """
    Process InterHand MANO pose → rotation matrices.

    InterHand NeuralAnnot stores full MANO axis-angle directly (same as FreiHAND).
    No hands_mean addition needed — verified by rotation axis compatibility analysis.
    """
    # Reshape to (16, 3) axis-angle
    aa = pose_48.reshape(16, 3).copy()

    # Negate full axis-angle for joints with flipped convention
    for j in _FLIP_JOINTS:
        aa[j] *= -1

    # Convert to rotation matrices
    rot_mat = axis_angle_to_matrix(aa)  # (16, 3, 3)
    return rot_mat


# ──────────────────────────────────────────────────────────────
# 2D projection and normalization
# ──────────────────────────────────────────────────────────────

def project_to_2d(joints_world, campos, camrot, focal, princpt):
    """Project 3D world joints → 2D pixel coordinates."""
    joints_cam = (camrot @ (joints_world - campos).T).T  # (21, 3)
    z = np.clip(joints_cam[:, 2], 1e-6, None)
    x_2d = joints_cam[:, 0] / z * focal[0] + princpt[0]
    y_2d = joints_cam[:, 1] / z * focal[1] + princpt[1]
    return np.stack([x_2d, y_2d], axis=-1)  # (21, 2)


def normalize_landmarks(lm_2d):
    """Wrist-center, scale by wrist→middle_tip, clip to [-5,5]."""
    lm = lm_2d.copy()
    lm -= lm[0:1]  # wrist-center

    scale = np.linalg.norm(lm[12])  # middle fingertip (MP joint 12)
    if scale < 1e-6:
        return None
    lm /= scale

    return np.clip(lm.flatten(), -5.0, 5.0).astype(np.float32)  # (42,)


# ──────────────────────────────────────────────────────────────
# Image cropping (for multiprocessing)
# ──────────────────────────────────────────────────────────────

def crop_single_image(args_tuple):
    """Crop a single image to 224x224. Used by multiprocessing pool."""
    src_path, dst_path, bbox = args_tuple

    if os.path.exists(dst_path):
        return True

    try:
        from PIL import Image
        img = Image.open(src_path)
        x, y, w, h = bbox

        cx, cy = x + w / 2, y + h / 2
        side = max(w, h) * 1.3  # 30% padding
        x1 = max(0, int(cx - side / 2))
        y1 = max(0, int(cy - side / 2))
        x2 = min(img.width, int(cx + side / 2))
        y2 = min(img.height, int(cy + side / 2))

        if x2 - x1 < 10 or y2 - y1 < 10:
            return False

        crop = img.crop((x1, y1, x2, y2))
        crop = crop.resize((224, 224), Image.BILINEAR)

        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        crop.save(dst_path, 'JPEG', quality=95)
        return True
    except Exception:
        return False


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Preprocess InterHand2.6M')
    parser.add_argument('--skip-crops', action='store_true',
                        help='Skip image cropping (annotations only)')
    parser.add_argument('--max-samples', type=int, default=0,
                        help='Limit samples (0=all)')
    parser.add_argument('--workers', type=int, default=0,
                        help='Workers for cropping (0=auto)')
    parser.add_argument('--max-per-pose', type=int, default=0,
                        help='Max camera views per (capture, frame). 0=all')
    args = parser.parse_args()

    n_workers = args.workers if args.workers > 0 else max(1, cpu_count() - 2)

    print('=' * 70)
    print('  InterHand2.6M Preprocessing Pipeline')
    print('=' * 70)

    # ── Step 1: Load annotations ──────────────────────────────
    print('\n[1/7] Loading annotation JSONs...')

    print('  data.json...', flush=True)
    with open(ANNOT_DIR / 'InterHand2.6M_train_data.json') as f:
        data = json.load(f)
    images_list = data['images']
    anns_list = data['annotations']
    del data
    print(f'    {len(images_list):,} images, {len(anns_list):,} annotations')

    print('  joint_3d.json...', flush=True)
    with open(ANNOT_DIR / 'InterHand2.6M_train_joint_3d.json') as f:
        joint_3d_data = json.load(f)
    print(f'    {len(joint_3d_data)} captures')

    print('  camera.json...', flush=True)
    with open(ANNOT_DIR / 'InterHand2.6M_train_camera.json') as f:
        camera_data = json.load(f)
    print(f'    {len(camera_data)} captures')

    print('  MANO_NeuralAnnot.json...', flush=True)
    with open(ANNOT_DIR / 'InterHand2.6M_train_MANO_NeuralAnnot.json') as f:
        mano_data = json.load(f)
    print(f'    {len(mano_data)} captures')

    # ── Step 2: (no-op — hands_mean not needed) ────────────────
    print('\n[2/7] Skipping hands_mean (InterHand stores full MANO theta directly)')

    # ── Step 3: Filter valid right-hand samples ───────────────
    print('\n[3/7] Filtering valid right-hand samples...')

    valid_indices = []
    stats = {'total': len(anns_list), 'not_right': 0, 'type_invalid': 0,
             'joints_invalid': 0, 'no_3d': 0, 'no_mano': 0, 'no_image': 0, 'valid': 0}

    pose_view_count = {}

    for i in range(len(anns_list)):
        if i % 200000 == 0:
            pct = i / len(anns_list) * 100
            print(f'    Scanning... {pct:.0f}% ({i:,}/{len(anns_list):,})', flush=True)

        ann = anns_list[i]
        img_info = images_list[i]

        if ann['hand_type'] != 'right':
            stats['not_right'] += 1
            continue
        if ann['hand_type_valid'] != 1:
            stats['type_invalid'] += 1
            continue

        # All 21 right-hand joints valid (joint_valid[0:21])
        jv = ann['joint_valid']
        if not all(jv[j][0] >= 1.0 for j in range(21)):
            stats['joints_invalid'] += 1
            continue

        capture = str(img_info['capture'])
        frame = str(img_info['frame_idx'])

        if capture not in joint_3d_data or frame not in joint_3d_data[capture]:
            stats['no_3d'] += 1
            continue

        if capture not in mano_data or frame not in mano_data[capture]:
            stats['no_mano'] += 1
            continue
        if mano_data[capture][frame].get('right') is None:
            stats['no_mano'] += 1
            continue

        img_path = IMAGE_ROOT / img_info['file_name']
        if not img_path.exists():
            stats['no_image'] += 1
            continue

        if args.max_per_pose > 0:
            pose_key = (int(capture), int(frame))
            cnt = pose_view_count.get(pose_key, 0)
            if cnt >= args.max_per_pose:
                continue
            pose_view_count[pose_key] = cnt + 1

        valid_indices.append(i)
        stats['valid'] += 1

        if args.max_samples > 0 and stats['valid'] >= args.max_samples:
            break

    print(f'\n    Filtering results:')
    print(f'      Total annotations:    {stats["total"]:>10,}')
    print(f'      Not right hand:       {stats["not_right"]:>10,}')
    print(f'      Type invalid:         {stats["type_invalid"]:>10,}')
    print(f'      Joints invalid:       {stats["joints_invalid"]:>10,}')
    print(f'      No 3D annotation:     {stats["no_3d"]:>10,}')
    print(f'      No MANO fit:          {stats["no_mano"]:>10,}')
    print(f'      No image file:        {stats["no_image"]:>10,}')
    print(f'      ───────────────────────────────────')
    print(f'      VALID samples:        {stats["valid"]:>10,}')

    if stats['valid'] == 0:
        print('\nERROR: No valid samples found!')
        sys.exit(1)

    # ── Step 4: Process annotations ───────────────────────────
    print(f'\n[4/7] Processing {len(valid_indices):,} samples...')

    N = len(valid_indices)
    all_landmarks = np.zeros((N, 42), dtype=np.float32)
    all_joints_3d = np.zeros((N, 21, 3), dtype=np.float32)
    all_rotations = np.zeros((N, 16, 3, 3), dtype=np.float32)
    all_capture_ids = np.zeros(N, dtype=np.int32)
    all_image_info = []

    skipped = 0
    processed = 0

    for out_idx, ann_idx in enumerate(valid_indices):
        if out_idx % 50000 == 0:
            pct = out_idx / N * 100
            print(f'    Processing... {pct:.0f}% ({out_idx:,}/{N:,})', flush=True)

        ann = anns_list[ann_idx]
        img_info = images_list[ann_idx]

        capture = str(img_info['capture'])
        frame = str(img_info['frame_idx'])
        camera = str(img_info['camera'])

        # ── 3D joints ──
        j3d_entry = joint_3d_data[capture][frame]
        # world_coord: 42 joints total. Right hand = first 21 (indices 0-20)
        world_coord = np.array(j3d_entry['world_coord'][:21], dtype=np.float64)

        # Reorder: InterHand → MediaPipe
        joints_mp = world_coord[IH_TO_MP]
        joints_mp -= joints_mp[0:1]  # wrist-center

        # Sanity: bone lengths
        index_bone = np.linalg.norm(joints_mp[6] - joints_mp[5])
        if index_bone < 5 or index_bone > 200:
            skipped += 1
            continue

        # ── 2D landmarks ──
        cam_entry = camera_data[capture]
        campos = np.array(cam_entry['campos'][camera], dtype=np.float64)
        camrot = np.array(cam_entry['camrot'][camera], dtype=np.float64)
        focal = np.array(cam_entry['focal'][camera], dtype=np.float64)
        princpt = np.array(cam_entry['princpt'][camera], dtype=np.float64)

        # Project using original world coords (before wrist-centering)
        lm_2d = project_to_2d(world_coord[IH_TO_MP], campos, camrot, focal, princpt)

        lm_norm = normalize_landmarks(lm_2d)
        if lm_norm is None:
            skipped += 1
            continue

        # ── MANO rotations ──
        mano_pose = np.array(mano_data[capture][frame]['right']['pose'], dtype=np.float64)
        rot_mat = process_mano_pose(mano_pose)

        # Verify rotation matrices (det ≈ 1.0)
        dets = np.linalg.det(rot_mat)
        if not np.allclose(dets, 1.0, atol=0.1):
            skipped += 1
            continue

        # ── Store ──
        all_landmarks[processed] = lm_norm
        all_joints_3d[processed] = joints_mp.astype(np.float32)
        all_rotations[processed] = rot_mat.astype(np.float32)
        all_capture_ids[processed] = int(capture)

        src_path = str(IMAGE_ROOT / img_info['file_name'])
        bbox = ann['bbox']
        all_image_info.append((src_path, bbox, processed))

        processed += 1

    # Trim
    all_landmarks = all_landmarks[:processed]
    all_joints_3d = all_joints_3d[:processed]
    all_rotations = all_rotations[:processed]
    all_capture_ids = all_capture_ids[:processed]

    print(f'\n    Processed: {processed:,}  Skipped: {skipped:,}')

    # Free JSON memory
    del anns_list, images_list, joint_3d_data, mano_data, camera_data

    # ── Step 5: Verification ──────────────────────────────────
    print(f'\n[5/7] Verification checks...')

    # Bone lengths
    bone_lengths = np.linalg.norm(all_joints_3d[:, 6] - all_joints_3d[:, 5], axis=-1)
    print(f'    Index PIP-MCP bone: mean={bone_lengths.mean():.1f}mm, '
          f'std={bone_lengths.std():.1f}mm, '
          f'range=[{bone_lengths.min():.1f}, {bone_lengths.max():.1f}]')

    # Rotation: mean angle from identity per finger joint
    angles = []
    for j in range(1, 16):
        R = all_rotations[:, j]
        trace = np.clip(R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2], -1, 3)
        angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
        angles.append(np.degrees(angle).mean())
    angles = np.array(angles)
    print(f'    Rotation from identity (finger joints):')
    print(f'      Overall mean: {angles.mean():.1f}°  Range: [{angles.min():.1f}°, {angles.max():.1f}°]')

    # Landmarks
    lm_std = all_landmarks.std(axis=0).mean()
    print(f'    Landmark std (mean): {lm_std:.3f}')

    # Captures
    unique_caps = np.unique(all_capture_ids)
    print(f'    Unique captures: {len(unique_caps)}')

    # Compare with FreiHAND rotations
    frei_rot_path = DATA_DIR / 'pose_params.npy'
    if frei_rot_path.exists():
        print(f'\n    Comparing with FreiHAND...')
        frei_pose = np.load(frei_rot_path)
        frei_aa = frei_pose[:, :48].reshape(-1, 16, 3)
        frei_angles = []
        for j in range(1, 16):
            theta = np.linalg.norm(frei_aa[:, j], axis=-1)
            frei_angles.append(np.degrees(theta).mean())
        frei_angles = np.array(frei_angles)

        print(f'      FreiHAND mean angles: {frei_angles.mean():.1f}°')
        print(f'      InterHand mean angles: {angles.mean():.1f}°')

        diffs = np.abs(angles - frei_angles)
        print(f'      Per-joint max diff: {diffs.max():.1f}° (joint {diffs.argmax() + 1})')
        if diffs.max() > 15:
            print(f'      WARNING: Large mismatch! Sign flip may need adjustment.')
        else:
            print(f'      OK — distributions match within 15°')

    # ── Step 6: Save .npy arrays ──────────────────────────────
    print(f'\n[6/7] Saving .npy arrays...')

    np.save(DATA_DIR / 'interhand_landmarks.npy', all_landmarks)
    print(f'    interhand_landmarks.npy: {all_landmarks.shape}')

    np.save(DATA_DIR / 'interhand_joints_3d.npy', all_joints_3d)
    print(f'    interhand_joints_3d.npy: {all_joints_3d.shape}')

    np.save(DATA_DIR / 'interhand_rotations.npy', all_rotations)
    print(f'    interhand_rotations.npy: {all_rotations.shape}')

    np.save(DATA_DIR / 'interhand_capture_ids.npy', all_capture_ids)
    print(f'    interhand_capture_ids.npy: {all_capture_ids.shape}')

    # ── Step 7: Crop images ───────────────────────────────────
    if args.skip_crops:
        print(f'\n[7/7] Skipping image cropping (--skip-crops)')
        paths = [info[0] for info in all_image_info]
        with open(DATA_DIR / 'interhand_image_paths.json', 'w') as f:
            json.dump(paths, f)
        print(f'    Saved {len(paths)} original image paths')
    else:
        print(f'\n[7/7] Cropping {len(all_image_info):,} images to 224x224...')
        print(f'    Output: {CROP_DIR}')
        print(f'    Workers: {n_workers}')

        os.makedirs(CROP_DIR, exist_ok=True)

        crop_tasks = []
        crop_paths = []
        for src_path, bbox, idx in all_image_info:
            dst_path = str(CROP_DIR / f'{idx:06d}.jpg')
            crop_tasks.append((src_path, dst_path, bbox))
            crop_paths.append(dst_path)

        done = 0
        failed = 0
        with Pool(n_workers) as pool:
            for i, success in enumerate(pool.imap_unordered(
                    crop_single_image, crop_tasks, chunksize=200)):
                if success:
                    done += 1
                else:
                    failed += 1
                total = i + 1
                if total % 50000 == 0 or total == len(crop_tasks):
                    pct = total / len(crop_tasks) * 100
                    print(f'    Cropping... {pct:.0f}% ({total:,}/{len(crop_tasks):,})  '
                          f'done={done:,} failed={failed:,}', flush=True)

        print(f'    Done: {done:,}  Failed: {failed:,}')

        with open(DATA_DIR / 'interhand_image_paths.json', 'w') as f:
            json.dump(crop_paths, f)
        print(f'    Saved {len(crop_paths)} crop paths')

    # ── Summary ───────────────────────────────────────────────
    print('\n' + '=' * 70)
    print(f'  Preprocessing complete!')
    print(f'  Total samples: {processed:,}')
    print(f'  Files saved to: {DATA_DIR}')
    print('=' * 70)


if __name__ == '__main__':
    main()
