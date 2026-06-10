"""
preprocess_korean_test.py
=========================

Turn a folder of captured Korean hand photos into the .npy layout the
existing evaluation/training pipeline expects.

Input:
  data/korean_test/raw/{subject}_{pose}_{angle}[_NN].jpg
  (plus optional sidecar .json from capture_korean.py — used to skip
   detection if it's already there)

Output:
  data/korean_test/
    landmarks_2d.npy   (N, 21, 2)  pixel coords
    landmarks_norm.npy (N, 21, 2)  normalized 0-1 coords
    rgb/{idx:04d}.jpg  cropped & resized to 224x224
    subject_id.npy     (N,) S1 string array
    pose_label.npy     (N,) S1 string array
    angle.npy          (N,) S1 string array
    valid.npy          (N,) bool — True if MediaPipe found a hand
    bbox.npy           (N, 4) x1,y1,x2,y2 in original image coords
    manifest.json      counts per subject / pose, paths, settings

Usage:
  my_venv/bin/python scripts/preprocess_korean_test.py
  my_venv/bin/python scripts/preprocess_korean_test.py --raw-dir /alt/path
"""

import os, sys, json, glob, re, shutil, argparse
import numpy as np
import cv2
from collections import defaultdict

import mediapipe as mp
from mediapipe.tasks import python as mp_py
from mediapipe.tasks.python import vision as mp_vision

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'hand_landmarker.task')
DEFAULT_RAW = os.path.join(PROJECT_ROOT, 'data', 'korean_test', 'raw')
DEFAULT_OUT = os.path.join(PROJECT_ROOT, 'data', 'korean_test')

# Matches s01_fist_top.jpg, s10_pinch_45_02.jpg, etc.
FNAME_RE = re.compile(r'^(s\d+)_([a-zA-Z]+)_(top|45|front)(?:_(\d+))?\.jpg$')


def make_detector():
    opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_py.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.3,  # gentler — we want recall here
    )
    return mp_vision.HandLandmarker.create_from_options(opts)


def crop_and_resize(img, landmarks_px, out_size=224, pad_frac=0.30):
    """Tight square crop around the hand, resized to out_size."""
    x1, y1 = landmarks_px.min(axis=0)
    x2, y2 = landmarks_px.max(axis=0)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * (0.5 + pad_frac)
    half = max(half, 30)  # don't go absurdly tight
    bx1, by1 = int(cx - half), int(cy - half)
    bx2, by2 = int(cx + half), int(cy + half)

    h, w = img.shape[:2]
    bx1, by1 = max(0, bx1), max(0, by1)
    bx2, by2 = min(w, bx2), min(h, by2)
    crop = img[by1:by2, bx1:bx2]
    if crop.size == 0:
        return None, (bx1, by1, bx2, by2)
    crop_resized = cv2.resize(crop, (out_size, out_size))
    return crop_resized, (bx1, by1, bx2, by2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw-dir', default=DEFAULT_RAW)
    ap.add_argument('--out-dir', default=DEFAULT_OUT)
    ap.add_argument('--out-size', type=int, default=224,
                    help='cropped RGB output resolution')
    ap.add_argument('--keep-invalid', action='store_true',
                    help='keep entries where MediaPipe failed (valid=False)')
    args = ap.parse_args()

    if not os.path.isdir(args.raw_dir):
        print(f'ERROR: raw dir does not exist: {args.raw_dir}')
        sys.exit(1)

    jpgs = sorted(glob.glob(os.path.join(args.raw_dir, '*.jpg')))
    if not jpgs:
        print(f'ERROR: no .jpg files in {args.raw_dir}')
        sys.exit(1)
    print(f'Found {len(jpgs)} photos in {args.raw_dir}')

    rgb_out = os.path.join(args.out_dir, 'rgb')
    os.makedirs(rgb_out, exist_ok=True)

    detector = make_detector()

    records = []   # (subject, pose, angle, landmarks_px, landmarks_norm, valid, bbox, src_path)
    n_invalid = 0
    stats = defaultdict(int)

    for jpg in jpgs:
        fname = os.path.basename(jpg)
        m = FNAME_RE.match(fname)
        if not m:
            print(f'  skip (bad name): {fname}')
            continue
        subject, pose, angle, _ = m.groups()

        img = cv2.imread(jpg)
        if img is None:
            print(f'  skip (unreadable): {fname}')
            continue
        h, w = img.shape[:2]

        # Prefer sidecar JSON if present
        side_path = jpg.replace('.jpg', '.json')
        used_sidecar = False
        landmarks_norm = None
        if os.path.exists(side_path):
            try:
                with open(side_path) as f:
                    sd = json.load(f)
                if 'landmarks_norm' in sd and len(sd['landmarks_norm']) == 21:
                    landmarks_norm = np.array(sd['landmarks_norm'], dtype=np.float32)[:, :2]
                    used_sidecar = True
            except Exception as e:
                print(f'  sidecar parse failed for {fname}: {e}')

        if landmarks_norm is None:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            result = detector.detect(mp_img)
            if not result.hand_landmarks:
                n_invalid += 1
                print(f'  MediaPipe MISS: {fname}')
                if args.keep_invalid:
                    records.append({
                        'subject': subject, 'pose': pose, 'angle': angle,
                        'lm_norm': np.full((21, 2), np.nan, dtype=np.float32),
                        'lm_px':   np.full((21, 2), np.nan, dtype=np.float32),
                        'valid': False,
                        'bbox': (0, 0, w, h),
                        'src': jpg,
                    })
                continue
            landmarks_norm = np.array(
                [[lm.x, lm.y] for lm in result.hand_landmarks[0]], dtype=np.float32)

        landmarks_px = landmarks_norm * np.array([w, h], dtype=np.float32)

        # Crop & save
        crop, bbox = crop_and_resize(img, landmarks_px, out_size=args.out_size)
        if crop is None:
            n_invalid += 1
            print(f'  bad crop: {fname}')
            continue
        idx = len(records)
        out_jpg = os.path.join(rgb_out, f'{idx:04d}.jpg')
        cv2.imwrite(out_jpg, crop, [cv2.IMWRITE_JPEG_QUALITY, 92])

        records.append({
            'subject': subject, 'pose': pose, 'angle': angle,
            'lm_norm': landmarks_norm,
            'lm_px':   landmarks_px,
            'valid': True,
            'bbox': bbox,
            'src': jpg,
            'sidecar': used_sidecar,
        })
        stats[(subject, pose)] += 1

    if not records:
        print('No valid samples — nothing to save.')
        return

    # Pack arrays
    N = len(records)
    landmarks_2d = np.stack([r['lm_px']   for r in records]).astype(np.float32)
    landmarks_norm = np.stack([r['lm_norm'] for r in records]).astype(np.float32)
    subjects = np.array([r['subject'] for r in records])
    poses    = np.array([r['pose']    for r in records])
    angles   = np.array([r['angle']   for r in records])
    valid    = np.array([r['valid']   for r in records], dtype=bool)
    bboxes   = np.array([r['bbox']    for r in records], dtype=np.int32)

    np.save(os.path.join(args.out_dir, 'landmarks_2d.npy'),   landmarks_2d)
    np.save(os.path.join(args.out_dir, 'landmarks_norm.npy'), landmarks_norm)
    np.save(os.path.join(args.out_dir, 'subject_id.npy'),     subjects)
    np.save(os.path.join(args.out_dir, 'pose_label.npy'),     poses)
    np.save(os.path.join(args.out_dir, 'angle.npy'),          angles)
    np.save(os.path.join(args.out_dir, 'valid.npy'),          valid)
    np.save(os.path.join(args.out_dir, 'bbox.npy'),           bboxes)

    manifest = {
        'n_samples': int(N),
        'n_invalid_skipped': int(n_invalid),
        'n_subjects': int(len(set(subjects.tolist()))),
        'n_poses': int(len(set(poses.tolist()))),
        'rgb_dir': 'rgb/',
        'out_size': args.out_size,
        'per_subject_per_pose': {f'{s}/{p}': int(c) for (s, p), c in stats.items()},
        'note': 'landmarks are MediaPipe Hands (21 pts, MCP-first); valid=False means detection failed.',
    }
    with open(os.path.join(args.out_dir, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)

    print('\n' + '=' * 60)
    print(f'  Saved to: {args.out_dir}/')
    print(f'  Samples:  {N} valid, {n_invalid} skipped')
    print(f'  Subjects: {sorted(set(subjects.tolist()))}')
    print(f'  Poses:    {sorted(set(poses.tolist()))}')
    print('=' * 60)


if __name__ == '__main__':
    main()
