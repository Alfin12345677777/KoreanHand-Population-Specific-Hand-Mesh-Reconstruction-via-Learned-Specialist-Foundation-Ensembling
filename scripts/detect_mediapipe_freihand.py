#!/usr/bin/env python3
"""
Detect MediaPipe 2D landmarks on FreiHAND training images.

Saves:
  data/freihand_mediapipe_landmarks.npy  — (130240, 42) normalized 2D
  data/freihand_mediapipe_valid.npy      — (130240,) bool mask
  data/freihand_mediapipe_confidence.npy — (130240,) float detection confidence

Normalization matches training format:
  - wrist-relative (joint 0 = origin)
  - scaled by wrist→middle fingertip distance (joint 12)
  - clipped to [-5, 5]
  - flattened to 42-dim
"""

import os
import sys
import numpy as np
import mediapipe as mp
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
IMG_DIR = os.path.join(DATA_DIR, 'training', 'rgb')

MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'hand_landmarker.task')

OUT_LM   = os.path.join(DATA_DIR, 'freihand_mediapipe_landmarks.npy')
OUT_MASK = os.path.join(DATA_DIR, 'freihand_mediapipe_valid.npy')
OUT_CONF = os.path.join(DATA_DIR, 'freihand_mediapipe_confidence.npy')


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-images', type=int, default=130240,
                        help='Number of images to process (default: all 130240)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from partial cache')
    args = parser.parse_args()

    n_images = args.n_images

    # Check for partial results
    if args.resume and os.path.exists(OUT_LM):
        landmarks = np.load(OUT_LM)
        valid = np.load(OUT_MASK)
        confidence = np.load(OUT_CONF)
        # Find where we left off (last valid or processed index)
        start_idx = 0
        for i in range(n_images - 1, -1, -1):
            if valid[i] or np.any(landmarks[i] != 0):
                start_idx = i + 1
                break
        print(f"Resuming from index {start_idx}")
    else:
        landmarks = np.zeros((n_images, 42), dtype=np.float32)
        valid = np.zeros(n_images, dtype=bool)
        confidence = np.zeros(n_images, dtype=np.float32)
        start_idx = 0

    # Set up MediaPipe
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        num_hands=1,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

    n_detected = int(valid[:start_idx].sum())
    n_failed = start_idx - n_detected

    for idx in tqdm(range(start_idx, n_images), desc="MediaPipe detection",
                    initial=start_idx, total=n_images):
        img_path = os.path.join(IMG_DIR, f"{idx:08d}.jpg")
        if not os.path.exists(img_path):
            n_failed += 1
            continue

        mp_img = mp.Image.create_from_file(img_path)
        w, h = mp_img.width, mp_img.height

        result = detector.detect(mp_img)

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            lm = np.array([[l.x * w, l.y * h] for l in hand], dtype=np.float32)

            # Get confidence score
            conf = result.handedness[0][0].score if result.handedness else 0.5

            # Normalize: wrist-relative, scale by joint 12 (middle fingertip)
            lm -= lm[0:1]  # wrist-relative
            scale = np.linalg.norm(lm[12])
            if scale < 1e-6:
                n_failed += 1
                continue
            lm /= scale
            lm_flat = np.clip(lm.reshape(42), -5.0, 5.0)

            landmarks[idx] = lm_flat
            valid[idx] = True
            confidence[idx] = conf
            n_detected += 1
        else:
            n_failed += 1

        # Save checkpoint every 10000 images
        if (idx + 1) % 10000 == 0:
            np.save(OUT_LM, landmarks)
            np.save(OUT_MASK, valid)
            np.save(OUT_CONF, confidence)
            pct = n_detected / (idx + 1) * 100
            print(f"  Checkpoint at {idx+1}: {n_detected} detected ({pct:.1f}%), "
                  f"{n_failed} failed")

    detector.close()

    # Final save
    np.save(OUT_LM, landmarks)
    np.save(OUT_MASK, valid)
    np.save(OUT_CONF, confidence)

    pct = n_detected / n_images * 100
    print(f"\nDone! {n_detected}/{n_images} detected ({pct:.1f}%)")
    print(f"Failed: {n_failed}")
    print(f"Saved:")
    print(f"  {OUT_LM}   {landmarks.shape}")
    print(f"  {OUT_MASK} {valid.shape}")
    print(f"  {OUT_CONF} {confidence.shape}")

    # Quick sanity check against GT
    gt_lm = np.load(os.path.join(DATA_DIR, 'landmarks_2d.npy'))
    # Compare first 100 valid base images
    diffs = []
    for i in range(min(1000, len(gt_lm))):
        if valid[i]:
            diff = np.abs(landmarks[i] - gt_lm[i]).mean()
            diffs.append(diff)
    if diffs:
        print(f"\nSanity check (GT vs MediaPipe, {len(diffs)} base samples):")
        print(f"  Mean abs diff: {np.mean(diffs):.4f}")
        print(f"  Median abs diff: {np.median(diffs):.4f}")
        print(f"  Max abs diff: {np.max(diffs):.4f}")


if __name__ == '__main__':
    main()
