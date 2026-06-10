"""
extract_hamer_pseudolabels.py
=============================
Run HaMeR inference on FreiHAND images to generate pseudo-label rotation matrices.
These are used as distillation targets for our lightweight model.

Output: data/hamer_pseudo_rotations.npy — (N, 16, 3, 3) float32

Usage:
  CUDA_VISIBLE_DEVICES=1 /home/user/Documents/Handpose_project/hamer_venv/bin/python \
      scripts/extract_hamer_pseudolabels.py
"""

import os, sys
import numpy as np
import torch
import cv2
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAMER_ROOT = os.path.join(PROJECT_ROOT, 'hamer_repo')

# Add hamer to path and change CWD so relative _DATA path resolves correctly
sys.path.insert(0, HAMER_ROOT)
os.chdir(HAMER_ROOT)

from hamer.models import load_hamer, DEFAULT_CHECKPOINT

DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
IMG_DIR = os.path.join(DATA_DIR, 'training', 'rgb')
OUTPUT_PATH = os.path.join(DATA_DIR, 'hamer_pseudo_rotations.npy')

# FreiHAND has 32560 base images × 4 augmentations = 130240
# Augmented images share the same MANO params as base, so we only
# need to run HaMeR on 32560 unique images, then tile 4×.
N_BASE = 32560
N_AUG_COPIES = 4
BATCH_SIZE = 64


def preprocess_freihand_for_hamer(img_bgr, target_size=256):
    """
    Preprocess a FreiHAND 224x224 cropped hand image for HaMeR.

    HaMeR expects 256x256 images, then internally crops 32px from left/right
    to get 256x192 for the ViT backbone.

    FreiHAND images are already hand-centered 224x224 crops.
    We resize to 256x256 with padding to preserve aspect ratio.
    """
    h, w = img_bgr.shape[:2]

    # Resize to 256x256 (slight stretch is OK for square images)
    img_resized = cv2.resize(img_bgr, (target_size, target_size),
                             interpolation=cv2.INTER_LINEAR)

    # Convert BGR → RGB, HWC → CHW, uint8 → float32
    img_rgb = img_resized[:, :, ::-1].copy()
    img_tensor = torch.from_numpy(img_rgb).float().permute(2, 0, 1)  # (3, 256, 256)

    # ImageNet normalization (HaMeR uses same as standard)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1) * 255.0
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1) * 255.0
    img_tensor = (img_tensor - mean) / std

    return img_tensor


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Load HaMeR (checkpoint already extracted)
    model, model_cfg = load_hamer(DEFAULT_CHECKPOINT)
    model = model.to(device)
    model.eval()
    print(f'HaMeR loaded from {DEFAULT_CHECKPOINT}')
    print(f'  Image size: {model_cfg.MODEL.IMAGE_SIZE}')

    # Collect all base image paths (first 32560)
    img_paths = []
    for i in range(N_BASE):
        path = os.path.join(IMG_DIR, f'{i:08d}.jpg')
        if not os.path.exists(path):
            raise FileNotFoundError(f'Missing: {path}')
        img_paths.append(path)
    print(f'  Found {len(img_paths)} base FreiHAND images')

    # Run inference in batches
    all_rotations = []  # will be (N_BASE, 16, 3, 3)

    with torch.no_grad():
        for start in tqdm(range(0, N_BASE, BATCH_SIZE), desc='HaMeR inference'):
            end = min(start + BATCH_SIZE, N_BASE)
            batch_imgs = []

            for i in range(start, end):
                img_bgr = cv2.imread(img_paths[i])
                img_tensor = preprocess_freihand_for_hamer(img_bgr,
                    target_size=model_cfg.MODEL.IMAGE_SIZE)
                batch_imgs.append(img_tensor)

            batch_tensor = torch.stack(batch_imgs).to(device)  # (B, 3, 256, 256)

            # HaMeR expects batch dict with 'img' key
            batch = {'img': batch_tensor}
            output = model(batch)

            # Extract rotations: global_orient (B, 1, 3, 3) + hand_pose (B, 15, 3, 3)
            global_orient = output['pred_mano_params']['global_orient']  # (B, 1, 3, 3)
            hand_pose = output['pred_mano_params']['hand_pose']          # (B, 15, 3, 3)

            # Concatenate to (B, 16, 3, 3)
            rotations = torch.cat([global_orient, hand_pose], dim=1)     # (B, 16, 3, 3)
            all_rotations.append(rotations.cpu().numpy())

    # Stack all batches → (N_BASE, 16, 3, 3)
    base_rotations = np.concatenate(all_rotations, axis=0)
    print(f'\nBase rotations: {base_rotations.shape}')

    # Tile 4× for augmented copies (same MANO params, different backgrounds)
    full_rotations = np.tile(base_rotations, (N_AUG_COPIES, 1, 1, 1))
    print(f'Full rotations (4× tiled): {full_rotations.shape}')

    # Verify rotation matrices are valid SO(3)
    det = np.linalg.det(full_rotations.reshape(-1, 3, 3))
    orth_err = np.abs(
        np.einsum('...ij,...kj->...ik', full_rotations.reshape(-1, 3, 3),
                  full_rotations.reshape(-1, 3, 3))
        - np.eye(3)
    ).max()
    print(f'  Det range: [{det.min():.4f}, {det.max():.4f}] (should be ~1.0)')
    print(f'  Max orthogonality error: {orth_err:.6f} (should be ~0)')

    # Save
    np.save(OUTPUT_PATH, full_rotations.astype(np.float32))
    print(f'\nSaved: {OUTPUT_PATH}')
    print(f'  Shape: {full_rotations.shape}')
    print(f'  Size: {full_rotations.nbytes / 1e6:.1f} MB')

    # Quick comparison with FreiHAND GT
    from train_semgcn_dualhead import axis_angle_to_matrix
    gt_pose = np.load(os.path.join(DATA_DIR, 'pose_params.npy')).astype(np.float32)
    gt_rot = axis_angle_to_matrix(
        torch.from_numpy(gt_pose[:N_BASE].reshape(-1, 16, 3))).numpy()

    # Compare first 100 samples
    R_diff = np.einsum('...ij,...kj->...ik',
                       base_rotations[:100, 1:],  # skip wrist
                       gt_rot[:100, 1:])
    trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
    angles = np.arccos(np.clip((trace - 1) / 2, -1, 1))
    mean_err = np.degrees(angles.mean())
    print(f'\n  HaMeR vs GT rotation error (first 100, joints 1-15): {mean_err:.1f} deg')
    print(f'  (This tells us if HaMeR and GT use the same MANO convention)')


if __name__ == '__main__':
    main()
