"""
extract_hamer_train_rotations.py
=================================
Run HaMeR on full FreiHAND train set (32,560 base images), save 16 MANO
rotation matrices per sample. Tile 4× for augmented copies (same MANO pose).

Why rotations > joints as distillation target:
  Joints are shape-dependent (depend on MANO betas + camera + frame).
  Rotations are pure pose — shape-independent, frame-independent, directly
  comparable to our rotation head's output. Cleanest possible distill signal.

Output: data/hamer_train_rotations.npy   shape (130240, 16, 3, 3) float32

Usage:
  CUDA_VISIBLE_DEVICES=0 hamer_venv/bin/python scripts/extract_hamer_train_rotations.py
"""
import os, sys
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
OUT_ROTS = os.path.join(DATA_DIR, 'hamer_train_rotations.npy')

N_BASE = 32560
N_AUG = 4
BATCH_SIZE = 64


def preprocess(img_bgr, target_size=256):
    img_resized = cv2.resize(img_bgr, (target_size, target_size), cv2.INTER_LINEAR)
    img_rgb = img_resized[:, :, ::-1].copy()
    img_tensor = torch.from_numpy(img_rgb).float().permute(2, 0, 1)
    img_tensor = (img_tensor / 255.0 - 0.5) * 2.0
    return img_tensor


def main():
    device = torch.device('cuda')
    print('Loading HaMeR...')
    model, model_cfg = load_hamer('_DATA/hamer_ckpts/checkpoints/hamer.ckpt')
    model.eval().to(device)
    print(f'  HaMeR image size: {model_cfg.MODEL.IMAGE_SIZE}')
    print(f'\nRunning on full FreiHAND train: {N_BASE} base images')

    all_rots = []
    with torch.no_grad():
        for start in tqdm(range(0, N_BASE, BATCH_SIZE)):
            end = min(start + BATCH_SIZE, N_BASE)
            batch_imgs = []
            for i in range(start, end):
                p = os.path.join(IMG_DIR, f'{i:08d}.jpg')
                img = cv2.imread(p)
                batch_imgs.append(preprocess(img, model_cfg.MODEL.IMAGE_SIZE))
            batch = {'img': torch.stack(batch_imgs).to(device)}
            out = model(batch)
            # MANO rotation parameters (3x3 rotation matrices)
            go = out['pred_mano_params']['global_orient']  # (B, 1, 3, 3)
            hp = out['pred_mano_params']['hand_pose']      # (B, 15, 3, 3)
            rots = torch.cat([go, hp], dim=1).cpu().numpy()  # (B, 16, 3, 3)
            all_rots.append(rots)

    base_rots = np.concatenate(all_rots, axis=0).astype(np.float32)
    print(f'\nBase rotations: {base_rots.shape}')

    # Tile 4x for augmented copies (same hand pose per base)
    full_rots = np.tile(base_rots, (N_AUG, 1, 1, 1))
    print(f'Tiled (4x aug): {full_rots.shape}')
    # Sanity: rotation matrices should be orthonormal, det ~= 1
    sample_det = np.linalg.det(full_rots[0])
    print(f'  Sample det (should be ~1): {sample_det}')
    print(f'  Sample matrix [0,0]:\n{full_rots[0, 0]}')

    np.save(OUT_ROTS, full_rots)
    print(f'\nSaved: {OUT_ROTS}')
    print(f'  Size: {full_rots.nbytes / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
