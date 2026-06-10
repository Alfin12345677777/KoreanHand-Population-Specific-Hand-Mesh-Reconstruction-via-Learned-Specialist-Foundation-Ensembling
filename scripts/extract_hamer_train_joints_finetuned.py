"""
extract_hamer_train_joints_finetuned.py
========================================
Same as extract_hamer_train_joints.py but loads the FINE-TUNED HaMeR checkpoint
(models/hamer_finetuned_head_ep3.ckpt) instead of the original.

Output: data/hamer_train_joints_finetuned.npy   shape (130240, 21, 3) float32 mm

Usage:
  CUDA_VISIBLE_DEVICES=1 hamer_venv/bin/python scripts/extract_hamer_train_joints_finetuned.py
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
OUT_JOINTS = os.path.join(DATA_DIR, 'hamer_train_joints_finetuned.npy')
FINETUNED_CKPT = os.path.join(PROJECT_ROOT, 'models/hamer_finetuned_head_ep3.ckpt')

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
    print('Loading HaMeR architecture...')
    model, model_cfg = load_hamer('_DATA/hamer_ckpts/checkpoints/hamer.ckpt')

    print(f'Loading fine-tuned weights from: {FINETUNED_CKPT}')
    ckpt = torch.load(FINETUNED_CKPT, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['state_dict'])
    print(f'  Fine-tuned ep={ckpt["epoch"]}, pos_loss={ckpt["pos_loss"]:.3f}mm')

    model.eval().to(device)
    print(f'\nRunning on full FreiHAND train: {N_BASE} base images')

    all_joints = []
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
            joints = out['pred_keypoints_3d'].cpu().numpy() * 1000.0  # m → mm
            joints = joints - joints[:, 0:1, :]  # wrist-relative
            all_joints.append(joints)

    base_joints = np.concatenate(all_joints, axis=0).astype(np.float32)
    print(f'\nBase joints: {base_joints.shape}')

    # Tile 4× for augmented copies (same hand pose per base)
    full_joints = np.tile(base_joints, (N_AUG, 1, 1))
    print(f'Tiled (4× aug): {full_joints.shape}')
    print(f'  range x[{full_joints[..., 0].min():.1f}, {full_joints[..., 0].max():.1f}] '
          f'y[{full_joints[..., 1].min():.1f}, {full_joints[..., 1].max():.1f}] '
          f'z[{full_joints[..., 2].min():.1f}, {full_joints[..., 2].max():.1f}] (mm)')

    np.save(OUT_JOINTS, full_joints)
    print(f'\nSaved: {OUT_JOINTS}')
    print(f'  Size: {full_joints.nbytes / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
