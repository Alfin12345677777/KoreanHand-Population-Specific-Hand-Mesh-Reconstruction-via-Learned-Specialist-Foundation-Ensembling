"""
finetune_hamer_head_korean.py
=============================
Fair-comparison ablation: fine-tune HaMeR's MANO head on KOREAN data (AIHub VL,
92,443 samples). Same protocol as scripts/finetune_hamer_head.py but Korean data.

This produces a HaMeR baseline that has SEEN Korean during training, addressing
the reviewer critique: "you compared trained-on-Korean us vs zero-shot HaMeR,
which is unfair." With this baseline we can claim:
  - Apples-to-apples comparison: HaMeR(head-FT-Korean) vs OURS(trained-on-Korean)
  - Both saw Korean data; differences attribute to architecture/scale, not data.

Frozen: HaMeR ViT-H backbone (~631M params).
Trained: HaMeR mano_head only (~40M params).

Inputs:
  - HaMeR pretrained ckpt: hamer_repo/_DATA/hamer_ckpts/checkpoints/hamer.ckpt
  - AIHub Korean images:   data/aihub_korean_train_150k/rgb/{i:06d}.jpg
  - AIHub GT 3D joints:    data/aihub_korean_train_150k/joints3d_mm.npy (mm, MP21 order)
  - AIHub GT rotations:    data/aihub_korean_train_150k/rotations.npy (16, 3, 3)

Output:
  - models/hamer_head_finetuned_korean_ep{N}.ckpt
  - eval table appended to: outputs/hamer_korean_ablation.json

Usage:
  CUDA_VISIBLE_DEVICES=0 hamer_venv/bin/python scripts/finetune_hamer_head_korean.py
"""
import os, sys, json
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAMER_ROOT = os.path.join(PROJECT_ROOT, 'hamer_repo')
sys.path.insert(0, HAMER_ROOT)
os.chdir(HAMER_ROOT)

from hamer.models import load_hamer

DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
KOREAN_DIR = os.path.join(DATA_DIR, 'aihub_korean_train_150k')
IMG_DIR = os.path.join(KOREAN_DIR, 'rgb')
OUT_CKPT = os.path.join(PROJECT_ROOT, 'models', 'hamer_head_finetuned_korean.ckpt')

BATCH_SIZE = 16
EPOCHS = 3
LR = 1e-4


def preprocess(img_bgr, target_size):
    img_resized = cv2.resize(img_bgr, (target_size, target_size), cv2.INTER_LINEAR)
    img_rgb = img_resized[:, :, ::-1].copy()
    img_tensor = torch.from_numpy(img_rgb).float().permute(2, 0, 1)
    img_tensor = (img_tensor / 255.0 - 0.5) * 2.0
    return img_tensor


def geodesic_loss(R_pred, R_gt):
    """Mean SO(3) geodesic distance over batch of (B, 16, 3, 3) rotation matrices."""
    RR = R_pred @ R_gt.transpose(-1, -2)
    traces = RR.diagonal(dim1=-2, dim2=-1).sum(-1)
    cos_ang = torch.clamp((traces - 1) / 2, -1 + 1e-6, 1 - 1e-6)
    return torch.acos(cos_ang).mean()


def main():
    device = torch.device('cuda')
    print('Loading HaMeR...')
    model, model_cfg = load_hamer('_DATA/hamer_ckpts/checkpoints/hamer.ckpt')
    model.to(device)

    # Freeze ViT-H backbone + discriminator. Train only mano_head (~40M params).
    n_total = 0
    n_trainable = 0
    for name, p in model.named_parameters():
        n_total += p.numel()
        if name.startswith('mano_head.'):
            n_trainable += p.numel()
        else:
            p.requires_grad = False
    print(f'  Backbone+discriminator frozen. Trainable: {n_trainable/1e6:.2f}M / {n_total/1e6:.2f}M')
    assert n_trainable < 50e6, f"Too many trainable params ({n_trainable/1e6:.1f}M)"

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR, weight_decay=1e-4)

    # Load AIHub Korean GT
    j3d_all = np.load(os.path.join(KOREAN_DIR, 'joints3d_mm.npy')).astype(np.float32)  # (N, 21, 3) mm, MP21
    j3d_wr = j3d_all - j3d_all[:, 0:1]   # wrist-relative
    R_gt_all = np.load(os.path.join(KOREAN_DIR, 'rotations.npy')).astype(np.float32)   # (N, 16, 3, 3)
    N_TOTAL = len(j3d_all)
    print(f'  Loaded {N_TOTAL} Korean AIHub training samples')

    # Use ALL samples for training (Korean test bundle is held-out separately at data/aihub_korean_test/)
    train_indices = list(range(N_TOTAL))

    for epoch in range(EPOCHS):
        np.random.shuffle(train_indices)
        total_loss_pos = total_loss_rot = 0
        n_batches = 0
        pbar = tqdm(range(0, len(train_indices), BATCH_SIZE), desc=f'ep{epoch+1}')
        for start in pbar:
            end = min(start + BATCH_SIZE, len(train_indices))
            batch_indices = train_indices[start:end]
            batch_imgs, batch_xyz, batch_rot = [], [], []
            valid_idx = []
            for i in batch_indices:
                p = os.path.join(IMG_DIR, f'{i:06d}.jpg')
                img = cv2.imread(p)
                if img is None:
                    continue
                batch_imgs.append(preprocess(img, model_cfg.MODEL.IMAGE_SIZE))
                batch_xyz.append(j3d_wr[i])
                batch_rot.append(R_gt_all[i])
                valid_idx.append(i)
            if len(batch_imgs) == 0:
                continue
            batch = {'img': torch.stack(batch_imgs).to(device)}
            xyz_gt = torch.tensor(np.stack(batch_xyz)).to(device)         # (B, 21, 3) mm
            rot_gt = torch.tensor(np.stack(batch_rot)).to(device)         # (B, 16, 3, 3)

            out = model(batch)
            j_pred = out['pred_keypoints_3d'] * 1000.0   # m -> mm
            j_pred = j_pred - j_pred[:, 0:1]
            go = out['pred_mano_params']['global_orient']  # (B, 1, 3, 3)
            hp = out['pred_mano_params']['hand_pose']      # (B, 15, 3, 3)
            R_pred = torch.cat([go, hp], dim=1)            # (B, 16, 3, 3)

            loss_pos = F.l1_loss(j_pred, xyz_gt)
            loss_rot = geodesic_loss(R_pred, rot_gt)
            loss = loss_pos + 5.0 * loss_rot

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()

            total_loss_pos += loss_pos.item()
            total_loss_rot += loss_rot.item()
            n_batches += 1
            if n_batches % 10 == 0:
                pbar.set_postfix(pos=f'{total_loss_pos/n_batches:.2f}mm',
                                 rot=f'{np.degrees(total_loss_rot/n_batches):.2f}deg')
        print(f'  Epoch {epoch+1}: pos={total_loss_pos/n_batches:.3f}mm  '
              f'rot={np.degrees(total_loss_rot/n_batches):.3f}°')

        # Save after each epoch
        ckpt_path = OUT_CKPT.replace('.ckpt', f'_ep{epoch+1}.ckpt')
        torch.save({'state_dict': model.state_dict(),
                    'epoch': epoch + 1,
                    'pos_loss': total_loss_pos / n_batches,
                    'rot_loss_deg': np.degrees(total_loss_rot / n_batches)},
                   ckpt_path)
        print(f'  Saved: {ckpt_path}')


if __name__ == '__main__':
    main()
