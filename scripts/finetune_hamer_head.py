"""
finetune_hamer_head.py
======================
Fine-tune HaMeR's MANO regression head on FreiHAND train (excluding our val).
ViT-H backbone is frozen — only the small MANO head + camera head are trained.
Practical alternative to full HaMeR fine-tuning (which needs 100GB+ pre-tarred
data we don't have).

Inputs:
  - HaMeR pretrained checkpoint: hamer_repo/_DATA/hamer_ckpts/checkpoints/hamer.ckpt
  - FreiHAND images: data/training/rgb/{i:08d}.jpg
  - FreiHAND GT 3D joints (wrist-relative mm): data/training_xyz.json
  - FreiHAND GT MANO rotations: data/rotation_targets_blended.npy
  - Train/val split: same seed=42 as our model (excludes val from training)

Output:
  - models/hamer_finetuned_head.ckpt  (HaMeR weights with head re-trained)

After this finishes, re-run extract_hamer_train_joints.py and
extract_hamer_train_rotations.py with the new checkpoint to produce better
distillation targets, then launch v41.

Usage:
  CUDA_VISIBLE_DEVICES=1 hamer_venv/bin/python scripts/finetune_hamer_head.py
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
IMG_DIR = os.path.join(DATA_DIR, 'training', 'rgb')
OUT_CKPT = os.path.join(PROJECT_ROOT, 'models', 'hamer_finetuned_head.ckpt')

N_BASE = 32560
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
    # Bug fix: previous version's 'fc' keyword matched ViT MLP layers (mlp.fc1/fc2),
    # accidentally unfreezing 420M backbone params and risking catastrophic forgetting.
    n_total = 0
    n_trainable = 0
    for name, p in model.named_parameters():
        n_total += p.numel()
        # Train ONLY mano_head — exact top-level prefix match
        if name.startswith('mano_head.'):
            n_trainable += p.numel()
        else:
            p.requires_grad = False
    print(f'  Backbone+discriminator frozen. Trainable: {n_trainable/1e6:.2f}M / {n_total/1e6:.2f}M params')
    assert n_trainable < 50e6, f"Too many trainable params ({n_trainable/1e6:.1f}M) — backbone may not be frozen"

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR, weight_decay=1e-4)

    # Load GT
    with open(os.path.join(DATA_DIR, 'training_xyz.json')) as f:
        xyz = np.array(json.load(f), dtype=np.float32) * 1000.0  # mm
    xyz_wr = xyz - xyz[:, 0:1]   # wrist-relative
    R_gt_all = np.load(os.path.join(DATA_DIR, 'rotation_targets_blended.npy'))
    rc = np.load(os.path.join(DATA_DIR, 'rotation_confidence.npy'))

    # Train/val split (same seed as our model)
    rng = np.random.RandomState(42)
    base_perm = rng.permutation(N_BASE)
    val_bases = set(base_perm[:3256])
    train_bases = [i for i in range(N_BASE) if i not in val_bases]
    print(f'  Train: {len(train_bases)} base samples (val held out)')

    for epoch in range(EPOCHS):
        np.random.shuffle(train_bases)
        total_loss_pos = total_loss_rot = 0
        n_batches = 0
        pbar = tqdm(range(0, len(train_bases), BATCH_SIZE), desc=f'ep{epoch+1}')
        for start in pbar:
            end = min(start + BATCH_SIZE, len(train_bases))
            batch_indices = train_bases[start:end]
            batch_imgs, batch_xyz, batch_rot, batch_w = [], [], [], []
            for i in batch_indices:
                p = os.path.join(IMG_DIR, f'{i:08d}.jpg')
                img = cv2.imread(p)
                batch_imgs.append(preprocess(img, model_cfg.MODEL.IMAGE_SIZE))
                batch_xyz.append(xyz_wr[i])
                batch_rot.append(R_gt_all[i])
                batch_w.append(rc[i])
            batch = {'img': torch.stack(batch_imgs).to(device)}
            xyz_gt = torch.tensor(np.stack(batch_xyz)).to(device)         # (B, 21, 3) mm
            rot_gt = torch.tensor(np.stack(batch_rot)).to(device)         # (B, 16, 3, 3)
            conf = torch.tensor(np.stack(batch_w)).to(device).float()     # (B,)
            # Only use high-confidence samples for rotation supervision
            conf_mask = conf > 0.99

            out = model(batch)
            j_pred = out['pred_keypoints_3d'] * 1000.0   # m -> mm
            j_pred = j_pred - j_pred[:, 0:1]              # wrist-rel
            go = out['pred_mano_params']['global_orient']  # (B, 1, 3, 3)
            hp = out['pred_mano_params']['hand_pose']      # (B, 15, 3, 3)
            R_pred = torch.cat([go, hp], dim=1)            # (B, 16, 3, 3)

            loss_pos = F.l1_loss(j_pred, xyz_gt)
            if conf_mask.any():
                loss_rot = geodesic_loss(R_pred[conf_mask], rot_gt[conf_mask])
            else:
                loss_rot = torch.tensor(0.0, device=device)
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
