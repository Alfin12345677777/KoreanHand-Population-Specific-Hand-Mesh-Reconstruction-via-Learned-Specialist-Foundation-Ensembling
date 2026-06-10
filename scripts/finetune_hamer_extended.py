"""
finetune_hamer_extended.py
==========================
Resume HaMeR Korean FT from ep3, train 5 more epochs (ep4-8).
Goal: push teacher below 5.5mm Korean mesh, then distill into our student.

Output: models/hamer_head_finetuned_korean_ep{4..8}.ckpt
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

KOREAN_DIR = os.path.join(PROJECT_ROOT, 'data', 'aihub_korean_train_150k')
IMG_DIR = os.path.join(KOREAN_DIR, 'rgb')
RESUME_CKPT = os.path.join(PROJECT_ROOT, 'models', 'hamer_head_finetuned_korean_ep3.ckpt')
OUT_BASE = os.path.join(PROJECT_ROOT, 'models', 'hamer_head_finetuned_korean')

BATCH_SIZE = 16
START_EP = 4
END_EP = 8
LR = 5e-5


def preprocess(img_bgr, target_size):
    img_resized = cv2.resize(img_bgr, (target_size, target_size), cv2.INTER_LINEAR)
    img_rgb = img_resized[:, :, ::-1].copy()
    img_tensor = torch.from_numpy(img_rgb).float().permute(2, 0, 1)
    img_tensor = (img_tensor / 255.0 - 0.5) * 2.0
    return img_tensor


def geodesic_loss(R_pred, R_gt):
    RR = R_pred @ R_gt.transpose(-1, -2)
    traces = RR.diagonal(dim1=-2, dim2=-1).sum(-1)
    cos_ang = torch.clamp((traces - 1) / 2, -1 + 1e-6, 1 - 1e-6)
    return torch.acos(cos_ang).mean()


def main():
    device = torch.device('cuda')
    print('Loading HaMeR (resume from ep3)...')
    model, model_cfg = load_hamer('_DATA/hamer_ckpts/checkpoints/hamer.ckpt')
    model.to(device)

    print(f'Loading ep3 weights from {RESUME_CKPT}')
    ckpt = torch.load(RESUME_CKPT, map_location=device, weights_only=False)
    sd = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
    model.load_state_dict(sd, strict=False)

    n_trainable = 0
    for name, p in model.named_parameters():
        if name.startswith('mano_head.'):
            n_trainable += p.numel()
        else:
            p.requires_grad = False
    print(f'  Trainable: {n_trainable/1e6:.2f}M (mano_head only)')

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR, weight_decay=1e-4)

    j3d_all = np.load(os.path.join(KOREAN_DIR, 'joints3d_mm.npy')).astype(np.float32)
    j3d_wr = j3d_all - j3d_all[:, 0:1]
    R_gt_all = np.load(os.path.join(KOREAN_DIR, 'rotations.npy')).astype(np.float32)
    N = len(j3d_all)
    print(f'  Loaded {N} Korean training samples')

    train_indices = list(range(N))

    for epoch in range(START_EP, END_EP + 1):
        np.random.shuffle(train_indices)
        total_pos = total_rot = 0
        n_batches = 0
        pbar = tqdm(range(0, len(train_indices), BATCH_SIZE), desc=f'ep{epoch}')
        for start in pbar:
            end_b = min(start + BATCH_SIZE, len(train_indices))
            batch_indices = train_indices[start:end_b]
            batch_imgs, batch_xyz, batch_rot = [], [], []
            for i in batch_indices:
                p = os.path.join(IMG_DIR, f'{i:06d}.jpg')
                img = cv2.imread(p)
                if img is None: continue
                batch_imgs.append(preprocess(img, model_cfg.MODEL.IMAGE_SIZE))
                batch_xyz.append(j3d_wr[i])
                batch_rot.append(R_gt_all[i])
            if not batch_imgs: continue
            batch = {'img': torch.stack(batch_imgs).to(device)}
            xyz_gt = torch.tensor(np.stack(batch_xyz)).to(device)
            rot_gt = torch.tensor(np.stack(batch_rot)).to(device)

            out = model(batch)
            j_pred = out['pred_keypoints_3d'] * 1000.0
            j_pred = j_pred - j_pred[:, 0:1]
            go = out['pred_mano_params']['global_orient']
            hp = out['pred_mano_params']['hand_pose']
            R_pred = torch.cat([go, hp], dim=1)

            loss_pos = F.l1_loss(j_pred, xyz_gt)
            loss_rot = geodesic_loss(R_pred, rot_gt)
            loss = loss_pos + 5.0 * loss_rot

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            total_pos += loss_pos.item(); total_rot += loss_rot.item()
            n_batches += 1
            if n_batches % 10 == 0:
                pbar.set_postfix(pos=f'{total_pos/n_batches:.2f}mm',
                                 rot=f'{np.degrees(total_rot/n_batches):.2f}deg')
        print(f'  Epoch {epoch}: pos={total_pos/n_batches:.3f}mm  rot={np.degrees(total_rot/n_batches):.3f}°')

        ckpt_path = f'{OUT_BASE}_ep{epoch}.ckpt'
        torch.save({'state_dict': model.state_dict(),
                    'epoch': epoch,
                    'pos_loss': total_pos / n_batches,
                    'rot_loss_deg': np.degrees(total_rot / n_batches)},
                   ckpt_path)
        print(f'  Saved: {ckpt_path}')


if __name__ == '__main__':
    main()
