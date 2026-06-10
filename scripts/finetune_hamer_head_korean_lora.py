"""
finetune_hamer_head_korean_lora.py
===================================
LoRA fine-tune of HaMeR's mano_head on Korean data.

This version (v2) MATCHES the loss formulation of the working full-FT
recipe (scripts/finetune_hamer_head_korean.py) exactly, with LoRA
wrappers replacing full-parameter updates. The fair-comparison ablation
is then "same data, same loss, same eval — full FT vs LoRA".

Key fixes from v1 (which failed):
  - Joints in MILLIMETERS (not meters) → 1000x larger gradients
  - Geodesic SO(3) rotation loss (not MSE on matrix elements)
  - Loss weighting: pos + 5.0 * rot (matches full FT)
  - LR: 1e-4 (matches full FT; LoRA can tolerate this)
  - LoRA rank bumped 8 -> 16 (more capacity)

Outputs:
  models/hamer_head_lora_korean_ep{N}.ckpt   (LoRA state dict only)
  outputs/hamer_lora_korean_history.json     (per-epoch losses)
"""
import os, sys, json, math
import numpy as np
import torch
import torch.nn as nn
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

# ---- Hyperparameters (mirror full-FT recipe that produced 5.78mm) ----
BATCH_SIZE = 16
EPOCHS = 8
LR = 1e-4              # matches full-FT; LoRA tolerates this
WEIGHT_DECAY = 1e-4
LORA_RANK = 16         # bumped from 8 (more capacity)
LORA_ALPHA = 32
LORA_DROPOUT = 0.05


# =============================================================================
# LoRA implementation
# =============================================================================
class LoRALayer(nn.Module):
    """y = base(x) + (dropout(x) @ A @ B) * (alpha/rank)."""
    def __init__(self, base_linear: nn.Linear, rank: int, alpha: int, dropout: float):
        super().__init__()
        self.base = base_linear  # frozen
        in_f = base_linear.in_features
        out_f = base_linear.out_features
        self.lora_A = nn.Parameter(torch.empty(in_f, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_B = nn.Parameter(torch.zeros(rank, out_f))
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x):
        base_out = self.base(x)
        lora_out = self.dropout(x) @ self.lora_A @ self.lora_B * self.scaling
        return base_out + lora_out


def inject_lora(model: nn.Module, rank: int = LORA_RANK, alpha: int = LORA_ALPHA,
                 dropout: float = LORA_DROPOUT,
                 target_keywords=('to_qkv', 'to_kv', 'to_q', 'to_out')):
    targets = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(kw in name for kw in target_keywords):
            targets.append((name, mod))
    n_lora_params = 0
    for name, mod in targets:
        parts = name.split('.')
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p) if not p.isdigit() else parent[int(p)]  # type: ignore[index]
        attr = parts[-1]
        lora_wrapper = LoRALayer(mod, rank, alpha, dropout)
        setattr(parent, attr, lora_wrapper)
        n_lora_params += lora_wrapper.lora_A.numel() + lora_wrapper.lora_B.numel()
    return len(targets), n_lora_params


# =============================================================================
# Geodesic SO(3) loss (matches full-FT)
# =============================================================================
def geodesic_loss(R_pred, R_gt):
    """Mean SO(3) geodesic over (B, 16, 3, 3) rotation matrices."""
    RR = R_pred @ R_gt.transpose(-1, -2)
    traces = RR.diagonal(dim1=-2, dim2=-1).sum(-1)
    cos_ang = torch.clamp((traces - 1) / 2, -1 + 1e-6, 1 - 1e-6)
    return torch.acos(cos_ang).mean()


def preprocess(img_bgr, target_size):
    img_resized = cv2.resize(img_bgr, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    img_rgb = img_resized[:, :, ::-1].copy()
    img_tensor = torch.from_numpy(img_rgb).float().permute(2, 0, 1)
    return (img_tensor / 255.0 - 0.5) * 2.0


# =============================================================================
# Training
# =============================================================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    print('Loading HaMeR...')
    model, model_cfg = load_hamer('_DATA/hamer_ckpts/checkpoints/hamer.ckpt')
    model = model.to(device).eval()

    # Freeze ALL parameters
    for p in model.parameters():
        p.requires_grad = False

    # Inject LoRA into mano_head only
    n_layers, n_lora_params = inject_lora(model.mano_head, rank=LORA_RANK,
                                           alpha=LORA_ALPHA, dropout=LORA_DROPOUT)
    print(f'Injected {n_layers} LoRA adapters: {n_lora_params/1e6:.3f}M trainable params')
    model = model.to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f'Total trainable: {sum(p.numel() for p in trainable)/1e6:.3f}M')
    print(f'Total model:     {sum(p.numel() for p in model.parameters())/1e6:.2f}M')

    # === Load training data (joints kept in mm, matches full-FT) ===
    print('Loading Korean train data...')
    j3d_all = np.load(os.path.join(KOREAN_DIR, 'joints3d_mm.npy')).astype(np.float32)
    j3d_wr  = j3d_all - j3d_all[:, 0:1]   # wrist-relative, in mm
    R_gt_all = np.load(os.path.join(KOREAN_DIR, 'rotations.npy')).astype(np.float32)
    N_TOTAL = len(j3d_all)
    print(f'  {N_TOTAL} training frames')

    target_size = model_cfg.MODEL.IMAGE_SIZE

    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)

    history = []
    for epoch in range(1, EPOCHS + 1):
        print(f'\n=== Epoch {epoch}/{EPOCHS} ===')
        train_indices = list(range(N_TOTAL))
        np.random.shuffle(train_indices)

        total_pos = total_rot = 0.0
        n_batches = 0

        pbar = tqdm(range(0, N_TOTAL, BATCH_SIZE), desc=f'ep{epoch}')
        for start in pbar:
            end = min(start + BATCH_SIZE, N_TOTAL)
            batch_indices = train_indices[start:end]
            batch_imgs, batch_xyz, batch_rot = [], [], []
            for i in batch_indices:
                path = os.path.join(IMG_DIR, f'{i:06d}.jpg')
                img = cv2.imread(path)
                if img is None: continue
                batch_imgs.append(preprocess(img, target_size))
                batch_xyz.append(j3d_wr[i])
                batch_rot.append(R_gt_all[i])
            if len(batch_imgs) == 0: continue

            batch = {'img': torch.stack(batch_imgs).to(device)}
            xyz_gt = torch.tensor(np.stack(batch_xyz)).to(device)    # mm
            rot_gt = torch.tensor(np.stack(batch_rot)).to(device)

            out = model(batch)
            j_pred = out['pred_keypoints_3d'] * 1000.0   # m -> mm
            j_pred = j_pred - j_pred[:, 0:1]              # wrist-relative
            go = out['pred_mano_params']['global_orient']
            hp = out['pred_mano_params']['hand_pose']
            R_pred = torch.cat([go, hp], dim=1)

            loss_pos = F.l1_loss(j_pred, xyz_gt)         # in mm
            loss_rot = geodesic_loss(R_pred, rot_gt)
            loss = loss_pos + 5.0 * loss_rot

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

            total_pos += loss_pos.item()
            total_rot += loss_rot.item()
            n_batches += 1
            if n_batches % 50 == 0:
                pbar.set_postfix(pos_mm=f'{total_pos/n_batches:.2f}',
                                 rot_deg=f'{np.degrees(total_rot/n_batches):.1f}')

        avg_pos = total_pos / max(n_batches, 1)
        avg_rot = total_rot / max(n_batches, 1)
        print(f'  Epoch {epoch}: pos={avg_pos:.2f}mm  rot={np.degrees(avg_rot):.2f}°')

        # Save LoRA state only
        out_path = os.path.join(PROJECT_ROOT, 'models', f'hamer_head_lora_korean_ep{epoch}.ckpt')
        lora_state = {k: v for k, v in model.state_dict().items() if 'lora_' in k}
        torch.save({'lora_state': lora_state, 'epoch': epoch,
                    'pos_loss_mm': avg_pos, 'rot_loss_deg': float(np.degrees(avg_rot)),
                    'config': {'rank': LORA_RANK, 'alpha': LORA_ALPHA, 'lr': LR,
                                'n_lora_params': n_lora_params}}, out_path)
        print(f'  Saved {out_path}  ({os.path.getsize(out_path)/1e6:.1f} MB)')

        history.append({'epoch': epoch, 'pos_loss_mm': avg_pos,
                         'rot_loss_deg': float(np.degrees(avg_rot))})
        with open(os.path.join(PROJECT_ROOT, 'outputs/hamer_lora_korean_history.json'), 'w') as f:
            json.dump(history, f, indent=2)

    print('\n=== Training complete ===')
    for h in history:
        print(f'  ep{h["epoch"]}: pos={h["pos_loss_mm"]:.2f}mm rot={h["rot_loss_deg"]:.2f}°')


if __name__ == '__main__':
    main()
