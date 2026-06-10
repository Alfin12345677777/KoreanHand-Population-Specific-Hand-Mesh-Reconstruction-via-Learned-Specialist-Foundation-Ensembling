"""
pretrain_rgb_position.py
========================
Stage 1 of the v47 pipeline: train an RGB-only position predictor.

Architecture:
  Image (224x224) -> DINOv2-S (last 4 blocks unfrozen) -> global pool
                  -> MLP (cnn_dim -> 512 -> 256 -> 63) -> 21x3 joints

Loss:
  L1(rgb_pred, gt_pos_wrist_centered)   <- FULL position target

Purpose:
  Force the RGB branch to learn meaningful hand-position features from images
  alone, without leaning on 2D-landmark scaffolding. The pretrained weights are
  later loaded into the main model as the "RGB-position expert" head.

  This is the cleanest test of "does RGB carry useful hand-position info?":
  if RGB-only Korean PA-MPJPE ends up at <12mm, RGB is useful and v47-stage-2
  integration will gain from it. If it ends up at >20mm, RGB cannot extract
  enough info from frozen-DINO features.

Data:
  FreiHAND train (130K, has images) + AIHub train (92K Korean, has images)
  = 222K samples for training, all with valid images.

Usage:
  CUDA_VISIBLE_DEVICES=1 my_venv/bin/python scripts/pretrain_rgb_position.py \
      --epochs 15 --lr 1e-4 --batch-size 64
"""
import os, sys, json, argparse, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_hybrid_rgb_gcn import ImageFeatureExtractor

PROJECT_ROOT = '/home/user/Documents/Handpose_project'


class RGBPosPredictor(nn.Module):
    """Pure RGB -> 21x3 joints. No 2D landmark input."""
    def __init__(self, backbone='dinov2_s', n_unfreeze=4, hidden=512):
        super().__init__()
        self.cnn = ImageFeatureExtractor(pretrained=True, backbone=backbone)
        cnn_dim = self.cnn.out_channels
        # Image normalization
        self.register_buffer('img_mean',
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('img_std',
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        # Position head: MLP from pooled DINO features to 21*3
        self.head = nn.Sequential(
            nn.Linear(cnn_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 63),
        )
        # Init final layer small for stable start
        nn.init.normal_(self.head[-1].weight, std=0.01)
        nn.init.zeros_(self.head[-1].bias)
        # Unfreeze last n_unfreeze backbone blocks
        if n_unfreeze > 0 and backbone.startswith('dinov2'):
            freeze_p, unfreeze_p = self.cnn.get_unfreeze_params(n_unfreeze)
            for p in freeze_p:
                p.requires_grad = False
            for p in unfreeze_p:
                p.requires_grad = True

    def forward(self, img):
        # img: (B, 3, 224, 224) in [0, 1]
        x = (img - self.img_mean) / self.img_std
        feat_maps = self.cnn(x)             # (B, cnn_dim, H, W)
        feat = feat_maps.mean(dim=[2, 3])   # global avg pool
        return self.head(feat)              # (B, 63)


class MixedRGBDataset(Dataset):
    """FreiHAND (130K) + AIHub (92K) images + GT 3D joints (wrist-centered mm).

    Augmentation: only PHOTOMETRIC augs that don't change geometry — color jitter,
    grayscale, gaussian blur. Geometry-changing augs (flip, rotation, crop) would
    invalidate the wrist-centered 3D GT joints, so they are excluded.
    """
    def __init__(self, augment=False, is_train=True):
        with open(os.path.join(PROJECT_ROOT, 'data', 'training_xyz.json')) as f:
            xyz = np.array(json.load(f), dtype=np.float32) * 1000.0  # m -> mm
        self.fh_j3d = np.tile(xyz, (4, 1, 1))
        self.fh_j3d -= self.fh_j3d[:, 0:1]
        self.fh_img_dir = os.path.join(PROJECT_ROOT, 'data', 'training', 'rgb')
        self.fh_n = len(self.fh_j3d)
        self.ai_j3d = np.load(os.path.join(PROJECT_ROOT,
            'data/aihub_korean_train_150k/joints3d_mm.npy')).astype(np.float32)
        self.ai_img_dir = os.path.join(PROJECT_ROOT, 'data/aihub_korean_train_150k/rgb')
        self.ai_n = len(self.ai_j3d)
        self.N = self.fh_n + self.ai_n
        self.augment = augment and is_train
        if self.augment:
            self.transform = T.Compose([
                T.Resize((224, 224)),
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
                T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.3),
                T.RandomGrayscale(p=0.1),
                T.ToTensor(),
            ])
        else:
            self.transform = T.Compose([T.Resize((224, 224)), T.ToTensor()])
        print(f'  Pretrain dataset: {self.fh_n} FH + {self.ai_n} AIHub = {self.N} total'
              f'  (augment={self.augment})')

    def __len__(self):
        return self.N

    def __getitem__(self, idx):
        if idx < self.fh_n:
            j3d = self.fh_j3d[idx]
            img_path = os.path.join(self.fh_img_dir, f'{idx:08d}.jpg')
        else:
            ai = idx - self.fh_n
            j3d = self.ai_j3d[ai]
            img_path = os.path.join(self.ai_img_dir, f'{ai:06d}.jpg')
        img = self.transform(Image.open(img_path).convert('RGB'))
        return img, torch.from_numpy(j3d).float().reshape(63)


def get_val_split(n_total, seed=42, val_frac=0.05):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_total)
    n_val = int(n_total * val_frac)
    return perm[n_val:], perm[:n_val]


def pa_mpjpe(pred_b63, gt_b63):
    """Batch PA-MPJPE in mm. Inputs: (B, 63)."""
    B = pred_b63.shape[0]
    p = pred_b63.reshape(B, 21, 3); g = gt_b63.reshape(B, 21, 3)
    errs = []
    for i in range(B):
        pi = (p[i] - p[i].mean(0)).cpu().numpy()
        gi = (g[i] - g[i].mean(0)).cpu().numpy()
        sp = np.linalg.norm(pi); sg = np.linalg.norm(gi)
        if sp < 1e-8 or sg < 1e-8: continue
        H = (pi / sp).T @ (gi / sg)
        U, S, Vt = np.linalg.svd(H)
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        s = S.sum() * sg / sp
        errs.append(np.linalg.norm(s * (pi @ R.T) - gi, axis=-1).mean())
    return float(np.mean(errs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--lr-cnn', type=float, default=1e-6, help='separate LR for unfrozen DINO blocks')
    ap.add_argument('--n-unfreeze', type=int, default=4)
    ap.add_argument('--out', default='models/rgb_pos_pretrained.pth')
    ap.add_argument('--augment', action='store_true',
                    help='Enable photometric augmentation: color jitter, gaussian blur, grayscale. '
                         'Geometry-changing augs are excluded (would invalidate wrist-centered 3D GT).')
    args = ap.parse_args()

    device = torch.device('cuda')
    print(f'Building RGBPosPredictor (DINOv2-S, last {args.n_unfreeze} blocks unfrozen)')
    model = RGBPosPredictor(backbone='dinov2_s', n_unfreeze=args.n_unfreeze).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f'  Total: {n_total/1e6:.2f}M  Trainable: {n_train/1e6:.2f}M')

    train_ds = MixedRGBDataset(augment=args.augment, is_train=True)
    val_ds   = MixedRGBDataset(augment=False, is_train=False)  # never aug at val time
    train_idx, val_idx = get_val_split(len(train_ds))
    train_dl = DataLoader(torch.utils.data.Subset(train_ds, train_idx.tolist()),
                          batch_size=args.batch_size, shuffle=True,
                          num_workers=8, pin_memory=True, persistent_workers=True)
    val_dl = DataLoader(torch.utils.data.Subset(val_ds, val_idx.tolist()),
                        batch_size=args.batch_size, shuffle=False,
                        num_workers=8, pin_memory=True, persistent_workers=True)
    print(f'  train batches: {len(train_dl)}  val: {len(val_dl)}')

    # Separate param groups for backbone vs head (different LRs)
    cnn_params = [p for n, p in model.named_parameters() if n.startswith('cnn.') and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith('cnn.') and p.requires_grad]
    opt = torch.optim.AdamW([
        {'params': head_params, 'lr': args.lr},
        {'params': cnn_params,  'lr': args.lr_cnn},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val = float('inf')
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        running, n_batches = 0.0, 0
        for img, j3d in train_dl:
            img = img.to(device, non_blocking=True)
            j3d = j3d.to(device, non_blocking=True)
            pred = model(img)
            loss = F.l1_loss(pred, j3d)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            running += loss.item(); n_batches += 1
        sched.step()
        train_l = running / max(n_batches, 1)

        model.eval()
        v_raw, v_pa, n_v = 0.0, 0.0, 0
        with torch.no_grad():
            for img, j3d in val_dl:
                img = img.to(device); j3d = j3d.to(device)
                pred = model(img)
                v_raw += F.l1_loss(pred, j3d).item() * img.size(0)
                v_pa += pa_mpjpe(pred, j3d) * img.size(0)
                n_v += img.size(0)
        v_raw /= n_v; v_pa /= n_v
        dt = time.time() - t0
        print(f'Epoch [{ep+1:3d}/{args.epochs}] train L1={train_l:7.3f}  '
              f'val_raw={v_raw:6.2f}mm  val_pa={v_pa:6.2f}mm  ({dt:.0f}s)  lr_cnn={opt.param_groups[1]["lr"]:.2e}', flush=True)

        if v_pa < best_val:
            best_val = v_pa
            torch.save({
                'epoch': ep + 1,
                'model_state_dict': model.state_dict(),
                'val_pa_mpjpe_mm': v_pa,
                'val_raw_mm': v_raw,
                'args': vars(args),
            }, os.path.join(PROJECT_ROOT, args.out))
            print(f'  -> saved best (val_pa={v_pa:.2f}mm)')

    print(f'\nDone. Best val_pa = {best_val:.2f}mm at {args.out}')


if __name__ == '__main__':
    main()
