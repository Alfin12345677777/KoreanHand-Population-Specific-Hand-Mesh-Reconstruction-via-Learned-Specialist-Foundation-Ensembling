"""
train_semgcn_lifter.py
======================
Standalone SemGCN 2D→3D hand joint lifter — identical graph architecture
to the PoseEncoder inside UnifiedHandModel, but trained purely as a lifter.

Goal: benchmark SemGCN vs Martinez on the same data/split/losses.

Architecture (v2 — fixed BN + per-joint output):
  Input:  (B, 21, 2) landmarks
  GCN1:   SemGraphConv(2  → 128) + BN(128) + ReLU
  GCN2:   SemGraphConv(128 → 128) + BN(128) + ReLU + skip
  GCN3:   SemGraphConv(128 → 128) + BN(128) + ReLU + skip
  Output: SemGraphConv(128 → 3) — per-joint XYZ prediction

Losses (same as Martinez experiment):
  L_pos    : MSE on all 21 joints
  L_bone_len: bone length MSE
  L_bone_dir: bone direction cosine
  L_z      : extra Z-depth MSE (LAMBDA_Z=5.0 default, override with --lambda-z)
  L_tip    : extra positional weight on DIP+TIP joints

Usage:
  my_venv/bin/python scripts/train_semgcn_lifter.py
  my_venv/bin/python scripts/train_semgcn_lifter.py --tag gcn_v1 --epochs 3000
  my_venv/bin/python scripts/train_semgcn_lifter.py --resume --tag gcn_v1
"""

import os, sys, argparse, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, 'outputs')

FREIHAND_LM_NPY   = os.path.join(DATA_DIR, 'landmarks_2d.npy')
FREIHAND_XYZ_JSON = os.path.join(DATA_DIR, 'training_xyz.json')
HO3D_LM_NPY       = os.path.join(DATA_DIR, 'ho3d_landmarks.npy')
HO3D_J3D_NPY      = os.path.join(DATA_DIR, 'ho3d_joints_3d.npy')
SYNTH_LM_NPY      = os.path.join(DATA_DIR, 'mano_synth_landmarks.npy')
SYNTH_J3D_NPY     = os.path.join(DATA_DIR, 'mano_synth_joints_3d.npy')

# Hyperparameters
BATCH_SIZE    = 256
LR            = 1e-3
GCN_HIDDEN    = 256
DROPOUT       = 0.3
RANDOM_SEED   = 42

# Loss weights (same as Martinez experiment for fair comparison)
LAMBDA_BONE_LEN = 0.5
LAMBDA_BONE_DIR = 1.0
LAMBDA_Z        = 1.0
LAMBDA_TIP_POS  = 3.0
LAMBDA_DIP_POS  = 3.0
LAMBDA_BEND     = 0.0
TIP_DIR_BOOST   = 2.0
AUGMENT_NOISE   = 0.03
AUGMENT_JITTER  = 0.15

TIP_JOINT_IDS = [4, 8, 12, 16, 20]
DIP_JOINT_IDS = [3, 7, 11, 15, 19]
PIP_JOINT_IDS = [2, 6, 10, 14, 18]
MCP_JOINT_IDS = [1, 5, 9, 13, 17]

# Chains for bend-angle loss: (parent, joint, child) triplets
BEND_TRIPLETS = [
    # Index: MCP, PIP, DIP
    (5, 6, 7), (6, 7, 8),
    # Middle
    (9, 10, 11), (10, 11, 12),
    # Ring
    (13, 14, 15), (14, 15, 16),
    # Pinky
    (17, 18, 19), (18, 19, 20),
    # Thumb
    (1, 2, 3), (2, 3, 4),
]

BONES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
]
TIP_BONES = {(3,4),(7,8),(11,12),(15,16),(19,20)}

_HAND_EDGES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),           # cross-palm connections
]

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ---------------------------------------------------------------------------
# Graph helpers
# ---------------------------------------------------------------------------

def build_hand_adjacency(n_joints=21):
    A = torch.zeros(n_joints, n_joints)
    for i, j in _HAND_EDGES:
        A[i, j] = 1.0; A[j, i] = 1.0
    A += torch.eye(n_joints)
    D = A.sum(dim=1)
    D_inv_sqrt = torch.diag(D.pow(-0.5))
    return D_inv_sqrt @ A @ D_inv_sqrt


class SemGraphConv(nn.Module):
    """Semantic Graph Convolution (Zhao et al. 2019) — learnable adjacency."""
    def __init__(self, in_features, out_features, adj, bias=True):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(in_features, out_features))
        self.M = nn.Parameter(adj.clone())
        self.b = nn.Parameter(torch.zeros(1, 1, out_features)) if bias else None
        nn.init.xavier_uniform_(self.W)

    def forward(self, x):
        h = x @ self.W
        out = self.M @ h
        if self.b is not None:
            out = out + self.b
        return out


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class SemGCNLifter(nn.Module):
    """
    SemGCN 2D→3D joint lifter.
    Same graph architecture as PoseEncoder in UnifiedHandModel,
    but dedicated to lifting only (no axis-angle, no pose branch).

    Input:  (B, 42) flat landmarks
    Output: (B, 63) 3D joints (21×3, mm, wrist-relative)
    """

    def __init__(self, gcn_hidden=GCN_HIDDEN, dropout=DROPOUT):
        super().__init__()
        A = build_hand_adjacency(21)
        self.register_buffer('A', A)

        self.gcn1 = SemGraphConv(2, gcn_hidden, A)
        self.gcn2 = SemGraphConv(gcn_hidden, gcn_hidden, A)
        self.gcn3 = SemGraphConv(gcn_hidden, gcn_hidden, A)
        self.gcn4 = SemGraphConv(gcn_hidden, gcn_hidden, A)
        # BN per-feature (not per-joint) — normalize across joints & batch
        self.bn1  = nn.BatchNorm1d(gcn_hidden)
        self.bn2  = nn.BatchNorm1d(gcn_hidden)
        self.bn3  = nn.BatchNorm1d(gcn_hidden)
        self.bn4  = nn.BatchNorm1d(gcn_hidden)
        self.drop = nn.Dropout(dropout)

        # Per-joint output head: GCN→3 preserves graph structure end-to-end
        self.output_gcn = SemGraphConv(gcn_hidden, 3, A)
        nn.init.normal_(self.output_gcn.W, std=0.01)
        nn.init.zeros_(self.output_gcn.b)

    def forward(self, x):
        """x: (B, 42) → (B, 63)"""
        B = x.shape[0]
        j = x.view(B, 21, 2)                         # (B, 21, 2)

        # GCN layers with per-feature BN: (B,21,C) → transpose → BN(C) → transpose back
        h = self.gcn1(j)                              # (B, 21, H)
        h = F.relu(self.bn1(h.transpose(1, 2)).transpose(1, 2))
        h = self.drop(h)
        r = h
        h = self.gcn2(h)
        h = F.relu(self.bn2(h.transpose(1, 2)).transpose(1, 2) + r)
        h = self.drop(h)
        r = h
        h = self.gcn3(h)
        h = F.relu(self.bn3(h.transpose(1, 2)).transpose(1, 2) + r)
        h = self.drop(h)
        r = h
        h = self.gcn4(h)
        h = F.relu(self.bn4(h.transpose(1, 2)).transpose(1, 2) + r)

        # Per-joint output: GCN → (B, 21, 3) — preserves graph structure
        out = self.output_gcn(h)                      # (B, 21, 3)
        return out.reshape(B, 63)                     # (B, 63)


# ---------------------------------------------------------------------------
# Dataset (identical to Martinez experiment)
# ---------------------------------------------------------------------------

class LiftingDataset(Dataset):
    def __init__(self, landmarks, joints_3d, augment=False, wrist_rel=True):
        lm = landmarks.reshape(-1, 21, 2).copy()
        if wrist_rel:
            lm -= lm[:, 0:1, :]          # subtract wrist position from 2D
        self.lm  = torch.from_numpy(lm.reshape(-1, 42).astype(np.float32))
        self.j3d = torch.from_numpy(joints_3d.astype(np.float32))
        self.augment = augment

    def __len__(self): return len(self.lm)

    def __getitem__(self, idx):
        lm  = self.lm[idx].clone()
        j3d = self.j3d[idx].clone()
        if self.augment:
            scale = 1.0 + AUGMENT_JITTER * (2 * torch.rand(1) - 1)
            lm = lm * scale + torch.randn_like(lm) * AUGMENT_NOISE
            lm = torch.clamp(lm, -5.0, 5.0)
        return lm, j3d.reshape(-1)


# ---------------------------------------------------------------------------
# Structural losses (identical to Martinez experiment)
# ---------------------------------------------------------------------------

def bone_length_loss(pred, gt):
    p3, g3 = pred.view(-1,21,3), gt.view(-1,21,3)
    loss = sum(F.mse_loss((p3[:,c]-p3[:,p]).norm(dim=-1),
                           (g3[:,c]-g3[:,p]).norm(dim=-1)) for p,c in BONES)
    return loss / len(BONES)

def bone_direction_loss(pred, gt):
    p3, g3 = pred.view(-1,21,3), gt.view(-1,21,3)
    loss, total_w = 0.0, 0.0
    for p, c in BONES:
        pd = F.normalize(p3[:,c]-p3[:,p], dim=-1, eps=1e-8)
        gd = F.normalize(g3[:,c]-g3[:,p], dim=-1, eps=1e-8)
        w = TIP_DIR_BOOST if (p,c) in TIP_BONES else 1.0
        loss += w * (1.0 - F.cosine_similarity(pd, gd, dim=-1)).mean()
        total_w += w
    return loss / total_w


def bend_angle_loss(pred, gt):
    """
    Penalize difference in bend angle at each joint.
    Bend angle = angle between incoming and outgoing bone at a joint.
    This directly fights mean regression on curl.
    """
    p3, g3 = pred.view(-1, 21, 3), gt.view(-1, 21, 3)
    loss = 0.0
    for parent, joint, child in BEND_TRIPLETS:
        # Incoming and outgoing bone directions
        pv1 = F.normalize(p3[:, joint] - p3[:, parent], dim=-1, eps=1e-8)
        pv2 = F.normalize(p3[:, child] - p3[:, joint], dim=-1, eps=1e-8)
        gv1 = F.normalize(g3[:, joint] - g3[:, parent], dim=-1, eps=1e-8)
        gv2 = F.normalize(g3[:, child] - g3[:, joint], dim=-1, eps=1e-8)
        # Bend angle = arccos(dot(v1, v2))
        pred_cos = (pv1 * pv2).sum(-1).clamp(-1, 1)
        gt_cos   = (gv1 * gv2).sum(-1).clamp(-1, 1)
        pred_angle = torch.acos(pred_cos)
        gt_angle   = torch.acos(gt_cos)
        loss += F.mse_loss(pred_angle, gt_angle)
    return loss / len(BEND_TRIPLETS)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs',    type=int,   default=3000)
    parser.add_argument('--lr',        type=float, default=LR)
    parser.add_argument('--lambda-z',  type=float, default=LAMBDA_Z)
    parser.add_argument('--tag',       type=str,   default='gcn_v1')
    parser.add_argument('--resume',    action='store_true')
    parser.add_argument('--use-synth', action='store_true',
                        help='Add MANO synthetic fist data')
    parser.add_argument('--no-wrist-rel', action='store_true', default=False,
                        help='Skip wrist-relative 2D normalization (use raw landmarks)')
    parser.add_argument('--gcn-hidden', type=int, default=GCN_HIDDEN,
                        help='GCN hidden dimension (256=203K, 450=~600K)')
    parser.add_argument('--lambda-tip', type=float, default=LAMBDA_TIP_POS,
                        help='Tip joint loss weight (default 3.0)')
    parser.add_argument('--lambda-dip', type=float, default=LAMBDA_DIP_POS,
                        help='DIP joint loss weight (default 3.0)')
    parser.add_argument('--lambda-bend', type=float, default=LAMBDA_BEND,
                        help='Bend angle loss weight (default 0.0)')
    parser.add_argument('--warm-restarts', action='store_true')
    args = parser.parse_args()

    LAMBDA_Z_run = args.lambda_z
    LAMBDA_TIP_run = args.lambda_tip
    LAMBDA_DIP_run = args.lambda_dip
    LAMBDA_BEND_run = args.lambda_bend
    model_path = os.path.join(MODELS_DIR, f'semgcn_{args.tag}.pth')
    chart_path = os.path.join(OUTPUTS_DIR, 'plots', f'semgcn_{args.tag}_training.png')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}  tag={args.tag}  LAMBDA_Z={LAMBDA_Z_run}')

    # ── Load data (same merge as Martinez experiment) ──────────────────
    print('\nLoading FreiHAND ...')
    lm_frei = np.load(FREIHAND_LM_NPY).astype(np.float32)
    with open(FREIHAND_XYZ_JSON) as f:
        xyz = json.load(f)
    j3d_frei = np.array(xyz, dtype=np.float32) * 1000.0
    j3d_frei -= j3d_frei[:, 0:1]
    print(f'  {len(lm_frei)} samples')

    parts_lm  = [lm_frei]
    parts_j3d = [j3d_frei]

    if os.path.exists(HO3D_LM_NPY):
        lm_ho3d  = np.load(HO3D_LM_NPY).astype(np.float32)
        j3d_ho3d = np.load(HO3D_J3D_NPY).astype(np.float32)
        parts_lm.append(lm_ho3d);  parts_j3d.append(j3d_ho3d)
        print(f'  HO3D: {len(lm_ho3d)} samples')

    if args.use_synth and os.path.exists(SYNTH_LM_NPY):
        lm_s  = np.load(SYNTH_LM_NPY).astype(np.float32)
        j3d_s = np.load(SYNTH_J3D_NPY).astype(np.float32)
        parts_lm.append(lm_s);  parts_j3d.append(j3d_s)
        print(f'  Synthetic: {len(lm_s)} samples')

    lm_all  = np.concatenate(parts_lm,  axis=0)
    j3d_all = np.concatenate(parts_j3d, axis=0)
    N = len(lm_all)

    idx     = np.random.RandomState(RANDOM_SEED).permutation(N)
    n_val   = max(1, int(0.1 * N))
    train_i, val_i = idx[:N-n_val], idx[N-n_val:]

    wrist_rel = not args.no_wrist_rel
    print(f'  Wrist-relative 2D: {wrist_rel}  |  LAMBDA_Z: {LAMBDA_Z_run}  |  LAMBDA_TIP: {LAMBDA_TIP_run}  |  LAMBDA_DIP: {LAMBDA_DIP_run}  |  LAMBDA_BEND: {LAMBDA_BEND_run}  |  LR: {args.lr}')
    train_ds = LiftingDataset(lm_all[train_i], j3d_all[train_i], augment=True,  wrist_rel=wrist_rel)
    val_ds   = LiftingDataset(lm_all[val_i],   j3d_all[val_i],   augment=False, wrist_rel=wrist_rel)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    print(f'  Total: {N}  Train: {len(train_ds)}  Val: {len(val_ds)}')

    # ── Model ──────────────────────────────────────────────────────────
    model = SemGCNLifter(gcn_hidden=args.gcn_hidden).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'  SemGCNLifter: {n_params:,} params')

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    if args.warm_restarts:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=500, T_mult=2)
        print('  Scheduler: SGDR (T_0=500, T_mult=2)')
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch = 0
    best_mpjpe  = float('inf')

    if args.resume and os.path.exists(model_path):
        ck = torch.load(model_path, map_location=device, weights_only=False)
        model.load_state_dict(ck['model_state_dict'])
        start_epoch = ck.get('epoch', 0) + 1
        best_mpjpe  = ck.get('mpjpe', float('inf'))
        for _ in range(start_epoch):
            scheduler.step()
        print(f'  Resumed from epoch {start_epoch}  best_mpjpe={best_mpjpe:.2f}mm')

    # ── Training loop ──────────────────────────────────────────────────
    train_losses, val_mpjpes = [], []
    total_epochs = start_epoch + args.epochs
    print(f'\nTraining {args.epochs} epochs ({start_epoch}→{total_epochs}) ...\n')

    for epoch in range(start_epoch, total_epochs):
        model.train()
        total_train = 0.0
        for lm_b, j3d_b in train_dl:
            lm_b  = lm_b.to(device)
            j3d_b = j3d_b.to(device)
            optimizer.zero_grad()

            pred = model(lm_b)
            p3   = pred.view(-1,21,3)
            g3   = j3d_b.view(-1,21,3)

            loss_pos  = F.mse_loss(pred, j3d_b)
            loss_blen = bone_length_loss(pred, j3d_b)
            loss_bdir = bone_direction_loss(pred, j3d_b)
            loss_z    = F.mse_loss(p3[:,:,2], g3[:,:,2])
            loss_tip  = F.mse_loss(p3[:,TIP_JOINT_IDS], g3[:,TIP_JOINT_IDS])
            loss_dip  = F.mse_loss(p3[:,DIP_JOINT_IDS], g3[:,DIP_JOINT_IDS])

            loss = (loss_pos
                    + LAMBDA_BONE_LEN * loss_blen
                    + LAMBDA_BONE_DIR * loss_bdir
                    + LAMBDA_Z_run    * loss_z
                    + LAMBDA_TIP_run  * loss_tip
                    + LAMBDA_DIP_run  * loss_dip)

            if LAMBDA_BEND_run > 0:
                loss_bend = bend_angle_loss(pred, j3d_b)
                loss = loss + LAMBDA_BEND_run * loss_bend
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_train += loss.item() * len(lm_b)

        train_loss = total_train / len(train_ds)
        scheduler.step()

        # ── Validate ──────────────────────────────────────────────────
        model.eval()
        all_pred, all_gt = [], []
        with torch.no_grad():
            for lm_b, j3d_b in val_dl:
                pred = model(lm_b.to(device)).cpu()
                all_pred.append(pred)
                all_gt.append(j3d_b)

        preds = torch.cat(all_pred).view(-1,21,3)
        gts   = torch.cat(all_gt).view(-1,21,3)
        mpjpe = (preds - gts).norm(dim=-1).mean().item()
        z_mae = (preds[:,:,2] - gts[:,:,2]).abs().mean().item()

        train_losses.append(train_loss)
        val_mpjpes.append(mpjpe)

        is_best = mpjpe < best_mpjpe
        if is_best:
            best_mpjpe = mpjpe
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'mpjpe': mpjpe,
                'gcn_hidden': args.gcn_hidden,
            }, model_path)

        if (epoch + 1) % 20 == 0 or is_best:
            lr_now = scheduler.get_last_lr()[0]
            tag = ' ← best' if is_best else ''
            print(f'Epoch [{epoch+1:4d}/{total_epochs}]  '
                  f'Train: {train_loss:.1f}  '
                  f'MPJPE: {mpjpe:.2f}mm  '
                  f'Z_MAE: {z_mae:.1f}mm  '
                  f'LR: {lr_now:.2e}{tag}')

    # ── Final eval ─────────────────────────────────────────────────────
    ck = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(ck['model_state_dict'])
    model.eval()
    all_pred, all_gt = [], []
    with torch.no_grad():
        for lm_b, j3d_b in val_dl:
            all_pred.append(model(lm_b.to(device)).cpu())
            all_gt.append(j3d_b)
    preds = torch.cat(all_pred).view(-1,21,3)
    gts   = torch.cat(all_gt).view(-1,21,3)
    mpjpe = (preds - gts).norm(dim=-1).mean().item()

    print(f'\n{"="*60}')
    print(f'Best MPJPE : {best_mpjpe:.2f}mm')
    print(f'Final MPJPE: {mpjpe:.2f}mm')
    for i, ax in enumerate(['X','Y','Z']):
        print(f'  {ax}-MAE: {(preds[:,:,i]-gts[:,:,i]).abs().mean():.2f}mm')

    print(f'\n--- Comparison (same config: wrist_rel={wrist_rel}, LAMBDA_Z={LAMBDA_Z_run}) ---')
    print(f'  SemGCN   ({args.tag}): {best_mpjpe:.2f}mm')
    print(f'  Martinez (v6a):  11.07mm  (wrist_rel=True, LAMBDA_Z=5.0, 500 epochs)')
    print(f'  Martinez (v4):    9.64mm  (wrist_rel=True, LAMBDA_Z=1.0, combined val)')

    # ── Plot ───────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(chart_path), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), facecolor='#111')
    for ax in [ax1, ax2]:
        ax.set_facecolor('#1a1a1a'); ax.tick_params(colors='gray')

    ax1.plot(train_losses, color='#FF6B6B', linewidth=1.2, label='Train loss')
    ax1.set_yscale('log'); ax1.set_title('Train Loss', color='white')
    ax1.set_xlabel('Epoch', color='gray'); ax1.legend()

    ax2.plot(val_mpjpes, color='#4ECDC4', linewidth=1.2, label='Val MPJPE')
    ax2.axhline(best_mpjpe, color='#F9CA24', linestyle='--', linewidth=1,
                label=f'Best {best_mpjpe:.2f}mm')
    ax2.axhline(9.64, color='#FF6B6B', linestyle=':', linewidth=1,
                label='Martinez v4 9.64mm')
    ax2.set_title('Val MPJPE vs Martinez', color='white')
    ax2.set_xlabel('Epoch', color='gray'); ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(chart_path, dpi=120, bbox_inches='tight', facecolor='#111')
    print(f'\nChart → {chart_path}')
    print(f'Model → {model_path}')
    print('='*60)


if __name__ == '__main__':
    main()
