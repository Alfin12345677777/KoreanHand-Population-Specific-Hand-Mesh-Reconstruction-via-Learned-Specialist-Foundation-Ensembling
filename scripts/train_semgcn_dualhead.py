"""
train_semgcn_dualhead.py
========================
SemGCN with dual output heads:
  Head 1: Per-joint 3D position (21×3) — supervised by MPJPE (all data)
  Head 2: Per-joint 6D rotation  (16×6) — supervised by geodesic loss (FreiHAND + DexYCB)

The 6D continuous rotation representation (Zhou et al. 2019) eliminates:
  - Geometric IK (116° error)
  - Learned IK residual (19° error)
  - Axis-angle discontinuities

Architecture:
  Input:  (B, 21, 2) landmarks
  GCN1:   SemGraphConv(2   → H) + BN(H) + ReLU
  GCN2:   SemGraphConv(H   → H) + BN(H) + ReLU + skip
  GCN3:   SemGraphConv(H   → H) + BN(H) + ReLU + skip
  GCN4:   SemGraphConv(H   → H) + BN(H) + ReLU + skip
  Head1:  SemGraphConv(H   → 3) → 21×3 positions
  Head2:  SemGraphConv(H   → 6) → select 16 MANO joints → Gram-Schmidt → 16×3×3 rotations

Pipeline:
  OLD: 2D → GCN → joints → geometric IK → learned IK → axis-angle → LBS → mesh
  NEW: 2D → GCN → joints + rotations → rotation matrices → LBS → mesh

Usage:
  my_venv/bin/python scripts/train_semgcn_dualhead.py --tag dh_v1 --epochs 3000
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
FREIHAND_POSE_NPY = os.path.join(DATA_DIR, 'pose_params.npy')
HO3D_LM_NPY       = os.path.join(DATA_DIR, 'ho3d_landmarks.npy')
HO3D_J3D_NPY      = os.path.join(DATA_DIR, 'ho3d_joints_3d.npy')
DEXYCB_LM_NPY     = os.path.join(DATA_DIR, 'dexycb_landmarks.npy')
DEXYCB_J3D_NPY    = os.path.join(DATA_DIR, 'dexycb_joints_3d.npy')
DEXYCB_ROT_NPY    = os.path.join(DATA_DIR, 'dexycb_rotations.npy')

# Hyperparameters
BATCH_SIZE    = 256
LR            = 1e-3
GCN_HIDDEN    = 450
DROPOUT       = 0.3
RANDOM_SEED   = 42

# Loss weights
LAMBDA_POS      = 1.0
LAMBDA_BONE_LEN = 0.5
LAMBDA_BONE_DIR = 1.0
LAMBDA_Z        = 1.0
LAMBDA_TIP      = 3.0
LAMBDA_ROT      = 2.0      # geodesic rotation loss weight
LAMBDA_PIP      = 4.0      # PIP cosine bend loss (MSE on cos vs GT cos)
LAMBDA_COUPLE   = 0.2      # soft DIP-PIP anatomical coupling

TIP_JOINT_IDS = [4, 8, 12, 16, 20]
DIP_JOINT_IDS = [3, 7, 11, 15, 19]

# (MCP, PIP, DIP) triplets for 4 fingers (excl thumb — thumb bending is different)
PIP_TRIPLETS = [(5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19)]
# (PIP, DIP, TIP) triplets for 4 fingers
DIP_TRIPLETS = [(6, 7, 8), (10, 11, 12), (14, 15, 16), (18, 19, 20)]
# DIP/PIP angle ratios measured from FreiHAND data (NOT textbook 0.67 — actual data)
DIP_PIP_RATIOS = [0.36, 0.34, 0.54, 0.47]   # Index, Middle, Ring, Pinky

BONES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
]
TIP_BONES = {(3,4),(7,8),(11,12),(15,16),(19,20)}
TIP_DIR_BOOST = 2.0

# 21 MediaPipe joints → 16 MANO joints mapping
# MANO order: wrist, index1-3, middle1-3, pinky1-3, ring1-3, thumb1-3
MANO16_FROM_MP21 = [0, 5,6,7, 9,10,11, 17,18,19, 13,14,15, 1,2,3]

_HAND_EDGES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

AUGMENT_NOISE  = 0.03
AUGMENT_JITTER = 0.15

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ---------------------------------------------------------------------------
# 6D rotation utilities (Zhou et al. 2019)
# ---------------------------------------------------------------------------

def gram_schmidt_6d(r6d):
    """
    Convert 6D representation to rotation matrix via Gram-Schmidt.
    r6d: (..., 6) → (..., 3, 3) proper rotation matrix
    """
    a1 = r6d[..., 0:3]
    a2 = r6d[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)  # (..., 3, 3)


def rotation_matrix_to_6d(R):
    """R: (..., 3, 3) → (..., 6) — first two columns."""
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def axis_angle_to_matrix(aa):
    """
    aa: (..., 3) axis-angle → (..., 3, 3) rotation matrix (Rodrigues).
    """
    theta = aa.norm(dim=-1, keepdim=True).clamp(min=1e-8)  # (..., 1)
    axis = aa / theta  # (..., 3)
    cos_t = torch.cos(theta).unsqueeze(-1)  # (..., 1, 1)
    sin_t = torch.sin(theta).unsqueeze(-1)  # (..., 1, 1)

    # Skew-symmetric matrix
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = torch.zeros_like(x)
    K = torch.stack([
        torch.stack([zero, -z, y], dim=-1),
        torch.stack([z, zero, -x], dim=-1),
        torch.stack([-y, x, zero], dim=-1),
    ], dim=-2)  # (..., 3, 3)

    I = torch.eye(3, device=aa.device, dtype=aa.dtype).expand_as(K)
    R = I + sin_t * K + (1 - cos_t) * (K @ K)
    return R


def geodesic_loss(R_pred, R_gt):
    """
    Geodesic distance between rotation matrices.
    L = arccos((trace(R_pred^T @ R_gt) - 1) / 2)
    Returns mean angle error in radians.
    """
    R_diff = R_pred.transpose(-1, -2) @ R_gt
    trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
    cos_angle = (trace - 1.0) / 2.0
    cos_angle = cos_angle.clamp(-1 + 1e-7, 1 - 1e-7)  # numerical safety
    angle = torch.acos(cos_angle)
    return angle.mean()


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
    """Semantic Graph Convolution — learnable adjacency."""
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

class SemGCNDualHead(nn.Module):
    """
    SemGCN with dual output heads:
      Head 1: 21×3 joint positions (mm)
      Head 2: 16×6D continuous rotations → Gram-Schmidt → 16×3×3
    """

    def __init__(self, gcn_hidden=GCN_HIDDEN, dropout=DROPOUT):
        super().__init__()
        A = build_hand_adjacency(21)
        self.register_buffer('A', A)
        self.register_buffer('mano16_idx',
                             torch.tensor(MANO16_FROM_MP21, dtype=torch.long))

        # Shared backbone
        self.gcn1 = SemGraphConv(2, gcn_hidden, A)
        self.gcn2 = SemGraphConv(gcn_hidden, gcn_hidden, A)
        self.gcn3 = SemGraphConv(gcn_hidden, gcn_hidden, A)
        self.gcn4 = SemGraphConv(gcn_hidden, gcn_hidden, A)
        self.bn1 = nn.BatchNorm1d(gcn_hidden)
        self.bn2 = nn.BatchNorm1d(gcn_hidden)
        self.bn3 = nn.BatchNorm1d(gcn_hidden)
        self.bn4 = nn.BatchNorm1d(gcn_hidden)
        self.drop = nn.Dropout(dropout)

        # Head 1: per-joint position (21 joints × 3)
        self.pos_head = SemGraphConv(gcn_hidden, 3, A)
        nn.init.normal_(self.pos_head.W, std=0.01)
        nn.init.zeros_(self.pos_head.b)

        # Head 2: per-joint 6D rotation (21 joints × 6, select 16 MANO)
        self.rot_head = SemGraphConv(gcn_hidden, 6, A)
        nn.init.normal_(self.rot_head.W, std=0.01)
        # Initialize bias to identity rotation in 6D: [1,0,0, 0,1,0]
        with torch.no_grad():
            identity_6d = torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float32)
            self.rot_head.b.data.copy_(identity_6d.view(1, 1, 6))

    def forward(self, x, return_rotations=False):
        """
        x: (B, 42) → positions (B, 63) and optionally rotations (B, 16, 3, 3)
        """
        B = x.shape[0]
        j = x.view(B, 21, 2)

        # Shared GCN backbone
        h = self.gcn1(j)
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

        # Head 1: positions
        pos = self.pos_head(h)  # (B, 21, 3)

        if not return_rotations:
            return pos.reshape(B, 63)

        # Head 2: rotations
        rot_6d = self.rot_head(h)                    # (B, 21, 6)
        rot_6d_16 = rot_6d[:, self.mano16_idx]       # (B, 16, 6)
        rot_mat = gram_schmidt_6d(rot_6d_16)         # (B, 16, 3, 3)

        return pos.reshape(B, 63), rot_mat


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class DualHeadDataset(Dataset):
    """
    Returns landmarks, 3D joints, and optionally GT rotation matrices.
    FreiHAND samples have GT rotations; HO3D samples do not (rot = None).
    """

    def __init__(self, landmarks, joints_3d, rot_matrices=None,
                 has_rot_mask=None, augment=False):
        lm = landmarks.reshape(-1, 21, 2).copy()
        lm -= lm[:, 0:1]  # wrist-relative
        self.lm = torch.from_numpy(lm.reshape(-1, 42).astype(np.float32))
        self.j3d = torch.from_numpy(joints_3d.astype(np.float32))

        if rot_matrices is not None:
            self.rot = torch.from_numpy(rot_matrices.astype(np.float32))
        else:
            self.rot = None

        if has_rot_mask is not None:
            self.has_rot = torch.from_numpy(has_rot_mask.astype(np.bool_))
        else:
            self.has_rot = None

        self.augment = augment

    def __len__(self):
        return len(self.lm)

    def __getitem__(self, idx):
        lm = self.lm[idx].clone()
        j3d = self.j3d[idx].clone()
        if self.augment:
            scale = 1.0 + AUGMENT_JITTER * (2 * torch.rand(1) - 1)
            lm = lm * scale + torch.randn_like(lm) * AUGMENT_NOISE
            lm = torch.clamp(lm, -5.0, 5.0)

        rot = self.rot[idx] if self.rot is not None else torch.zeros(16, 3, 3)
        has = self.has_rot[idx] if self.has_rot is not None else torch.tensor(False)

        return lm, j3d.reshape(-1), rot, has


# ---------------------------------------------------------------------------
# Structural losses
# ---------------------------------------------------------------------------

def bone_length_loss(pred, gt):
    p3, g3 = pred.view(-1, 21, 3), gt.view(-1, 21, 3)
    loss = sum(F.mse_loss((p3[:, c] - p3[:, p]).norm(dim=-1),
                          (g3[:, c] - g3[:, p]).norm(dim=-1)) for p, c in BONES)
    return loss / len(BONES)


def bone_direction_loss(pred, gt):
    p3, g3 = pred.view(-1, 21, 3), gt.view(-1, 21, 3)
    loss, total_w = 0.0, 0.0
    for p, c in BONES:
        pd = F.normalize(p3[:, c] - p3[:, p], dim=-1, eps=1e-8)
        gd = F.normalize(g3[:, c] - g3[:, p], dim=-1, eps=1e-8)
        w = TIP_DIR_BOOST if (p, c) in TIP_BONES else 1.0
        loss += w * (1.0 - F.cosine_similarity(pd, gd, dim=-1)).mean()
        total_w += w
    return loss / total_w


def pip_bend_loss(pred, gt):
    """
    MSE between predicted and GT cosine of bend angle at PIP and DIP joints.
    Uses cosine similarity (no arccos) → gradient never explodes.
    MSE(cos_pred, cos_gt) is zero when correct, penalises mismatch both ways.
    Covers 4 fingers × 2 joints (PIP + DIP) = 8 triplets.
    """
    p3, g3 = pred.view(-1, 21, 3), gt.view(-1, 21, 3)
    loss = 0.0
    for a, b, c in PIP_TRIPLETS + DIP_TRIPLETS:
        vp1 = F.normalize(p3[:, b] - p3[:, a], dim=-1, eps=1e-8)
        vp2 = F.normalize(p3[:, c] - p3[:, b], dim=-1, eps=1e-8)
        vg1 = F.normalize(g3[:, b] - g3[:, a], dim=-1, eps=1e-8)
        vg2 = F.normalize(g3[:, c] - g3[:, b], dim=-1, eps=1e-8)
        cos_pred = (vp1 * vp2).sum(dim=-1)   # cos(bend angle), no arccos needed
        cos_gt   = (vg1 * vg2).sum(dim=-1)
        loss += F.mse_loss(cos_pred, cos_gt)
    return loss / (len(PIP_TRIPLETS) + len(DIP_TRIPLETS))


def dip_pip_coupling_loss(pred):
    """
    Soft anatomical prior: DIP angle ≈ ratio * PIP angle.
    Uses per-finger ratios measured from FreiHAND data (NOT textbook 0.67).
    Measured ratios: Index=0.36, Middle=0.34, Ring=0.54, Pinky=0.47.
    Applied in cosine space: (1-cos_dip) ≈ ratio * (1-cos_pip).
    Small lambda (0.2) keeps this as a gentle regulariser, not a hard constraint.
    """
    p3 = pred.view(-1, 21, 3)
    loss = 0.0
    for (ma, mb, mc), (pa, pb, pc), ratio in zip(PIP_TRIPLETS, DIP_TRIPLETS, DIP_PIP_RATIOS):
        # PIP bend: (1 - cos) at PIP joint
        vp1 = F.normalize(p3[:, mb] - p3[:, ma], dim=-1, eps=1e-8)
        vp2 = F.normalize(p3[:, mc] - p3[:, mb], dim=-1, eps=1e-8)
        bend_pip = 1.0 - (vp1 * vp2).sum(dim=-1)   # 0=straight, >0=bent
        # DIP bend: (1 - cos) at DIP joint
        vd1 = F.normalize(p3[:, pb] - p3[:, pa], dim=-1, eps=1e-8)
        vd2 = F.normalize(p3[:, pc] - p3[:, pb], dim=-1, eps=1e-8)
        bend_dip = 1.0 - (vd1 * vd2).sum(dim=-1)
        # Soft prior: DIP should follow PIP proportionally
        target_dip = ratio * bend_pip.detach()   # detach PIP — don't pull it via coupling
        loss += F.mse_loss(bend_dip, target_dip)
    return loss / len(PIP_TRIPLETS)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs',     type=int,   default=3000)
    parser.add_argument('--lr',         type=float, default=LR)
    parser.add_argument('--tag',        type=str,   default='dh_v1')
    parser.add_argument('--gcn-hidden', type=int,   default=GCN_HIDDEN)
    parser.add_argument('--lambda-rot',    type=float, default=LAMBDA_ROT)
    parser.add_argument('--lambda-z',      type=float, default=LAMBDA_Z)
    parser.add_argument('--lambda-tip',    type=float, default=LAMBDA_TIP)
    parser.add_argument('--lambda-pip',    type=float, default=LAMBDA_PIP)
    parser.add_argument('--lambda-couple', type=float, default=LAMBDA_COUPLE)
    parser.add_argument('--curl-power',    type=float, default=1.5,
                        help='Exponent for curl-weighted sampler (0=uniform, 1.5=default)')
    parser.add_argument('--resume',        action='store_true')
    args = parser.parse_args()

    model_path     = os.path.join(MODELS_DIR, f'semgcn_{args.tag}.pth')
    model_path_rot = os.path.join(MODELS_DIR, f'semgcn_{args.tag}_best_rot.pth')
    chart_path     = os.path.join(OUTPUTS_DIR, 'plots', f'semgcn_{args.tag}_training.png')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}  tag={args.tag}')
    print(f'  LAMBDA_ROT: {args.lambda_rot}  LAMBDA_Z: {args.lambda_z}  '
          f'LAMBDA_TIP: {args.lambda_tip}  LAMBDA_PIP: {args.lambda_pip}  '
          f'LAMBDA_COUPLE: {args.lambda_couple}  curl_power: {args.curl_power}  LR: {args.lr}')

    # ── Load data ─────────────────────────────────────────────────────
    print('\nLoading FreiHAND ...')
    lm_frei = np.load(FREIHAND_LM_NPY).astype(np.float32)
    with open(FREIHAND_XYZ_JSON) as f:
        xyz = json.load(f)
    j3d_frei = np.array(xyz, dtype=np.float32) * 1000.0
    j3d_frei -= j3d_frei[:, 0:1]
    N_frei = len(lm_frei)
    print(f'  FreiHAND: {N_frei} samples')

    # GT pose params → rotation matrices (FreiHAND only)
    gt_pose = np.load(FREIHAND_POSE_NPY).astype(np.float32)  # (32560, 48)
    gt_aa = gt_pose.reshape(-1, 16, 3)
    gt_aa_t = torch.from_numpy(gt_aa)
    gt_rot_frei = axis_angle_to_matrix(gt_aa_t).numpy()  # (32560, 16, 3, 3)
    print(f'  GT rotations: {gt_rot_frei.shape}')

    parts_lm  = [lm_frei]
    parts_j3d = [j3d_frei]
    parts_rot = [gt_rot_frei]
    parts_has = [np.ones(N_frei, dtype=np.float32)]  # FreiHAND has GT rotations

    if os.path.exists(HO3D_LM_NPY):
        lm_ho3d = np.load(HO3D_LM_NPY).astype(np.float32)
        j3d_ho3d = np.load(HO3D_J3D_NPY).astype(np.float32)
        N_ho3d = len(lm_ho3d)
        parts_lm.append(lm_ho3d)
        parts_j3d.append(j3d_ho3d)
        parts_rot.append(np.zeros((N_ho3d, 16, 3, 3), dtype=np.float32))  # dummy
        parts_has.append(np.zeros(N_ho3d, dtype=np.float32))  # HO3D has no GT rotations
        print(f'  HO3D: {N_ho3d} samples (position only, no GT rotations)')

    if os.path.exists(DEXYCB_LM_NPY):
        lm_dex   = np.load(DEXYCB_LM_NPY).astype(np.float32)
        j3d_dex  = np.load(DEXYCB_J3D_NPY).astype(np.float32)
        rot_dex  = np.load(DEXYCB_ROT_NPY).astype(np.float32)
        N_dex    = len(lm_dex)
        parts_lm.append(lm_dex)
        parts_j3d.append(j3d_dex)
        parts_rot.append(rot_dex)
        parts_has.append(np.ones(N_dex, dtype=np.float32))   # DexYCB has GT rotations
        print(f'  DexYCB: {N_dex} samples (position + GT rotations)')

    lm_all  = np.concatenate(parts_lm, axis=0)
    j3d_all = np.concatenate(parts_j3d, axis=0)
    rot_all = np.concatenate(parts_rot, axis=0)
    has_all = np.concatenate(parts_has, axis=0)
    N = len(lm_all)

    # Train/val split
    idx = np.random.RandomState(RANDOM_SEED).permutation(N)
    n_val = max(1, int(0.1 * N))
    train_i, val_i = idx[:N - n_val], idx[N - n_val:]

    train_ds = DualHeadDataset(lm_all[train_i], j3d_all[train_i],
                               rot_all[train_i], has_all[train_i], augment=True)
    val_ds   = DualHeadDataset(lm_all[val_i], j3d_all[val_i],
                               rot_all[val_i], has_all[val_i], augment=False)

    # ── Curl-weighted sampler (oversamples fist/grasp, reduces open-hand dominance) ──
    # Computed on training split j3d only — must align with train_ds index order.
    if args.curl_power > 0:
        from torch.utils.data import WeightedRandomSampler

        def _compute_curl(j3d):
            chains = [[5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20]]
            c = np.zeros(len(j3d))
            for chain in chains:
                for k in range(len(chain)-2):
                    a, b, cc = chain[k], chain[k+1], chain[k+2]
                    v1 = j3d[:,b]-j3d[:,a]; v2 = j3d[:,cc]-j3d[:,b]
                    v1n = v1/(np.linalg.norm(v1,axis=-1,keepdims=True)+1e-8)
                    v2n = v2/(np.linalg.norm(v2,axis=-1,keepdims=True)+1e-8)
                    c += np.arccos(np.clip((v1n*v2n).sum(-1),-1,1))
            return c

        curl_scores = _compute_curl(j3d_all[train_i])   # (N_train,)
        weights = (curl_scores ** args.curl_power).astype(np.float32)
        weights = np.clip(weights, 1e-6, None)           # avoid zero weights
        weights /= weights.sum()
        sampler = WeightedRandomSampler(
            torch.from_numpy(weights), num_samples=len(weights), replacement=True
        )
        train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              sampler=sampler, num_workers=4)   # no shuffle — sampler handles it
        fist_frac = weights[curl_scores >= np.percentile(curl_scores, 95)].sum()
        print(f'  Curl-weighted sampler: power={args.curl_power}  '
              f'fist draws≈{fist_frac*100:.1f}% of epoch (was 5%)')
    else:
        train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
        print(f'  Uniform sampler (curl_power=0)')

    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    print(f'  Total: {N}  Train: {len(train_ds)}  Val: {len(val_ds)}')
    print(f'  Samples with GT rotations: {int(has_all.sum())} / {N}')

    # ── Model ─────────────────────────────────────────────────────────
    model = SemGCNDualHead(gcn_hidden=args.gcn_hidden).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'  SemGCNDualHead: {n_params:,} params')

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch = 0
    best_mpjpe = float('inf')
    best_rot_err = float('inf')

    if args.resume and os.path.exists(model_path):
        ck = torch.load(model_path, map_location=device, weights_only=False)
        model.load_state_dict(ck['model_state_dict'])
        start_epoch = ck.get('epoch', 0) + 1
        best_mpjpe = ck.get('mpjpe', float('inf'))
        best_rot_err = ck.get('rot_err_deg', float('inf'))
        if 'optimizer_state_dict' in ck:
            optimizer.load_state_dict(ck['optimizer_state_dict'])
        if 'scheduler_state_dict' in ck:
            scheduler.load_state_dict(ck['scheduler_state_dict'])
        else:
            for _ in range(start_epoch):
                scheduler.step()
        print(f'  Resumed from epoch {start_epoch}  mpjpe={best_mpjpe:.2f}mm  rot={best_rot_err:.1f}°')

    # ── Training loop ─────────────────────────────────────────────────
    train_losses, val_mpjpes, val_rot_errs = [], [], []
    total_epochs = start_epoch + args.epochs
    print(f'\nTraining {args.epochs} epochs ({start_epoch}→{total_epochs}) ...\n')

    for epoch in range(start_epoch, total_epochs):
        model.train()
        total_train = 0.0

        for lm_b, j3d_b, rot_b, has_b in train_dl:
            lm_b  = lm_b.to(device)
            j3d_b = j3d_b.to(device)
            rot_b = rot_b.to(device)
            has_b = has_b.to(device)

            optimizer.zero_grad()

            pos_pred, rot_pred = model(lm_b, return_rotations=True)
            p3 = pos_pred.view(-1, 21, 3)
            g3 = j3d_b.view(-1, 21, 3)

            # Position losses (all samples)
            loss_pos    = F.mse_loss(pos_pred, j3d_b)
            loss_blen   = bone_length_loss(pos_pred, j3d_b)
            loss_bdir   = bone_direction_loss(pos_pred, j3d_b)
            loss_z      = F.mse_loss(p3[:, :, 2], g3[:, :, 2])
            loss_tip    = F.mse_loss(p3[:, TIP_JOINT_IDS + DIP_JOINT_IDS],
                                     g3[:, TIP_JOINT_IDS + DIP_JOINT_IDS])
            loss_pip    = pip_bend_loss(pos_pred, j3d_b)
            loss_couple = dip_pip_coupling_loss(pos_pred)

            loss = (LAMBDA_POS         * loss_pos
                    + LAMBDA_BONE_LEN  * loss_blen
                    + LAMBDA_BONE_DIR  * loss_bdir
                    + args.lambda_z    * loss_z
                    + args.lambda_tip  * loss_tip
                    + args.lambda_pip  * loss_pip
                    + args.lambda_couple * loss_couple)

            # Rotation loss (only FreiHAND samples with GT rotations)
            if has_b.any() and args.lambda_rot > 0:
                mask = has_b.bool()
                rot_loss = geodesic_loss(rot_pred[mask], rot_b[mask])
                loss = loss + args.lambda_rot * rot_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_train += loss.item() * len(lm_b)

        train_loss = total_train / len(train_ds)
        scheduler.step()

        # ── Validate ──────────────────────────────────────────────────
        model.eval()
        all_pred, all_gt = [], []
        all_rot_pred, all_rot_gt, all_has = [], [], []

        with torch.no_grad():
            for lm_b, j3d_b, rot_b, has_b in val_dl:
                pos_pred, rot_pred = model(lm_b.to(device), return_rotations=True)
                all_pred.append(pos_pred.cpu())
                all_gt.append(j3d_b)
                all_rot_pred.append(rot_pred.cpu())
                all_rot_gt.append(rot_b)
                all_has.append(has_b)

        preds = torch.cat(all_pred).view(-1, 21, 3)
        gts   = torch.cat(all_gt).view(-1, 21, 3)
        mpjpe = (preds - gts).norm(dim=-1).mean().item()
        z_mae = (preds[:, :, 2] - gts[:, :, 2]).abs().mean().item()

        # Rotation error (only on samples with GT)
        rot_preds = torch.cat(all_rot_pred)
        rot_gts   = torch.cat(all_rot_gt)
        has_mask  = torch.cat(all_has).bool()

        if has_mask.any():
            rot_diff = rot_preds[has_mask].transpose(-1, -2) @ rot_gts[has_mask]
            trace = rot_diff[..., 0, 0] + rot_diff[..., 1, 1] + rot_diff[..., 2, 2]
            cos_angle = ((trace - 1.0) / 2.0).clamp(-1, 1)
            rot_err_deg = torch.acos(cos_angle).mean().item() * 180 / np.pi
        else:
            rot_err_deg = float('nan')

        train_losses.append(train_loss)
        val_mpjpes.append(mpjpe)
        val_rot_errs.append(rot_err_deg)

        # Save best by MPJPE
        is_best = mpjpe < best_mpjpe
        if is_best:
            best_mpjpe = mpjpe
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'epoch': epoch,
                'mpjpe': mpjpe,
                'rot_err_deg': rot_err_deg,
                'gcn_hidden': args.gcn_hidden,
                'dual_head': True,
            }, model_path)

        # Save best by rotation error (separate checkpoint)
        is_best_rot = rot_err_deg < best_rot_err
        if is_best_rot:
            best_rot_err = rot_err_deg
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'epoch': epoch,
                'mpjpe': mpjpe,
                'rot_err_deg': rot_err_deg,
                'gcn_hidden': args.gcn_hidden,
                'dual_head': True,
            }, model_path_rot)

        if (epoch + 1) % 5 == 0:
            lr_now = scheduler.get_last_lr()[0]
            tag = ''
            if is_best and is_best_rot:
                tag = ' ← best pos+rot'
            elif is_best:
                tag = ' ← best pos'
            elif is_best_rot:
                tag = ' ← best rot'
            print(f'Epoch [{epoch + 1:4d}/{total_epochs}]  '
                  f'Train: {train_loss:.1f}  '
                  f'MPJPE: {mpjpe:.2f}mm  '
                  f'Z_MAE: {z_mae:.1f}mm  '
                  f'Rot: {rot_err_deg:.1f}°  '
                  f'LR: {lr_now:.2e}{tag}')

    # ── Final eval ────────────────────────────────────────────────────
    ck = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(ck['model_state_dict'])
    model.eval()

    all_pred, all_gt = [], []
    all_rot_pred, all_rot_gt, all_has = [], [], []
    with torch.no_grad():
        for lm_b, j3d_b, rot_b, has_b in val_dl:
            pos_pred, rot_pred = model(lm_b.to(device), return_rotations=True)
            all_pred.append(pos_pred.cpu())
            all_gt.append(j3d_b)
            all_rot_pred.append(rot_pred.cpu())
            all_rot_gt.append(rot_b)
            all_has.append(has_b)

    preds = torch.cat(all_pred).view(-1, 21, 3)
    gts   = torch.cat(all_gt).view(-1, 21, 3)
    mpjpe = (preds - gts).norm(dim=-1).mean().item()

    rot_preds = torch.cat(all_rot_pred)
    rot_gts   = torch.cat(all_rot_gt)
    has_mask  = torch.cat(all_has).bool()
    if has_mask.any():
        rot_diff = rot_preds[has_mask].transpose(-1, -2) @ rot_gts[has_mask]
        trace = rot_diff[..., 0, 0] + rot_diff[..., 1, 1] + rot_diff[..., 2, 2]
        cos_angle = ((trace - 1.0) / 2.0).clamp(-1, 1)
        rot_err_deg = torch.acos(cos_angle).mean().item() * 180 / np.pi

        # Per-joint rotation error
        per_joint_angle = torch.acos(cos_angle).view(-1, 16) * 180 / np.pi
        per_joint_mean = per_joint_angle.mean(dim=0)
        joint_names_16 = ['Wrist', 'IdxMCP', 'IdxPIP', 'IdxDIP',
                          'MidMCP', 'MidPIP', 'MidDIP',
                          'PnkMCP', 'PnkPIP', 'PnkDIP',
                          'RngMCP', 'RngPIP', 'RngDIP',
                          'ThCMC', 'ThMCP', 'ThIP']
    else:
        rot_err_deg = float('nan')

    print(f'\n{"=" * 60}')
    print(f'Best MPJPE    : {best_mpjpe:.2f}mm')
    print(f'Best Rot Error: {best_rot_err:.1f}°')
    print(f'Final MPJPE   : {mpjpe:.2f}mm')
    print(f'Final Rot Err : {rot_err_deg:.1f}°')

    if has_mask.any():
        print(f'\nPer-joint rotation error:')
        for i, name in enumerate(joint_names_16):
            print(f'  {name:<12}: {per_joint_mean[i]:.1f}°')

    for i, ax_name in enumerate(['X', 'Y', 'Z']):
        print(f'  {ax_name}-MAE: {(preds[:, :, i] - gts[:, :, i]).abs().mean():.2f}mm')

    # ── Plot ──────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(chart_path), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor='#111')
    for ax in axes:
        ax.set_facecolor('#1a1a1a')
        ax.tick_params(colors='gray')

    axes[0].plot(train_losses, color='#FF6B6B', linewidth=1.2)
    axes[0].set_yscale('log')
    axes[0].set_title('Train Loss', color='white')
    axes[0].set_xlabel('Epoch', color='gray')

    axes[1].plot(val_mpjpes, color='#4ECDC4', linewidth=1.2)
    axes[1].axhline(best_mpjpe, color='#F9CA24', linestyle='--', linewidth=1,
                    label=f'Best {best_mpjpe:.2f}mm')
    axes[1].axhline(8.24, color='#FF6B6B', linestyle=':', linewidth=1,
                    label='gcn_v3 8.24mm')
    axes[1].set_title('Val MPJPE', color='white')
    axes[1].set_xlabel('Epoch', color='gray')
    axes[1].legend(fontsize=8)

    axes[2].plot(val_rot_errs, color='#9B59B6', linewidth=1.2)
    axes[2].axhline(best_rot_err, color='#F9CA24', linestyle='--', linewidth=1,
                    label=f'Best {best_rot_err:.1f}°')
    axes[2].set_title('Val Rotation Error (°)', color='white')
    axes[2].set_xlabel('Epoch', color='gray')
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(chart_path, dpi=120, bbox_inches='tight', facecolor='#111')
    print(f'\nChart → {chart_path}')
    print(f'Model → {model_path}')
    print('=' * 60)


if __name__ == '__main__':
    main()
