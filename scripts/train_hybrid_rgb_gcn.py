"""
train_hybrid_rgb_gcn.py
=======================
Hybrid RGB + GCN model for hand pose estimation.

Architecture:
  GCN backbone:  2D landmarks (42) → SemGCN (4 layers) → per-joint features (21, H)
  CNN backbone:  RGB image (224×224) → ResNet-18 (pretrained) → 512-dim global feature
  Position head: GCN features → SemGraphConv → 21×3 positions  [GCN only, all data]
  Rotation head: GCN features + CNN features fused → 16×6D → Gram-Schmidt → 16×3×3
                 [CNN provides appearance cues for depth/curl; zeroed for non-image samples]

Key improvements over train_semgcn_dualhead.py:
  - RGB image features resolve depth ambiguity that 2D landmarks cannot
  - Wrist (joint 0) excluded from rotation loss (unpredictable global orient)
  - Uses all 130K augmented FreiHAND images (4× backgrounds)
  - 3-phase training: frozen CNN → unfreeze with low LR → full cosine anneal
  - GCN backbone initialized from pretrained dh_v5 checkpoint

Usage:
  CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \\
      --tag hybrid_v1 --epochs 3000 --batch-size 256 \\
      --pretrained-gcn models/semgcn_dh_v5.pth \\
      --use-augmented --freeze-cnn-epochs 100 --lambda-rot 5.0
"""

import os, sys, argparse, json, math, pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights, resnet50, ResNet50_Weights
from torchvision import transforms as T
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))

# Import shared utilities from existing training script
from train_semgcn_dualhead import (
    SemGraphConv, build_hand_adjacency, gram_schmidt_6d, axis_angle_to_matrix,
    bone_length_loss, bone_direction_loss, pip_bend_loss, dip_pip_coupling_loss,
    BONES, TIP_BONES, TIP_DIR_BOOST, TIP_JOINT_IDS, DIP_JOINT_IDS,
    PIP_TRIPLETS, DIP_TRIPLETS, DIP_PIP_RATIOS, MANO16_FROM_MP21,
    _HAND_EDGES, AUGMENT_NOISE, AUGMENT_JITTER,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DATA_DIR    = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR  = os.path.join(PROJECT_ROOT, 'models')
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, 'outputs')
IMG_DIR     = os.path.join(DATA_DIR, 'training', 'rgb')

FREIHAND_LM_NPY   = os.path.join(DATA_DIR, 'landmarks_2d.npy')
FREIHAND_XYZ_JSON  = os.path.join(DATA_DIR, 'training_xyz.json')
FREIHAND_POSE_NPY  = os.path.join(DATA_DIR, 'pose_params.npy')
HO3D_LM_NPY       = os.path.join(DATA_DIR, 'ho3d_landmarks.npy')
HO3D_J3D_NPY      = os.path.join(DATA_DIR, 'ho3d_joints_3d.npy')
DEXYCB_LM_NPY     = os.path.join(DATA_DIR, 'dexycb_landmarks.npy')
DEXYCB_J3D_NPY    = os.path.join(DATA_DIR, 'dexycb_joints_3d.npy')
DEXYCB_ROT_NPY    = os.path.join(DATA_DIR, 'dexycb_rotations.npy')
IH_LM_NPY         = os.path.join(DATA_DIR, 'interhand_landmarks.npy')
IH_J3D_NPY        = os.path.join(DATA_DIR, 'interhand_joints_3d.npy')
IH_ROT_NPY        = os.path.join(DATA_DIR, 'interhand_rotations.npy')
IH_ROT_ALIGNED    = os.path.join(DATA_DIR, 'interhand_rotations_aligned.npy')
IH_CAP_NPY        = os.path.join(DATA_DIR, 'interhand_capture_ids.npy')
IH_IMG_DIR        = os.path.join(DATA_DIR, 'interhand_crops')
IH_IMG_OFFSET     = 1_000_000  # file indices >= this mean InterHand crops
AIHUB_IMG_OFFSET  = 20_000_000  # file indices >= this mean AIHub 71647 crops

# Hyperparameters
GCN_HIDDEN    = 450
DROPOUT       = 0.3
RANDOM_SEED   = 42

# Loss weights (same as dh_v5 for position; wrist excluded for rotation)
LAMBDA_POS      = 1.0
LAMBDA_BONE_LEN = 0.5
LAMBDA_BONE_DIR = 1.0
LAMBDA_Z        = 1.0
LAMBDA_TIP      = 3.0
LAMBDA_ROT      = 5.0
LAMBDA_PIP      = 4.0
LAMBDA_COUPLE   = 0.2
LAMBDA_FK       = 1.0    # FK-consistency loss weight
LAMBDA_BMC      = 2.0    # Biomechanical constraint loss weight

N_FREI_BASE = 32560
N_FREI_AUG_COPIES = 4

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ---------------------------------------------------------------------------
# Rotation loss (wrist excluded)
# ---------------------------------------------------------------------------

def geodesic_loss_no_wrist(R_pred, R_gt, reduction='mean'):
    """
    Geodesic distance on joints 1-15 only (skip wrist = joint 0).
    Wrist encodes camera viewpoint (mean 136 deg from identity),
    which is unrecoverable from normalized 2D landmarks or single-view RGB.

    reduction='mean' → scalar (mean over batch+joints)
    reduction='none' → (B,) tensor — per-sample mean over joints. Enables
                       confidence-weighted per-sample loss aggregation upstream.
    """
    Rp = R_pred[:, 1:]  # (B, 15, 3, 3)
    Rg = R_gt[:, 1:]
    R_diff = Rp.transpose(-1, -2) @ Rg
    trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
    cos_angle = ((trace - 1.0) / 2.0).clamp(-1 + 1e-7, 1 - 1e-7)
    per_joint = torch.acos(cos_angle)  # (B, 15)
    if reduction == 'none':
        return per_joint.mean(dim=-1)  # (B,)
    return per_joint.mean()


# Per-joint geodesic weights: upweight MCP/PIP joints that have highest error
# MANO joints 1-15 (after removing wrist):
#   0:I_MCP 1:I_PIP 2:I_DIP 3:M_MCP 4:M_PIP 5:M_DIP
#   6:P_MCP 7:P_PIP 8:P_DIP 9:R_MCP 10:R_PIP 11:R_DIP
#   12:T_MCP 13:T_PIP 14:T_DIP
JOINT_ROT_WEIGHTS = torch.tensor([
    2.0, 1.5, 1.0,   # Index MCP/PIP/DIP
    2.0, 1.5, 1.0,   # Middle MCP/PIP/DIP
    2.5, 1.5, 1.0,   # Pinky MCP/PIP/DIP  (pinky MCP = worst at 52°)
    2.0, 1.5, 1.0,   # Ring MCP/PIP/DIP
    1.5, 1.0, 1.0,   # Thumb MCP/PIP/DIP
], dtype=torch.float32)

# M9+: tip-focused weights (DIPs are now the weakest joints, 21-23° error)
# Inverse pattern: emphasize DIP/tip joints since MCPs are well-fit.
JOINT_ROT_WEIGHTS_TIP = torch.tensor([
    1.0, 1.5, 2.5,   # Index MCP/PIP/DIP   (boost DIP)
    1.0, 1.5, 2.5,   # Middle
    1.0, 1.5, 2.5,   # Pinky
    1.0, 1.5, 2.5,   # Ring
    1.0, 1.5, 3.0,   # Thumb (worst tip — gets 3x)
], dtype=torch.float32)

# M10+: ALL-HIGH weights (no demotion of MCPs — fixes M9 mistake).
# Lesson: MCP errors propagate through FK chain — never reduce them.
# Total supervision DOUBLES vs M8 default (36 vs 24).
JOINT_ROT_WEIGHTS_ALL_HIGH = torch.tensor([
    2.5, 2.0, 2.5,   # Index MCP/PIP/DIP   (all high)
    2.5, 2.0, 2.5,   # Middle
    2.5, 2.0, 2.5,   # Pinky
    2.5, 2.0, 2.5,   # Ring
    2.0, 1.5, 3.0,   # Thumb: tip extra (3x)
], dtype=torch.float32)

# Thumb-heavy table: forces specialist to learn thumb CMC abduction.
# Diagnostic showed M8 under-rotates thumb CMC by ~5° on average.
# Boost CMC (j=13) to 5x, MCP (j=14) to 4x, IP (j=15) to 3x.
JOINT_ROT_WEIGHTS_THUMB_HEAVY = torch.tensor([
    2.5, 2.0, 2.5,   # Index
    2.5, 2.0, 2.5,   # Middle
    2.5, 2.0, 2.5,   # Pinky
    2.5, 2.0, 2.5,   # Ring
    5.0, 4.0, 3.0,   # Thumb: CMC abduction critical
], dtype=torch.float32)


# Mutable module-level pointer so CLI flag can switch weight tables.
_active_joint_rot_weights = JOINT_ROT_WEIGHTS


def geodesic_loss_weighted(R_pred, R_gt, device=None, reduction='mean'):
    """Geodesic loss with per-joint weights (table selected by --rot-tip-weighted)."""
    Rp = R_pred[:, 1:]  # (B, 15, 3, 3)
    Rg = R_gt[:, 1:]
    R_diff = Rp.transpose(-1, -2) @ Rg
    trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
    cos_angle = ((trace - 1.0) / 2.0).clamp(-1 + 1e-7, 1 - 1e-7)
    angles = torch.acos(cos_angle)  # (B, 15)
    w = _active_joint_rot_weights.to(angles.device)
    per_sample = (angles * w).sum(dim=-1) / w.sum()  # (B,)
    if reduction == 'none':
        return per_sample
    return per_sample.mean()


def geodesic_loss_with_wrist(R_pred, R_gt, wrist_weight=0.5):
    """Geodesic loss on all 16 joints, with separate wrist weight."""
    R_diff = R_pred.transpose(-1, -2) @ R_gt
    trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
    cos_angle = ((trace - 1.0) / 2.0).clamp(-1 + 1e-7, 1 - 1e-7)
    angles = torch.acos(cos_angle)  # (B, 16)
    # Weight: wrist gets wrist_weight, fingers get 1.0
    w = torch.ones(16, device=angles.device)
    w[0] = wrist_weight
    return (angles * w.unsqueeze(0)).sum(dim=-1).mean() / w.sum()


# Low-axis-alignment joints (0-indexed in 15-joint array after removing wrist):
# Original calibration (pre-alignment raw IH file, cos(mean_axis)<0.5 vs FH):
#   Mid_PIP=4(0.48), Pnk_MCP=6(0.23), Pnk_PIP=7(0.46), Pnk_DIP=8(0.06),
#   Rng_MCP=9(0.15), Rng_DIP=11(0.09), Tmb_CMC=12(0.24)
# IH_LOW_AXIS_JOINTS = [4, 6, 7, 8, 9, 11, 12]
#
# Re-measurement 2026-05-19 against interhand_rotations_aligned.npy (the file
# we actually use): proper per-joint nearest-neighbor geodesic distance
# (IH-aligned → FH set) shows ALL 15 joints have excess ≤ 3° over the
# FH-FH baseline. The alignment correction matrices fix the axis-convention
# problem cleanly. No joints need masking when using the aligned file.
# Recommended for v29+ runs: omit --ih-mask-low-axis-joints to use the full
# 15-joint IH rotation supervision.
IH_LOW_AXIS_JOINTS = [4, 6, 7, 8, 9, 11, 12]   # retained for backward compat


def geodesic_loss_masked_joints(R_pred, R_gt, mask_joints, use_weighted=False, reduction='mean'):
    """Geodesic loss excluding specific joints (for InterHand low-axis joints)."""
    Rp = R_pred[:, 1:]  # (B, 15, 3, 3)
    Rg = R_gt[:, 1:]
    R_diff = Rp.transpose(-1, -2) @ Rg
    trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
    cos_angle = ((trace - 1.0) / 2.0).clamp(-1 + 1e-7, 1 - 1e-7)
    angles = torch.acos(cos_angle)  # (B, 15)
    joint_mask = torch.ones(15, device=angles.device)
    for j in mask_joints:
        joint_mask[j] = 0.0
    angles = angles * joint_mask.unsqueeze(0)
    if use_weighted:
        w = JOINT_ROT_WEIGHTS.to(angles.device) * joint_mask
        per_sample = (angles * w).sum(dim=-1) / w.sum()
    else:
        per_sample = angles.sum(dim=-1) / joint_mask.sum()
    if reduction == 'none':
        return per_sample
    return per_sample.mean()


# ---------------------------------------------------------------------------
# Frobenius (chordal) rotation loss — smoother gradients than geodesic
# ---------------------------------------------------------------------------

def frobenius_loss_no_wrist(R_pred, R_gt, reduction='mean'):
    """Chordal distance ||R_pred - R_gt||_F on joints 1-15 (skip wrist)."""
    Rp = R_pred[:, 1:]  # (B, 15, 3, 3)
    Rg = R_gt[:, 1:]
    per_sample = ((Rp - Rg) ** 2).sum(dim=(-1, -2)).mean(dim=-1)  # (B,)
    if reduction == 'none':
        return per_sample
    return per_sample.mean()


def frobenius_loss_weighted(R_pred, R_gt, reduction='mean'):
    """Frobenius loss with per-joint weights (same as geodesic_loss_weighted)."""
    Rp = R_pred[:, 1:]  # (B, 15, 3, 3)
    Rg = R_gt[:, 1:]
    per_joint = ((Rp - Rg) ** 2).sum(dim=(-1, -2))  # (B, 15)
    w = JOINT_ROT_WEIGHTS.to(per_joint.device)
    per_sample = (per_joint * w).sum(dim=-1) / w.sum()  # (B,)
    if reduction == 'none':
        return per_sample
    return per_sample.mean()


def frobenius_loss_masked_joints(R_pred, R_gt, mask_joints, use_weighted=False, reduction='mean'):
    """Frobenius loss excluding specific joints."""
    Rp = R_pred[:, 1:]
    Rg = R_gt[:, 1:]
    per_joint = ((Rp - Rg) ** 2).sum(dim=(-1, -2))  # (B, 15)
    joint_mask = torch.ones(15, device=per_joint.device)
    for j in mask_joints:
        joint_mask[j] = 0.0
    per_joint = per_joint * joint_mask.unsqueeze(0)
    if use_weighted:
        w = JOINT_ROT_WEIGHTS.to(per_joint.device) * joint_mask
        per_sample = (per_joint * w).sum(dim=-1) / w.sum()
    else:
        per_sample = per_joint.sum(dim=-1) / joint_mask.sum()
    if reduction == 'none':
        return per_sample
    return per_sample.mean()


# ---------------------------------------------------------------------------
# Focal per-joint rotation loss — upweight hard joints dynamically
# ---------------------------------------------------------------------------

def focal_rotation_weights(R_pred, R_gt, gamma=0.5):
    """
    Compute per-joint weights inversely proportional to current error.
    Hard joints (high error) get more gradient. Returns (B, 15) weights.
    gamma controls focus strength: 0=uniform, 1=fully inverse.
    """
    Rp = R_pred[:, 1:]  # (B, 15, 3, 3)
    Rg = R_gt[:, 1:]
    R_diff = Rp.transpose(-1, -2) @ Rg
    trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
    cos_angle = ((trace - 1.0) / 2.0).clamp(-1 + 1e-7, 1 - 1e-7)
    angles = torch.acos(cos_angle).detach()  # (B, 15), no grad
    # Normalize: higher error → higher weight
    # w_j = (angle_j / mean_angle) ^ gamma
    mean_angle = angles.mean(dim=-1, keepdim=True).clamp(min=1e-4)
    weights = (angles / mean_angle).pow(gamma)
    return weights  # (B, 15)


# ---------------------------------------------------------------------------
# Mean pose utilities for residual rotation prediction
# ---------------------------------------------------------------------------

def load_mano_mean_rotations():
    """Load MANO hands_mean as 15 rotation matrices (identity for wrist)."""
    mano_path = os.path.join(MODELS_DIR, 'MANO_RIGHT.pkl')
    mano = np.load(mano_path, allow_pickle=True, encoding='latin1')
    hands_mean = mano['hands_mean']  # (45,) axis-angle for 15 finger joints
    # Convert to rotation matrices
    mean_aa = torch.tensor(hands_mean, dtype=torch.float32).reshape(15, 3)
    mean_rot = axis_angle_to_matrix(mean_aa)  # (15, 3, 3)
    # Prepend wrist identity
    wrist_I = torch.eye(3).unsqueeze(0)  # (1, 3, 3)
    return torch.cat([wrist_I, mean_rot], dim=0)  # (16, 3, 3)


# ---------------------------------------------------------------------------
# Forward Kinematics (differentiable, batch)
# ---------------------------------------------------------------------------

# MANO parent chain (16 joints)
FK_PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]

# Map MANO 16 joints → MediaPipe 21 joints for position comparison
# MANO: wrist(0), index(1-3), middle(4-6), pinky(7-9), ring(10-12), thumb(13-15)
# MP21: wrist(0), thumb(1-4), index(5-8), middle(9-12), ring(13-16), pinky(17-20)
MANO16_TO_MP21 = [0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3]


def fk_batch(rotations, rest_joints):
    """
    Differentiable forward kinematics.

    Args:
        rotations:   (B, 16, 3, 3) local rotation matrices
        rest_joints: (16, 3) rest-pose joint positions (registered buffer)

    Returns:
        posed_joints: (B, 16, 3) world-space joint positions
    """
    B = rotations.shape[0]
    device = rotations.device

    # Build 4×4 transforms
    world_T = torch.zeros(B, 16, 4, 4, device=device)
    world_T[:, :, 3, 3] = 1.0

    for j in range(16):
        local_T = torch.zeros(B, 4, 4, device=device)
        local_T[:, :3, :3] = rotations[:, j]
        local_T[:, 3, 3] = 1.0

        if FK_PARENTS[j] == -1:
            local_T[:, :3, 3] = rest_joints[j].expand(B, -1)
            world_T[:, j] = local_T
        else:
            p = FK_PARENTS[j]
            local_T[:, :3, 3] = (rest_joints[j] - rest_joints[p]).expand(B, -1)
            world_T[:, j] = world_T[:, p].clone() @ local_T

    return world_T[:, :, :3, 3]  # (B, 16, 3)


def fk_batch_transforms(rotations, rest_joints):
    """
    Differentiable FK returning full 4x4 world transforms (needed for LBS).

    Args:
        rotations:   (B, 16, 3, 3) local rotation matrices
        rest_joints: (16, 3) rest-pose joint positions
    Returns:
        world_T:     (B, 16, 4, 4) world transforms
        posed_joints:(B, 16, 3) world-space joint positions
    """
    B = rotations.shape[0]
    device = rotations.device

    world_T = torch.zeros(B, 16, 4, 4, device=device)
    world_T[:, :, 3, 3] = 1.0

    for j in range(16):
        local_T = torch.zeros(B, 4, 4, device=device)
        local_T[:, :3, :3] = rotations[:, j]
        local_T[:, 3, 3] = 1.0

        if FK_PARENTS[j] == -1:
            local_T[:, :3, 3] = rest_joints[j].expand(B, -1)
            world_T[:, j] = local_T
        else:
            p = FK_PARENTS[j]
            local_T[:, :3, 3] = (rest_joints[j] - rest_joints[p]).expand(B, -1)
            world_T[:, j] = world_T[:, p].clone() @ local_T

    return world_T, world_T[:, :, :3, 3]


def lbs_batch(template_verts, blend_weights, world_transforms, rest_joints):
    """
    Differentiable Linear Blend Skinning (batched).

    Args:
        template_verts: (V, 3)  rest-pose vertex positions
        blend_weights:  (V, 16) per-vertex blend weights
        world_transforms: (B, 16, 4, 4) world transforms from FK
        rest_joints:    (16, 3) rest-pose joint positions
    Returns:
        posed_verts: (B, V, 3) posed vertex positions
    """
    B = world_transforms.shape[0]
    V = template_verts.shape[0]
    device = world_transforms.device

    # Build rest-pose chain (identity rotations)
    rest_chain = torch.zeros(16, 4, 4, device=device)
    rest_chain[:, 3, 3] = 1.0
    for j in range(16):
        if FK_PARENTS[j] == -1:
            rest_chain[j, :3, :3] = torch.eye(3, device=device)
            rest_chain[j, :3, 3] = rest_joints[j]
        else:
            p = FK_PARENTS[j]
            rel = torch.eye(4, device=device)
            rel[:3, 3] = rest_joints[j] - rest_joints[p]
            rest_chain[j] = rest_chain[p] @ rel

    # Skinning transforms: T_skin = T_world @ T_rest^-1
    rest_inv = torch.linalg.inv(rest_chain)  # (16, 4, 4)
    skin_T = world_transforms @ rest_inv.unsqueeze(0)  # (B, 16, 4, 4)

    # Homogeneous vertices: (V, 4)
    verts_h = torch.cat([template_verts,
                         torch.ones(V, 1, device=device)], dim=1)

    # Weighted blend: for each vertex, sum w_j * (T_skin_j @ v)
    # skin_T: (B, 16, 4, 4), verts_h: (V, 4) -> transformed: (B, 16, V, 4)
    transformed = torch.einsum('bjkl,vl->bjvk', skin_T, verts_h)  # (B, 16, V, 4)
    # blend_weights: (V, 16) -> (1, 16, V, 1)
    w = blend_weights.T.unsqueeze(0).unsqueeze(-1)  # (1, 16, V, 1)
    posed_h = (w * transformed).sum(dim=1)  # (B, V, 4)

    return posed_h[:, :, :3]  # (B, V, 3)


def vertex_loss(rot_pred, rot_gt, template_verts, blend_weights, rest_joints):
    """
    Differentiable vertex loss: compare posed meshes from predicted vs GT rotations.

    Both meshes use the same template (Korean MANO), so vertex correspondence is exact.
    The loss measures how well predicted rotations reproduce the GT mesh surface.

    Args:
        rot_pred: (B, 16, 3, 3) predicted rotation matrices
        rot_gt:   (B, 16, 3, 3) ground truth rotation matrices
        template_verts: (V, 3) rest-pose vertices
        blend_weights:  (V, 16) blend weights
        rest_joints:    (16, 3) rest-pose joints
    Returns:
        Scalar loss (mean per-vertex L1 error in meters)
    """
    # FK + LBS for predicted rotations
    world_T_pred, _ = fk_batch_transforms(rot_pred, rest_joints)
    verts_pred = lbs_batch(template_verts, blend_weights, world_T_pred, rest_joints)

    # FK + LBS for GT rotations (detached — no gradient through GT)
    with torch.no_grad():
        world_T_gt, _ = fk_batch_transforms(rot_gt, rest_joints)
        verts_gt = lbs_batch(template_verts, blend_weights, world_T_gt, rest_joints)

    # L1 per-vertex error in mm (template is in meters, ×1000 for mm scale)
    # This makes vertex loss ~5mm for 15° rotation error, comparable to rotation loss
    return torch.abs(verts_pred - verts_gt).mean() * 1000.0


def build_mesh_laplacian(faces, n_verts):
    """Build uniform Laplacian operator L: (V, V) sparse matrix.
    L[i, i] = 1, L[i, j] = -1/|N(i)| for j in neighbors(i).
    (L @ V)[i] = V[i] - mean(V[neighbors(i)])
    """
    from collections import defaultdict
    adj = defaultdict(set)
    for f in faces:
        for i in range(3):
            adj[int(f[i])].add(int(f[(i+1) % 3]))
            adj[int(f[i])].add(int(f[(i+2) % 3]))
    rows, cols, vals = [], [], []
    for i in range(n_verts):
        rows.append(i); cols.append(i); vals.append(1.0)
        n_neighbors = len(adj[i])
        if n_neighbors > 0:
            inv_n = -1.0 / n_neighbors
            for j in adj[i]:
                rows.append(i); cols.append(j); vals.append(inv_n)
    rows_t = torch.tensor(rows, dtype=torch.long)
    cols_t = torch.tensor(cols, dtype=torch.long)
    vals_t = torch.tensor(vals, dtype=torch.float32)
    indices = torch.stack([rows_t, cols_t])
    return torch.sparse_coo_tensor(indices, vals_t, (n_verts, n_verts)).coalesce()


def laplacian_loss(rot_pred, rot_gt, template_verts, blend_weights, rest_joints, L_op):
    """Mesh Laplacian smoothness loss (HandFI 2024 inspired).

    Penalises difference in per-vertex Laplacian between predicted and GT meshes.
    Encourages predicted surface to have similar local geometry (curvature) as GT.

    Args:
        L_op: precomputed (V, V) sparse Laplacian operator on device

    Returns:
        Mean L1 Laplacian difference in mm.
    """
    world_T_pred, _ = fk_batch_transforms(rot_pred, rest_joints)
    verts_pred = lbs_batch(template_verts, blend_weights, world_T_pred, rest_joints)
    with torch.no_grad():
        world_T_gt, _ = fk_batch_transforms(rot_gt, rest_joints)
        verts_gt = lbs_batch(template_verts, blend_weights, world_T_gt, rest_joints)
    # Apply Laplacian to each batch element. verts: (B, V, 3)
    # L_op @ V_b for each b. Use bmm with dense conversion (V=778 is small).
    B = verts_pred.shape[0]
    L_dense = L_op.to_dense()  # (V, V) — 778x778, fine
    L_pred_lap = L_dense @ verts_pred  # (B, V, 3)
    L_gt_lap = L_dense @ verts_gt
    return torch.abs(L_pred_lap - L_gt_lap).mean() * 1000.0


def fk_consistency_loss(rot_pred, pos_pred_mp21, rest_joints):
    """
    FK-consistency: compare bone DIRECTIONS from FK vs position head.

    We can't compare absolute positions because FK uses Korean mesh rest joints
    (different scale/space than position head output). Instead we compare:
    1. Bone direction vectors (cosine similarity) — rotation directly controls direction
    2. Relative bone length ratios — structure consistency

    This is equivalent to the "bone direction loss" from WACV 2024, but derived
    from predicted rotations via FK rather than from predicted positions.

    Args:
        rot_pred:       (B, 16, 3, 3) predicted rotation matrices
        pos_pred_mp21:  (B, 21, 3) position head output (MediaPipe order)
        rest_joints:    (16, 3) MANO rest-pose joints (Korean mesh coords)

    Returns:
        Scalar loss
    """
    fk_joints = fk_batch(rot_pred, rest_joints)  # (B, 16, 3)
    fk_joints = fk_joints - fk_joints[:, 0:1]    # wrist-centered

    pos_mano16 = pos_pred_mp21[:, MANO16_TO_MP21]  # (B, 16, 3)

    # Compare bone directions (parent→child) via cosine similarity
    loss = torch.tensor(0.0, device=rot_pred.device)
    n_bones = 0
    for j in range(1, 16):
        p = FK_PARENTS[j]
        fk_dir = F.normalize(fk_joints[:, j] - fk_joints[:, p], dim=-1, eps=1e-8)
        pos_dir = F.normalize(pos_mano16[:, j] - pos_mano16[:, p], dim=-1, eps=1e-8)
        loss = loss + (1.0 - F.cosine_similarity(fk_dir, pos_dir, dim=-1)).mean()
        n_bones += 1

    return loss / n_bones


# ---------------------------------------------------------------------------
# Biomechanical joint angle constraints (Paper 4: ECCV 2020)
# ---------------------------------------------------------------------------

# Anatomical joint angle limits (radians) for finger joints
# Each entry: (mano_joint_idx, min_flex_rad, max_flex_rad, max_abduction_rad)
# Flex = curl (around local X-axis), Abduction = splay (around local Z-axis)
# Source: hand biomechanics literature + FreiHAND statistics
JOINT_ANGLE_LIMITS = [
    # Limits widened to match actual FreiHAND data range + 20% margin.
    # Only penalize truly extreme/impossible rotations.
    # Index: MCP, PIP, DIP
    (1,  -0.7, 2.5, 1.5),   # MCP: wide flex + splay
    (2,  -0.3, 2.5, 0.3),   # PIP
    (3,  -0.3, 2.0, 0.3),   # DIP
    # Middle: MCP, PIP, DIP
    (4,  -0.7, 2.5, 1.5),
    (5,  -0.3, 2.5, 0.3),
    (6,  -0.3, 2.0, 0.3),
    # Pinky: MCP, PIP, DIP
    (7,  -1.1, 2.5, 1.5),   # Pinky MCP has widest range in data
    (8,  -0.3, 2.5, 0.3),
    (9,  -0.3, 2.0, 0.3),
    # Ring: MCP, PIP, DIP
    (10, -0.7, 2.5, 1.5),
    (11, -0.3, 2.5, 0.3),
    (12, -0.3, 2.0, 0.3),
    # Thumb: (very flexible, wide limits)
    (13, -1.0, 2.0, 1.5),
    (14, -0.5, 2.0, 0.5),
    (15, -0.3, 1.8, 0.3),
]


def biomechanical_loss(rot_pred):
    """
    Soft penalty for joint rotations outside anatomical limits.

    Extracts the effective flex angle (rotation magnitude around local X-axis)
    and abduction angle (around Z-axis) from each rotation matrix, then
    penalizes if they exceed limits.

    Uses a hinge loss: penalty = max(0, angle - limit)^2

    Args:
        rot_pred: (B, 16, 3, 3) predicted rotation matrices
    Returns:
        Scalar loss
    """
    loss = torch.tensor(0.0, device=rot_pred.device)

    for joint_idx, min_flex, max_flex, max_abd in JOINT_ANGLE_LIMITS:
        R = rot_pred[:, joint_idx]  # (B, 3, 3)

        # Extract Euler angles (approximate) from rotation matrix
        # flex ≈ atan2(R[2,1], R[2,2]) — rotation around X axis
        # abd  ≈ atan2(R[1,0], R[0,0]) — rotation around Z axis
        flex = torch.atan2(R[:, 2, 1], R[:, 2, 2])
        abd  = torch.atan2(R[:, 1, 0], R[:, 0, 0]).abs()

        # Hinge penalties
        over_flex  = F.relu(flex - max_flex) ** 2
        under_flex = F.relu(min_flex - flex) ** 2
        over_abd   = F.relu(abd - max_abd) ** 2

        loss = loss + over_flex.mean() + under_flex.mean() + over_abd.mean()

    return loss / len(JOINT_ANGLE_LIMITS)


# ---------------------------------------------------------------------------
# Self-collision loss (v34) — prevent finger bones from passing through
# each other or through the palm. Uses capsule approximation of bones with
# segment-to-segment distance for the penalty.
#
# Inspired by Hasson et al. CVPR'19 (GraspNet) + Karunratanakul et al. CVPR'20
# (Grasping Field). For MANO topology, modeling each finger as 3 connected
# capsules (parent→child segments with a radius) gives a fast, differentiable
# proxy for self-intersection that runs in O(1) per finger pair.
# ---------------------------------------------------------------------------

# MANO finger groups: list of (parent, child) bone pairs per finger.
# Each finger has 3 phalangeal bones (MCP→PIP, PIP→DIP, DIP→tip).
# We INCLUDE the wrist→MCP bone because thumb/pinky can collide through palm.
FINGER_BONE_GROUPS = {
    'I': [(0, 1), (1, 2), (2, 3)],     # Index
    'M': [(0, 4), (4, 5), (5, 6)],     # Middle
    'P': [(0, 7), (7, 8), (8, 9)],     # Pinky
    'R': [(0, 10), (10, 11), (11, 12)], # Ring
    'T': [(0, 13), (13, 14), (14, 15)], # Thumb
}


def _segment_to_segment_distance(p1, p2, p3, p4):
    """
    Minimum distance between segments (p1, p2) and (p3, p4) in 3D.

    All inputs (B, 3). Returns (B,) distances.
    Eberly's clamped closest-point method (differentiable in PyTorch).
    Reference: Eberly, "3D Game Engine Design" §6.6.
    """
    d1 = p2 - p1
    d2 = p4 - p3
    r = p1 - p3
    a = (d1 * d1).sum(-1)
    b = (d1 * d2).sum(-1)
    c = (d2 * d2).sum(-1)
    d = (d1 * r).sum(-1)
    e = (d2 * r).sum(-1)
    f = a * c - b * b
    eps = 1e-8
    # When segments are nearly parallel (f≈0), fall back to midpoint distance
    safe_f = torch.where(f.abs() < eps, torch.ones_like(f), f)
    s = (b * e - c * d) / safe_f
    t = (a * e - b * d) / safe_f
    s = s.clamp(0.0, 1.0)
    t = t.clamp(0.0, 1.0)
    closest1 = p1 + d1 * s.unsqueeze(-1)
    closest2 = p3 + d2 * t.unsqueeze(-1)
    return (closest1 - closest2).norm(dim=-1)


def self_collision_loss(rot_pred, rest_joints, capsule_radius=3.0, margin=1.0):
    """
    Penalize self-intersection of finger bones via capsule approximation.

    For each pair of bones from DIFFERENT fingers, compute segment-to-segment
    distance. Penalty fires when distance < 2*radius + margin (margin gives
    a soft cushion before contact). Penalty is hinge-squared.

    Args:
        rot_pred:        (B, 16, 3, 3) predicted rotations
        rest_joints:     (16, 3) MANO rest-pose joint positions in mm
        capsule_radius:  bone radius in mm (typical finger ~8mm; use ~5mm to
                         only catch genuine intersection, not normal contact)
        margin:          extra mm before hinge fires (allows light brushing)
    Returns:
        Scalar loss.
    """
    # FK to get posed joint positions
    posed_joints = fk_batch(rot_pred, rest_joints)   # (B, 16, 3)
    threshold = 2.0 * capsule_radius + margin

    loss = torch.tensor(0.0, device=rot_pred.device)
    n_pairs = 0
    fingers = list(FINGER_BONE_GROUPS.keys())
    for i in range(len(fingers)):
        for j in range(i + 1, len(fingers)):
            for b1 in FINGER_BONE_GROUPS[fingers[i]]:
                for b2 in FINGER_BONE_GROUPS[fingers[j]]:
                    # Skip wrist-anchored pairs (both start at wrist → naturally close)
                    if b1[0] == 0 and b2[0] == 0:
                        continue
                    p1 = posed_joints[:, b1[0]]
                    p2 = posed_joints[:, b1[1]]
                    p3 = posed_joints[:, b2[0]]
                    p4 = posed_joints[:, b2[1]]
                    dist = _segment_to_segment_distance(p1, p2, p3, p4)
                    # Hinge: only penalize when too close
                    penalty = F.relu(threshold - dist) ** 2
                    loss = loss + penalty.mean()
                    n_pairs += 1
    return loss / max(n_pairs, 1)


# ---------------------------------------------------------------------------
# Procrustes-aligned position distillation loss (v36)
# ---------------------------------------------------------------------------
# Why: when distilling HaMeR's joint predictions, we measured raw MPJPE ~7mm
# but PA-MPJPE 3.5mm. The 3.5mm gap is systematic scale/rotation offset between
# our model's coordinate frame and HaMeR's. Direct L1 distillation fights this
# offset instead of learning HaMeR's relative joint structure. PA-aligned
# distillation removes the systematic offset per-sample (via Procrustes),
# leaving only the true relative-structure mismatch as the gradient signal.

def pa_align_distill_loss(pred, target):
    """L1 distillation after per-sample Procrustes alignment.

    Aligns `target` to `pred`'s frame (rotation + uniform scale) WITHOUT gradient
    through the alignment, then computes L1(pred, aligned_target). Gradient
    flows only through pred, pulling it toward HaMeR's relative hand structure.

    Args:
        pred:   (B, 21, 3) our model's predicted joints (wrist-relative mm)
        target: (B, 21, 3) HaMeR's predicted joints (wrist-relative mm)
    Returns:
        Scalar L1 loss, smaller magnitude than direct L1 because frame is aligned.
    """
    B = pred.shape[0]
    with torch.no_grad():
        # Center
        p_c = pred - pred.mean(dim=1, keepdim=True)            # (B, 21, 3)
        t_c = target - target.mean(dim=1, keepdim=True)
        # Frobenius norms over (21, 3) per sample
        pn = p_c.reshape(B, -1).norm(dim=1).clamp(min=1e-8)    # (B,)
        tn = t_c.reshape(B, -1).norm(dim=1).clamp(min=1e-8)
        Pn = p_c / pn.view(B, 1, 1)
        Tn = t_c / tn.view(B, 1, 1)
        # Cross-covariance: H = Tn^T Pn (3, 3 per sample)
        H = Tn.transpose(1, 2) @ Pn                            # (B, 3, 3)
        # SVD; use eye reflection check
        U, S, Vh = torch.linalg.svd(H)
        V = Vh.transpose(-1, -2)
        # Determine reflection-fix sign so det(V @ U^T) > 0
        det = torch.linalg.det(V @ U.transpose(-1, -2))         # (B,)
        D = torch.eye(3, device=pred.device, dtype=pred.dtype).unsqueeze(0).expand(B, -1, -1).contiguous()
        D[:, 2, 2] = torch.sign(det)
        R = V @ D @ U.transpose(-1, -2)                        # (B, 3, 3)
        # Scale: trace(S * D) * (pn / tn)  (Markley/Umeyama scaling)
        sd = (S * D.diagonal(dim1=-2, dim2=-1)).sum(dim=-1)    # (B,)
        s = (sd * pn / tn).view(B, 1, 1)
        # Aligned target = s * (t_c @ R^T), then re-center to pred's mean
        t_aligned = s * (t_c @ R.transpose(-1, -2)) + pred.mean(dim=1, keepdim=True)
    return F.l1_loss(pred, t_aligned)


# ---------------------------------------------------------------------------
# CNN backbone — spatial feature maps (NOT global pool)
# ---------------------------------------------------------------------------

class ImageFeatureExtractor(nn.Module):
    """CNN/ViT backbone → spatial feature maps (B, C, H, W).

    Supports:
      - ResNet-18 (C=512, 7×7)
      - ResNet-50 (C=2048, 7×7)
      - DINOv2 ViT-S/14 (C=384, 16×16) — self-supervised ViT, global attention
    """

    def __init__(self, pretrained=True, backbone='resnet50'):
        super().__init__()
        self.backbone_type = backbone

        if backbone == 'dinov2_b':
            # DINOv2 ViT-B/14: 86M params, patch_size=14, embed_dim=768
            # 224/14 = 16 → 16×16 = 256 patch tokens
            self.backbone = torch.hub.load(
                'facebookresearch/dinov2', 'dinov2_vitb14', pretrained=pretrained)
            self.out_channels = 768
            self.spatial_h = 16
            self.spatial_w = 16
            self.n_spatial = 256
        elif backbone == 'dinov2_s':
            # DINOv2 ViT-S/14: 22M params, patch_size=14, embed_dim=384
            # 224/14 = 16 → 16×16 = 256 patch tokens
            self.backbone = torch.hub.load(
                'facebookresearch/dinov2', 'dinov2_vits14', pretrained=pretrained)
            self.out_channels = 384
            self.spatial_h = 16
            self.spatial_w = 16
            self.n_spatial = 256
        elif backbone == 'resnet50':
            weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            base = resnet50(weights=weights)
            self.out_channels = 2048
            self.spatial_h = 7
            self.spatial_w = 7
            self.n_spatial = 49
            # Stop at layer4 output — (B, C, 7, 7) for 224×224 input
            self.backbone = nn.Sequential(
                base.conv1, base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3, base.layer4,
            )
        else:
            weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            base = resnet18(weights=weights)
            self.out_channels = 512
            self.spatial_h = 7
            self.spatial_w = 7
            self.n_spatial = 49
            self.backbone = nn.Sequential(
                base.conv1, base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3, base.layer4,
            )

    def forward(self, img):
        """img: (B, 3, 224, 224) → (B, C, H, W) spatial feature maps."""
        if self.backbone_type in ('dinov2_s', 'dinov2_b'):
            # DINOv2 returns dict with patch tokens (B, 256, C)
            out = self.backbone.forward_features(img)
            tokens = out['x_norm_patchtokens']  # (B, 256, C)
            # Reshape to spatial grid (B, C, 16, 16)
            B = tokens.shape[0]
            return tokens.permute(0, 2, 1).view(B, self.out_channels,
                                                 self.spatial_h, self.spatial_w)
        else:
            return self.backbone(img)

    def get_unfreeze_params(self, n_blocks=0):
        """Get parameters for partial unfreezing (DINOv2 only).
        n_blocks=0: all frozen. n_blocks=2: last 2 transformer blocks + norm.
        Returns (freeze_params, unfreeze_params).
        """
        if self.backbone_type not in ('dinov2_s', 'dinov2_b') or n_blocks == 0:
            return list(self.parameters()), []
        # DINOv2 ViT has: patch_embed, blocks[0..11], norm
        all_params = set(self.parameters())
        unfreeze = set()
        # Unfreeze last n_blocks
        n_total = len(self.backbone.blocks)
        for i in range(max(0, n_total - n_blocks), n_total):
            unfreeze.update(self.backbone.blocks[i].parameters())
        # Always unfreeze final norm
        unfreeze.update(self.backbone.norm.parameters())
        freeze = all_params - unfreeze
        return list(freeze), list(unfreeze)


# ---------------------------------------------------------------------------
# Fusion rotation head — cross-attention (coordinate-free)
# ---------------------------------------------------------------------------

class FusionRotHead(nn.Module):
    """
    Rotation head with coordinate-free cross-attention over CNN spatial features.

    Supports:
    - Residual rotation: predict delta from MANO mean pose (--residual-rot)
    - Iterative Error Feedback: refine prediction over N passes (--ief-iters)
    - Both combined: each IEF iteration predicts a residual correction

    Flow:
      GCN features (B, 21, H)  → Q projection → (B, 21, attn_dim)
      CNN feat maps (B, C, H_s, W_s) → flatten → K,V projection
      Cross-attention → (B, 21, attn_dim)
      Concat with GCN features [+ current rotation embedding] → MLP → 6D delta
      Compose delta with current estimate → iterate
    """

    def __init__(self, gcn_dim, img_dim=512, img_proj_dim=128, adj=None,
                 n_heads=4, use_pe=True, use_joint_embed=True,
                 n_spatial_tokens=49, spatial_grid_h=7,
                 ief_iters=1, residual_rot=False,
                 gate_fusion=False, aux_2d_head=False, aux_3d_head=False,
                 heatmap_25d_head=False):
        super().__init__()
        attn_dim = img_proj_dim
        self.gate_fusion = gate_fusion
        self.has_aux_2d = aux_2d_head
        self.has_aux_3d = aux_3d_head
        self.has_heatmap_25d = heatmap_25d_head
        self.spatial_grid_h = spatial_grid_h
        self.n_spatial_tokens = n_spatial_tokens
        self.n_heads = n_heads
        self.n_spatial_tokens = n_spatial_tokens
        self.ief_iters = ief_iters
        self.residual_rot = residual_rot
        head_dim = attn_dim // n_heads
        assert attn_dim % n_heads == 0, f"attn_dim={attn_dim} not divisible by n_heads={n_heads}"

        # Cross-attention projections
        self.q_proj = nn.Linear(gcn_dim, attn_dim)
        self.k_proj = nn.Linear(img_dim, attn_dim)
        self.v_proj = nn.Linear(img_dim, attn_dim)
        # Learnable attention temperature (CLIP-style)
        self.attn_logit_scale = nn.Parameter(
            torch.tensor(math.log(1.0 / math.sqrt(16.0))))
        self.attn_drop = nn.Dropout(0.1)

        # Multi-head output projection
        self.out_proj = nn.Linear(attn_dim, attn_dim)

        # 2D sinusoidal positional encoding on spatial tokens
        if use_pe:
            pe = torch.zeros(n_spatial_tokens, attn_dim)
            pe_base = float(n_spatial_tokens)
            grid_w = n_spatial_tokens // spatial_grid_h
            for pos in range(n_spatial_tokens):
                row, col = pos // grid_w, pos % grid_w
                for i in range(0, attn_dim, 4):
                    freq = 1.0 / (pe_base ** (i / attn_dim))
                    pe[pos, i]   = math.sin(row * freq)
                    pe[pos, i+1] = math.cos(row * freq)
                    pe[pos, i+2] = math.sin(col * freq)
                    pe[pos, i+3] = math.cos(col * freq)
            self.register_buffer('spatial_pe', pe)
        else:
            self.spatial_pe = None

        # Learned joint-type embedding on queries
        if use_joint_embed:
            self.joint_embed = nn.Embedding(21, attn_dim)
        else:
            self.joint_embed = None

        # Global context (avgpool) as residual
        self.global_proj = nn.Sequential(
            nn.Linear(img_dim, attn_dim),
            nn.ReLU(),
        )

        # IEF: if >1 iteration, feed current rotation estimate back into MLP
        # Current rotation encoded as 6D (first two columns of 3x3 matrix)
        rot_feedback_dim = 6 * 16 // 16 if ief_iters > 1 else 0  # 6 per joint
        fused_dim = gcn_dim + attn_dim + (6 if ief_iters > 1 else 0)

        # Per-joint MLP: predicts 6D rotation (delta if IEF/residual)
        self.rot_mlp = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 6),
        )
        # Initialize last layer to predict near-zero delta (identity in 6D: [1,0,0,0,1,0])
        nn.init.normal_(self.rot_mlp[-1].weight, std=0.001)
        with torch.no_grad():
            self.rot_mlp[-1].bias.copy_(
                torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float32))

        self.register_buffer('mano16_idx',
                             torch.tensor(MANO16_FROM_MP21, dtype=torch.long))

        # Mean pose buffer for residual rotation (loaded externally after construction)
        # Shape: (16, 3, 3) — identity for wrist, hands_mean for fingers
        self.register_buffer('mean_rot', torch.eye(3).unsqueeze(0).expand(16, -1, -1).clone())

        # Gated fusion: learnable per-joint gate on image features
        if gate_fusion:
            self.gate_proj = nn.Linear(gcn_dim, attn_dim)
            # Init bias to +2 so sigmoid starts ~0.88 (gate open, gentle start)
            nn.init.zeros_(self.gate_proj.weight)
            nn.init.constant_(self.gate_proj.bias, 2.0)

        # Auxiliary 2D keypoint head: predict (x,y) per joint from image features
        if aux_2d_head:
            self.aux_2d_proj = nn.Linear(attn_dim, 2)

        # Auxiliary 3D joint position head (v32): predict (x,y,z) per joint from image
        # features. Same idea as aux_2d but for 3D. Forces DINO to learn depth and
        # foreshortening cues that are useful for both position and rotation prediction.
        if aux_3d_head:
            self.aux_3d_proj = nn.Linear(attn_dim, 3)

        # 2.5D heatmap head (v33): per-joint, predict (a) a heatmap H ∈ R^{Hs×Ws}
        # over the spatial grid → soft-argmax → continuous (u,v) ∈ [0,1]², and
        # (b) a scalar relative depth d ∈ R per joint. Loss: L1((u,v), gt_2d) +
        # λ_d · L1(d, gt_depth). Architecturally inspired by Iqbal et al. ECCV'18
        # "Hand Pose Estimation via Latent 2.5D Heatmap Regression". Lets the
        # image encoder learn explicit spatial localization (heatmap is geometrically
        # grounded) instead of forcing it to output abstract coordinates directly.
        if heatmap_25d_head:
            self.heatmap_25d_proj = nn.Linear(attn_dim, n_spatial_tokens)  # → heatmap (B,21,Hs*Ws)
            self.depth_25d_proj = nn.Linear(attn_dim, 1)                   # → scalar (B,21,1)
            # Precompute soft-argmax coordinate grid in [0,1] for both axes
            grid_w = n_spatial_tokens // spatial_grid_h
            xs = torch.linspace(0.0, 1.0, grid_w)
            ys = torch.linspace(0.0, 1.0, spatial_grid_h)
            yy, xx = torch.meshgrid(ys, xs, indexing='ij')
            coord_grid = torch.stack([xx, yy], dim=-1)             # (Hs, Ws, 2)
            self.register_buffer('coord_grid',
                                 coord_grid.view(n_spatial_tokens, 2))   # (S, 2)

    def _cross_attention(self, gcn_feat, feat_maps, has_image):
        """Shared cross-attention computation (called once, reused across IEF iters)."""
        B = feat_maps.shape[0]
        H = self.n_heads
        S = feat_maps.shape[2] * feat_maps.shape[3]

        spatial = feat_maps.flatten(2).permute(0, 2, 1)           # (B, S, C)

        Q = self.q_proj(gcn_feat)                                 # (B, 21, attn_dim)
        K = self.k_proj(spatial)                                  # (B, S, attn_dim)
        V = self.v_proj(spatial)                                  # (B, S, attn_dim)

        if self.spatial_pe is not None:
            K = K + self.spatial_pe[:S].unsqueeze(0)

        if self.joint_embed is not None:
            Q = Q + self.joint_embed.weight.unsqueeze(0)

        head_dim = Q.shape[-1] // H
        Q = Q.view(B, 21, H, head_dim).permute(0, 2, 1, 3)
        K = K.view(B, S, H, head_dim).permute(0, 2, 1, 3)
        V = V.view(B, S, H, head_dim).permute(0, 2, 1, 3)

        scale = self.attn_logit_scale.exp().clamp(max=100.0)
        attn = torch.softmax(Q @ K.transpose(-1, -2) * scale, dim=-1)
        with torch.no_grad():
            self._attn_entropy = -(attn * torch.log(attn + 1e-8)).sum(-1).mean().item()
        attn = self.attn_drop(attn)
        img_per_joint = attn @ V

        img_per_joint = img_per_joint.permute(0, 2, 1, 3).contiguous().view(B, 21, -1)
        img_per_joint = self.out_proj(img_per_joint)

        global_feat = feat_maps.mean(dim=[2, 3])
        global_proj = self.global_proj(global_feat)
        img_per_joint = img_per_joint + global_proj.unsqueeze(1)

        if has_image is not None:
            img_per_joint = img_per_joint * has_image.float().view(B, 1, 1)

        return img_per_joint  # (B, 21, attn_dim)

    def forward(self, gcn_feat, feat_maps, has_image):
        """
        gcn_feat:  (B, 21, H)
        feat_maps: (B, C, H_s, W_s) spatial feature maps
        has_image: (B,) bool
        Returns:   (B, 16, 3, 3) rotations, and optionally (B, 21, 2) aux_2d
        """
        B = feat_maps.shape[0]

        # Cross-attention (computed once, shared across IEF iterations)
        img_per_joint = self._cross_attention(gcn_feat, feat_maps, has_image)

        # Auxiliary 2D keypoint prediction from image features (before gating)
        aux_2d = None
        if self.has_aux_2d:
            aux_2d = self.aux_2d_proj(img_per_joint)  # (B, 21, 2)

        # Auxiliary 3D joint position prediction (v32) — same pre-gate features.
        # Goal: make DINO learn depth/foreshortening features that flow back through
        # cross-attention to help rotation. Does NOT replace the main pos_head output.
        aux_3d = None
        if self.has_aux_3d:
            aux_3d = self.aux_3d_proj(img_per_joint)  # (B, 21, 3) in mm scale

        # 2.5D heatmap prediction (v33): per-joint heatmap over the 7×7 grid +
        # scalar relative depth. Soft-argmax converts heatmap → continuous (u,v)
        # in [0,1] image coordinates. This provides spatially-grounded supervision
        # for the image encoder (heatmap = "where IS the joint in the image"),
        # which is mathematically equivalent to but more learnable than direct
        # (u,v) regression. Output is a dict so consumers can pick what they need.
        hm25d = None
        if self.has_heatmap_25d:
            B = img_per_joint.shape[0]
            heat_logits = self.heatmap_25d_proj(img_per_joint)            # (B,21,S)
            heat_prob = torch.softmax(heat_logits, dim=-1)                # (B,21,S)
            # Soft-argmax: weighted average of coord_grid positions
            uv = torch.einsum('bjs,sc->bjc', heat_prob, self.coord_grid)  # (B,21,2)
            depth = self.depth_25d_proj(img_per_joint).squeeze(-1)        # (B,21)
            hm25d = {'uv': uv, 'depth': depth, 'heat_logits': heat_logits}

        # Gated fusion: let model learn per-joint image contribution
        if self.gate_fusion:
            gate = torch.sigmoid(self.gate_proj(gcn_feat))  # (B, 21, attn_dim)
            img_per_joint = img_per_joint * gate

        # Base features for rot MLP (without rotation feedback)
        base_fused = torch.cat([gcn_feat, img_per_joint], dim=-1)  # (B, 21, gcn+attn)
        base_16 = base_fused[:, self.mano16_idx]                   # (B, 16, fused_dim)

        # Initialize current rotation estimate
        if self.residual_rot or self.ief_iters > 1:
            # Start from mean pose
            cur_rot = self.mean_rot.unsqueeze(0).expand(B, -1, -1, -1)  # (B, 16, 3, 3)
        else:
            cur_rot = None

        for ief_iter in range(self.ief_iters):
            if self.ief_iters > 1:
                # Feedback: encode current rotation as 6D and concat
                cur_6d = cur_rot[..., :2].transpose(-1, -2).reshape(B, 16, 6)  # first 2 cols
                mlp_input = torch.cat([base_16, cur_6d], dim=-1)  # (B, 16, fused+6)
            else:
                mlp_input = base_16

            delta_6d = self.rot_mlp(mlp_input)                     # (B, 16, 6)
            delta_rot = gram_schmidt_6d(delta_6d)                  # (B, 16, 3, 3)

            if cur_rot is not None:
                # Compose: R_new = delta @ R_current
                cur_rot = delta_rot @ cur_rot
            else:
                cur_rot = delta_rot

        # Return tuple of varying length depending on which aux heads are enabled.
        # v32 added aux_3d; v33 added hm25d (a dict, not a tensor — consumers must
        # handle both kinds). Pattern:
        #   no aux → (rot,)
        #   any aux → (rot, aux_2d, aux_3d, hm25d) — each is None if disabled
        any_aux = aux_2d is not None or aux_3d is not None or hm25d is not None
        if any_aux:
            return cur_rot, aux_2d, aux_3d, hm25d
        return cur_rot  # (B, 16, 3, 3) — no aux heads enabled


# ---------------------------------------------------------------------------
# Full hybrid model
# ---------------------------------------------------------------------------

class HybridRGBGCN(nn.Module):
    """
    GCN backbone (all samples) + CNN backbone (image samples only).
    Position head uses GCN features only.
    Rotation head fuses GCN + CNN features.
    """

    def __init__(self, gcn_hidden=GCN_HIDDEN, dropout=DROPOUT,
                 img_proj_dim=128, pretrained_cnn=True, cnn_backbone='resnet50',
                 ief_iters=1, residual_rot=False,
                 gate_fusion=False, aux_2d_head=False, aux_3d_head=False,
                 heatmap_25d_head=False,
                 pos_rgb_residual=False, pos_rgb_scale_init=0.0,
                 pos_pretrained_mlp=False, pos_pretrained_alpha=0.1):
        super().__init__()
        self.detach_gcn_for_rot = True   # set via args after construction
        self.pos_grad_leak = 0.0        # stop-gradient leak for position branch
        A = build_hand_adjacency(21)
        self.register_buffer('A', A)

        # GCN backbone (same architecture as SemGCNDualHead)
        self.gcn1 = SemGraphConv(2, gcn_hidden, A)
        self.gcn2 = SemGraphConv(gcn_hidden, gcn_hidden, A)
        self.gcn3 = SemGraphConv(gcn_hidden, gcn_hidden, A)
        self.gcn4 = SemGraphConv(gcn_hidden, gcn_hidden, A)
        self.bn1 = nn.BatchNorm1d(gcn_hidden)
        self.bn2 = nn.BatchNorm1d(gcn_hidden)
        self.bn3 = nn.BatchNorm1d(gcn_hidden)
        self.bn4 = nn.BatchNorm1d(gcn_hidden)
        self.drop = nn.Dropout(dropout)

        # Position head (GCN only)
        self.pos_head = SemGraphConv(gcn_hidden, 3, A)
        nn.init.normal_(self.pos_head.W, std=0.01)
        nn.init.zeros_(self.pos_head.b)

        # CNN/ViT backbone
        self.cnn = ImageFeatureExtractor(pretrained=pretrained_cnn, backbone=cnn_backbone)
        cnn_dim = self.cnn.out_channels  # 512/2048 for resnet, 384 for dinov2

        # v44c: per-joint RGB->position via SemGraphConv on cross-attention output.
        # Architecturally forces RGB to feed pos_head. ZERO-init weights so model
        # starts identical to v40; weights grow if RGB has useful position info.
        # NO scale gate (avoids the v44 chicken-and-egg where scale=0 -> no gradient).
        self.pos_rgb_residual = pos_rgb_residual
        if pos_rgb_residual:
            # Per-joint linear from cross-attention output (img_proj_dim) to 3D
            self.pos_head_rgb = SemGraphConv(img_proj_dim, 3, A)
            nn.init.zeros_(self.pos_head_rgb.W)
            nn.init.zeros_(self.pos_head_rgb.b)

        # M3 (Hybrid): pretrained MLP head from Stage 1 RGB-only model.
        # Architecture matches scripts/pretrain_rgb_position.py exactly so weights
        # transfer cleanly. Adds an INDEPENDENT position contribution from a
        # well-trained RGB feature extractor (vs the chicken-and-egg in pos_rgb_residual).
        # pos_final = pos_main + alpha * pretrained_mlp(dino_global)
        self.pos_pretrained_mlp = pos_pretrained_mlp
        if pos_pretrained_mlp:
            hidden = 512
            self.pretrained_pos_mlp = nn.Sequential(
                nn.Linear(cnn_dim, hidden),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden, hidden // 2),
                nn.GELU(),
                nn.Linear(hidden // 2, 63),
            )
            # alpha gates the contribution. Init != 0 avoids chicken-and-egg.
            self.pretrained_pos_alpha = nn.Parameter(torch.tensor([float(pos_pretrained_alpha)]))

        # Fusion rotation head
        self.rot_head = FusionRotHead(gcn_dim=gcn_hidden,
                                      img_dim=cnn_dim,
                                      img_proj_dim=img_proj_dim,
                                      adj=A,
                                      n_spatial_tokens=self.cnn.n_spatial,
                                      spatial_grid_h=self.cnn.spatial_h,
                                      ief_iters=ief_iters,
                                      residual_rot=residual_rot,
                                      gate_fusion=gate_fusion,
                                      aux_2d_head=aux_2d_head,
                                      aux_3d_head=aux_3d_head,
                                      heatmap_25d_head=heatmap_25d_head)

        # Load MANO mean pose for residual rotation prediction
        if residual_rot or ief_iters > 1:
            mean_rot = load_mano_mean_rotations()  # (16, 3, 3)
            self.rot_head.mean_rot.copy_(mean_rot)
            print(f'  Loaded MANO mean pose for {"residual" if residual_rot else "IEF"} rotation '
                  f'(ief_iters={ief_iters})')

        # ImageNet normalization buffers
        self.register_buffer('img_mean',
                             torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('img_std',
                             torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _gcn_forward(self, lm):
        """Shared GCN backbone. lm: (B, 42) → (B, 21, H)."""
        B = lm.shape[0]
        j = lm.view(B, 21, 2)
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
        return h  # (B, 21, H)

    def forward(self, landmarks, images=None, has_image=None,
                return_rotations=False, img_features=None):
        """
        landmarks:    (B, 42)
        images:       (B, 3, 224, 224) in [0,1] or None
        has_image:    (B,) bool
        img_features: (B, 21, 512) pre-extracted per-joint features (bypasses CNN)
        """
        B = landmarks.shape[0]
        h = self._gcn_forward(landmarks)

        # Gradient routing between position and rotation branches:
        #   detach_gcn_for_rot=True (default): pos ← h, rot ← h.detach()
        #   detach_gcn_for_rot=False, leak=0:  pos ← h.detach(), rot ← h  (v15b)
        #   detach_gcn_for_rot=False, leak>0:  pos ← h.detach() + leak*(h - h.detach()), rot ← h
        if self.detach_gcn_for_rot:
            pos_input = h
        elif self.pos_grad_leak > 0:
            pos_input = h.detach() + self.pos_grad_leak * (h - h.detach())
        else:
            pos_input = h.detach()

        # v44: compute feat_maps early when needed for pos_rgb_residual or rotation.
        # Skip CNN forward entirely if not needed (return_rotations=False AND no
        # pos_rgb_residual) to keep landmark-only mode cheap.
        feat_maps = None
        need_feat_maps = return_rotations or self.pos_rgb_residual
        if need_feat_maps:
            cnn_dim = self.cnn.out_channels
            feat_maps = torch.zeros(B, cnn_dim, self.cnn.spatial_h, self.cnn.spatial_w,
                                    device=landmarks.device)
            if img_features is not None:
                # Pre-extracted mode: img_features is (B, C, 7, 7) spatial maps
                feat_maps = img_features
            elif images is not None and has_image is not None and has_image.any():
                img_norm = (images - self.img_mean) / self.img_std
                mask = has_image.bool()
                feat_maps[mask] = self.cnn(img_norm[mask])

        # Position prediction (main path = GCN only)
        pos_main = self.pos_head(pos_input).reshape(B, 63)
        pos = pos_main

        # v44c/v46: per-joint RGB position residual via cross-attention output.
        # Stores pos_main and pos_rgb on the model for auxiliary-loss access during
        # training (residual-learning supervision per He et al. 2016 / Tang 2020):
        # external code computes  aux_loss = L1(pos_rgb, gt - pos_main.detach())
        if self.pos_rgb_residual and feat_maps is not None:
            img_per_joint = self.rot_head._cross_attention(pos_input, feat_maps, has_image)
            pos_rgb = self.pos_head_rgb(img_per_joint).reshape(B, 63)
            pos = pos_main + pos_rgb
            self._cached_pos_main = pos_main
            self._cached_pos_rgb = pos_rgb
        else:
            self._cached_pos_main = pos_main
            self._cached_pos_rgb = None

        # M3 Hybrid: pretrained MLP head contribution (independent of pos_rgb_residual)
        # pos += alpha * pretrained_mlp(global_pool(DINO))
        if self.pos_pretrained_mlp and feat_maps is not None:
            dino_global = feat_maps.mean(dim=[2, 3])
            if has_image is not None:
                dino_global = dino_global * has_image.float().unsqueeze(1)
            pos_pretrained = self.pretrained_pos_mlp(dino_global)  # (B, 63)
            pos = pos + self.pretrained_pos_alpha * pos_pretrained
            self._cached_pos_pretrained = pos_pretrained
        else:
            self._cached_pos_pretrained = None

        if not return_rotations:
            return pos

        rot_input = h.detach() if self.detach_gcn_for_rot else h
        rot_out = self.rot_head(rot_input, feat_maps, has_image)
        if isinstance(rot_out, tuple):
            # v33: 4-tuple (rot, aux_2d, aux_3d, hm25d) — each may be None
            if len(rot_out) == 4:
                rot_mat, aux_2d, aux_3d, hm25d = rot_out
                return pos, rot_mat, aux_2d, aux_3d, hm25d
            # v32 legacy: 3-tuple (rot, aux_2d, aux_3d)
            if len(rot_out) == 3:
                rot_mat, aux_2d, aux_3d = rot_out
                return pos, rot_mat, aux_2d, aux_3d
            # Pre-v32 legacy: 2-tuple (rot, aux_2d)
            rot_mat, aux_2d = rot_out
            return pos, rot_mat, aux_2d
        return pos, rot_out


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

# Per-joint noise scales for structured augmentation (MediaPipe order).
# Fingertips and thumb get more noise (detectors are less reliable there).
_JOINT_NOISE_SCALES = torch.ones(21)
_JOINT_NOISE_SCALES[1:5]  = 1.5   # thumb (CMC→tip): higher noise
_JOINT_NOISE_SCALES[4]    = 2.0   # thumb tip: highest
_JOINT_NOISE_SCALES[8]    = 1.5   # index tip
_JOINT_NOISE_SCALES[12]   = 1.5   # middle tip
_JOINT_NOISE_SCALES[16]   = 1.5   # ring tip
_JOINT_NOISE_SCALES[17:21] = 1.3  # pinky chain: slightly higher
_JOINT_NOISE_SCALES[20]   = 1.8   # pinky tip


def _landmark_noise_augment(lm):
    """Structured noise augmentation simulating realistic 2D detector errors.

    Applied to the 42-dim normalized landmark vector (21 joints × 2 coords).
    Designed to bridge the gap between clean GT landmarks and noisy MediaPipe.

    Noise types (randomly combined):
      1. Per-joint Gaussian jitter with anatomical weighting
      2. Random joint dropout (zero out 1-3 joints)
      3. Small global translation shift
      4. Small global scale perturbation
    """
    lm_2d = lm.reshape(21, 2)

    # 1. Per-joint jitter (weighted by joint type)
    #    Std ~0.04-0.08 in normalized coords (GT-vs-MP diff is ~0.05-0.10)
    noise_std = 0.05
    scales = _JOINT_NOISE_SCALES.unsqueeze(1)  # (21, 1)
    jitter = torch.randn(21, 2) * noise_std * scales
    lm_2d = lm_2d + jitter

    # 2. Random joint dropout (10% chance, drop 1-3 joints → replace with neighbor)
    if torch.rand(1).item() < 0.10:
        n_drop = torch.randint(1, 4, (1,)).item()
        drop_idx = torch.randperm(20)[:n_drop] + 1  # never drop wrist
        for di in drop_idx:
            # Replace with nearest parent joint (rough approximation)
            parent = max(0, di.item() - 1)
            lm_2d[di] = lm_2d[parent] + torch.randn(2) * 0.02

    # 3. Global translation shift (small)
    if torch.rand(1).item() < 0.3:
        shift = torch.randn(2) * 0.03
        lm_2d = lm_2d + shift
        lm_2d = lm_2d - lm_2d[0:1]  # re-center on wrist

    # 4. Global scale perturbation
    if torch.rand(1).item() < 0.3:
        s = 1.0 + (torch.rand(1).item() - 0.5) * 0.1  # ±5%
        lm_2d = lm_2d * s

    return lm_2d.reshape(42)


class HybridDataset(Dataset):
    """
    Returns landmarks, 3D joints, rotations, and optionally RGB images
    (or pre-extracted CNN features when use_preextracted=True).
    """

    def __init__(self, indices, lm_all, j3d_all, rot_all,
                 has_rot_all, has_image_all, img_file_idx_all,
                 img_dir, augment=False, img_transform=None,
                 img_dropout=0.0, preextracted_features=None,
                 hamer_rot_all=None, orig_rot_all=None,
                 interhand_img_dir=None, ds_id_all=None,
                 rot_weight_all=None,
                 mp_lm_all=None, mp_valid_all=None,
                 landmark_source='gt', mix_mediapipe_prob=0.5,
                 landmark_noise_aug=False,
                 hamer_pos_all=None, has_hamer_pos_all=None,
                 aihub_img_dir=None):
        self.indices = indices
        self.lm_all = lm_all
        self.j3d_all = j3d_all
        self.rot_all = rot_all
        self.has_rot_all = has_rot_all
        self.has_image_all = has_image_all
        self.img_file_idx_all = img_file_idx_all
        self.img_dir = img_dir
        self.interhand_img_dir = interhand_img_dir or IH_IMG_DIR
        self.aihub_img_dir = aihub_img_dir
        self.augment = augment
        self.img_transform = img_transform
        self.img_dropout = img_dropout
        self.preextracted_features = preextracted_features  # (N_total, 512) or None
        self.hamer_rot_all = hamer_rot_all  # (N_total, 16, 3, 3) or None
        self.orig_rot_all = orig_rot_all  # original GT for validation metric (N_total, 16, 3, 3) or None
        self.ds_id_all = ds_id_all  # 0=FreiHAND, 1=HO3D, 2=DexYCB, 3=InterHand
        self.rot_weight_all = rot_weight_all  # per-sample rotation loss weight
        # Landmark robustness
        self.mp_lm_all = mp_lm_all          # (N_total, 42) MediaPipe landmarks or None
        self.mp_valid_all = mp_valid_all      # (N_total,) bool mask or None
        self.landmark_source = landmark_source
        self.mix_mediapipe_prob = mix_mediapipe_prob
        self.landmark_noise_aug = landmark_noise_aug
        self.hamer_pos_all = hamer_pos_all  # (N_total, 21, 3) HaMeR-predicted joints (mm wrist-rel) or None
        self.has_hamer_pos_all = has_hamer_pos_all  # (N_total,) float mask

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        gi = self.indices[idx]

        # ── Landmark source selection ──
        use_mp = False
        if self.mp_lm_all is not None and self.augment:
            is_frei = (self.ds_id_all is not None and self.ds_id_all[gi] == 0)
            mp_valid = (self.mp_valid_all is not None and self.mp_valid_all[gi])
            if is_frei and mp_valid:
                if self.landmark_source == 'mediapipe':
                    use_mp = True
                elif self.landmark_source == 'mixed':
                    use_mp = (torch.rand(1).item() < self.mix_mediapipe_prob)

        if use_mp:
            lm = torch.from_numpy(self.mp_lm_all[gi].copy()).float()
        else:
            lm = torch.from_numpy(self.lm_all[gi].copy()).float()

        if self.augment:
            # Structured noise augmentation (simulates detector errors)
            if self.landmark_noise_aug and torch.rand(1).item() < 0.5:
                lm = _landmark_noise_augment(lm)
            # Standard mild augmentation (always applied during training)
            scale = 1.0 + AUGMENT_JITTER * (2 * torch.rand(1) - 1)
            lm = lm * scale + torch.randn_like(lm) * AUGMENT_NOISE
            lm = torch.clamp(lm, -5.0, 5.0)

        j3d = torch.from_numpy(self.j3d_all[gi].copy()).float()
        rot = torch.from_numpy(self.rot_all[gi].copy()).float()
        has_rot = torch.tensor(bool(self.has_rot_all[gi]))
        has_image = torch.tensor(bool(self.has_image_all[gi]))

        # HaMeR pseudo-label (zero if not available for this sample)
        if self.hamer_rot_all is not None:
            hamer_rot = torch.from_numpy(self.hamer_rot_all[gi].copy()).float()
        else:
            hamer_rot = torch.zeros(16, 3, 3)

        # Pre-extracted features mode: return 512-dim vector instead of image
        if self.preextracted_features is not None:
            if has_image.item():
                if self.augment and self.img_dropout > 0 and torch.rand(1).item() < self.img_dropout:
                    feat = torch.zeros(512)
                    has_image = torch.tensor(False)
                else:
                    feat = torch.from_numpy(self.preextracted_features[gi].copy()).float()
            else:
                feat = torch.zeros(512)
            return lm, j3d.reshape(-1), rot, has_rot, feat, has_image, hamer_rot

        # Live image mode: load JPEG
        if has_image.item():
            # Training-time image dropout for robustness
            if self.augment and self.img_dropout > 0 and torch.rand(1).item() < self.img_dropout:
                img = torch.zeros(3, 224, 224)
                has_image = torch.tensor(False)
            else:
                file_idx = self.img_file_idx_all[gi]
                if file_idx >= AIHUB_IMG_OFFSET:
                    ai_idx = file_idx - AIHUB_IMG_OFFSET
                    img_path = os.path.join(self.aihub_img_dir, f'{ai_idx:06d}.jpg')
                elif file_idx >= IH_IMG_OFFSET:
                    ih_idx = file_idx - IH_IMG_OFFSET
                    img_path = os.path.join(self.interhand_img_dir, f'{ih_idx:06d}.jpg')
                else:
                    img_path = os.path.join(self.img_dir, f'{file_idx:08d}.jpg')
                pil_img = Image.open(img_path).convert('RGB')
                if self.img_transform is not None:
                    img = self.img_transform(pil_img)
                else:
                    img = T.ToTensor()(pil_img)
        else:
            img = torch.zeros(3, 224, 224)

        # Original GT for validation (if targets were replaced, this differs from rot)
        if self.orig_rot_all is not None:
            orig_rot = torch.from_numpy(self.orig_rot_all[gi].copy()).float()
        else:
            orig_rot = rot

        ds_id = torch.tensor(self.ds_id_all[gi] if self.ds_id_all is not None else 0)
        rot_w = torch.tensor(self.rot_weight_all[gi] if self.rot_weight_all is not None else 1.0)
        # v35: HaMeR position teacher (zeros + mask=0 when not available)
        if self.hamer_pos_all is not None:
            hamer_pos = torch.from_numpy(self.hamer_pos_all[gi].copy()).float()
            has_hamer_pos = torch.tensor(self.has_hamer_pos_all[gi], dtype=torch.float32)
        else:
            hamer_pos = torch.zeros(21, 3)
            has_hamer_pos = torch.tensor(0.0)
        return (lm, j3d.reshape(-1), rot, has_rot, img, has_image,
                hamer_rot, orig_rot, ds_id, rot_w, hamer_pos, has_hamer_pos)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs',           type=int,   default=3000)
    parser.add_argument('--batch-size',       type=int,   default=256)
    parser.add_argument('--tag',              type=str,   default='hybrid_v1')
    parser.add_argument('--gcn-hidden',       type=int,   default=GCN_HIDDEN)
    parser.add_argument('--img-proj-dim',     type=int,   default=128)
    parser.add_argument('--pretrained-gcn',   type=str,   default='')
    parser.add_argument('--use-augmented',    action='store_true', default=True)
    parser.add_argument('--img-dropout',      type=float, default=0.2)
    parser.add_argument('--freeze-cnn-epochs',type=int,   default=100)
    parser.add_argument('--lambda-rot',       type=float, default=LAMBDA_ROT)
    parser.add_argument('--lambda-z',         type=float, default=LAMBDA_Z)
    parser.add_argument('--lambda-tip',       type=float, default=LAMBDA_TIP)
    parser.add_argument('--lambda-pip',       type=float, default=LAMBDA_PIP)
    parser.add_argument('--lambda-couple',    type=float, default=LAMBDA_COUPLE)
    parser.add_argument('--lambda-fk',        type=float, default=LAMBDA_FK)
    parser.add_argument('--lambda-bmc',       type=float, default=LAMBDA_BMC)
    parser.add_argument('--lambda-laplacian', type=float, default=0.0,
                        help='M10b+: weight on mesh Laplacian smoothness loss. '
                             'Penalises Laplacian difference between predicted and GT mesh. '
                             'HandFI (2024) proven to improve mesh quality. Recommended: 0.05.')
    parser.add_argument('--lambda-vertex',    type=float, default=0.0,
                        help='Vertex loss weight: FK+LBS pred mesh vs GT mesh (0=disabled). '
                             'Requires Korean MANO template. Recommended: 0.05')
    parser.add_argument('--use-weighted-rot',  action='store_true',
                        help='Use per-joint weighted geodesic loss (upweight MCP/PIP)')
    parser.add_argument('--rot-tip-weighted',  action='store_true',
                        help='M9+: use tip-focused weights instead of MCP-focused. '
                             'Boosts DIP/tip rotation supervision (now the weakest joints).')
    parser.add_argument('--rot-all-high', action='store_true',
                        help='M10+: ALL joints high weight (no MCP demotion). '
                             'Fixes M9 mistake where MCPs degraded by 1.17° on average. '
                             'Total supervision doubles vs M8 default.')
    parser.add_argument('--rot-thumb-heavy', action='store_true',
                        help='ThumbFix: boost thumb-chain weights (CMC 5x, MCP 4x, IP 3x) '
                             'to fix systematic thumb CMC under-abduction (M8 predicts '
                             '39° vs GT 44°). Use with --init-from for continued training.')
    parser.add_argument('--curl-power',       type=float, default=1.5)
    parser.add_argument('--lr-gcn',           type=float, default=1e-3)
    parser.add_argument('--lr-cnn',           type=float, default=5e-5)
    parser.add_argument('--lr-fusion',        type=float, default=1e-3)
    parser.add_argument('--use-preextracted', action='store_true',
                        help='Use pre-extracted ResNet-18 features (fast Phase 1)')
    parser.add_argument('--cnn-backbone',     type=str,   default='resnet50',
                        choices=['resnet18', 'resnet50', 'dinov2_s', 'dinov2_b'],
                        help='Backbone: resnet18/50, dinov2_s (ViT-S/14, 384-dim), or dinov2_b (ViT-B/14, 768-dim)')
    parser.add_argument('--dino-unfreeze-blocks', type=int, default=0,
                        help='DINOv2 only: number of last ViT blocks to unfreeze in Phase 2 (0=fully frozen)')
    parser.add_argument('--resume',           action='store_true')
    parser.add_argument('--init-from',        type=str, default='',
                        help='Load full model weights from this checkpoint (fresh optimizer/epoch)')
    # 3-phase schedule: Phase 1 (rot_head only) → Phase 2 (all, cosine) → Phase 3 (low LR polish)
    parser.add_argument('--phase2-epoch',     type=int,   default=0,
                        help='Epoch to start Phase 2 (unfreeze GCN+CNN). 0=disabled (use freeze-cnn-epochs)')
    parser.add_argument('--phase3-epoch',     type=int,   default=0,
                        help='Epoch to start Phase 3 (drop LR 10×, cosine to zero). 0=disabled')
    parser.add_argument('--lr-gcn-p2',        type=float, default=0, help='GCN LR for Phase 2 (0=use lr-gcn)')
    parser.add_argument('--lr-cnn-p2',        type=float, default=0, help='CNN LR for Phase 2 (0=use lr-cnn)')
    parser.add_argument('--lr-fusion-p2',     type=float, default=0, help='Fusion LR for Phase 2 (0=use lr-fusion)')
    parser.add_argument('--skip-pos-loss',    action='store_true',
                        help='Skip position training losses (dead compute when GCN+pos_head frozen). '
                             'Pos predictions still computed for FK/validation, but L_pos/L_blen/L_bdir/'
                             'L_z/L_tip/L_pip/L_couple excluded from training loss.')
    parser.add_argument('--detach-gcn-for-rot', action='store_true', default=True,
                        help='Detach GCN features before rot_head (old behavior). '
                             'Use --no-detach-gcn-for-rot to let rotation gradients flow into GCN.')
    parser.add_argument('--no-detach-gcn-for-rot', dest='detach_gcn_for_rot', action='store_false',
                        help='Allow rotation loss gradients to flow through GCN backbone.')
    parser.add_argument('--pos-grad-leak', type=float, default=0.0,
                        help='Stop-gradient leak for position branch (0=full detach from GCN, '
                             '1=full gradient). Position gradients to GCN are scaled by this factor. '
                             'Only used when --no-detach-gcn-for-rot is set.')
    # HaMeR distillation
    parser.add_argument('--hamer-pseudo',     type=str,   default='',
                        help='Path to HaMeR pseudo-rotations .npy (N_frei, 16, 3, 3)')
    parser.add_argument('--hamer-pseudo-aihub', type=str, default='',
                        help='M10f: path to .npy of rotation pseudo-labels for AIHub samples '
                             '(N_aihub, 16, 3, 3). Mirrors --hamer-joints-aihub but for rotations. '
                             'Use this to train against ensemble or HaMeR-FT-Korean rotation targets.')
    parser.add_argument('--lambda-distill',   type=float, default=0.0,
                        help='Final weight for HaMeR distillation loss (geodesic on joints 1-15)')
    parser.add_argument('--distill-schedule', type=str,   default='',
                        help='Distillation warmup: "epoch1:w1,epoch2:w2,..." e.g. "0:0.2,20:0.5,80:1.0"')
    # Option C: replace GT rotation targets with blended HaMeR targets
    parser.add_argument('--rot-targets',      type=str,   default='',
                        help='Path to replacement rotation targets .npy (N_frei, 16, 3, 3). '
                             'Replaces GT rotations for training. Used for HaMeR-filtered targets.')
    # InterHand rotation weight (for ablation: 0=disable IH rot, 0.25=quarter, 1.0=full)
    parser.add_argument('--ih-rot-weight',    type=float, default=1.0,
                        help='Weight multiplier for InterHand rotation loss (0 to disable)')
    # Mask low-axis-alignment joints from InterHand rotation loss
    # These joints have cos(mean_axis) < 0.5 vs FreiHAND: Middle_PIP(4), Pinky_MCP(6),
    # Pinky_DIP(8), Ring_MCP(9), Ring_DIP(11) — 0-indexed in MANO joints 1-15
    parser.add_argument('--ih-mask-low-axis-joints', action='store_true',
                        help='Mask 5 low-axis-alignment joints from InterHand rotation loss')
    parser.add_argument('--ih-aligned-rot', action='store_true',
                        help='Use axis-aligned InterHand rotations (all 15 joints usable)')
    parser.add_argument('--aihub-data-dir', type=str, default='',
                        help='AIHub 71647 train bundle dir (landmarks2d.npy, joints3d_mm.npy, rgb/). '
                             'Rotation supervision is enabled when bundle contains rotations.npy '
                             '(convention verified 2026-05-31: standard MANO axis-angle, 1.07mm Procrustes FK). '
                             'Disable via --aihub-no-rot. All AIHub samples go to TRAIN.')
    parser.add_argument('--aihub-no-rot', action='store_true',
                        help='Ignore AIHub rotations.npy even if present (force position-only supervision).')
    parser.add_argument('--aihub-rot-weight', type=float, default=1.0,
                        help='Per-sample rotation-loss weight for AIHub samples '
                             '(stored in rot_weight tensor; multiplies the standard --lambda-rot). '
                             'Set <1 to be conservative if AIHub rotations differ from FreiHAND ones.')
    parser.add_argument('--no-interhand', action='store_true',
                        help='Skip InterHand 2.6M loading entirely. Use when its noisy MANO rotations '
                             '(see PLANNER ch10c / project_interhand_fix_v28) hurt the target task. '
                             'Bumps AIHub train mix from ~7%% to ~14%%.')
    parser.add_argument('--pos-rgb-residual', action='store_true',
                        help='v44: add a learnable RGB->position residual. '
                             'pos = pos_head(gcn) + scale*pos_head_rgb(dino_global). '
                             'Tests whether RGB has useful position info.')
    parser.add_argument('--pos-rgb-scale-init', type=float, default=0.0,
                        help='[DEPRECATED in v44c arch; kept for backward compat] '
                             'Initial scale value for legacy linear pos_rgb_residual.')
    parser.add_argument('--lambda-pos-rgb-aux', type=float, default=0.0,
                        help='v46: weight on the RGB-position residual-learning auxiliary loss. '
                             'aux_loss = L1(pos_rgb, gt_pos - pos_main.detach()). '
                             'Forces the RGB branch to learn position info (per He et al. 2016 '
                             'residual learning / Tang et al. 2020 auxiliary supervision). '
                             'Only fires when --pos-rgb-residual is on. Recommended: 0.3-1.0.')
    parser.add_argument('--init-cnn-from-pretrain', type=str, default='',
                        help='M3: path to Stage 1 pretrain checkpoint. Loads ONLY the cnn.* keys '
                             '(DINOv2 backbone weights) into the main model. Replaces v40s '
                             'DINOv2 init with the hand-position-tuned ones from Stage 1.')
    parser.add_argument('--pos-pretrained-mlp-path', type=str, default='',
                        help='M3: path to Stage 1 pretrain checkpoint. Builds a pretrained_pos_mlp '
                             'module (same arch as Stage 1s head) and loads the head.* weights '
                             'into it. Adds: pos += alpha * pretrained_mlp(dino_global).')
    parser.add_argument('--pos-pretrained-alpha', type=float, default=0.1,
                        help='M3: initial blend weight for the pretrained MLP contribution. '
                             'Learnable. Init != 0 avoids the v44 chicken-and-egg.')
    parser.add_argument('--rot-confidence-weights', type=str, default='',
                        help='Path to hamer_quality_masks.npz. When set, per-sample '
                             'rotation loss is weighted by 1/err^power (downweighting '
                             'samples where HaMeR disagrees with FreiHAND labels). '
                             'FreiHAND samples only.')
    parser.add_argument('--rot-confidence-power', type=float, default=4.0,
                        help='Exponent for confidence weighting. Higher = more contrast '
                             'between confident vs noisy samples. Default 4.0 gives '
                             '~5x weight spread, clamped to [0.2, 5.0].')
    parser.add_argument('--wrist-rot-weight',  type=float, default=0.0,
                        help='Weight for wrist rotation loss (0=skip wrist, 0.25-0.5=light supervision)')
    # v19 improvements: Frobenius loss, residual rotation, IEF, focal weighting
    parser.add_argument('--rot-loss-type',    type=str,   default='geodesic',
                        choices=['geodesic', 'frobenius', 'combined'],
                        help='Rotation loss type: geodesic (default), frobenius (smoother), '
                             'combined (0.5*geodesic + 0.5*frobenius)')
    parser.add_argument('--ief-iters',        type=int,   default=1,
                        help='Iterative Error Feedback iterations (1=single pass, 3=recommended)')
    parser.add_argument('--residual-rot',     action='store_true',
                        help='Predict residual rotation from MANO mean pose instead of absolute')
    parser.add_argument('--focal-rot',        action='store_true',
                        help='Use focal per-joint weighting (upweight hard joints dynamically)')
    parser.add_argument('--focal-gamma',      type=float, default=0.5,
                        help='Focal weighting strength (0=uniform, 1=fully inverse, default=0.5)')
    # ── Landmark robustness training ──
    parser.add_argument('--landmark-source',  type=str, default='gt',
                        choices=['gt', 'mediapipe', 'mixed'],
                        help='2D landmark source: gt, mediapipe, or mixed (default: gt)')
    parser.add_argument('--mediapipe-landmarks', type=str,
                        default=os.path.join(DATA_DIR, 'freihand_mediapipe_landmarks.npy'),
                        help='Path to MediaPipe-detected landmarks (130240, 42)')
    parser.add_argument('--mediapipe-valid-mask', type=str,
                        default=os.path.join(DATA_DIR, 'freihand_mediapipe_valid.npy'),
                        help='Path to MediaPipe valid detection mask (130240,)')
    parser.add_argument('--mix-mediapipe-prob', type=float, default=0.5,
                        help='Probability of using MediaPipe landmarks in mixed mode')
    parser.add_argument('--landmark-noise-aug', action='store_true',
                        help='Add structured noise augmentation simulating detector errors')
    parser.add_argument('--warmup-steps', type=int, default=0,
                        help='Linear LR warmup steps at start of each phase (0=off)')
    parser.add_argument('--wd-fusion', type=float, default=1e-4,
                        help='Weight decay for fusion/rot_head params (default: 1e-4). '
                             'Set to 0 to prevent cross-attention weight decay death.')
    parser.add_argument('--wd-cnn', type=float, default=1e-4,
                        help='Weight decay for CNN/DINO params (default: 1e-4). '
                             'Set to 0 when unfreezing DINO blocks to prevent weight collapse.')
    parser.add_argument('--clip-gcn', type=float, default=0,
                        help='Per-group gradient clipping for GCN params (0=off). '
                             'Prevents GCN gradient spikes from destabilizing training.')
    parser.add_argument('--safety-rot-margin', type=float, default=5.0,
                        help='Safety stop margin for rotation error (degrees). '
                             'Stop if rot > best + margin after phase2+5 epochs.')
    parser.add_argument('--reinit-cross-attn', action='store_true',
                        help='Re-initialize cross-attention projections (q/k/v/out_proj) '
                             'after loading checkpoint. Use when source checkpoint has '
                             'dead (zero) cross-attention weights.')
    # DINOv2 fix: gated fusion + auxiliary 2D keypoint loss
    parser.add_argument('--gate-fusion', action='store_true',
                        help='Learnable per-joint gate on image features. Allows model to '
                             'shut off image when it hurts rotation prediction.')
    parser.add_argument('--lambda-aux-2d', type=float, default=0.0,
                        help='Weight for auxiliary 2D keypoint loss on cross-attention output. '
                             'Forces image encoder to learn hand structure. 0=disabled, 0.5=recommended.')
    parser.add_argument('--lambda-aux-3d', type=float, default=0.0,
                        help='v32: weight for auxiliary 3D joint position loss on cross-attention '
                             'output. Forces image encoder to learn depth/foreshortening. Should '
                             'help rotation via richer DINO features even though pos_head is unchanged. '
                             '0=disabled, 0.3=recommended starting point.')
    parser.add_argument('--lambda-hm25d', type=float, default=0.0,
                        help='v33: weight for 2.5D heatmap loss (Iqbal et al. ECCV\'18 inspired). '
                             'Predicts per-joint heatmap + relative depth from image features. '
                             'Soft-argmax gives continuous (u,v); depth is regressed scalar. '
                             'Loss = L1((u,v), gt_norm_2d) + λ_d * L1(depth, gt_depth). '
                             '0=disabled, 0.5=recommended starting point.')
    parser.add_argument('--hm25d-depth-weight', type=float, default=0.5,
                        help='Within hm25d loss, weight of depth term relative to (u,v) term.')
    parser.add_argument('--lambda-collision', type=float, default=0.0,
                        help='v34: weight for self-collision penalty (prevents finger bones '
                             'from passing through each other or the palm). Capsule-based, '
                             'segment-to-segment distance, hinge-squared. 0=disabled.')
    parser.add_argument('--collision-radius', type=float, default=3.0,
                        help='Bone radius in mm for self-collision capsule check. Default 3mm. '
                             'Calibrated: rest-pose min inter-bone distance is 8.18mm (P-R fingers), '
                             'so radius=3 + margin=1 → threshold=7mm avoids false positives at rest.')
    parser.add_argument('--collision-margin', type=float, default=1.0,
                        help='Extra mm before collision hinge fires (allows light brushing). '
                             'Default 1mm. Threshold = 2*radius + margin.')
    parser.add_argument('--hamer-joints-path', type=str, default='',
                        help='v35: path to .npy of HaMeR-predicted 3D joints '
                             '(N_frei, 21, 3) mm wrist-relative. When set, adds '
                             'position distillation loss against HaMeR predictions.')
    parser.add_argument('--hamer-joints-aihub', type=str, default='',
                        help='M10d: path to .npy of HaMeR-FT-Korean predicted 3D joints '
                             'on AIHub (N_aihub, 21, 3) mm wrist-relative. Independent '
                             'of --hamer-joints-path; both can be combined.')
    parser.add_argument('--mano-template', type=str,
                        default='models/korean_mano_template.npz',
                        help='Ablation: path to MANO template .npz used by vertex+laplacian '
                             'losses. Default: Korean. Pass standard_mano_template.npz to '
                             'ablate Korean template contribution.')
    parser.add_argument('--lambda-reproj-2d', type=float, default=0.0,
                        help='v41: weight on 2D reprojection consistency loss. '
                             'Normalizes pos_pred xy and lm_b by middle-MCP scale, '
                             'then L1. Forces 3D predictions to remain consistent '
                             'with the 2D landmarks the model was given. '
                             '0=disabled. Recommended 0.5-1.0.')
    parser.add_argument('--lambda-pos-distill', type=float, default=0.0,
                        help='v35: weight on position distillation loss '
                             '(L1 between pos_pred and HaMeR teacher predictions). '
                             '0=disabled. Recommended 0.5-1.0 since HaMeR is verified '
                             '~2x more accurate than v22 on FreiHAND.')
    parser.add_argument('--pos-distill-pa-align', action='store_true', default=True,
                        help='v36+: apply per-sample Procrustes alignment to HaMeR '
                             'predictions before L1 distillation. Removes the '
                             'systematic frame offset between our model and HaMeR '
                             '(measured raw MPJPE 7.0mm vs PA-MPJPE 3.5mm), letting '
                             'the model learn HaMeR\'s relative joint structure '
                             'instead of fighting the offset.')
    parser.add_argument('--lambda-aux-3d-bone', type=float, default=10.0,
                        help='Within aux_3d loss, weight of bone-direction cosine term relative '
                             'to per-joint L1. Default 10x compensates for unit scale (cosine ~0.01 '
                             'vs L1 ~30mm). Set to 0 to disable bone-direction loss.')
    args = parser.parse_args()

    # M9+: swap rotation weight table at runtime if --rot-tip-weighted set
    # M10+: --rot-all-high overrides with all-high weights (no MCP demotion)
    # ThumbFix: --rot-thumb-heavy boosts thumb CMC weight to fix under-abduction
    global _active_joint_rot_weights
    if getattr(args, 'rot_thumb_heavy', False):
        _active_joint_rot_weights = JOINT_ROT_WEIGHTS_THUMB_HEAVY
        print(f'  Rotation weights: THUMB-HEAVY (CMC 5x, MCP 4x, IP 3x)')
    elif args.rot_all_high:
        _active_joint_rot_weights = JOINT_ROT_WEIGHTS_ALL_HIGH
        print(f'  Rotation weights: ALL-HIGH (MCP 2.5x, PIP 2.0x, DIP 2.5x, thumb tip 3.0x)')
    elif args.rot_tip_weighted:
        _active_joint_rot_weights = JOINT_ROT_WEIGHTS_TIP
        print(f'  Rotation weights: TIP-FOCUSED (DIPs boosted, MCPs demoted)')

    model_path     = os.path.join(MODELS_DIR, f'semgcn_{args.tag}.pth')
    model_path_rot = os.path.join(MODELS_DIR, f'semgcn_{args.tag}_best_rot.pth')
    chart_path     = os.path.join(OUTPUTS_DIR, 'plots', f'semgcn_{args.tag}_training.png')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}  tag={args.tag}')
    print(f'  cnn_backbone={args.cnn_backbone}  lambda_rot={args.lambda_rot}  freeze_cnn_epochs={args.freeze_cnn_epochs}  ih_rot_weight={args.ih_rot_weight}')
    if args.skip_pos_loss:
        print(f'  ** skip_pos_loss=True: position training losses DISABLED (rotation-only training) **')
    print(f'  lr_gcn={args.lr_gcn}  lr_cnn={args.lr_cnn}  lr_fusion={args.lr_fusion}')
    print(f'  img_dropout={args.img_dropout}  img_proj_dim={args.img_proj_dim}')
    if args.ief_iters > 1 or args.residual_rot or args.rot_loss_type != 'geodesic' or args.focal_rot:
        print(f'  v19: rot_loss={args.rot_loss_type}  ief_iters={args.ief_iters}  '
              f'residual_rot={args.residual_rot}  focal_rot={args.focal_rot}  '
              f'focal_gamma={args.focal_gamma}')
    if args.lambda_fk > 0 or args.lambda_bmc > 0 or args.lambda_vertex > 0:
        print(f'  lambda_fk={args.lambda_fk}  lambda_bmc={args.lambda_bmc}  '
              f'lambda_vertex={args.lambda_vertex}  weighted_rot={args.use_weighted_rot}')
    if args.landmark_source != 'gt' or args.landmark_noise_aug:
        print(f'  v21 robustness: landmark_source={args.landmark_source}  '
              f'mix_prob={args.mix_mediapipe_prob}  noise_aug={args.landmark_noise_aug}')
    if args.wd_fusion != 1e-4:
        print(f'  wd_fusion={args.wd_fusion} (cross-attn weight decay override)')
    if args.wd_cnn != 1e-4:
        print(f'  wd_cnn={args.wd_cnn} (CNN/DINO weight decay override)')
    if args.clip_gcn > 0:
        print(f'  clip_gcn={args.clip_gcn} (per-group GCN gradient clipping)')
    if args.safety_rot_margin != 1.0:
        print(f'  safety_rot_margin={args.safety_rot_margin}°')
    if args.gate_fusion or args.lambda_aux_2d > 0:
        print(f'  v27 DINO fix: gate_fusion={args.gate_fusion}  lambda_aux_2d={args.lambda_aux_2d}')
    # Parse distillation schedule
    distill_schedule = []
    if args.distill_schedule:
        for entry in args.distill_schedule.split(','):
            ep_str, w_str = entry.split(':')
            distill_schedule.append((int(ep_str), float(w_str)))
        distill_schedule.sort(key=lambda x: x[0])
        print(f'  distill_schedule={distill_schedule}')
    elif args.lambda_distill > 0:
        distill_schedule = [(0, args.lambda_distill)]

    def get_distill_weight(epoch):
        """Get distillation weight for current epoch from schedule."""
        if not distill_schedule:
            return 0.0
        w = distill_schedule[0][1]
        for ep, wt in distill_schedule:
            if epoch >= ep:
                w = wt
            else:
                break
        return w

    if distill_schedule:
        print(f'  lambda_distill schedule: {distill_schedule}  hamer_pseudo={args.hamer_pseudo}')

    # ── Load MANO rest joints (for FK-consistency and vertex loss) ─────
    mano_rest_joints = None
    mano_template_verts = None
    mano_blend_weights = None
    need_rest_joints = args.lambda_fk > 0 or args.lambda_vertex > 0
    if need_rest_joints:
        jreg_path = os.path.join(PROJECT_ROOT, 'models', 'k_mano_joint_regressor.json')
        with open(jreg_path) as f:
            jreg = json.load(f)
        # MANO joint order names
        mano_joint_names = [
            'wrist', 'index1', 'index2', 'index3',
            'middle1', 'middle2', 'middle3',
            'pinky1', 'pinky2', 'pinky3',
            'ring1', 'ring2', 'ring3',
            'thumb1', 'thumb2', 'thumb3',
        ]
        rest_j = np.zeros((16, 3), dtype=np.float32)
        for i, name in enumerate(mano_joint_names):
            rest_j[i] = jreg[name]['position_mm']
        mano_rest_joints = torch.from_numpy(rest_j).to(device)
        print(f'  FK rest joints loaded: {mano_rest_joints.shape}')

    # ── Load MANO template (Korean by default, switchable via --mano-template) ──
    if args.lambda_vertex > 0:
        tmpl_path = args.mano_template
        if not os.path.isabs(tmpl_path):
            tmpl_path = os.path.join(PROJECT_ROOT, tmpl_path)
        tmpl = np.load(tmpl_path)
        mano_template_verts = torch.from_numpy(
            tmpl['v_template'].astype(np.float32)).to(device)  # (778, 3) meters
        mano_blend_weights = torch.from_numpy(
            tmpl['weights'].astype(np.float32)).to(device)     # (778, 16)
        print(f'  MANO template loaded from {os.path.basename(tmpl_path)}: '
              f'{mano_template_verts.shape[0]} verts, '
              f'{mano_blend_weights.shape[1]} joints')
        # Use rest joints from template (in meters) — must match FK convention
        # The template stores J in meters, rest_j above is in mm from joint regressor
        # Use template J for vertex loss to ensure consistency with template verts
        tmpl_rest_j = torch.from_numpy(
            tmpl['J'].astype(np.float32)).to(device)  # (16, 3) meters
        print(f'  Vertex loss: lambda={args.lambda_vertex}, '
              f'template rest joints from npz (meters)')

        # M10b+: precompute Laplacian operator if --lambda-laplacian > 0
        mano_laplacian_op = None
        if args.lambda_laplacian > 0:
            faces = tmpl['faces']
            mano_laplacian_op = build_mesh_laplacian(
                faces, mano_template_verts.shape[0]).to(device)
            print(f'  Laplacian smoothness loss enabled: lambda={args.lambda_laplacian}')

    # ── Load data ─────────────────────────────────────────────────────
    print('\nLoading FreiHAND ...')
    lm_frei = np.load(FREIHAND_LM_NPY).astype(np.float32)
    with open(FREIHAND_XYZ_JSON) as f:
        xyz = json.load(f)
    j3d_frei = np.array(xyz, dtype=np.float32) * 1000.0
    j3d_frei -= j3d_frei[:, 0:1]

    gt_pose = np.load(FREIHAND_POSE_NPY).astype(np.float32).reshape(-1, 16, 3)
    # Bug fix 2026-05-31: pose_params.npy stores PCA RESIDUALS (no hands_mean).
    # Verified via FK test: raw axis-angle gives 12.46mm Procrustes error vs FH GT joints;
    # adding hands_mean to finger joints (1..15) drops it to 2.86mm. Until this fix, all
    # FH rotation supervision was off by ~33° per joint (the hands_mean magnitude), which
    # mis-aligned rot_head, fk_loss, vertex_loss targets, and conflicted with both HaMeR-
    # distill and AIHub rotation supervision. See [[freihand-rotation-bug-2026-05-31]].
    _mano_pkl_path = os.path.join(MODELS_DIR, 'MANO_RIGHT.pkl')
    with open(_mano_pkl_path, 'rb') as _f:
        _mano = pickle.load(_f, encoding='latin1')
    _hands_mean_fh = np.array(_mano['hands_mean']).reshape(15, 3).astype(np.float32)
    gt_pose[:, 1:] += _hands_mean_fh[None]  # wrist (idx 0) is global, no hands_mean
    gt_aa_t = torch.from_numpy(gt_pose)
    gt_rot_frei = axis_angle_to_matrix(gt_aa_t).numpy()

    # Augmented FreiHAND: tile GT 4× to match 130K images
    if args.use_augmented:
        n_copies = N_FREI_AUG_COPIES
        lm_frei_full = np.tile(lm_frei, (n_copies, 1))
        j3d_frei_full = np.tile(j3d_frei, (n_copies, 1, 1))
        rot_frei_full = np.tile(gt_rot_frei, (n_copies, 1, 1, 1))
        N_frei = len(lm_frei_full)
        # Image file indices: 0..130239 (directly the filename)
        img_idx_frei = np.arange(N_frei, dtype=np.int64)
        print(f'  FreiHAND: {N_frei} samples ({n_copies}× augmented, images + rotations)')
    else:
        lm_frei_full = lm_frei
        j3d_frei_full = j3d_frei
        rot_frei_full = gt_rot_frei
        N_frei = len(lm_frei_full)
        img_idx_frei = np.arange(N_frei, dtype=np.int64)
        print(f'  FreiHAND: {N_frei} samples (originals only, images + rotations)')

    # ── MediaPipe landmarks for robustness training ──
    mp_lm_frei = None
    mp_valid_frei = None
    if args.landmark_source in ('mediapipe', 'mixed'):
        if os.path.exists(args.mediapipe_landmarks) and os.path.exists(args.mediapipe_valid_mask):
            mp_lm_raw = np.load(args.mediapipe_landmarks).astype(np.float32)
            mp_valid_raw = np.load(args.mediapipe_valid_mask).astype(bool)
            # Handle size: MediaPipe file is (130240,42), may need slicing for non-augmented
            if len(mp_lm_raw) >= N_frei:
                mp_lm_frei = mp_lm_raw[:N_frei]
                mp_valid_frei = mp_valid_raw[:N_frei]
            else:
                # Tile to match augmented size
                n_tile = N_frei // len(mp_lm_raw)
                mp_lm_frei = np.tile(mp_lm_raw, (n_tile, 1))[:N_frei]
                mp_valid_frei = np.tile(mp_valid_raw, n_tile)[:N_frei]
            n_valid = mp_valid_frei.sum()
            print(f'  MediaPipe landmarks loaded: {mp_lm_frei.shape}, '
                  f'{n_valid}/{N_frei} valid ({n_valid/N_frei*100:.1f}%)')
        else:
            print(f'  WARNING: MediaPipe landmarks not found at {args.mediapipe_landmarks}')
            print(f'           Falling back to landmark_source=gt')
            args.landmark_source = 'gt'

    # Option C: replace rotation targets with blended HaMeR targets
    # Keep original GT for validation metric
    gt_rot_frei_orig = rot_frei_full.copy()
    if args.rot_targets and os.path.exists(args.rot_targets):
        alt_rot = np.load(args.rot_targets).astype(np.float32)
        assert alt_rot.shape == rot_frei_full.shape, \
            f'rot_targets shape {alt_rot.shape} != expected {rot_frei_full.shape}'
        rot_frei_full = alt_rot
        print(f'  ** Rotation targets REPLACED with: {args.rot_targets}')
        print(f'     (Validation still reports error vs ORIGINAL GT)')

    has_rot_frei = np.ones(N_frei, dtype=np.float32)
    has_img_frei = np.ones(N_frei, dtype=np.float32)

    # v35: HaMeR position pseudo-labels for distillation (FreiHAND only).
    # HaMeR is verified ~2× more accurate than v22 on FreiHAND PA-MPJPE (3.5mm
    # vs 7.2mm on val). Distilling its joint position predictions provides a
    # cleaner training signal than the (model-fit) FreiHAND labels alone.
    hamer_pos_all = None
    if args.hamer_joints_path and os.path.exists(args.hamer_joints_path):
        hamer_pos_frei = np.load(args.hamer_joints_path).astype(np.float32)
        assert hamer_pos_frei.shape == (N_frei, 21, 3), \
            f'HaMeR joints shape mismatch: {hamer_pos_frei.shape} vs expected ({N_frei}, 21, 3)'
        print(f'  HaMeR joint teacher loaded: {hamer_pos_frei.shape}')
        # We'll concat to N total below (zeros for non-FreiHAND samples)
    elif args.lambda_pos_distill > 0:
        print(f'  WARNING: --lambda-pos-distill={args.lambda_pos_distill} '
              f'but --hamer-joints-path not given or file missing')
        hamer_pos_frei = None
    else:
        hamer_pos_frei = None

    # HaMeR pseudo-labels for distillation (FreiHAND only)
    hamer_rot_all = None
    if args.hamer_pseudo and os.path.exists(args.hamer_pseudo):
        hamer_rot_frei = np.load(args.hamer_pseudo).astype(np.float32)
        assert hamer_rot_frei.shape == (N_frei, 16, 3, 3), \
            f'HaMeR pseudo shape mismatch: {hamer_rot_frei.shape} vs expected ({N_frei}, 16, 3, 3)'
        print(f'  HaMeR pseudo-labels loaded: {hamer_rot_frei.shape}')
    elif args.lambda_distill > 0:
        print(f'  WARNING: --lambda-distill={args.lambda_distill} but no HaMeR pseudo-labels found')
        hamer_rot_frei = None
    else:
        hamer_rot_frei = None

    # HO3D
    parts_lm   = [lm_frei_full]
    parts_j3d  = [j3d_frei_full]
    parts_rot  = [rot_frei_full]
    parts_hrot = [has_rot_frei]
    parts_himg = [has_img_frei]
    parts_fidx = [img_idx_frei]
    N_ho3d = 0
    N_dex  = 0

    if os.path.exists(HO3D_LM_NPY):
        lm_ho3d  = np.load(HO3D_LM_NPY).astype(np.float32)
        j3d_ho3d = np.load(HO3D_J3D_NPY).astype(np.float32)
        N_ho3d   = len(lm_ho3d)
        parts_lm.append(lm_ho3d)
        parts_j3d.append(j3d_ho3d)
        parts_rot.append(np.zeros((N_ho3d, 16, 3, 3), dtype=np.float32))
        parts_hrot.append(np.zeros(N_ho3d, dtype=np.float32))
        # Check if HO3D has pre-extracted image features
        ho3d_mask_path = os.path.join(DATA_DIR, 'ho3d_valid_mask.npy')
        if args.use_preextracted and os.path.exists(ho3d_mask_path):
            ho3d_img_mask = np.load(ho3d_mask_path).astype(np.float32)
            parts_himg.append(ho3d_img_mask)
            n_ho3d_img = int(ho3d_img_mask.sum())
            print(f'  HO3D: {N_ho3d} samples (position only, {n_ho3d_img} with images)')
        else:
            parts_himg.append(np.zeros(N_ho3d, dtype=np.float32))
            print(f'  HO3D: {N_ho3d} samples (position only)')
        parts_fidx.append(np.full(N_ho3d, -1, dtype=np.int64))

    if os.path.exists(DEXYCB_LM_NPY):
        lm_dex  = np.load(DEXYCB_LM_NPY).astype(np.float32)
        j3d_dex = np.load(DEXYCB_J3D_NPY).astype(np.float32)
        rot_dex = np.load(DEXYCB_ROT_NPY).astype(np.float32)
        N_dex   = len(lm_dex)
        parts_lm.append(lm_dex)
        parts_j3d.append(j3d_dex)
        parts_rot.append(rot_dex)
        parts_hrot.append(np.zeros(N_dex, dtype=np.float32))   # disable rot loss — conflicts with FreiHAND by ~45°/joint
        parts_himg.append(np.zeros(N_dex, dtype=np.float32))
        parts_fidx.append(np.full(N_dex, -1, dtype=np.int64))
        print(f'  DexYCB: {N_dex} samples (position only, rot disabled — cross-dataset conflict)')

    # InterHand2.6M
    N_ih = 0
    ih_capture_ids = None
    if args.no_interhand:
        print('  InterHand: SKIPPED (--no-interhand). AIHub fraction of train rises ~7% -> ~14%.')
    elif os.path.exists(IH_LM_NPY):
        lm_ih  = np.load(IH_LM_NPY).astype(np.float32)
        j3d_ih = np.load(IH_J3D_NPY).astype(np.float32)
        ih_rot_path = IH_ROT_ALIGNED if args.ih_aligned_rot and os.path.exists(IH_ROT_ALIGNED) else IH_ROT_NPY
        rot_ih = np.load(ih_rot_path).astype(np.float32)
        ih_capture_ids = np.load(IH_CAP_NPY).astype(np.int32)
        N_ih   = len(lm_ih)
        if args.ih_aligned_rot and ih_rot_path == IH_ROT_ALIGNED:
            print(f'  InterHand: using ALIGNED rotations (all 15 joints usable)')
        # Verify rotation file integrity
        import time as _time
        ih_rot_mtime = os.path.getmtime(ih_rot_path)
        ih_rot_mtime_str = _time.strftime('%Y-%m-%d %H:%M', _time.localtime(ih_rot_mtime))
        ih_rot_angles = np.degrees(np.arccos(np.clip(
            (rot_ih[:, 1:, 0, 0] + rot_ih[:, 1:, 1, 1] + rot_ih[:, 1:, 2, 2] - 1) / 2, -1, 1)))
        ih_old_exists = os.path.exists(IH_ROT_NPY.replace('.npy', '_old_wrong.npy'))
        print(f'    Rotation file: {IH_ROT_NPY}')
        print(f'    Modified: {ih_rot_mtime_str}  Old backup exists: {ih_old_exists}')
        print(f'    Mean finger angle: {ih_rot_angles.mean():.1f}°  (FreiHAND≈28°, old corrupt≈33°)')
        parts_lm.append(lm_ih)
        parts_j3d.append(j3d_ih)
        parts_rot.append(rot_ih)
        parts_hrot.append(np.ones(N_ih, dtype=np.float32))    # HAS rotation
        # Check if crops exist
        if os.path.isdir(IH_IMG_DIR) and len(os.listdir(IH_IMG_DIR)) > 0:
            parts_himg.append(np.ones(N_ih, dtype=np.float32))   # HAS images
            img_idx_ih = np.arange(N_ih, dtype=np.int64) + IH_IMG_OFFSET
            parts_fidx.append(img_idx_ih)
            print(f'  InterHand: {N_ih} samples (position + rotation + images)')
        else:
            parts_himg.append(np.zeros(N_ih, dtype=np.float32))
            parts_fidx.append(np.full(N_ih, -1, dtype=np.int64))
            print(f'  InterHand: {N_ih} samples (position + rotation, no images)')

    # AIHub 71647 (Korean, object-manipulation)
    # Rotation convention verified 2026-05-31: standard MANO axis-angle (Procrustes FK 1.07mm).
    N_aihub = 0
    if args.aihub_data_dir and os.path.isdir(args.aihub_data_dir):
        lm_ai  = np.load(os.path.join(args.aihub_data_dir, 'landmarks2d.npy')).astype(np.float32)
        j3d_ai = np.load(os.path.join(args.aihub_data_dir, 'joints3d_mm.npy')).astype(np.float32)
        N_aihub = len(lm_ai)
        parts_lm.append(lm_ai)
        parts_j3d.append(j3d_ai)
        ai_rot_path = os.path.join(args.aihub_data_dir, 'rotations.npy')
        if (not args.aihub_no_rot) and os.path.exists(ai_rot_path):
            rot_ai = np.load(ai_rot_path).astype(np.float32)
            assert rot_ai.shape == (N_aihub, 16, 3, 3), \
                f'AIHub rotations.npy shape {rot_ai.shape} != ({N_aihub},16,3,3)'
            parts_rot.append(rot_ai)
            parts_hrot.append(np.ones(N_aihub, dtype=np.float32))
            ai_rot_str = f'+ rotations (w={args.aihub_rot_weight})'
        else:
            parts_rot.append(np.zeros((N_aihub, 16, 3, 3), dtype=np.float32))
            parts_hrot.append(np.zeros(N_aihub, dtype=np.float32))
            ai_rot_str = 'no rotation'
        ai_rgb = os.path.join(args.aihub_data_dir, 'rgb')
        if os.path.isdir(ai_rgb) and len(os.listdir(ai_rgb)) > 0:
            parts_himg.append(np.ones(N_aihub, dtype=np.float32))
            parts_fidx.append(np.arange(N_aihub, dtype=np.int64) + AIHUB_IMG_OFFSET)
            print(f'  AIHub 71647: {N_aihub} samples (position + images, {ai_rot_str})')
        else:
            parts_himg.append(np.zeros(N_aihub, dtype=np.float32))
            parts_fidx.append(np.full(N_aihub, -1, dtype=np.int64))
            print(f'  AIHub 71647: {N_aihub} samples (position only, {ai_rot_str})')

    lm_all   = np.concatenate(parts_lm, axis=0)
    j3d_all  = np.concatenate(parts_j3d, axis=0)
    rot_all  = np.concatenate(parts_rot, axis=0)
    hrot_all = np.concatenate(parts_hrot, axis=0)
    himg_all = np.concatenate(parts_himg, axis=0)
    fidx_all = np.concatenate(parts_fidx, axis=0)
    N = len(lm_all)

    # Build full-length MediaPipe landmark arrays (only FreiHAND has them)
    if mp_lm_frei is not None:
        mp_lm_all = np.zeros((N, 42), dtype=np.float32)
        mp_valid_all = np.zeros(N, dtype=bool)
        mp_lm_all[:N_frei] = mp_lm_frei
        mp_valid_all[:N_frei] = mp_valid_frei
    else:
        mp_lm_all = None
        mp_valid_all = None

    # Dataset-ID array: 0=FreiHAND, 1=HO3D, 2=DexYCB, 3=InterHand
    ds_id_all = np.zeros(N, dtype=np.int32)
    offset = N_frei
    if N_ho3d > 0:
        ds_id_all[offset:offset+N_ho3d] = 1
        offset += N_ho3d
    if N_dex > 0:
        ds_id_all[offset:offset+N_dex] = 2
        offset += N_dex
    if N_ih > 0:
        ds_id_all[offset:offset+N_ih] = 3
        offset += N_ih
    if N_aihub > 0:
        ds_id_all[offset:offset+N_aihub] = 4
        offset += N_aihub

    # Per-sample rotation loss weight (FreiHAND=1.0, InterHand=ih_rot_weight, AIHub=aihub_rot_weight)
    rot_weight_all = np.ones(N, dtype=np.float32)
    if args.ih_rot_weight != 1.0 and N_ih > 0:
        ih_start = N_frei + N_ho3d + N_dex
        rot_weight_all[ih_start:ih_start+N_ih] = args.ih_rot_weight
        if args.ih_rot_weight == 0:
            # Also disable has_rot for InterHand to skip entirely
            hrot_all[ih_start:ih_start+N_ih] = 0.0
            print(f'  InterHand rotation loss DISABLED (ih_rot_weight=0)')
        else:
            print(f'  InterHand rotation loss weight: {args.ih_rot_weight}')
    if args.aihub_rot_weight != 1.0 and N_aihub > 0:
        aihub_start_w = N - N_aihub
        rot_weight_all[aihub_start_w:aihub_start_w+N_aihub] = args.aihub_rot_weight
        print(f'  AIHub rotation loss weight: {args.aihub_rot_weight}')

    # v31 confidence weighting: downweight FreiHAND samples where HaMeR disagrees
    # heavily with the FreiHAND label. weight = 1 / err^power, mean-normalized, clamped.
    # Hypothesis: low-err samples are "label-consensus" → confident supervision;
    # high-err samples → one of the models is wrong → noisy supervision.
    # Power exponent controls contrast (default 4.0 gives ~5x spread).
    if args.rot_confidence_weights and os.path.exists(args.rot_confidence_weights):
        qmasks = np.load(args.rot_confidence_weights)
        if 'hamer_sample_err' in qmasks:
            err = qmasks['hamer_sample_err'].astype(np.float32)
            assert err.shape[0] == N_frei, \
                f'hamer_sample_err len {err.shape[0]} != N_frei {N_frei}'
            p = args.rot_confidence_power
            w = 1.0 / np.power(err + 1.0, p)
            w = w / w.mean()                  # normalize: mean=1.0
            w = np.clip(w, 0.2, 5.0)          # avoid extreme outliers
            w = w / w.mean()                  # re-normalize after clamping
            rot_weight_all[:N_frei] *= w
            print(f'  v31 confidence weighting (power={p}): FreiHAND rot weights '
                  f'min={w.min():.3f} p5={np.percentile(w, 5):.3f} '
                  f'median={np.median(w):.3f} p95={np.percentile(w, 95):.3f} '
                  f'max={w.max():.3f}  (hamer_err {err.min():.1f}°-{err.max():.1f}°)')
        else:
            print(f'  WARNING: {args.rot_confidence_weights} has no hamer_sample_err key')

    # Build original GT rotation array for validation metric (unaffected by --rot-targets)
    # For FreiHAND: use original GT (not blended HaMeR targets)
    # For other datasets: use their actual rotation targets (not zeros!)
    if args.rot_targets:
        orig_parts = [gt_rot_frei_orig]
        # HO3D + DexYCB + InterHand: use rot_all (their actual GT rotations)
        n_other = N - N_frei
        if n_other > 0:
            orig_parts.append(rot_all[N_frei:].copy())
        orig_rot_all = np.concatenate(orig_parts, axis=0)
    else:
        orig_rot_all = None  # no replacement, rot_all IS the original GT

    # Build full hamer_rot_all array (FreiHAND pseudo + zeros for other datasets)
    # M10f: also accept AIHub rotation pseudo-labels via --hamer-pseudo-aihub
    hamer_rot_aihub = None
    if args.hamer_pseudo_aihub and os.path.exists(args.hamer_pseudo_aihub):
        hamer_rot_aihub = np.load(args.hamer_pseudo_aihub).astype(np.float32)
    aihub_start_rot = N_frei + N_ho3d + N_dex + N_ih
    N_aihub_rot = N - aihub_start_rot
    if hamer_rot_aihub is not None:
        assert hamer_rot_aihub.shape == (N_aihub_rot, 16, 3, 3), \
            f'AIHub HaMeR rot shape: {hamer_rot_aihub.shape} vs ({N_aihub_rot}, 16, 3, 3)'

    if hamer_rot_frei is not None or hamer_rot_aihub is not None:
        hamer_rot_all = np.zeros((N, 16, 3, 3), dtype=np.float32)
        if hamer_rot_frei is not None:
            hamer_rot_all[:N_frei] = hamer_rot_frei
            print(f'  HaMeR rotation distillation (FH): lambda_distill={args.lambda_distill}, '
                  f'applied to {N_frei}/{N} FreiHAND samples')
        if hamer_rot_aihub is not None:
            hamer_rot_all[aihub_start_rot:N] = hamer_rot_aihub
            print(f'  HaMeR rotation distillation (AIHub): '
                  f'applied to {N_aihub_rot}/{N} AIHub samples '
                  f'(indices [{aihub_start_rot}, {N}))')

    # v35: Build full hamer_pos_all array (FreiHAND HaMeR joints + zeros elsewhere).
    # Mask via has_hamer_pos so loss only fires on FH samples.
    # M10d: also accept HaMeR-FT-Korean teacher on AIHub via --hamer-joints-aihub.
    has_hamer_pos_all = np.zeros(N, dtype=np.float32)
    hamer_pos_aihub = None
    if args.hamer_joints_aihub and os.path.exists(args.hamer_joints_aihub):
        hamer_pos_aihub = np.load(args.hamer_joints_aihub).astype(np.float32)
    # AIHub is appended last after [FH, HO3D, Dex, IH]. Compute its slice independently
    # so we don't depend on the conditional ih_start defined elsewhere.
    aihub_start = N_frei + N_ho3d + N_dex + N_ih
    N_aihub_local = N - aihub_start
    if hamer_pos_aihub is not None:
        assert hamer_pos_aihub.shape == (N_aihub_local, 21, 3), \
            f'AIHub HaMeR shape mismatch: {hamer_pos_aihub.shape} vs ({N_aihub_local}, 21, 3)'

    if hamer_pos_frei is not None or hamer_pos_aihub is not None:
        # Build full N-sized teacher array with zeros for non-teacher regions
        hamer_pos_all = np.zeros((N, 21, 3), dtype=np.float32)
        if hamer_pos_frei is not None:
            hamer_pos_all[:N_frei] = hamer_pos_frei
            has_hamer_pos_all[:N_frei] = 1.0
            print(f'  HaMeR POSITION distillation (FH) enabled: '
                  f'lambda_pos_distill={args.lambda_pos_distill}  '
                  f'applied to {N_frei}/{N} FreiHAND samples')
        if hamer_pos_aihub is not None:
            hamer_pos_all[aihub_start:N] = hamer_pos_aihub
            has_hamer_pos_all[aihub_start:N] = 1.0
            print(f'  HaMeR POSITION distillation (AIHub) enabled: '
                  f'applied to {N_aihub_local}/{N} AIHub samples '
                  f'(indices [{aihub_start}, {N}))')

    # ── Train/val split ───────────────────────────────────────────────
    # Stratified: split FreiHAND by UNIQUE base poses to prevent leakage
    rng = np.random.RandomState(RANDOM_SEED)
    frei_base_perm = rng.permutation(N_FREI_BASE)
    n_frei_val = max(1, int(0.1 * N_FREI_BASE))
    frei_val_bases = set(frei_base_perm[:n_frei_val])

    # FreiHAND indices: [0, N_frei) — map to base via % N_FREI_BASE
    frei_train_idx = []
    frei_val_idx = []
    for i in range(N_frei):
        base = i % N_FREI_BASE
        if base in frei_val_bases:
            frei_val_idx.append(i)
        else:
            frei_train_idx.append(i)

    # HO3D + DexYCB indices — simple 90/10 split.
    # NOTE: order is FreiHAND, HO3D, DexYCB, InterHand, AIHub. Compute ih_start
    # explicitly (do NOT use N - N_ih: AIHub is appended AFTER InterHand).
    ih_start = N_frei + N_ho3d + N_dex   # InterHand starts here
    other_idx = np.arange(N_frei, ih_start)  # HO3D + DexYCB only
    rng2 = np.random.RandomState(RANDOM_SEED + 1)
    train_parts = [np.array(frei_train_idx, dtype=np.int64)]
    val_parts   = [np.array(frei_val_idx, dtype=np.int64)]
    if len(other_idx) > 0:
        other_perm = rng2.permutation(len(other_idx))
        n_other_val = max(1, int(0.1 * len(other_idx)))
        train_parts.append(other_idx[other_perm[n_other_val:]])
        val_parts.append(other_idx[other_perm[:n_other_val]])

    # InterHand: split by capture ID (prevents same-hand leakage)
    if N_ih > 0 and ih_capture_ids is not None:
        unique_caps = np.unique(ih_capture_ids)
        rng3 = np.random.RandomState(RANDOM_SEED + 2)
        cap_perm = rng3.permutation(len(unique_caps))
        n_val_caps = max(1, int(0.1 * len(unique_caps)))  # ~3 captures for val
        val_caps = set(unique_caps[cap_perm[:n_val_caps]])
        ih_train_idx = []
        ih_val_idx = []
        for i in range(N_ih):
            gi = ih_start + i
            if ih_capture_ids[i] in val_caps:
                ih_val_idx.append(gi)
            else:
                ih_train_idx.append(gi)
        train_parts.append(np.array(ih_train_idx, dtype=np.int64))
        val_parts.append(np.array(ih_val_idx, dtype=np.int64))
        print(f'  InterHand val split: {n_val_caps} captures held out '
              f'({len(ih_val_idx)} val / {len(ih_train_idx)} train)')

    # AIHub: ALL to train (test is the separate held-out-subject Korean bundle)
    if N_aihub > 0:
        aihub_start = N - N_aihub
        train_parts.append(np.arange(aihub_start, N, dtype=np.int64))
        print(f'  AIHub: {N_aihub} samples -> all TRAIN (test = held-out-subject bundle)')

    train_indices = np.concatenate(train_parts).astype(np.int64)
    val_indices   = np.concatenate(val_parts).astype(np.int64)
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    print(f'\n  Total: {N}  Train: {len(train_indices)}  Val: {len(val_indices)}')
    print(f'  Samples with GT rotations: {int(hrot_all.sum())} / {N}')
    print(f'  Samples with images: {int(himg_all.sum())} / {N}')
    n_val_img = himg_all[val_indices].sum()
    n_val_rot = hrot_all[val_indices].sum()
    print(f'  Val: {len(val_indices)} ({int(n_val_img)} with images, {int(n_val_rot)} with rotations)')

    # ── Load pre-extracted features if requested ────────────────────────
    preextracted = None
    if args.use_preextracted:
        frei_feat_path = os.path.join(DATA_DIR, 'freihand_resnet_features.npy')
        ho3d_feat_path = os.path.join(DATA_DIR, 'ho3d_resnet_features.npy')
        feat_parts = []

        if os.path.exists(frei_feat_path):
            frei_feats = np.load(frei_feat_path)  # (130240, 512)
            feat_parts.append(frei_feats)
            print(f'  Pre-extracted FreiHAND features: {frei_feats.shape}')
        else:
            raise FileNotFoundError(f'Missing {frei_feat_path}. Run extract_resnet_features.py first.')

        if os.path.exists(HO3D_LM_NPY):
            if os.path.exists(ho3d_feat_path):
                ho3d_feats = np.load(ho3d_feat_path)  # (83325, 512)
                feat_parts.append(ho3d_feats)
                print(f'  Pre-extracted HO3D features: {ho3d_feats.shape}')
            else:
                feat_parts.append(np.zeros((N_ho3d, 512), dtype=np.float32))
                print(f'  HO3D features not found, using zeros')

        if os.path.exists(DEXYCB_LM_NPY):
            feat_parts.append(np.zeros((N_dex, 512), dtype=np.float32))

        if N_ih > 0:
            feat_parts.append(np.zeros((N_ih, 512), dtype=np.float32))

        preextracted = np.concatenate(feat_parts, axis=0).astype(np.float32)
        assert len(preextracted) == N, f'Feature count {len(preextracted)} != data count {N}'
        print(f'  Combined pre-extracted features: {preextracted.shape}')
        print(f'  Non-zero feature rows: {(preextracted.sum(axis=1) != 0).sum()}')

    # ── Image transforms ──────────────────────────────────────────────
    train_img_transform = T.Compose([
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
        T.RandomGrayscale(p=0.05),
        T.ToTensor(),
    ])
    val_img_transform = T.Compose([T.ToTensor()])

    train_ds = HybridDataset(
        train_indices, lm_all, j3d_all, rot_all,
        hrot_all, himg_all, fidx_all, IMG_DIR,
        augment=True, img_transform=train_img_transform,
        img_dropout=args.img_dropout,
        preextracted_features=preextracted,
        hamer_rot_all=hamer_rot_all,
        orig_rot_all=orig_rot_all,
        ds_id_all=ds_id_all,
        rot_weight_all=rot_weight_all,
        mp_lm_all=mp_lm_all, mp_valid_all=mp_valid_all,
        landmark_source=args.landmark_source,
        mix_mediapipe_prob=args.mix_mediapipe_prob,
        landmark_noise_aug=args.landmark_noise_aug,
        hamer_pos_all=hamer_pos_all,
        has_hamer_pos_all=has_hamer_pos_all,
        aihub_img_dir=(os.path.join(args.aihub_data_dir, 'rgb') if args.aihub_data_dir else None),
    )
    val_ds = HybridDataset(
        val_indices, lm_all, j3d_all, rot_all,
        hrot_all, himg_all, fidx_all, IMG_DIR,
        augment=False, img_transform=val_img_transform,
        img_dropout=0.0,
        preextracted_features=preextracted,
        hamer_rot_all=hamer_rot_all,
        orig_rot_all=orig_rot_all,
        ds_id_all=ds_id_all,
        rot_weight_all=rot_weight_all,
        hamer_pos_all=hamer_pos_all,
        has_hamer_pos_all=has_hamer_pos_all,
        # Val always uses GT landmarks (no augmentation, no mixing)
    )

    # ── Curl-weighted sampler ─────────────────────────────────────────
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

        curl_scores = _compute_curl(j3d_all[train_indices])
        weights = (curl_scores ** args.curl_power).astype(np.float32)
        weights = np.clip(weights, 1e-6, None)
        weights /= weights.sum()
        sampler = WeightedRandomSampler(
            torch.from_numpy(weights), num_samples=len(weights), replacement=True)
        train_dl = DataLoader(train_ds, batch_size=args.batch_size,
                              sampler=sampler, num_workers=8,
                              pin_memory=True, persistent_workers=True)
        fist_frac = weights[curl_scores >= np.percentile(curl_scores, 95)].sum()
        print(f'  Curl-weighted sampler: power={args.curl_power}  '
              f'fist draws~{fist_frac*100:.1f}% of epoch')
    else:
        train_dl = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=8,
                              pin_memory=True, persistent_workers=True)

    val_dl = DataLoader(val_ds, batch_size=args.batch_size,
                        shuffle=False, num_workers=8,
                        pin_memory=True, persistent_workers=True)

    # ── Model ─────────────────────────────────────────────────────────
    model = HybridRGBGCN(
        gcn_hidden=args.gcn_hidden,
        img_proj_dim=args.img_proj_dim,
        pretrained_cnn=True,
        cnn_backbone=args.cnn_backbone,
        ief_iters=args.ief_iters,
        residual_rot=args.residual_rot,
        gate_fusion=args.gate_fusion,
        aux_2d_head=args.lambda_aux_2d > 0,
        aux_3d_head=args.lambda_aux_3d > 0,
        heatmap_25d_head=args.lambda_hm25d > 0,
        pos_rgb_residual=args.pos_rgb_residual,
        pos_rgb_scale_init=args.pos_rgb_scale_init,
        pos_pretrained_mlp=bool(args.pos_pretrained_mlp_path),
        pos_pretrained_alpha=args.pos_pretrained_alpha,
    ).to(device)
    model.detach_gcn_for_rot = args.detach_gcn_for_rot
    model.pos_grad_leak = args.pos_grad_leak

    # Load pretrained GCN weights from dh_v5
    if args.pretrained_gcn and os.path.exists(args.pretrained_gcn):
        ck = torch.load(args.pretrained_gcn, map_location=device, weights_only=False)
        pretrained_sd = ck['model_state_dict']
        new_sd = model.state_dict()
        loaded = []
        is_hybrid_ckpt = ck.get('hybrid', False)
        for key in pretrained_sd:
            if key in new_sd and pretrained_sd[key].shape == new_sd[key].shape:
                # Skip rot_head only when loading from non-hybrid (e.g. dh_v5)
                if 'rot_head' in key and not is_hybrid_ckpt:
                    continue
                new_sd[key] = pretrained_sd[key]
                loaded.append(key)
        model.load_state_dict(new_sd)
        print(f'\n  Loaded {len(loaded)} weight tensors from {args.pretrained_gcn}')
        if not is_hybrid_ckpt:
            print(f'  (skipped rot_head — loading from non-hybrid checkpoint)')
        src_mpjpe = ck.get('mpjpe', '?')
        src_rot = ck.get('rot_err_deg', '?')
        print(f'  Source checkpoint: MPJPE={src_mpjpe}mm, Rot={src_rot}°')

    n_params = sum(p.numel() for p in model.parameters())
    n_cnn = sum(p.numel() for p in model.cnn.parameters())
    backbone_label = 'DINOv2' if args.cnn_backbone.startswith('dinov2') else 'CNN'
    print(f'\n  HybridRGBGCN: {n_params:,} params ({backbone_label}: {n_cnn:,})')

    # ── Phase setup ─────────────────────────────────────────────────
    use_3phase = args.phase2_epoch > 0

    # Parameter groups (indices: 0=gcn, 1=pos, 2=cnn, 3=fusion)
    gcn_params = list(model.gcn1.parameters()) + list(model.gcn2.parameters()) + \
                 list(model.gcn3.parameters()) + list(model.gcn4.parameters()) + \
                 list(model.bn1.parameters()) + list(model.bn2.parameters()) + \
                 list(model.bn3.parameters()) + list(model.bn4.parameters())
    pos_params = list(model.pos_head.parameters())
    if args.pos_rgb_residual:
        pos_params += list(model.pos_head_rgb.parameters())
    # M3: pretrained MLP head + alpha go in the pos param group
    if args.pos_pretrained_mlp_path:
        pos_params += list(model.pretrained_pos_mlp.parameters())
        pos_params.append(model.pretrained_pos_alpha)
    cnn_params = list(model.cnn.parameters())
    fusion_rot_params = list(model.rot_head.parameters())

    if use_3phase:
        # 3-phase: Phase 1 trains ONLY fusion/rot_head, freeze GCN+CNN+pos
        for p in gcn_params + pos_params + cnn_params:
            p.requires_grad = False

        optimizer = torch.optim.Adam([
            {'params': gcn_params,       'lr': 0.0},       # frozen in Phase 1
            {'params': pos_params,       'lr': 0.0},       # frozen in Phase 1
            {'params': cnn_params,       'lr': 0.0,
             'weight_decay': args.wd_cnn},                 # separate wd for DINO blocks
            {'params': fusion_rot_params,'lr': args.lr_fusion,
             'weight_decay': args.wd_fusion},
        ], weight_decay=1e-4)

        # Phase 1 uses no scheduler (constant LR)
        scheduler = None
        print(f'  3-Phase schedule:')
        print(f'    Phase 1 (0→{args.phase2_epoch}): rot_head only, lr_fusion={args.lr_fusion}')
        p2_gcn = args.lr_gcn_p2 or args.lr_gcn
        p2_cnn = args.lr_cnn_p2 or args.lr_cnn
        p2_fus = args.lr_fusion_p2 or args.lr_fusion
        p3_epoch = args.phase3_epoch or args.epochs
        gcn_plan = f'gcn={p2_gcn}' if (not args.detach_gcn_for_rot and args.lr_gcn_p2 > 0) else 'gcn=0(frozen)'
        print(f'    Phase 2 ({args.phase2_epoch}→{p3_epoch}): CNN+rot, {gcn_plan} cnn={p2_cnn} fusion={p2_fus}')
        if args.phase3_epoch > 0:
            print(f'    Phase 3 ({args.phase3_epoch}→{args.epochs}): all LRs ÷10, cosine to zero')
    else:
        # Legacy 2-phase (freeze-cnn-epochs)
        for p in model.cnn.parameters():
            p.requires_grad = False
        print(f'  Phase 1: CNN frozen for first {args.freeze_cnn_epochs} epochs')

        optimizer = torch.optim.Adam([
            {'params': gcn_params,       'lr': args.lr_gcn},
            {'params': pos_params,       'lr': args.lr_gcn},
            {'params': cnn_params,       'lr': args.lr_cnn},
            {'params': fusion_rot_params,'lr': args.lr_fusion,
             'weight_decay': args.wd_fusion},
        ], weight_decay=1e-4)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    total_epochs = args.epochs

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
        if scheduler is not None and 'scheduler_state_dict' in ck:
            scheduler.load_state_dict(ck['scheduler_state_dict'])
        elif scheduler is not None:
            for _ in range(start_epoch):
                scheduler.step()
        # Unfreeze CNN if past phase 1 (legacy 2-phase)
        if not use_3phase and start_epoch >= args.freeze_cnn_epochs:
            for p in model.cnn.parameters():
                p.requires_grad = True
        # Handle resume past phase transitions (3-phase)
        if use_3phase and start_epoch > args.phase2_epoch:
            print(f'  Resuming past Phase 2 (epoch {args.phase2_epoch}) — applying Phase 2 settings')
            # Only unfreeze CNN + rot_head; keep GCN + pos_head frozen
            # GCN features must stay stable for rot_head (h.detach() reads them)
            for p in model.cnn.parameters():
                p.requires_grad = True
            for p in model.rot_head.parameters():
                p.requires_grad = True
            # v35: unfreeze pos_head if distillation is on
            p2_pos_lr_resume = 0.0
            if args.lambda_pos_distill > 0:
                for p in model.pos_head.parameters():
                    p.requires_grad = True
                p2_pos_lr_resume = args.lr_fusion_p2 or args.lr_fusion
            p2_cnn = args.lr_cnn_p2 or args.lr_cnn
            p2_fus = args.lr_fusion_p2 or args.lr_fusion
            optimizer.param_groups[0]['lr'] = 0.0    # gcn frozen
            optimizer.param_groups[1]['lr'] = p2_pos_lr_resume    # pos: 0 unless distill on
            optimizer.param_groups[2]['lr'] = p2_cnn
            optimizer.param_groups[3]['lr'] = p2_fus
            # Set initial_lr required by CosineAnnealingLR when using last_epoch
            for pg in optimizer.param_groups:
                pg['initial_lr'] = pg['lr']
            p3_epoch = args.phase3_epoch if args.phase3_epoch > 0 else total_epochs
            # Match eta_min to Phase 3 starting LR to prevent spike
            eta_min = (p2_fus / 10) if args.phase3_epoch > 0 else 0
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=p3_epoch - args.phase2_epoch,
                eta_min=eta_min,
                last_epoch=start_epoch - args.phase2_epoch - 1)
            if args.phase3_epoch > 0 and start_epoch > args.phase3_epoch:
                print(f'  Also past Phase 3 (epoch {args.phase3_epoch}) — applying Phase 3 settings')
                p3_gcn_lr = (p2_gcn / 10) if p2_gcn > 0 else 0.0
                p3_pos_lr_resume = p2_pos_lr_resume / 10 if args.lambda_pos_distill > 0 else 0.0
                optimizer.param_groups[0]['lr'] = p3_gcn_lr   # gcn
                optimizer.param_groups[1]['lr'] = p3_pos_lr_resume  # pos: nonzero if distill on
                optimizer.param_groups[2]['lr'] = p2_cnn / 10  # cnn
                optimizer.param_groups[3]['lr'] = p2_fus / 10  # fusion
                for pg in optimizer.param_groups:
                    pg['initial_lr'] = pg['lr']
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=total_epochs - args.phase3_epoch,
                    last_epoch=start_epoch - args.phase3_epoch - 1)
        print(f'  Resumed from epoch {start_epoch}  '
              f'mpjpe={best_mpjpe:.2f}mm  rot={best_rot_err:.1f}°')
    elif args.init_from and os.path.exists(args.init_from):
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        src_sd = ck['model_state_dict']
        new_sd = model.state_dict()
        # Partial load: skip layers whose shape changed (e.g. img_proj_dim mismatch)
        loaded, skipped = [], []
        for k, v in src_sd.items():
            if k not in new_sd:
                skipped.append(f'{k} (not in new model)')
            elif new_sd[k].shape != v.shape:
                skipped.append(f'{k}: {tuple(v.shape)} → {tuple(new_sd[k].shape)}')
            else:
                new_sd[k] = v
                loaded.append(k)
        model.load_state_dict(new_sd)
        src_epoch = ck.get('epoch', '?')
        src_rot = ck.get('rot_err_deg', '?')
        src_rot_fh = ck.get('rot_err_fh', None)
        src_mpjpe = ck.get('mpjpe', '?')
        print(f'  Initialized weights from: {args.init_from}')
        print(f'    Source: epoch={src_epoch}  mpjpe={src_mpjpe}  rot={src_rot}°')
        print(f'    Loaded {len(loaded)} tensors, skipped {len(skipped)} (shape mismatch):')
        for s in skipped:
            print(f'      SKIP {s}')
        print(f'    Starting fresh: epoch=0, new optimizer/scheduler')
        # Bug fix 2026-05-19: seed best_rot_err from the init checkpoint so the
        # new run must IMPROVE on the source, not just match it. Prefer FH-only
        # if available (matches new selection metric for IH-downweighted runs).
        seed_rot = src_rot_fh if (
            isinstance(src_rot_fh, (int, float)) and args.ih_rot_weight < 1.0
        ) else (src_rot if isinstance(src_rot, (int, float)) else None)
        if isinstance(seed_rot, (int, float)) and seed_rot < float('inf'):
            best_rot_err = float(seed_rot)
            print(f'    Seeded best_rot_err = {best_rot_err:.2f}° '
                  f'({"fh_only" if seed_rot == src_rot_fh else "combined"} from source)')
        if isinstance(src_mpjpe, (int, float)) and src_mpjpe < best_mpjpe:
            best_mpjpe = float(src_mpjpe)
            print(f'    Seeded best_mpjpe = {best_mpjpe:.2f}mm')

    # M3 Hybrid: load Stage 1 pretrained weights AFTER --init-from, so they
    # selectively override v40 weights only for the cnn.* and pretrained_pos_mlp keys.
    if args.init_cnn_from_pretrain and os.path.exists(args.init_cnn_from_pretrain):
        pt = torch.load(args.init_cnn_from_pretrain, map_location=device, weights_only=False)
        pt_sd = pt.get('model_state_dict', pt)
        cur = model.state_dict()
        loaded_cnn = []
        for k, v in pt_sd.items():
            if k.startswith('cnn.') and k in cur and cur[k].shape == v.shape:
                cur[k] = v
                loaded_cnn.append(k)
        model.load_state_dict(cur)
        src_val_pa = pt.get('val_pa_mpjpe_mm', '?')
        print(f'  M3: loaded {len(loaded_cnn)} cnn.* keys from Stage 1 pretrain '
              f'(val_pa={src_val_pa}mm at ep {pt.get("epoch", "?")})')

    if args.pos_pretrained_mlp_path and os.path.exists(args.pos_pretrained_mlp_path):
        pt = torch.load(args.pos_pretrained_mlp_path, map_location=device, weights_only=False)
        pt_sd = pt.get('model_state_dict', pt)
        cur = model.state_dict()
        loaded_mlp = []
        for k, v in pt_sd.items():
            if k.startswith('head.'):
                target_k = k.replace('head.', 'pretrained_pos_mlp.')
                if target_k in cur and cur[target_k].shape == v.shape:
                    cur[target_k] = v
                    loaded_mlp.append(target_k)
        model.load_state_dict(cur)
        print(f'  M3: loaded {len(loaded_mlp)} head.* -> pretrained_pos_mlp.* '
              f'(alpha init = {args.pos_pretrained_alpha})')

    # Re-initialize dead cross-attention weights
    if args.reinit_cross_attn:
        rot_head = model.rot_head
        for name in ['q_proj', 'k_proj', 'v_proj', 'out_proj']:
            layer = getattr(rot_head, name)
            old_norm = layer.weight.norm().item()
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
            new_norm = layer.weight.norm().item()
            print(f'    REINIT {name}: norm {old_norm:.6f} → {new_norm:.4f}')
        # Also reinit joint_embed if zero
        if rot_head.joint_embed is not None and rot_head.joint_embed.weight.norm().item() < 1e-6:
            nn.init.normal_(rot_head.joint_embed.weight, std=0.02)
            print(f'    REINIT joint_embed: norm → {rot_head.joint_embed.weight.norm():.4f}')

    print(f'\nTraining {total_epochs} epochs ({start_epoch}→{total_epochs}) ...\n')

    train_losses, val_mpjpes, val_rot_errs = [], [], []
    prev_train_loss = None  # for safety monitor

    # ── Training loop ─────────────────────────────────────────────────
    for epoch in range(start_epoch, total_epochs):

        # ── Phase transitions ────────────────────────────────────────
        if use_3phase:
            if epoch == args.phase2_epoch:
                # Phase 2: unfreeze CNN + rot_head; optionally unfreeze GCN
                p2_gcn_lr = 0.0
                gcn_status = 'frozen'
                if not args.detach_gcn_for_rot and args.lr_gcn_p2 > 0:
                    # Unfreeze GCN so rotation gradients can flow through
                    for p in gcn_params:
                        p.requires_grad = True
                    p2_gcn_lr = args.lr_gcn_p2
                    gcn_status = f'unfrozen lr={p2_gcn_lr}'
                print(f'  >>> Phase 2: Unfreezing CNN + rot_head (epoch {epoch}), GCN {gcn_status}')
                if args.cnn_backbone.startswith('dinov2') and args.dino_unfreeze_blocks == 0:
                    # DINOv2 fully frozen — don't unfreeze any backbone params
                    print(f'    DINOv2: fully frozen (--dino-unfreeze-blocks=0)')
                elif args.cnn_backbone.startswith('dinov2') and args.dino_unfreeze_blocks > 0:
                    freeze_p, unfreeze_p = model.cnn.get_unfreeze_params(args.dino_unfreeze_blocks)
                    for p in freeze_p:
                        p.requires_grad = False
                    for p in unfreeze_p:
                        p.requires_grad = True
                    print(f'    DINOv2: last {args.dino_unfreeze_blocks} blocks + norm unfrozen '
                          f'({sum(p.numel() for p in unfreeze_p):,} params)')
                else:
                    for p in model.cnn.parameters():
                        p.requires_grad = True
                for p in model.rot_head.parameters():
                    p.requires_grad = True
                # v35 fix: when position distillation is on, pos_head must train
                # too — otherwise HaMeR's signal can't reach the weights that
                # produce position predictions. Unfreeze pos_head at the same
                # LR as fusion. Position GT loss is still preserved (~50/50
                # GT/teacher contribution).
                p2_pos_lr = 0.0
                if args.lambda_pos_distill > 0:
                    for p in model.pos_head.parameters():
                        p.requires_grad = True
                    p2_pos_lr = args.lr_fusion_p2 or args.lr_fusion
                    print(f'  >>> v35: pos_head UNFROZEN (lr={p2_pos_lr:.2e}) for distillation')
                p2_cnn = args.lr_cnn_p2 or args.lr_cnn
                p2_fus = args.lr_fusion_p2 or args.lr_fusion
                optimizer.param_groups[0]['lr'] = p2_gcn_lr  # gcn: 0 or lr_gcn_p2
                optimizer.param_groups[1]['lr'] = p2_pos_lr  # pos: 0 unless --lambda-pos-distill > 0
                optimizer.param_groups[2]['lr'] = p2_cnn     # cnn
                optimizer.param_groups[3]['lr'] = p2_fus     # fusion
                p3_epoch = args.phase3_epoch if args.phase3_epoch > 0 else total_epochs
                # If Phase 3 exists, decay to Phase 3 starting LR (÷10) instead of 0
                # This prevents LR spike when Phase 3 resets
                if args.phase3_epoch > 0:
                    p3_eta_min_fus = p2_fus / 10
                    p3_eta_min_cnn = p2_cnn / 10
                    # Use max of group eta_mins as the scheduler eta_min
                    # (individual groups get their correct LR set at Phase 3 start)
                    eta_min = p3_eta_min_fus
                else:
                    eta_min = 0
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=p3_epoch - args.phase2_epoch,
                    eta_min=eta_min)
                print(f'    LRs: gcn={p2_gcn_lr:.2e} cnn={p2_cnn:.2e} fusion={p2_fus:.2e}  '
                      f'cosine over {p3_epoch - args.phase2_epoch} epochs'
                      f'{f", eta_min={eta_min:.1e}" if eta_min > 0 else ""}')
                # Freeze/unfreeze diagnostic
                n_gcn_grad = sum(p.requires_grad for p in gcn_params)
                n_cnn_grad = sum(p.requires_grad for p in model.cnn.parameters())
                n_rot_grad = sum(p.requires_grad for p in model.rot_head.parameters())
                print(f'    requires_grad: GCN={n_gcn_grad} CNN={n_cnn_grad} rot_head={n_rot_grad}')

            if args.phase3_epoch > 0 and epoch == args.phase3_epoch:
                # Phase 3: continue from Phase 2's eta_min (= p2/10), cosine to zero
                # NO LR jump — Phase 2 cosine already decayed to p2/10
                p2_cnn = args.lr_cnn_p2 or args.lr_cnn
                p2_fus = args.lr_fusion_p2 or args.lr_fusion
                p3_gcn_lr = (args.lr_gcn_p2 / 10) if (not args.detach_gcn_for_rot and args.lr_gcn_p2 > 0) else 0.0
                p3_cnn_lr = p2_cnn / 10
                p3_fus_lr = p2_fus / 10
                # v35 fix: keep pos_head trainable in Phase 3 if distillation is on
                p3_pos_lr = (args.lr_fusion_p2 or args.lr_fusion) / 10 if args.lambda_pos_distill > 0 else 0.0
                # Log LR before and after for continuity verification
                lr_before = [pg['lr'] for pg in optimizer.param_groups]
                # Bug fix 2026-05-24 (v36 exploded at Phase 3 transition with
                # pos_loss 90→1500, MPJPE 18→67mm):
                # When pos_head was trainable through all of Phase 2 (distill on),
                # an LR reset at Phase 3 start interacted badly with Adam stats and
                # the new scheduler being created from scratch (lost momentum
                # continuity). Keep the Phase 2 scheduler running and only nudge
                # the LRs softly to the new targets if needed. Since Phase 2
                # cosine already decayed to eta_min = p2/10 by this point, the
                # LR is already AT the desired Phase 3 starting value — so we
                # don't need to reset it. Just reinit the scheduler with the
                # CURRENT lrs (continuity) and cosine the rest of training to 0.
                if args.lambda_pos_distill > 0:
                    # Capture current LRs (= p2/10 thanks to Phase 2 cosine eta_min)
                    cur_lrs = [pg['lr'] for pg in optimizer.param_groups]
                    # Set initial_lr so the new scheduler uses these as base_lrs
                    for pg, lr in zip(optimizer.param_groups, cur_lrs):
                        pg['initial_lr'] = lr
                else:
                    optimizer.param_groups[0]['lr'] = p3_gcn_lr
                    optimizer.param_groups[1]['lr'] = p3_pos_lr
                    optimizer.param_groups[2]['lr'] = p3_cnn_lr
                    optimizer.param_groups[3]['lr'] = p3_fus_lr
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=total_epochs - args.phase3_epoch)
                lr_after = [pg['lr'] for pg in optimizer.param_groups]
                print(f'  >>> Phase 3: Polish (epoch {epoch})')
                print(f'    LR before: gcn={lr_before[0]:.2e} pos={lr_before[1]:.2e} '
                      f'cnn={lr_before[2]:.2e} fus={lr_before[3]:.2e}')
                print(f'    LR after:  gcn={lr_after[0]:.2e} pos={lr_after[1]:.2e} '
                      f'cnn={lr_after[2]:.2e} fus={lr_after[3]:.2e}')
                print(f'    cosine over {total_epochs - args.phase3_epoch} epochs → 0')
                # Freeze/unfreeze status
                n_gcn_grad = sum(p.requires_grad for p in gcn_params)
                n_cnn_grad = sum(p.requires_grad for p in model.cnn.parameters())
                n_rot_grad = sum(p.requires_grad for p in model.rot_head.parameters())
                print(f'    requires_grad: GCN={n_gcn_grad} CNN={n_cnn_grad} rot_head={n_rot_grad}')
        else:
            # Legacy 2-phase
            if epoch == args.freeze_cnn_epochs:
                print(f'  >>> Phase 2: Unfreezing CNN (epoch {epoch})')
                for p in model.cnn.parameters():
                    p.requires_grad = True

        model.train()
        # Keep frozen GCN/pos modules in eval mode — model.train() activates
        # their BatchNorm (uses batch stats) and Dropout, making h.detach()
        # stochastic even though params are frozen. This destabilizes rot_head.
        # Exception: if GCN is unfrozen for rotation (detach_gcn_for_rot=False),
        # keep GCN in train() mode so BatchNorm adapts; only pos_head stays eval.
        gcn_is_frozen = (use_3phase and (args.detach_gcn_for_rot or args.lr_gcn_p2 == 0
                         or epoch < args.phase2_epoch))
        if gcn_is_frozen or epoch < args.freeze_cnn_epochs:
            for m in [model.gcn1, model.gcn2, model.gcn3, model.gcn4,
                      model.bn1, model.bn2, model.bn3, model.bn4,
                      model.drop]:
                m.eval()
        # pos_head always eval in 3-phase (never trained after Phase 1)
        if use_3phase:
            model.pos_head.eval()
        total_train = 0.0
        n_batches = len(train_dl)
        # Bug fix 2026-05-24: accumulate loss components across ALL batches so
        # the displayed [pos=... posdistill=...] is a true epoch average rather
        # than the last batch's value (which showed wild swings like 4→10mm
        # despite training being stable).
        _lc_sum = {}
        _lc_n = 0
        # Track phase-local step for warmup
        if epoch == start_epoch or (use_3phase and epoch in (args.phase2_epoch, args.phase3_epoch)):
            warmup_step_counter = 0
            warmup_target_lrs = [g['lr'] for g in optimizer.param_groups]

        for batch_idx, (lm_b, j3d_b, rot_b, has_rot_b, img_b, has_img_b, hamer_rot_b, _orig_rot_b, ds_id_b, rot_w_b, hamer_pos_b, has_hamer_pos_b) in enumerate(train_dl):
            if batch_idx % 200 == 0 or batch_idx == n_batches - 1:
                pct = (batch_idx + 1) / n_batches
                bar_len = 25
                filled = int(bar_len * pct)
                bar = '\u2593' * filled + '\u2591' * (bar_len - filled)
                print(f'    [{bar}] {pct*100:5.1f}%  batch {batch_idx+1}/{n_batches}', flush=True)

            # Linear LR warmup
            if args.warmup_steps > 0 and warmup_step_counter < args.warmup_steps:
                frac = (warmup_step_counter + 1) / args.warmup_steps
                for gi, g in enumerate(optimizer.param_groups):
                    g['lr'] = warmup_target_lrs[gi] * frac
                warmup_step_counter += 1
                if warmup_step_counter == args.warmup_steps:
                    lr_strs = [f'{g["lr"]:.2e}' for g in optimizer.param_groups]
                    print(f'    [warmup] complete at step {warmup_step_counter}, '
                          f'LRs: {lr_strs}')

            lm_b      = lm_b.to(device)
            j3d_b     = j3d_b.to(device)
            rot_b     = rot_b.to(device)
            has_rot_b = has_rot_b.to(device)
            img_b     = img_b.to(device)
            has_img_b = has_img_b.to(device)
            # v35: HaMeR position teacher (stays on CPU/GPU as needed)
            hamer_pos_b = hamer_pos_b.to(device)
            has_hamer_pos_b = has_hamer_pos_b.to(device)

            optimizer.zero_grad()

            if args.use_preextracted:
                # img_b is (B, 512) pre-extracted features
                model_out = model(lm_b, has_image=has_img_b,
                                  return_rotations=True,
                                  img_features=img_b)
            else:
                model_out = model(lm_b, images=img_b,
                                  has_image=has_img_b,
                                  return_rotations=True)
            # Model output handling — supports all eras:
            #   2-tuple (pre-v30): (pos, rot)
            #   3-tuple (v30 pre-v32): (pos, rot, aux_2d)
            #   4-tuple (v32):       (pos, rot, aux_2d, aux_3d)
            #   5-tuple (v33):       (pos, rot, aux_2d, aux_3d, hm25d_dict)
            aux_2d_pred = aux_3d_pred = hm25d_pred = None
            if len(model_out) == 5:
                pos_pred, rot_pred, aux_2d_pred, aux_3d_pred, hm25d_pred = model_out
            elif len(model_out) == 4:
                pos_pred, rot_pred, aux_2d_pred, aux_3d_pred = model_out
            elif len(model_out) == 3:
                pos_pred, rot_pred, aux_2d_pred = model_out
            else:
                pos_pred, rot_pred = model_out
            p3 = pos_pred.view(-1, 21, 3)
            g3 = j3d_b.view(-1, 21, 3)

            # Position losses (skip when GCN+pos_head frozen — zero params update)
            if args.skip_pos_loss:
                loss = torch.tensor(0.0, device=device, requires_grad=True)
                loss_pos = loss_blen = loss_bdir = torch.tensor(0.0)
            else:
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

            # v46: RGB-position residual-learning auxiliary loss (only on samples
            # with images). Forces pos_head_rgb to learn the residual gap between
            # pos_main (2D-only) and ground truth, instead of collapsing to zero.
            # Reference: He et al. 2016 (ResNet residual learning), Tang et al.
            # 2020 (auxiliary supervision for multi-modal learning).
            if (args.pos_rgb_residual and args.lambda_pos_rgb_aux > 0
                and getattr(model, '_cached_pos_rgb', None) is not None
                and has_img_b.any()):
                img_mask = has_img_b.bool()
                pos_main_det = model._cached_pos_main[img_mask].detach()
                residual_target = j3d_b[img_mask] - pos_main_det
                pos_rgb_aux_loss = F.l1_loss(model._cached_pos_rgb[img_mask], residual_target)
                loss = loss + args.lambda_pos_rgb_aux * pos_rgb_aux_loss

            # Rotation loss (wrist excluded, masked to samples with GT)
            if has_rot_b.any() and args.lambda_rot > 0:
                mask = has_rot_b.bool()
                ds_cpu = ds_id_b  # keep on CPU
                mask_cpu = mask.cpu()
                needs_split = (args.ih_rot_weight not in (0.0, 1.0) or args.ih_mask_low_axis_joints) \
                              and (ds_cpu[mask_cpu] == 3).any()

                # Select loss functions based on --rot-loss-type
                # When v31 confidence weighting is on, we need per-sample reductions.
                use_conf_weights = bool(args.rot_confidence_weights)
                reduction_kw = {'reduction': 'none'} if use_conf_weights else {}

                if args.rot_loss_type == 'frobenius':
                    _loss_fn = (lambda rp, rg: (frobenius_loss_weighted if args.use_weighted_rot
                                                else frobenius_loss_no_wrist)(rp, rg, **reduction_kw))
                    _loss_fn_masked = (lambda rp, rg, mj, uw=False:
                                       frobenius_loss_masked_joints(rp, rg, mj, uw, **reduction_kw))
                elif args.rot_loss_type == 'combined':
                    _geo_fn = (lambda rp, rg: (geodesic_loss_weighted if args.use_weighted_rot
                                               else geodesic_loss_no_wrist)(rp, rg, **reduction_kw))
                    _frob_fn = (lambda rp, rg: (frobenius_loss_weighted if args.use_weighted_rot
                                                else frobenius_loss_no_wrist)(rp, rg, **reduction_kw))
                    _loss_fn = lambda rp, rg: 0.5 * _geo_fn(rp, rg) + 0.5 * _frob_fn(rp, rg)
                    _loss_fn_masked = lambda rp, rg, mj, uw=False: \
                        0.5 * geodesic_loss_masked_joints(rp, rg, mj, uw, **reduction_kw) + \
                        0.5 * frobenius_loss_masked_joints(rp, rg, mj, uw, **reduction_kw)
                else:  # geodesic (default)
                    _loss_fn = (lambda rp, rg: (geodesic_loss_weighted if args.use_weighted_rot
                                                else geodesic_loss_no_wrist)(rp, rg, **reduction_kw))
                    _loss_fn_masked = (lambda rp, rg, mj, uw=False:
                                       geodesic_loss_masked_joints(rp, rg, mj, uw, **reduction_kw))

                def _aggregate(per_sample_or_scalar, sample_weights=None):
                    """Reduce loss to scalar. If use_conf_weights → weighted mean.
                    Otherwise input is already scalar, returned as-is."""
                    if not use_conf_weights:
                        return per_sample_or_scalar
                    if sample_weights is None:
                        return per_sample_or_scalar.mean()
                    return (per_sample_or_scalar * sample_weights).sum() / \
                           sample_weights.sum().clamp(min=1e-8)

                if needs_split:
                    fh_mask_cpu = mask_cpu & (ds_cpu != 3)
                    ih_mask_cpu = mask_cpu & (ds_cpu == 3)
                    fh_mask = fh_mask_cpu.to(device)
                    ih_mask = ih_mask_cpu.to(device)
                    rot_loss = torch.tensor(0.0, device=device)
                    rot_loss_fh_val = rot_loss_ih_val = 0.0
                    if fh_mask.any():
                        fh_per = _loss_fn(rot_pred[fh_mask], rot_b[fh_mask])
                        fh_w = rot_w_b[fh_mask_cpu].to(device) if use_conf_weights else None
                        fh_rot = _aggregate(fh_per, fh_w)
                        rot_loss = rot_loss + fh_rot
                        rot_loss_fh_val = fh_rot.item()
                    if ih_mask.any():
                        if args.ih_mask_low_axis_joints:
                            ih_per = _loss_fn_masked(
                                rot_pred[ih_mask], rot_b[ih_mask],
                                IH_LOW_AXIS_JOINTS, args.use_weighted_rot)
                        else:
                            ih_per = _loss_fn(rot_pred[ih_mask], rot_b[ih_mask])
                        ih_w = rot_w_b[ih_mask_cpu].to(device) if use_conf_weights else None
                        ih_rot = _aggregate(ih_per, ih_w)
                        w = args.ih_rot_weight if args.ih_rot_weight != 1.0 else 1.0
                        rot_loss = rot_loss + w * ih_rot
                        rot_loss_ih_val = ih_rot.item()
                else:
                    per = _loss_fn(rot_pred[mask], rot_b[mask])
                    if use_conf_weights:
                        # mask_cpu indexes the cpu-resident rot_w_b
                        sample_w = rot_w_b[mask_cpu].to(device)
                        rot_loss = _aggregate(per, sample_w)
                    else:
                        rot_loss = per

                # Focal per-joint weighting: multiply loss by dynamic per-joint weights.
                # Bug fix 2026-05-19: previously computed focal_w on mixed FH+IH samples.
                # IH-aligned rotations live in the FH manifold but individual labels can
                # have higher per-pose noise than FH GT; their elevated per-joint errors
                # were inflating focal_w.mean() and over-amplifying the entire batch loss
                # (including the FH portion). Restrict focal_w computation to FH samples
                # — they are the clean signal we trust for hard-joint identification.
                if args.focal_rot:
                    if needs_split:
                        focal_mask = (mask_cpu & (ds_cpu == 0)).to(device)
                    else:
                        focal_mask = mask
                    if focal_mask.any():
                        focal_w = focal_rotation_weights(
                            rot_pred[focal_mask], rot_b[focal_mask], gamma=args.focal_gamma)
                        # Scale rot_loss by mean focal weight (keeps loss magnitude stable)
                        rot_loss = rot_loss * focal_w.mean()

                loss = loss + args.lambda_rot * rot_loss

                # Wrist rotation loss (separate, additive)
                if args.wrist_rot_weight > 0:
                    wrist_pred = rot_pred[mask][:, 0:1]  # (N, 1, 3, 3)
                    wrist_gt   = rot_b[mask][:, 0:1]
                    R_d = wrist_pred.transpose(-1, -2) @ wrist_gt
                    tr = R_d[..., 0, 0] + R_d[..., 1, 1] + R_d[..., 2, 2]
                    wrist_angle = torch.acos(((tr - 1.0) / 2.0).clamp(-1 + 1e-7, 1 - 1e-7))
                    loss = loss + args.lambda_rot * args.wrist_rot_weight * wrist_angle.mean()

            # FK-consistency loss: predicted rotations → FK → compare to position head
            if args.lambda_fk > 0 and has_rot_b.any() and mano_rest_joints is not None:
                mask = has_rot_b.bool()
                fk_loss = fk_consistency_loss(
                    rot_pred[mask], p3[mask], mano_rest_joints)
                loss = loss + args.lambda_fk * fk_loss

            # Biomechanical constraints: penalize anatomically impossible rotations
            if args.lambda_bmc > 0:
                bmc_loss = biomechanical_loss(rot_pred)
                loss = loss + args.lambda_bmc * bmc_loss

            # v34: Self-collision penalty — prevent finger bones from passing
            # through each other (e.g., index through middle, or thumb through
            # palm). Capsule-based, fast, fully differentiable, no GT needed.
            # Only fires when distance between non-adjacent finger bones is
            # < 2*radius + margin (~12mm by default). Helps cases where the
            # bio-mechanical angle penalty alone misses interpenetration.
            if args.lambda_collision > 0 and mano_rest_joints is not None:
                collision_loss = self_collision_loss(
                    rot_pred, mano_rest_joints,
                    capsule_radius=args.collision_radius,
                    margin=args.collision_margin)
                loss = loss + args.lambda_collision * collision_loss

            # Vertex loss: FK+LBS predicted mesh vs GT mesh (Korean MANO template)
            # Skip InterHand samples whenever IH rotation is downweighted (<1.0).
            # Reason: vertex loss uses GT rotations to build target meshes; if those
            # GT rotations are partly noisy (which is exactly why we downweight them),
            # the target meshes are wrong and the loss injects bad gradients into the
            # rotation head. Bug found 2026-05-19 audit: was only excluding at ==0.
            if args.lambda_vertex > 0 and has_rot_b.any() \
               and mano_template_verts is not None:
                vtx_mask = has_rot_b.bool()
                if args.ih_rot_weight < 1.0:
                    # Only use FreiHAND samples (ds_id=0) for vertex loss
                    vtx_mask = vtx_mask & (ds_id_b == 0).to(device)
                if vtx_mask.any():
                    vtx_loss = vertex_loss(
                        rot_pred[vtx_mask], rot_b[vtx_mask],
                        mano_template_verts, mano_blend_weights, tmpl_rest_j)
                    loss = loss + args.lambda_vertex * vtx_loss

            # M10b+: Laplacian smoothness loss (HandFI 2024 inspired)
            if args.lambda_laplacian > 0 and has_rot_b.any() \
               and mano_template_verts is not None and mano_laplacian_op is not None:
                lap_mask = has_rot_b.bool()
                if args.ih_rot_weight < 1.0:
                    lap_mask = lap_mask & (ds_id_b == 0).to(device)
                if lap_mask.any():
                    lap_loss = laplacian_loss(
                        rot_pred[lap_mask], rot_b[lap_mask],
                        mano_template_verts, mano_blend_weights, tmpl_rest_j,
                        mano_laplacian_op)
                    loss = loss + args.lambda_laplacian * lap_loss

            # Auxiliary 2D keypoint loss: force image encoder to learn hand structure
            if args.lambda_aux_2d > 0 and aux_2d_pred is not None and has_img_b.any():
                img_mask = has_img_b.bool()
                gt_2d = lm_b.view(-1, 21, 2)  # (B, 21, 2) — normalized 2D landmarks
                aux_2d_loss = F.l1_loss(aux_2d_pred[img_mask], gt_2d[img_mask])
                loss = loss + args.lambda_aux_2d * aux_2d_loss

            # v32: Auxiliary 3D position loss — force DINO to learn depth/foreshortening
            # cues. The aux_3d head predicts 3D joint positions from image features
            # alone. This does NOT change main pos_head output; it just enriches DINO
            # features so cross-attention to rot_head carries more position info.
            # Wrist-relative GT (j3d_b is already wrist-centered, in mm).
            #
            # v33: also add a bone-direction cosine term, so the model is forced to
            # produce structurally coherent 3D (correct finger geometry, not just
            # per-joint position error). Controlled by --lambda-aux-3d-bone.
            if args.lambda_aux_3d > 0 and aux_3d_pred is not None and has_img_b.any():
                img_mask = has_img_b.bool()
                gt_3d_full = j3d_b.view(-1, 21, 3)
                pred_3d_m = aux_3d_pred[img_mask]
                gt_3d_m = gt_3d_full[img_mask]
                aux_3d_loss = F.l1_loss(pred_3d_m, gt_3d_m)

                if args.lambda_aux_3d_bone > 0:
                    # MediaPipe parent-child finger chains (20 bones total)
                    bone_pairs = torch.tensor([
                        [0,1],[1,2],[2,3],[3,4],          # thumb
                        [0,5],[5,6],[6,7],[7,8],          # index
                        [0,9],[9,10],[10,11],[11,12],     # middle
                        [0,13],[13,14],[14,15],[15,16],   # ring
                        [0,17],[17,18],[18,19],[19,20],   # pinky
                    ], device=pred_3d_m.device)
                    pred_vec = pred_3d_m[:, bone_pairs[:, 1]] - pred_3d_m[:, bone_pairs[:, 0]]
                    gt_vec   = gt_3d_m[:, bone_pairs[:, 1]] - gt_3d_m[:, bone_pairs[:, 0]]
                    pred_dir = F.normalize(pred_vec, dim=-1, eps=1e-8)
                    gt_dir   = F.normalize(gt_vec, dim=-1, eps=1e-8)
                    bone_cos_loss = (1.0 - (pred_dir * gt_dir).sum(-1)).mean()
                    aux_3d_loss = aux_3d_loss + args.lambda_aux_3d_bone * bone_cos_loss

                loss = loss + args.lambda_aux_3d * aux_3d_loss

            # v41: 2D reprojection consistency loss.
            # Take pos_pred (x, y) of all 21 joints, normalize by middle-MCP
            # distance from wrist, compare to lm_b (input 2D landmarks) similarly
            # normalized. Forces predicted 3D to remain consistent with the 2D
            # landmarks the model was given. Scale normalization handles the
            # mm-vs-image-frame unit gap without needing camera intrinsics.
            if args.lambda_reproj_2d > 0:
                pred_xy = p3[:, :, :2]  # (B, 21, 2) in mm
                # Middle-MCP joint (idx 9 in MP21) used as scale anchor
                pred_scale = pred_xy[:, 9].norm(dim=-1, keepdim=True).clamp(min=1e-6)
                pred_xy_norm = pred_xy / pred_scale.unsqueeze(-1)
                lm_2d = lm_b.view(-1, 21, 2)
                lm_scale = lm_2d[:, 9].norm(dim=-1, keepdim=True).clamp(min=1e-6)
                lm_norm = lm_2d / lm_scale.unsqueeze(-1)
                reproj_loss = F.l1_loss(pred_xy_norm, lm_norm)
                loss = loss + args.lambda_reproj_2d * reproj_loss

            # v35/v36: Position distillation from HaMeR teacher (FreiHAND samples only).
            # HaMeR achieves 3.5mm PA-MPJPE on FH val vs our 7.2mm → a 2× stronger
            # teacher. NOTE: HaMeR was trained on FH train, so its predictions here
            # are partially-memorized; expect real generalization gain ~1mm.
            #
            # Bug fix 2026-05-24 (the "HaMeR mismatch"):
            #   1. HaMeR's joints are EXACTLY wrist-zero (joints - joints[:,0:1] in
            #      extract_hamer_train_joints.py). Our pos_pred is APPROXIMATELY
            #      wrist-relative but joint 0 is not strictly zero. Explicitly
            #      re-center pred to wrist before any L1/PA, so the wrist mismatch
            #      doesn't dominate the gradient.
            #   2. v35's direct L1 fights the GT position MSE (different frame).
            #      Make PA alignment the recommended path; keep direct as fallback.
            #   3. Warm up the distillation weight over first 5 epochs of Phase 2
            #      so it doesn't shock pos_head when it first unfreezes.
            if args.lambda_pos_distill > 0 and has_hamer_pos_b.any():
                hpos_mask = has_hamer_pos_b.bool()
                # Wrist-center pred so it matches HaMeR's strict wrist-zero convention
                p3_centered = p3 - p3[:, 0:1, :]
                p_sel = p3_centered[hpos_mask]
                t_sel = hamer_pos_b[hpos_mask]
                if args.pos_distill_pa_align:
                    pos_distill_loss = pa_align_distill_loss(p_sel, t_sel)
                else:
                    pos_distill_loss = F.l1_loss(p_sel, t_sel)
                # Warmup: ramp from 0 → lambda over the first 5 epochs after
                # pos_head unfreezes (Phase 2 start). Avoids shocking the head.
                if use_3phase and epoch >= args.phase2_epoch:
                    warm_epochs = 5
                    warm = min(1.0, (epoch - args.phase2_epoch + 1) / warm_epochs)
                else:
                    warm = 1.0
                loss = loss + warm * args.lambda_pos_distill * pos_distill_loss

            # v33: 2.5D heatmap loss — soft-argmax (u,v) ∈ [0,1] + relative depth.
            # GT (u,v): lm_b is already normalized 2D landmarks, but in image-frame
            # range ~[-1, +1] (verified earlier: lm.min=-5, max=5). We rescale to
            # [0, 1] for the heatmap target. GT depth: j3d_b[..., 2] (z-coord, mm).
            if args.lambda_hm25d > 0 and hm25d_pred is not None and has_img_b.any():
                img_mask = has_img_b.bool()
                # Normalize landmarks roughly to [0, 1] — same convention the
                # heatmap soft-argmax produces. Use a fixed scale: typical range
                # is [-1.5, +1.5] for normalized FreiHAND landmarks; shift+scale.
                lm_2d = lm_b.view(-1, 21, 2)
                # Normalize to [0,1] to match soft-argmax output range.
                # Data inspection: landmarks span [-5, +5] in raw form; 1st-99th
                # percentile is [-1.6, +1.3]. Use /5 to guarantee no clipping.
                gt_uv = (lm_2d + 2.5) / 5.0
                gt_uv = gt_uv.clamp(0.0, 1.0)
                hm25d_uv_loss = F.l1_loss(hm25d_pred['uv'][img_mask], gt_uv[img_mask])
                # Depth: use j3d_b z component, normalized by typical hand size
                gt_z = j3d_b.view(-1, 21, 3)[..., 2]  # (B, 21) — wrist-relative mm
                gt_z_norm = gt_z / 100.0  # rough hand-size normalization (mm → ~unit)
                hm25d_depth_loss = F.l1_loss(
                    hm25d_pred['depth'][img_mask], gt_z_norm[img_mask])
                hm25d_loss = hm25d_uv_loss + args.hm25d_depth_weight * hm25d_depth_loss
                loss = loss + args.lambda_hm25d * hm25d_loss

            # HaMeR distillation loss: geodesic(pred, hamer_pseudo) on FreiHAND samples
            cur_distill_w = get_distill_weight(epoch)
            if cur_distill_w > 0 and hamer_rot_all is not None:
                # Distillation mask: FreiHAND samples with has_rot=True (same mask as GT)
                mask_cpu = has_rot_b.bool().cpu()
                if mask_cpu.any():
                    hamer_b = hamer_rot_b[mask_cpu].to(device)
                    mask_gpu = mask_cpu.to(device)
                    distill_loss = geodesic_loss_no_wrist(rot_pred[mask_gpu], hamer_b)
                    loss = loss + cur_distill_w * distill_loss

            loss.backward()

            # Gradient norm logging (every 500 batches)
            if (batch_idx + 1) % 500 == 0:
                gn_gcn = sum(p.grad.norm().item() for p in gcn_params if p.grad is not None)
                gn_cnn = sum(p.grad.norm().item() for p in cnn_params if p.grad is not None)
                gn_rot = sum(p.grad.norm().item() for p in fusion_rot_params if p.grad is not None)
                # Bug fix 2026-05-24: also log pos_head grad — critical when
                # distillation is on (pos_head is the target of HaMeR distill loss).
                gn_pos = sum(p.grad.norm().item() for p in pos_params if p.grad is not None)
                print(f'    [grad] gcn={gn_gcn:.4f}  cnn={gn_cnn:.4f}  rot_head={gn_rot:.4f}  '
                      f'pos_head={gn_pos:.4f}  ratio_cnn/rot={gn_cnn/(gn_rot+1e-8):.2f}', flush=True)

            # Bug fix 2026-05-19: the previous global clip at 1.0 made the
            # per-group GCN clip a no-op (everything already capped) and
            # starved GCN of useful updates. Now clip per-group at sensible
            # magnitudes that match the gradient scales we observe (GCN ~thousands,
            # CNN ~tens, fusion/rot ~tens).
            if hasattr(args, 'clip_gcn') and args.clip_gcn > 0:
                torch.nn.utils.clip_grad_norm_(gcn_params, args.clip_gcn)
            torch.nn.utils.clip_grad_norm_(cnn_params, 10.0)
            torch.nn.utils.clip_grad_norm_(fusion_rot_params, 10.0)
            # Bug fix 2026-05-26: pos_head was missing from grad clip coverage.
            # When pos_head is unfrozen for distillation (--lambda-pos-distill > 0),
            # its uncapped grad spiked to 434+ at Phase 3 transition (v37/v38 both
            # exploded). pos_head gradient norms in healthy Phase 2 run ~100-200,
            # so clip at 50 catches spikes without throttling normal updates.
            torch.nn.utils.clip_grad_norm_(pos_params, 50.0)
            optimizer.step()
            total_train += loss.item() * len(lm_b)

            # Accumulate per-loss components across every batch (running sum →
            # divided by _lc_n at end of epoch for true average display).
            def _add(k, v):
                _lc_sum[k] = _lc_sum.get(k, 0.0) + float(v)
            _add('pos', loss_pos.item())
            _add('blen', loss_blen.item())
            _add('bdir', loss_bdir.item())
            if has_rot_b.any() and args.lambda_rot > 0 and 'rot_loss' in dir():
                _add('rot', rot_loss.item())
            if args.lambda_fk > 0 and 'fk_loss' in dir():
                _add('fk', fk_loss.item())
            if args.lambda_bmc > 0 and 'bmc_loss' in dir():
                _add('bmc', bmc_loss.item())
            if args.lambda_collision > 0 and 'collision_loss' in dir():
                _add('col', collision_loss.item())
            if args.lambda_vertex > 0 and 'vtx_loss' in dir():
                _add('vtx', vtx_loss.item())
            if args.lambda_aux_2d > 0 and 'aux_2d_loss' in dir():
                _add('aux2d', aux_2d_loss.item())
            if args.lambda_aux_3d > 0 and 'aux_3d_loss' in dir():
                _add('aux3d', aux_3d_loss.item())
            if args.lambda_hm25d > 0 and 'hm25d_loss' in dir():
                _add('hm25d', hm25d_loss.item())
                _add('hm25d_uv', hm25d_uv_loss.item())
                _add('hm25d_d', hm25d_depth_loss.item())
            if args.lambda_pos_distill > 0 and 'pos_distill_loss' in dir():
                _add('posdistill', pos_distill_loss.item())
            if args.lambda_reproj_2d > 0 and 'reproj_loss' in dir():
                _add('reproj2d', reproj_loss.item())
            # Audit 2026-05-26: log HaMeR rotation distill loss separately from GT rot loss
            if 'distill_loss' in dir():
                _add('rotdistill', distill_loss.item())
            _lc_n += 1
            if batch_idx == n_batches - 1:
                # Build final _lc dict as epoch averages
                _lc = {k: v / max(_lc_n, 1) for k, v in _lc_sum.items()}

        # Gate-fusion diagnostic: log per-epoch gate mean/min/max so we can
        # tell whether the model is using the image features or closing the gate.
        # Closed gate (~0) = CNN useless; open gate (~1) = CNN actively used.
        if getattr(args, 'gate_fusion', False) and hasattr(model.rot_head, 'gate_proj'):
            with torch.no_grad():
                # Sample one batch worth of gate values to characterize distribution
                gp = model.rot_head.gate_proj
                # gate = sigmoid(W·gcn_feat + b); at startup bias=2.0 → gate≈0.88
                # Just look at the bias as a quick proxy (won't drift much from start
                # if gate stays ~open; will drop sharply if gate is being shut)
                bias_mean = float(gp.bias.mean().item())
                bias_sig = float(torch.sigmoid(gp.bias).mean().item())
                weight_norm = float(gp.weight.norm().item())
                print(f'    [gate] bias_mean={bias_mean:+.3f}  sigmoid(bias)={bias_sig:.3f}  '
                      f'weight_norm={weight_norm:.3f}')

        train_loss = total_train / len(train_ds)
        if scheduler is not None:
            scheduler.step()

        # ── Validate ──────────────────────────────────────────────────
        model.eval()
        all_pred, all_gt = [], []
        all_rot_pred, all_rot_gt, all_has, all_ds = [], [], [], []

        with torch.no_grad():
            for lm_b, j3d_b, rot_b, has_rot_b, img_b, has_img_b, _hamer_b, orig_rot_b, ds_id_b, _rot_w_b, _hpos_b, _hhp_b in val_dl:
                if args.use_preextracted:
                    model_out = model(
                        lm_b.to(device), has_image=has_img_b.to(device),
                        return_rotations=True, img_features=img_b.to(device))
                else:
                    model_out = model(
                        lm_b.to(device), images=img_b.to(device),
                        has_image=has_img_b.to(device), return_rotations=True)
                pos_pred = model_out[0]
                rot_pred = model_out[1]
                all_pred.append(pos_pred.cpu())
                all_gt.append(j3d_b)
                all_rot_pred.append(rot_pred.cpu())
                all_rot_gt.append(orig_rot_b)  # always compare vs ORIGINAL GT
                all_has.append(has_rot_b)
                all_ds.append(ds_id_b)

        preds = torch.cat(all_pred).view(-1, 21, 3)
        gts   = torch.cat(all_gt).view(-1, 21, 3)
        mpjpe = (preds - gts).norm(dim=-1).mean().item()
        z_mae = (preds[:, :, 2] - gts[:, :, 2]).abs().mean().item()

        # Per-dataset MPJPE
        rot_preds = torch.cat(all_rot_pred)
        rot_gts   = torch.cat(all_rot_gt)
        has_mask  = torch.cat(all_has).bool()
        ds_ids    = torch.cat(all_ds)

        per_ds_mpjpe = {}
        for ds_val, ds_name in [(0, 'FH'), (1, 'HO'), (2, 'DX'), (3, 'IH')]:
            dm = ds_ids == ds_val
            if dm.any():
                per_ds_mpjpe[ds_name] = (preds[dm] - gts[dm]).norm(dim=-1).mean().item()

        def _rot_err(Rp, Rg):
            R_diff = Rp.transpose(-1, -2) @ Rg
            trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
            cos_angle = ((trace - 1.0) / 2.0).clamp(-1, 1)
            return torch.acos(cos_angle).mean().item() * 180 / np.pi

        def _rot_err_per_joint(Rp, Rg):
            """Return per-joint rotation error in degrees (15 joints, no wrist)."""
            R_diff = Rp.transpose(-1, -2) @ Rg
            trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
            cos_angle = ((trace - 1.0) / 2.0).clamp(-1, 1)
            return torch.acos(cos_angle).mean(dim=0) * 180 / np.pi  # (15,)

        if has_mask.any():
            rot_err_deg = _rot_err(rot_preds[has_mask][:, 1:], rot_gts[has_mask][:, 1:])
            rot_with_wrist = _rot_err(rot_preds[has_mask], rot_gts[has_mask])
        else:
            rot_err_deg = float('nan')
            rot_with_wrist = float('nan')

        # Per-dataset rotation error (no wrist)
        rot_fh = rot_ih = float('nan')
        fh_rot_mask = has_mask & (ds_ids == 0)
        ih_rot_mask = has_mask & (ds_ids == 3)
        if fh_rot_mask.any():
            rot_fh = _rot_err(rot_preds[fh_rot_mask][:, 1:], rot_gts[fh_rot_mask][:, 1:])
        if ih_rot_mask.any():
            rot_ih = _rot_err(rot_preds[ih_rot_mask][:, 1:], rot_gts[ih_rot_mask][:, 1:])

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
                'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
                'epoch': epoch, 'mpjpe': mpjpe, 'rot_err_deg': rot_err_deg,
                'gcn_hidden': args.gcn_hidden, 'hybrid': True,
            }, model_path)

        # Save best by rotation error (only if MPJPE is reasonable — avoids
        # saving early epochs where rotation is inherited but position is broken).
        # When InterHand rotation is downweighted (--ih-rot-weight < 1.0), use the
        # FreiHAND-only rotation error for selection — IH labels are partly noisy,
        # so checkpoint quality should be judged on the clean signal we trust.
        # Otherwise mixed FH+IH rot can mask real FH improvements.
        rot_for_selection = rot_fh if (
            args.ih_rot_weight < 1.0 and not np.isnan(rot_fh)
        ) else rot_err_deg
        is_best_rot = rot_for_selection < best_rot_err and mpjpe < 50.0
        if is_best_rot:
            best_rot_err = rot_for_selection
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
                'epoch': epoch, 'mpjpe': mpjpe,
                'rot_err_deg': rot_err_deg,           # combined (legacy field)
                'rot_err_fh': float(rot_fh) if not np.isnan(rot_fh) else None,
                'rot_err_ih': float(rot_ih) if not np.isnan(rot_ih) else None,
                'rot_selection_metric': 'fh_only' if rot_for_selection == rot_fh else 'combined',
                'gcn_hidden': args.gcn_hidden, 'hybrid': True,
            }, model_path_rot)

        if True:
            lr_now = optimizer.param_groups[3]['lr']  # fusion/rot LR (most informative)
            tag = ''
            if is_best and is_best_rot:
                tag = ' <- best pos+rot'
            elif is_best:
                tag = ' <- best pos'
            elif is_best_rot:
                tag = ' <- best rot'
            # Per-dataset rotation string
            rot_ds = ''
            if not np.isnan(rot_fh) or not np.isnan(rot_ih):
                rp = []
                if not np.isnan(rot_fh):
                    rp.append(f'FH={rot_fh:.1f}')
                if not np.isnan(rot_ih):
                    rp.append(f'IH={rot_ih:.1f}')
                rot_ds = f'  ({"/".join(rp)})'
            # Per-dataset MPJPE string
            mpjpe_ds = ''
            if len(per_ds_mpjpe) > 1:
                mp = [f'{k}={v:.1f}' for k, v in per_ds_mpjpe.items()]
                mpjpe_ds = f'  ({"/".join(mp)})'
            # Rot with/without wrist string
            rot_w_str = ''
            if not np.isnan(rot_with_wrist):
                rot_w_str = f'  Rot_w={rot_with_wrist:.1f}°'
            # Per-loss component string
            loss_str = ''
            if '_lc' in dir():
                lp = [f'{k}={v:.3f}' for k, v in _lc.items()]
                loss_str = f'  [{" ".join(lp)}]'
            print(f'Epoch [{epoch + 1:4d}/{total_epochs}]  '
                  f'Train: {train_loss:.1f}{loss_str}  '
                  f'MPJPE: {mpjpe:.2f}mm{mpjpe_ds}  '
                  f'Z_MAE: {z_mae:.1f}mm  '
                  f'Rot: {rot_err_deg:.1f}°{rot_ds}{rot_w_str}  '
                  f'LR: {lr_now:.2e}{tag}')

            # ── Safety monitor: detect training collapse ──────────────
            safety_halt = False
            if prev_train_loss is not None and train_loss > 3.0 * prev_train_loss:
                print(f'  !!! SAFETY: train loss jumped {prev_train_loss:.1f} → {train_loss:.1f} '
                      f'({train_loss/prev_train_loss:.1f}×) — STOPPING to protect checkpoint')
                safety_halt = True
            safety_rot_margin = getattr(args, 'safety_rot_margin', 1.0)
            # Compare against the SAME metric used for best_rot selection so the
            # safety check is internally consistent (bug fix 2026-05-19: mixing
            # rot_err_deg here with FH-only best_rot_err caused premature halts).
            if rot_for_selection > best_rot_err + safety_rot_margin and epoch > args.phase2_epoch + 5:
                print(f'  !!! SAFETY: rotation {rot_for_selection:.1f}° > best {best_rot_err:.1f}° + {safety_rot_margin}° '
                      f'(metric: {"fh_only" if rot_for_selection == rot_fh else "combined"}) — STOPPING to protect checkpoint')
                safety_halt = True
            if mpjpe > best_mpjpe + 2.0 and epoch > args.phase2_epoch + 5:
                print(f'  !!! SAFETY: MPJPE {mpjpe:.2f}mm > best {best_mpjpe:.2f}mm + 2.0mm '
                      f'— STOPPING to protect checkpoint')
                safety_halt = True
            prev_train_loss = train_loss
            if safety_halt:
                # Fallback: if no _best_rot.pth has been saved yet (e.g. specialization
                # run that never beat the seeded best), save the current state so
                # downstream eval scripts have something to load.
                if not os.path.exists(model_path_rot):
                    print(f'  Safety halt without prior best: saving current epoch '
                          f'as fallback to {model_path_rot}')
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                        'epoch': epoch + 1,
                        'mpjpe': mpjpe,
                        'rot_err_deg': rot_err_deg,
                        'rot_err_fh': rot_fh,
                        'rot_err_ih': rot_ih if 'rot_ih' in dir() else None,
                        'rot_selection_metric': 'fh_only' if rot_for_selection == rot_fh else 'combined',
                        'gcn_hidden': GCN_HIDDEN,
                        'hybrid': True,
                    }, model_path_rot)
                print(f'  Best checkpoint is safe at: {model_path_rot}')
                print(f'  Best rot: {best_rot_err:.1f}°  Best MPJPE: {best_mpjpe:.2f}mm')
                break

            # Per-joint rotation table every 10 epochs
            if (epoch + 1) % 10 == 0 or epoch == 0:
                jnames = ['I_MCP','I_PIP','I_DIP','M_MCP','M_PIP','M_DIP',
                          'P_MCP','P_PIP','P_DIP','R_MCP','R_PIP','R_DIP',
                          'T_CMC','T_MCP','T_IP']
                LOW_AXIS = {4, 6, 7, 9, 11}  # M_PIP, P_MCP, P_DIP, R_MCP, R_DIP (0-indexed in 15)
                if has_mask.any():
                    pj_all = _rot_err_per_joint(rot_preds[has_mask][:, 1:], rot_gts[has_mask][:, 1:])
                    pj_fh = _rot_err_per_joint(rot_preds[fh_rot_mask][:, 1:], rot_gts[fh_rot_mask][:, 1:]) if fh_rot_mask.any() else None
                    pj_ih = _rot_err_per_joint(rot_preds[ih_rot_mask][:, 1:], rot_gts[ih_rot_mask][:, 1:]) if ih_rot_mask.any() else None
                    header = '  Per-joint Rot°: '
                    header += ' '.join(f'{n:>6}' for n in jnames)
                    print(header)
                    line = '    ALL:          '
                    line += ' '.join(f'{pj_all[j].item():>6.1f}' for j in range(15))
                    print(line)
                    if pj_fh is not None:
                        line = '    FH:           '
                        line += ' '.join(f'{pj_fh[j].item():>6.1f}' for j in range(15))
                        print(line)
                    if pj_ih is not None:
                        line = '    IH:           '
                        line += ' '.join(f'{pj_ih[j].item():>6.1f}' for j in range(15))
                        # Mark low-axis joints
                        marks = '    low-axis:     '
                        marks += ' '.join(f'{"  ***":>6}' if j in LOW_AXIS else f'{"":>6}' for j in range(15))
                        print(line)
                        print(marks)
                # Attention entropy (uniform=3.89, peaked=low)
                if hasattr(model.rot_head, '_attn_entropy'):
                    print(f'  Attn entropy: {model.rot_head._attn_entropy:.3f}  '
                          f'(uniform={np.log(49):.2f})')

    # ── Final unconditional save (fixes bug where specialization runs that never
    # beat the seeded best_mpjpe / best_rot baseline produce no saved checkpoint) ──
    if not os.path.exists(model_path):
        print(f'  Fallback save: training completed without MPJPE improvement over '
              f'seeded baseline; saving final epoch to {model_path}')
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
            'epoch': epoch, 'mpjpe': mpjpe, 'rot_err_deg': rot_err_deg,
            'gcn_hidden': args.gcn_hidden, 'hybrid': True,
        }, model_path)
    if not os.path.exists(model_path_rot):
        print(f'  Fallback save: training completed without rotation improvement over '
              f'seeded baseline; saving final epoch to {model_path_rot}')
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
            'epoch': epoch, 'mpjpe': mpjpe,
            'rot_err_deg': rot_err_deg,
            'rot_err_fh': float(rot_fh) if not np.isnan(rot_fh) else None,
            'rot_err_ih': float(rot_ih) if not np.isnan(rot_ih) else None,
            'rot_selection_metric': 'fh_only' if rot_for_selection == rot_fh else 'combined',
            'gcn_hidden': args.gcn_hidden, 'hybrid': True,
        }, model_path_rot)

    # ── Final evaluation ──────────────────────────────────────────────
    ck = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(ck['model_state_dict'])
    model.eval()

    all_pred, all_gt = [], []
    all_rot_pred, all_rot_gt, all_has, all_ds_final = [], [], [], []
    with torch.no_grad():
        for lm_b, j3d_b, rot_b, has_rot_b, img_b, has_img_b, _hamer_b2, orig_rot_b2, ds_id_b2, _rot_w_b2, _hpos_b2, _hhp_b2 in val_dl:
            if args.use_preextracted:
                model_out = model(
                    lm_b.to(device), has_image=has_img_b.to(device),
                    return_rotations=True, img_features=img_b.to(device))
            else:
                model_out = model(
                    lm_b.to(device), images=img_b.to(device),
                    has_image=has_img_b.to(device), return_rotations=True)
            pos_pred = model_out[0]
            rot_pred = model_out[1]
            all_pred.append(pos_pred.cpu())
            all_gt.append(j3d_b)
            all_rot_pred.append(rot_pred.cpu())
            all_rot_gt.append(orig_rot_b2)
            all_has.append(has_rot_b)
            all_ds_final.append(ds_id_b2)

    preds = torch.cat(all_pred).view(-1, 21, 3)
    gts   = torch.cat(all_gt).view(-1, 21, 3)
    mpjpe = (preds - gts).norm(dim=-1).mean().item()

    rot_preds = torch.cat(all_rot_pred)
    rot_gts   = torch.cat(all_rot_gt)
    has_mask  = torch.cat(all_has).bool()
    ds_ids_final = torch.cat(all_ds_final)

    if has_mask.any():
        # Full 16-joint error for reporting
        rot_diff_all = rot_preds[has_mask].transpose(-1, -2) @ rot_gts[has_mask]
        trace_all = rot_diff_all[..., 0, 0] + rot_diff_all[..., 1, 1] + rot_diff_all[..., 2, 2]
        cos_all = ((trace_all - 1.0) / 2.0).clamp(-1, 1)
        angles_all = torch.acos(cos_all) * 180 / np.pi  # (N, 16)

        rot_err_deg = angles_all.mean().item()
        rot_err_no_wrist = angles_all[:, 1:].mean().item()

        per_joint_mean = angles_all.mean(dim=0)
        joint_names_16 = ['Wrist', 'IdxMCP', 'IdxPIP', 'IdxDIP',
                          'MidMCP', 'MidPIP', 'MidDIP',
                          'PnkMCP', 'PnkPIP', 'PnkDIP',
                          'RngMCP', 'RngPIP', 'RngDIP',
                          'ThCMC', 'ThMCP', 'ThIP']
    else:
        rot_err_deg = float('nan')
        rot_err_no_wrist = float('nan')

    # Per-dataset MPJPE (final)
    final_ds_mpjpe = {}
    for ds_val, ds_name in [(0, 'FH'), (1, 'HO'), (2, 'DX'), (3, 'IH')]:
        dm = ds_ids_final == ds_val
        if dm.any():
            final_ds_mpjpe[ds_name] = (preds[dm] - gts[dm]).norm(dim=-1).mean().item()

    # Per-dataset rotation (final, no wrist)
    final_ds_rot = {}
    for ds_val, ds_name in [(0, 'FH'), (3, 'IH')]:
        dm = has_mask & (ds_ids_final == ds_val)
        if dm.any():
            Rp = rot_preds[dm][:, 1:]
            Rg = rot_gts[dm][:, 1:]
            R_d = Rp.transpose(-1, -2) @ Rg
            tr = R_d[..., 0, 0] + R_d[..., 1, 1] + R_d[..., 2, 2]
            final_ds_rot[ds_name] = torch.acos(((tr - 1.0) / 2.0).clamp(-1, 1)).mean().item() * 180 / np.pi

    print(f'\n{"=" * 60}')
    print(f'Best MPJPE       : {best_mpjpe:.2f}mm')
    print(f'Best Rot (no wrist): {best_rot_err:.1f}°')
    print(f'Final MPJPE      : {mpjpe:.2f}mm')
    print(f'Final Rot (all)  : {rot_err_deg:.1f}°')
    print(f'Final Rot (no wrist): {rot_err_no_wrist:.1f}°')
    print(f'\nPer-dataset MPJPE:')
    for ds_name, v in final_ds_mpjpe.items():
        n = int((ds_ids_final == {'FH': 0, 'HO': 1, 'DX': 2, 'IH': 3}[ds_name]).sum())
        print(f'  MPJPE_{ds_name:<3}: {v:.2f}mm  (n={n})')
    print(f'Per-dataset Rotation (no wrist):')
    for ds_name, v in final_ds_rot.items():
        print(f'  Rot_{ds_name:<3}  : {v:.1f}°')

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
                    label=f'Best {best_rot_err:.1f}° (no wrist)')
    axes[2].set_title('Val Rotation Error (no wrist)', color='white')
    axes[2].set_xlabel('Epoch', color='gray')
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(chart_path, dpi=120, bbox_inches='tight', facecolor='#111')
    print(f'\nChart -> {chart_path}')
    print(f'Model -> {model_path}')
    print('=' * 60)


if __name__ == '__main__':
    main()
