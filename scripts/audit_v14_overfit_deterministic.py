#!/usr/bin/env python3
"""
Deterministic 64-sample overfit test for v14 architecture.

All stochasticity disabled:
  - No landmark augmentation
  - No image ColorJitter / RandomGrayscale
  - No img_dropout
  - No weighted/random sampler (sequential DataLoader)
  - All Dropout layers disabled (model.eval for frozen modules, manual disable for rot_head)
  - Deterministic CUDA ops
  - Frozen GCN/pos in eval mode (stable BatchNorm + no Dropout)

Logs: rot_deg curve, attention entropy, gradient ratios, ablation tests.
"""
import sys, os, math, json, copy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms

# Deterministic everything
torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

from scripts.train_hybrid_rgb_gcn import (
    HybridRGBGCN, gram_schmidt_6d, geodesic_loss_no_wrist,
    axis_angle_to_matrix, MANO16_FROM_MP21
)


def disable_all_dropout(module):
    """Recursively set all Dropout layers to p=0 (no-op)."""
    for child in module.modules():
        if isinstance(child, nn.Dropout):
            child.p = 0.0


def freeze_gcn_eval(model):
    """Freeze GCN + pos_head params and put them in eval mode."""
    frozen_names = []
    for name, p in model.named_parameters():
        if any(x in name for x in ['gcn1', 'gcn2', 'gcn3', 'gcn4',
                                     'bn1', 'bn2', 'bn3', 'bn4',
                                     'pos_head']):
            p.requires_grad = False
            frozen_names.append(name)
        elif 'cnn' in name or 'rot_head' in name:
            p.requires_grad = True
    # Eval mode for frozen modules: stable BatchNorm + no Dropout
    for m in [model.gcn1, model.gcn2, model.gcn3, model.gcn4,
              model.bn1, model.bn2, model.bn3, model.bn4,
              model.drop, model.pos_head]:
        m.eval()
    return frozen_names


def compute_grad_table(model):
    """Compute per-module gradient norms and ratios."""
    module_grads = {}
    for name, p in model.named_parameters():
        if p.grad is None or not p.requires_grad:
            continue
        if 'rot_head' in name:
            if 'q_proj' in name:         mod = 'rot_head.q_proj'
            elif 'k_proj' in name:       mod = 'rot_head.k_proj'
            elif 'v_proj' in name:       mod = 'rot_head.v_proj'
            elif 'out_proj' in name:     mod = 'rot_head.out_proj'
            elif 'joint_embed' in name:  mod = 'rot_head.joint_embed'
            elif 'global_proj' in name:  mod = 'rot_head.global_proj'
            elif 'rot_mlp' in name:      mod = 'rot_head.rot_mlp'
            elif 'attn_logit_scale' in name: mod = 'rot_head.attn_scale'
            else:                        mod = 'rot_head.other'
        elif 'cnn' in name:
            mod = 'cnn'
        else:
            mod = 'other'

        if mod not in module_grads:
            module_grads[mod] = {'grad_sq': 0.0, 'param_sq': 0.0}
        module_grads[mod]['grad_sq'] += p.grad.norm().item() ** 2
        module_grads[mod]['param_sq'] += p.norm().item() ** 2

    rows = []
    for mod in sorted(module_grads.keys()):
        gn = module_grads[mod]['grad_sq'] ** 0.5
        pn = module_grads[mod]['param_sq'] ** 0.5
        ratio = gn / (pn + 1e-8)
        rows.append((mod, gn, pn, ratio))
    return rows


def print_grad_table(rows):
    print(f"  {'Module':<30s} {'grad_norm':>10s}  {'param_norm':>10s}  {'ratio':>10s}")
    print(f"  {'-'*30} {'-'*10}  {'-'*10}  {'-'*10}")
    for mod, gn, pn, ratio in rows:
        flag = ' *** DEAD' if ratio < 1e-6 else ''
        print(f"  {mod:<30s} {gn:10.4f}  {pn:10.4f}  {ratio:10.7f}{flag}")


def compute_rot_deg(rot_pred, rot_gt):
    """Geodesic angle error in degrees, joints 1-15 (skip wrist)."""
    R_diff = rot_pred[:, 1:].transpose(-1, -2) @ rot_gt[:, 1:]
    trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
    angles = torch.acos(((trace - 1) / 2).clamp(-1+1e-7, 1-1e-7))
    return angles.rad2deg().mean().item()


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ── Load 64 deterministic samples ────────────────────────────────
    lm = np.load('data/landmarks_2d.npy').astype(np.float32)[:64]
    with open('data/training_xyz.json') as f:
        xyz = json.load(f)
    j3d_all = np.array(xyz, dtype=np.float32) * 1000.0
    j3d_all -= j3d_all[:, 0:1]
    j3d = j3d_all[:64]

    rot_targets = np.load('data/rotation_targets_blended.npy').astype(np.float32)[:64]
    if rot_targets.ndim == 4 and rot_targets.shape[-2:] == (3, 3):
        rot_mat = torch.from_numpy(rot_targets)
    else:
        rot_mat = axis_angle_to_matrix(torch.from_numpy(rot_targets))

    # Deterministic image loading — no augmentation, just resize + normalize
    img_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    images = []
    for i in range(64):
        img = Image.open(f'data/training/rgb/{i:08d}.jpg').convert('RGB')
        images.append(img_transform(img))
    images = torch.stack(images)

    lm_t = torch.from_numpy(lm).to(device)
    rot_t = rot_mat.to(device)
    images = images.to(device)
    has_image = torch.ones(64, dtype=torch.bool, device=device)

    # ── Build model ──────────────────────────────────────────────────
    model = HybridRGBGCN(img_proj_dim=512, pretrained_cnn=True,
                         cnn_backbone='resnet50').to(device)

    # Freeze GCN + pos_head, put in eval mode
    frozen_names = freeze_gcn_eval(model)

    # Disable ALL Dropout (including rot_head's attn_drop and MLP dropout)
    disable_all_dropout(model)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in trainable)
    print(f"Model: {n_total:,} total params, {n_train:,} trainable")
    print(f"Frozen: {len(frozen_names)} param groups (GCN + pos_head)")
    print(f"All Dropout disabled: p=0")
    print(f"Frozen modules in eval mode: BN uses running stats, no stochasticity")

    # Check initial attention scale
    scale_val = model.rot_head.attn_logit_scale.exp().item()
    print(f"Initial attention scale: {scale_val:.4f} (was 0.0884)")

    optimizer = torch.optim.Adam(trainable, lr=3e-3)

    N_EPOCHS = 200
    print(f"\n{'='*70}")
    print(f"DETERMINISTIC OVERFIT: 64 samples, {N_EPOCHS} epochs, lr=3e-3")
    print(f"{'='*70}")

    history = []

    for epoch in range(N_EPOCHS):
        # Train mode for CNN + rot_head only; frozen modules stay eval
        model.cnn.train()
        model.rot_head.train()
        # Re-disable dropout in rot_head after .train() reactivates it
        disable_all_dropout(model.rot_head)

        optimizer.zero_grad()
        pos_pred, rot_pred = model(lm_t, images=images,
                                   has_image=has_image,
                                   return_rotations=True)

        rot_loss = geodesic_loss_no_wrist(rot_pred, rot_t)
        loss = 5.0 * rot_loss
        loss.backward()

        # Get attention entropy
        attn_entropy = model.rot_head._attn_entropy
        attn_scale = model.rot_head.attn_logit_scale.exp().item()

        rot_deg = compute_rot_deg(rot_pred, rot_t)
        history.append((epoch, rot_deg, attn_entropy, attn_scale, loss.item()))

        if epoch % 25 == 0 or epoch == N_EPOCHS - 1:
            max_entropy = math.log(49)
            pct_uniform = attn_entropy / max_entropy * 100

            print(f"\nEpoch {epoch:3d}  rot_deg={rot_deg:.2f}°  "
                  f"loss={loss.item():.4f}  "
                  f"entropy={attn_entropy:.3f}/{max_entropy:.3f} ({pct_uniform:.1f}% uniform)  "
                  f"scale={attn_scale:.4f}")

            rows = compute_grad_table(model)
            print_grad_table(rows)

        optimizer.step()

    # ── Final summary ────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"OVERFIT RESULT: {history[0][1]:.1f}° → {history[-1][1]:.2f}° in {N_EPOCHS} epochs")
    if history[-1][1] < 3.0:
        print("PASS — model can overfit small batch")
    elif history[-1][1] < 8.0:
        print("MARGINAL — learning but slowly")
    else:
        print("FAIL — cannot overfit 64 samples")
    print(f"{'='*70}")

    # ── Entropy curve ────────────────────────────────────────────────
    print(f"\n--- Rotation & Entropy Curve ---")
    print(f"{'Epoch':>5s} {'rot_deg':>8s} {'entropy':>8s} {'%unif':>7s} {'scale':>8s}")
    for ep, rd, ent, sc, lo in history[::10]:
        print(f"{ep:5d} {rd:8.2f} {ent:8.3f} {ent/math.log(49)*100:6.1f}% {sc:8.4f}")
    ep, rd, ent, sc, lo = history[-1]
    print(f"{ep:5d} {rd:8.2f} {ent:8.3f} {ent/math.log(49)*100:6.1f}% {sc:8.4f}")

    # ── Ablation: zero attention vs zero joint_embed ─────────────────
    print(f"\n{'='*70}")
    print(f"ABLATION: Effect of zeroing attention / joint_embed")
    print(f"{'='*70}")

    model_copy = copy.deepcopy(model)
    model_copy.eval()

    with torch.no_grad():
        # Baseline
        _, rot_base = model_copy(lm_t, images=images, has_image=has_image,
                                  return_rotations=True)
        base_deg = compute_rot_deg(rot_base, rot_t)

        # Ablation 1: Zero out cross-attention output (keep global_proj)
        # Temporarily hook out_proj to return zeros
        orig_out_proj_weight = model_copy.rot_head.out_proj.weight.data.clone()
        orig_out_proj_bias = model_copy.rot_head.out_proj.bias.data.clone()
        model_copy.rot_head.out_proj.weight.data.zero_()
        model_copy.rot_head.out_proj.bias.data.zero_()
        _, rot_no_attn = model_copy(lm_t, images=images, has_image=has_image,
                                     return_rotations=True)
        noattn_deg = compute_rot_deg(rot_no_attn, rot_t)
        model_copy.rot_head.out_proj.weight.data.copy_(orig_out_proj_weight)
        model_copy.rot_head.out_proj.bias.data.copy_(orig_out_proj_bias)

        # Ablation 2: Zero out joint_embed
        if model_copy.rot_head.joint_embed is not None:
            orig_embed = model_copy.rot_head.joint_embed.weight.data.clone()
            model_copy.rot_head.joint_embed.weight.data.zero_()
            _, rot_no_embed = model_copy(lm_t, images=images, has_image=has_image,
                                         return_rotations=True)
            noembed_deg = compute_rot_deg(rot_no_embed, rot_t)
            model_copy.rot_head.joint_embed.weight.data.copy_(orig_embed)
        else:
            noembed_deg = base_deg

        # Ablation 3: Zero out ALL image features (no CNN contribution)
        _, rot_no_img = model_copy(lm_t, images=torch.zeros_like(images),
                                    has_image=torch.zeros(64, dtype=torch.bool, device=device),
                                    return_rotations=True)
        noimg_deg = compute_rot_deg(rot_no_img, rot_t)

    print(f"  Baseline (full model):        {base_deg:.2f}°")
    print(f"  Zero cross-attention output:  {noattn_deg:.2f}°  (delta={noattn_deg - base_deg:+.2f}°)")
    print(f"  Zero joint_embed:             {noembed_deg:.2f}°  (delta={noembed_deg - base_deg:+.2f}°)")
    print(f"  Zero ALL image features:      {noimg_deg:.2f}°  (delta={noimg_deg - base_deg:+.2f}°)")
    print()
    if abs(noimg_deg - base_deg) < 0.5:
        print("  WARNING: Zeroing images has <0.5° effect — image path may not be contributing!")
    if abs(noattn_deg - base_deg) < 0.5:
        print("  WARNING: Zeroing attention has <0.5° effect — cross-attention may be dead!")
    if abs(noembed_deg - base_deg) < 0.5:
        print("  NOTE: Joint_embed has <0.5° effect (may be OK if attention itself is working)")

    # ── Per-joint error breakdown ────────────────────────────────────
    print(f"\n--- Per-Joint Error (final model) ---")
    with torch.no_grad():
        _, rot_final = model_copy(lm_t, images=images, has_image=has_image,
                                   return_rotations=True)
        R_diff = rot_final[:, 1:].transpose(-1, -2) @ rot_t[:, 1:]
        trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
        angles = torch.acos(((trace - 1) / 2).clamp(-1+1e-7, 1-1e-7)).rad2deg()
        per_joint = angles.mean(dim=0)
        joint_names = ['I_MCP','I_PIP','I_DIP','M_MCP','M_PIP','M_DIP',
                       'P_MCP','P_PIP','P_DIP','R_MCP','R_PIP','R_DIP',
                       'T_MCP','T_PIP','T_DIP']
        for i, (name, deg) in enumerate(zip(joint_names, per_joint)):
            print(f"  {name:<6s}: {deg:.1f}°")


if __name__ == '__main__':
    main()
