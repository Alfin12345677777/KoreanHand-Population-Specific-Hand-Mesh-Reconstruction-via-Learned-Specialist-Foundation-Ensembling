#!/usr/bin/env python3
"""
Strict deterministic overfit audit for v14 architecture.

Tests:
  1. Direct target sanity (free learnable tensor → near-zero loss)
  2. Joint order verification
  3. LR/init sweep: LR={1e-3, 3e-4, 1e-4} × init_std={0.001, 0.01}
  4. Component comparison: rot_mlp only / attention-only (no global) / full v14
"""
import sys, os, math, json, copy, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms

# Deterministic
torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from scripts.train_hybrid_rgb_gcn import (
    HybridRGBGCN, gram_schmidt_6d, geodesic_loss_no_wrist,
    axis_angle_to_matrix, MANO16_FROM_MP21
)


# ─── Helpers ────────────────────────────────────────────────────────────────

def disable_all_dropout(module):
    for child in module.modules():
        if isinstance(child, nn.Dropout):
            child.p = 0.0

def freeze_gcn_eval(model):
    frozen = []
    for name, p in model.named_parameters():
        if any(x in name for x in ['gcn1','gcn2','gcn3','gcn4',
                                     'bn1','bn2','bn3','bn4','pos_head']):
            p.requires_grad = False
            frozen.append(name)
        elif 'cnn' in name or 'rot_head' in name:
            p.requires_grad = True
    for m in [model.gcn1, model.gcn2, model.gcn3, model.gcn4,
              model.bn1, model.bn2, model.bn3, model.bn4,
              model.drop, model.pos_head]:
        m.eval()
    return frozen

def set_train_no_stochastic(model):
    """CNN+rot_head in train mode, then disable all dropout."""
    model.cnn.train()
    model.rot_head.train()
    disable_all_dropout(model.rot_head)
    disable_all_dropout(model.cnn)

def compute_rot_deg(rot_pred, rot_gt):
    R_diff = rot_pred[:, 1:].transpose(-1, -2) @ rot_gt[:, 1:]
    trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
    angles = torch.acos(((trace - 1) / 2).clamp(-1+1e-7, 1-1e-7))
    return angles.rad2deg().mean().item()

def compute_rot_deg_all16(rot_pred, rot_gt):
    """All 16 joints including wrist."""
    R_diff = rot_pred.transpose(-1, -2) @ rot_gt
    trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
    angles = torch.acos(((trace - 1) / 2).clamp(-1+1e-7, 1-1e-7))
    return angles.rad2deg().mean(dim=0)  # (16,)

JOINT_NAMES_16 = [
    'Wrist', 'I_MCP', 'I_PIP', 'I_DIP',
    'M_MCP', 'M_PIP', 'M_DIP',
    'P_MCP', 'P_PIP', 'P_DIP',
    'R_MCP', 'R_PIP', 'R_DIP',
    'T_CMC', 'T_MCP', 'T_IP',
]


# ─── Data loading ───────────────────────────────────────────────────────────

def load_data(device, n_samples=64):
    """Load first n FreiHAND samples with ORIGINAL GT rotations (not blended)."""
    lm = np.load('data/landmarks_2d.npy').astype(np.float32)[:n_samples]
    with open('data/training_xyz.json') as f:
        xyz = json.load(f)
    j3d = np.array(xyz[:n_samples], dtype=np.float32) * 1000.0
    j3d -= j3d[:, 0:1]

    # Original GT rotations from MANO pose params (NOT blended/HaMeR)
    gt_pose = np.load('data/pose_params.npy').astype(np.float32)[:n_samples]
    gt_aa = torch.from_numpy(gt_pose.reshape(-1, 16, 3))
    rot_mat = axis_angle_to_matrix(gt_aa)

    img_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    images = []
    for i in range(n_samples):
        img = Image.open(f'data/training/rgb/{i:08d}.jpg').convert('RGB')
        images.append(img_transform(img))
    images = torch.stack(images)

    lm_t = torch.from_numpy(lm).to(device)
    rot_t = rot_mat.to(device)
    images = images.to(device)
    has_image = torch.ones(n_samples, dtype=torch.bool, device=device)
    return lm_t, rot_t, images, has_image


# ─── TEST 1: Direct target sanity ──────────────────────────────────────────

def test_direct_target(rot_t, device):
    """Optimize a free (64,16,6) tensor directly against GT. Must reach ~0."""
    print(f"\n{'='*70}")
    print(f"TEST 1: Direct target sanity — learnable (64,16,6) → gram_schmidt → loss")
    print(f"{'='*70}")

    N = rot_t.shape[0]
    # Initialize from GT's first two columns (should start near zero loss)
    gt_6d = rot_t[..., :2].reshape(N, 16, 6).clone()
    param = nn.Parameter(gt_6d + torch.randn_like(gt_6d) * 0.5)  # perturb

    optimizer = torch.optim.Adam([param], lr=5e-2)

    n_ep = 500
    for epoch in range(n_ep):
        optimizer.zero_grad()
        R_pred = gram_schmidt_6d(param)
        loss = geodesic_loss_no_wrist(R_pred, rot_t)
        loss.backward()
        optimizer.step()

        if epoch % 100 == 0 or epoch == n_ep - 1:
            with torch.no_grad():
                deg = compute_rot_deg(R_pred, rot_t)
                deg_all = compute_rot_deg_all16(R_pred, rot_t)
            print(f"  Epoch {epoch:3d}  loss={loss.item():.6f}  rot_deg={deg:.4f}°  "
                  f"wrist={deg_all[0]:.2f}°")

    with torch.no_grad():
        R_final = gram_schmidt_6d(param)
        deg = compute_rot_deg(R_final, rot_t)
        deg_all = compute_rot_deg_all16(R_final, rot_t)

    if deg < 1.0:
        print(f"\n  PASS: {deg:.4f}° — loss/metric/GT format are correct")
    else:
        print(f"\n  FAIL: {deg:.4f}° — something wrong with loss, metric, or GT format!")
        print(f"  Per-joint errors:")
        for i, name in enumerate(JOINT_NAMES_16):
            print(f"    {name:<6s}: {deg_all[i]:.4f}°")
    return deg < 1.0


# ─── TEST 2: Joint order verification ──────────────────────────────────────

def test_joint_order(rot_t, device):
    print(f"\n{'='*70}")
    print(f"TEST 2: Joint order verification")
    print(f"{'='*70}")

    print(f"\n  MANO16_FROM_MP21 = {MANO16_FROM_MP21}")
    print(f"  MANO joint order: wrist, idx1-3, mid1-3, pnk1-3, rng1-3, th1-3")
    print(f"  MP joint order:   wrist, th1-4, idx1-4, mid1-4, rng1-4, pnk1-4")
    print()

    # Check: does the mapping make sense?
    mp_names = ['wrist',
                'T_CMC','T_MCP','T_IP','T_TIP',
                'I_MCP','I_PIP','I_DIP','I_TIP',
                'M_MCP','M_PIP','M_DIP','M_TIP',
                'R_MCP','R_PIP','R_DIP','R_TIP',
                'P_MCP','P_PIP','P_DIP','P_TIP']

    print(f"  MANO → MP mapping:")
    for i, mp_idx in enumerate(MANO16_FROM_MP21):
        print(f"    MANO[{i:2d}] = {JOINT_NAMES_16[i]:<6s} ← MP[{mp_idx:2d}] = {mp_names[mp_idx]}")

    # Verify GT rotation properties
    print(f"\n  GT rotation matrix properties (sample 0):")
    for j in range(16):
        R = rot_t[0, j].cpu().numpy()
        det = np.linalg.det(R)
        orth = np.max(np.abs(R @ R.T - np.eye(3)))
        trace = np.trace(R)
        angle = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
        print(f"    {JOINT_NAMES_16[j]:<6s}: det={det:.4f}  orth_err={orth:.6f}  "
              f"angle_from_I={angle:.1f}°")

    # Per-joint GT angle from identity (averaged over all samples)
    print(f"\n  Mean GT angle from identity (all {rot_t.shape[0]} samples):")
    with torch.no_grad():
        I = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand_as(rot_t)
        trace = (rot_t * I).sum(dim=(-2, -1))  # trace via element-wise
        # Actually compute trace properly
        trace = rot_t[..., 0, 0] + rot_t[..., 1, 1] + rot_t[..., 2, 2]
        angles = torch.acos(((trace - 1) / 2).clamp(-1+1e-7, 1-1e-7)).rad2deg()
        per_joint = angles.mean(dim=0)
        for i, name in enumerate(JOINT_NAMES_16):
            flag = " *** LARGE" if per_joint[i] > 90 else ""
            print(f"    {name:<6s}: {per_joint[i]:.1f}°{flag}")


# ─── TEST 3: LR/init sweep ─────────────────────────────────────────────────

def run_overfit_variant(lm_t, rot_t, images, has_image, device,
                        lr=1e-3, init_std=0.001, n_epochs=300,
                        label="", disable_global=False, freeze_cnn=False):
    """Run one overfit variant and return final rot_deg + history."""
    torch.manual_seed(42)

    model = HybridRGBGCN(img_proj_dim=512, pretrained_cnn=True,
                         cnn_backbone='resnet50').to(device)
    freeze_gcn_eval(model)
    disable_all_dropout(model)

    # Apply init_std to rot_mlp final layer
    nn.init.normal_(model.rot_head.rot_mlp[-1].weight, std=init_std)
    with torch.no_grad():
        model.rot_head.rot_mlp[-1].bias.copy_(
            torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float32))

    if freeze_cnn:
        for p in model.cnn.parameters():
            p.requires_grad = False

    if disable_global:
        # Zero out global_proj and freeze it
        for p in model.rot_head.global_proj.parameters():
            p.data.zero_()
            p.requires_grad = False

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=lr, weight_decay=0)

    history = []
    for epoch in range(n_epochs):
        set_train_no_stochastic(model)
        optimizer.zero_grad()

        pos_pred, rot_pred = model(lm_t, images=images,
                                   has_image=has_image,
                                   return_rotations=True)
        loss = 5.0 * geodesic_loss_no_wrist(rot_pred, rot_t)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            deg = compute_rot_deg(rot_pred, rot_t)
            ent = model.rot_head._attn_entropy
        history.append((epoch, deg, ent, loss.item()))

    return history, model


def test_lr_init_sweep(lm_t, rot_t, images, has_image, device):
    print(f"\n{'='*70}")
    print(f"TEST 3: LR/init sweep — 6 configs × 300 epochs")
    print(f"{'='*70}")

    configs = [
        (1e-3, 0.001), (1e-3, 0.01),
        (3e-4, 0.001), (3e-4, 0.01),
        (1e-4, 0.001), (1e-4, 0.01),
    ]

    results = []
    for lr, std in configs:
        label = f"lr={lr:.0e}_std={std}"
        t0 = time.time()
        hist, _ = run_overfit_variant(
            lm_t, rot_t, images, has_image, device,
            lr=lr, init_std=std, n_epochs=300, label=label)
        dt = time.time() - t0

        final_deg = hist[-1][1]
        best_deg = min(h[1] for h in hist)
        best_ep = min(range(len(hist)), key=lambda i: hist[i][1])
        final_ent = hist[-1][2]

        results.append((lr, std, final_deg, best_deg, best_ep, final_ent, dt))
        print(f"  lr={lr:.0e} std={std:.3f}: "
              f"final={final_deg:.2f}° best={best_deg:.2f}°@ep{best_ep} "
              f"entropy={final_ent:.3f} ({dt:.0f}s)")

    # Print learning curves for best config
    best_cfg = min(results, key=lambda x: x[3])
    print(f"\n  Best config: lr={best_cfg[0]:.0e} std={best_cfg[1]:.3f} "
          f"→ {best_cfg[3]:.2f}°")
    return best_cfg


# ─── TEST 4: Component comparison ──────────────────────────────────────────

def test_rot_mlp_only(lm_t, rot_t, images, has_image, device, n_epochs=300):
    """Freeze CNN entirely, only train rot_mlp with fixed GCN+CNN features."""
    print(f"\n  Variant A: rot_mlp only (CNN+attention frozen)")
    torch.manual_seed(42)

    model = HybridRGBGCN(img_proj_dim=512, pretrained_cnn=True,
                         cnn_backbone='resnet50').to(device)
    freeze_gcn_eval(model)
    disable_all_dropout(model)

    # Freeze everything except rot_mlp
    for name, p in model.named_parameters():
        if 'rot_mlp' not in name:
            p.requires_grad = False

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    optimizer = torch.optim.Adam(trainable, lr=1e-3, weight_decay=0)
    print(f"    Trainable params: {n_params:,} (rot_mlp only)")

    history = []
    for epoch in range(n_epochs):
        model.rot_head.rot_mlp.train()
        optimizer.zero_grad()
        # Need to forward through whole model to get features
        with torch.no_grad():
            model.eval()
            pos_pred, rot_pred_scratch = model(lm_t, images=images,
                                                has_image=has_image,
                                                return_rotations=True)
        # But we need grad through rot_mlp, so redo just the rot_head part
        model.rot_head.rot_mlp.train()
        pos_pred, rot_pred = model(lm_t, images=images, has_image=has_image,
                                   return_rotations=True)
        loss = 5.0 * geodesic_loss_no_wrist(rot_pred, rot_t)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            deg = compute_rot_deg(rot_pred, rot_t)
        history.append((epoch, deg))

    final = history[-1][1]
    best = min(h[1] for h in history)
    best_ep = min(range(len(history)), key=lambda i: history[i][1])
    print(f"    Result: final={final:.2f}° best={best:.2f}°@ep{best_ep}")
    return history


def test_components(lm_t, rot_t, images, has_image, device):
    print(f"\n{'='*70}")
    print(f"TEST 4: Component comparison — 300 epochs each")
    print(f"{'='*70}")

    # A: rot_mlp only
    hist_mlp = test_rot_mlp_only(lm_t, rot_t, images, has_image, device)

    # B: Full v14 without global residual
    print(f"\n  Variant B: v14 attention WITHOUT global residual")
    t0 = time.time()
    hist_nogl, _ = run_overfit_variant(
        lm_t, rot_t, images, has_image, device,
        lr=1e-3, init_std=0.001, n_epochs=300,
        disable_global=True)
    dt = time.time() - t0
    final_b = hist_nogl[-1][1]
    best_b = min(h[1] for h in hist_nogl)
    best_b_ep = min(range(len(hist_nogl)), key=lambda i: hist_nogl[i][1])
    print(f"    Result: final={final_b:.2f}° best={best_b:.2f}°@ep{best_b_ep} ({dt:.0f}s)")

    # C: Full v14 (reference, same as LR sweep best)
    print(f"\n  Variant C: Full v14 (reference)")
    t0 = time.time()
    hist_full, model_full = run_overfit_variant(
        lm_t, rot_t, images, has_image, device,
        lr=1e-3, init_std=0.001, n_epochs=300)
    dt = time.time() - t0
    final_c = hist_full[-1][1]
    best_c = min(h[1] for h in hist_full)
    best_c_ep = min(range(len(hist_full)), key=lambda i: hist_full[i][1])
    print(f"    Result: final={final_c:.2f}° best={best_c:.2f}°@ep{best_c_ep} ({dt:.0f}s)")

    # D: Full v14 with frozen CNN (only rot_head trains, but all of rot_head)
    print(f"\n  Variant D: v14 with frozen CNN (rot_head only)")
    t0 = time.time()
    hist_frozen_cnn, _ = run_overfit_variant(
        lm_t, rot_t, images, has_image, device,
        lr=1e-3, init_std=0.001, n_epochs=300,
        freeze_cnn=True)
    dt = time.time() - t0
    final_d = hist_frozen_cnn[-1][1]
    best_d = min(h[1] for h in hist_frozen_cnn)
    best_d_ep = min(range(len(hist_frozen_cnn)), key=lambda i: hist_frozen_cnn[i][1])
    print(f"    Result: final={final_d:.2f}° best={best_d:.2f}°@ep{best_d_ep} ({dt:.0f}s)")

    # Summary table
    print(f"\n  {'Variant':<35s} {'Final':>8s} {'Best':>8s} {'@Epoch':>7s}")
    print(f"  {'-'*35} {'-'*8} {'-'*8} {'-'*7}")
    best_mlp = min(h[1] for h in hist_mlp)
    best_mlp_ep = min(range(len(hist_mlp)), key=lambda i: hist_mlp[i][1])
    print(f"  {'A: rot_mlp only':<35s} {hist_mlp[-1][1]:8.2f} {best_mlp:8.2f} {best_mlp_ep:7d}")
    print(f"  {'B: v14 no global residual':<35s} {final_b:8.2f} {best_b:8.2f} {best_b_ep:7d}")
    print(f"  {'C: Full v14':<35s} {final_c:8.2f} {best_c:8.2f} {best_c_ep:7d}")
    print(f"  {'D: v14 frozen CNN':<35s} {final_d:8.2f} {best_d:8.2f} {best_d_ep:7d}")

    return model_full


# ─── Per-joint breakdown ───────────────────────────────────────────────────

def per_joint_breakdown(model, lm_t, rot_t, images, has_image, device):
    print(f"\n{'='*70}")
    print(f"Per-joint error breakdown (final model)")
    print(f"{'='*70}")

    model.eval()
    with torch.no_grad():
        _, rot_pred = model(lm_t, images=images, has_image=has_image,
                            return_rotations=True)
        per_joint = compute_rot_deg_all16(rot_pred, rot_t)

    for i, name in enumerate(JOINT_NAMES_16):
        bar = '#' * int(per_joint[i] / 2)
        print(f"  {name:<6s}: {per_joint[i]:6.2f}°  {bar}")


# ─── Main ──────────────────────────────────────────────────────────────────

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Using ORIGINAL GT rotations (not blended/HaMeR)")
    print(f"All stochasticity disabled. weight_decay=0. No scheduler.")

    lm_t, rot_t, images, has_image = load_data(device, n_samples=64)
    print(f"Data: {lm_t.shape[0]} samples, rot={rot_t.shape}, images={images.shape}")

    # ── Test 1: Direct target sanity ──
    sanity_ok = test_direct_target(rot_t, device)

    # ── Test 2: Joint order ──
    test_joint_order(rot_t, device)

    if not sanity_ok:
        print("\n!!! WARNING: Direct target test did not converge — check loss/GT")

    # ── Test 3: LR/init sweep ──
    best_cfg = test_lr_init_sweep(lm_t, rot_t, images, has_image, device)

    # ── Test 4: Component comparison ──
    model = test_components(lm_t, rot_t, images, has_image, device)

    # ── Per-joint breakdown ──
    per_joint_breakdown(model, lm_t, rot_t, images, has_image, device)

    print(f"\n{'='*70}")
    print(f"AUDIT COMPLETE")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
