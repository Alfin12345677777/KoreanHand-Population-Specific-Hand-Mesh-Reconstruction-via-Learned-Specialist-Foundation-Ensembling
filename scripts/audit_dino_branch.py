#!/usr/bin/env python3
"""
Audit: Is the DINOv2 image branch actually contributing to predictions?

Tests:
1. Feature norms at each stage (CNN output, projected, cross-attn, fused)
2. Prediction comparison: RGB vs zero images vs shuffled vs no-image
3. Ablation: zero cross-attention, zero image tokens, zero joint features
"""

import os
import sys
import json
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from scripts.train_hybrid_rgb_gcn import HybridRGBGCN, GCN_HIDDEN


def load_model(checkpoint_path, device):
    sd = torch.load(os.path.join(PROJECT_ROOT, checkpoint_path), map_location='cpu')
    if 'model_state_dict' in sd:
        ck = sd
        sd = ck['model_state_dict']
    else:
        ck = {}
    gcn_hidden = ck.get('gcn_hidden', GCN_HIDDEN)
    img_proj_dim = sd['rot_head.k_proj.weight'].shape[0]
    in_dim = sd['rot_head.rot_mlp.0.weight'].shape[1]
    base_fused = gcn_hidden + img_proj_dim
    ief_iters = 3 if in_dim == base_fused + 6 else 1
    has_mean_rot = 'rot_head.mean_rot' in sd
    residual = has_mean_rot and not torch.allclose(
        sd['rot_head.mean_rot'].cpu(),
        torch.eye(3).unsqueeze(0).expand(16, -1, -1))

    model = HybridRGBGCN(
        gcn_hidden=gcn_hidden,
        cnn_backbone='dinov2_s',
        img_proj_dim=img_proj_dim,
        ief_iters=ief_iters,
        residual_rot=residual,
    ).to(device)
    model.load_state_dict(sd, strict=False)
    if residual and has_mean_rot:
        model.rot_head.mean_rot.data.copy_(sd['rot_head.mean_rot'])
    model.eval()
    epoch = ck.get('epoch', '?')
    print(f"Model loaded (epoch {epoch}), ief_iters={ief_iters}, residual={residual}")
    print(f"  img_proj_dim={img_proj_dim}, gcn_hidden={gcn_hidden}")
    return model


def load_eval_data(device, n_samples=100):
    """Load first n_samples from FreiHAND eval set."""
    eval_dir = os.path.join(PROJECT_ROOT, 'data', 'FreiHAND_eval')

    # GT 2D landmarks
    with open(os.path.join(eval_dir, 'evaluation_K.json')) as f:
        K_list = json.load(f)
    with open(os.path.join(eval_dir, 'evaluation_xyz.json')) as f:
        xyz_list = json.load(f)

    gt_lm_2d = []
    for i in range(n_samples):
        K = np.array(K_list[i])
        xyz = np.array(xyz_list[i])
        proj = (K @ xyz.T).T
        uv = proj[:, :2] / proj[:, 2:3]
        gt_lm_2d.append(uv)
    gt_lm_2d = np.array(gt_lm_2d, dtype=np.float32)

    # Normalize
    wrist = gt_lm_2d[:, 0:1, :]
    lm_centered = gt_lm_2d - wrist
    scale = np.linalg.norm(lm_centered[:, 12, :], axis=-1, keepdims=True)
    scale = np.maximum(scale, 1e-6)
    lm_normed = lm_centered / scale[:, :, np.newaxis]
    lm_flat = lm_normed.reshape(n_samples, -1).astype(np.float32)

    # Load images
    img_dir = os.path.join(eval_dir, 'evaluation', 'rgb')
    if not os.path.exists(img_dir):
        img_dir = os.path.join(eval_dir, 'rgb')

    from torchvision import transforms
    from PIL import Image

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    imgs = []
    img_files = sorted(os.listdir(img_dir))
    for i in range(n_samples):
        img = Image.open(os.path.join(img_dir, img_files[i])).convert('RGB')
        imgs.append(transform(img))
    images = torch.stack(imgs)

    return torch.from_numpy(lm_flat).to(device), images.to(device)


def audit_feature_norms(model, lm, images, device):
    """Check feature norms at each stage of the image pipeline."""
    print("\n" + "=" * 70)
    print("AUDIT 1: Feature norms at each stage")
    print("=" * 70)

    B = lm.shape[0]
    model.eval()

    with torch.no_grad():
        # GCN forward
        h = model._gcn_forward(lm)
        print(f"\n  GCN output h:        shape={tuple(h.shape)}, "
              f"norm={h.norm(dim=-1).mean():.4f}, "
              f"min={h.min():.4f}, max={h.max():.4f}")

        # CNN forward
        img_norm = (images - model.img_mean) / model.img_std
        feat_maps = model.cnn(img_norm)
        print(f"  CNN feat_maps:       shape={tuple(feat_maps.shape)}, "
              f"norm={feat_maps.flatten(2).norm(dim=-1).mean():.4f}, "
              f"min={feat_maps.min():.4f}, max={feat_maps.max():.4f}")

        # Cross-attention internals
        rot_head = model.rot_head
        spatial = feat_maps.flatten(2).permute(0, 2, 1)  # (B, S, C)
        Q = rot_head.q_proj(h)
        K = rot_head.k_proj(spatial)
        V = rot_head.v_proj(spatial)

        print(f"  Q (from GCN):        shape={tuple(Q.shape)}, norm={Q.norm(dim=-1).mean():.4f}")
        print(f"  K (from CNN):        shape={tuple(K.shape)}, norm={K.norm(dim=-1).mean():.4f}")
        print(f"  V (from CNN):        shape={tuple(V.shape)}, norm={V.norm(dim=-1).mean():.4f}")

        if rot_head.spatial_pe is not None:
            S = K.shape[1]
            K_pe = K + rot_head.spatial_pe[:S].unsqueeze(0)
            print(f"  K + pos_embed:       norm={K_pe.norm(dim=-1).mean():.4f}")
            print(f"  spatial_pe:          norm={rot_head.spatial_pe[:S].norm(dim=-1).mean():.4f}")

        if rot_head.joint_embed is not None:
            Q_je = Q + rot_head.joint_embed.weight.unsqueeze(0)
            print(f"  Q + joint_embed:     norm={Q_je.norm(dim=-1).mean():.4f}")
            print(f"  joint_embed:         norm={rot_head.joint_embed.weight.norm(dim=-1).mean():.4f}")

        # Full cross-attention output
        has_image = torch.ones(B, dtype=torch.bool, device=device)
        img_per_joint = rot_head._cross_attention(h, feat_maps, has_image)
        print(f"\n  img_per_joint (attn out): shape={tuple(img_per_joint.shape)}, "
              f"norm={img_per_joint.norm(dim=-1).mean():.4f}, "
              f"min={img_per_joint.min():.4f}, max={img_per_joint.max():.4f}")

        # No-image: zero feat_maps
        feat_maps_zero = torch.zeros_like(feat_maps)
        has_image_false = torch.zeros(B, dtype=torch.bool, device=device)
        img_per_joint_zero = rot_head._cross_attention(h, feat_maps_zero, has_image_false)
        print(f"  img_per_joint (no img):   shape={tuple(img_per_joint_zero.shape)}, "
              f"norm={img_per_joint_zero.norm(dim=-1).mean():.4f}")

        # Zero feat_maps but has_image=True (to see if cross-attn on zeros gives non-zero)
        img_per_joint_zero_true = rot_head._cross_attention(h, feat_maps_zero, has_image)
        print(f"  img_per_joint (zero+True): "
              f"norm={img_per_joint_zero_true.norm(dim=-1).mean():.4f}")

        # Global projection
        global_feat = feat_maps.mean(dim=[2, 3])
        global_proj = rot_head.global_proj(global_feat)
        print(f"\n  global_feat (CNN avg):    norm={global_feat.norm(dim=-1).mean():.4f}")
        print(f"  global_proj (projected):  norm={global_proj.norm(dim=-1).mean():.4f}")

        # Fused features
        base_fused = torch.cat([h, img_per_joint], dim=-1)
        print(f"\n  base_fused [gcn|img]:     shape={tuple(base_fused.shape)}")
        print(f"    gcn part norm:          {h.norm(dim=-1).mean():.4f}")
        print(f"    img part norm:          {img_per_joint.norm(dim=-1).mean():.4f}")
        print(f"    ratio img/gcn:          {img_per_joint.norm(dim=-1).mean() / h.norm(dim=-1).mean():.4f}")

        # Attention entropy
        entropy = rot_head._attn_entropy
        n_spatial = feat_maps.shape[2] * feat_maps.shape[3]
        uniform_entropy = np.log(n_spatial)
        print(f"\n  Attention entropy:        {entropy:.4f} (uniform={uniform_entropy:.2f})")
        print(f"  Entropy ratio:            {entropy/uniform_entropy:.2%} of uniform")


def audit_prediction_comparison(model, lm, images, device):
    """Compare predictions across input modes."""
    print("\n" + "=" * 70)
    print("AUDIT 2: Prediction comparison across input modes")
    print("=" * 70)

    B = lm.shape[0]
    model.eval()

    with torch.no_grad():
        # Mode A: GT landmarks + real images
        has_true = torch.ones(B, dtype=torch.bool, device=device)
        has_false = torch.zeros(B, dtype=torch.bool, device=device)

        pos_a, rot_a = model(lm, images=images, has_image=has_true, return_rotations=True)

        # Mode B: GT landmarks + no images
        pos_b, rot_b = model(lm, has_image=has_false, return_rotations=True)

        # Mode C: GT landmarks + zero images (has_image=True but blank)
        zero_imgs = torch.zeros_like(images)
        pos_c, rot_c = model(lm, images=zero_imgs, has_image=has_true, return_rotations=True)

        # Mode D: GT landmarks + shuffled images
        perm = torch.randperm(B)
        shuffled_imgs = images[perm]
        pos_d, rot_d = model(lm, images=shuffled_imgs, has_image=has_true, return_rotations=True)

        # Mode E: GT landmarks + random noise images
        random_imgs = torch.randn_like(images) * 0.5 + 0.5
        pos_e, rot_e = model(lm, images=random_imgs, has_image=has_true, return_rotations=True)

    # Compare rotations
    def rot_diff(r1, r2):
        """Mean geodesic distance in degrees."""
        R = r1 @ r2.transpose(-1, -2)
        trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
        cos_angle = (trace - 1) / 2
        cos_angle = cos_angle.clamp(-1, 1)
        return torch.acos(cos_angle).mean().item() * 180 / np.pi

    def pos_diff(p1, p2):
        """Mean L2 distance in mm."""
        return (p1 - p2).norm(dim=-1).mean().item()

    print(f"\n  {'Comparison':<40s} {'Rot diff (°)':>12s} {'Pos diff (mm)':>14s}")
    print(f"  {'-'*66}")
    print(f"  {'A (RGB) vs B (no image)':<40s} {rot_diff(rot_a, rot_b):>12.6f} {pos_diff(pos_a, pos_b):>14.6f}")
    print(f"  {'A (RGB) vs C (zero image, has=True)':<40s} {rot_diff(rot_a, rot_c):>12.6f} {pos_diff(pos_a, pos_c):>14.6f}")
    print(f"  {'A (RGB) vs D (shuffled images)':<40s} {rot_diff(rot_a, rot_d):>12.6f} {pos_diff(pos_a, pos_d):>14.6f}")
    print(f"  {'A (RGB) vs E (random noise images)':<40s} {rot_diff(rot_a, rot_e):>12.6f} {pos_diff(pos_a, pos_e):>14.6f}")
    print(f"  {'B (no image) vs C (zero image)':<40s} {rot_diff(rot_b, rot_c):>12.6f} {pos_diff(pos_b, pos_c):>14.6f}")

    # Check if predictions are EXACTLY identical (bit-for-bit)
    print(f"\n  Bit-exact checks:")
    print(f"    rot A == rot B (RGB vs no-img):    {torch.equal(rot_a, rot_b)}")
    print(f"    pos A == pos B (RGB vs no-img):    {torch.equal(pos_a, pos_b)}")
    print(f"    rot B == rot C (no-img vs zero):   {torch.equal(rot_b, rot_c)}")

    # Max element-wise difference
    print(f"\n  Max element-wise rotation difference (A vs B): {(rot_a - rot_b).abs().max():.10f}")
    print(f"  Max element-wise position difference (A vs B): {(pos_a - pos_b).abs().max():.10f}")


def audit_ablation(model, lm, images, device):
    """Surgically ablate different components."""
    print("\n" + "=" * 70)
    print("AUDIT 3: Surgical ablation of image pathway components")
    print("=" * 70)

    B = lm.shape[0]
    model.eval()

    with torch.no_grad():
        h = model._gcn_forward(lm)
        has_true = torch.ones(B, dtype=torch.bool, device=device)

        # Normal forward
        img_norm = (images - model.img_mean) / model.img_std
        feat_maps_real = model.cnn(img_norm)

        # Normal rotation
        rot_normal = model.rot_head(h, feat_maps_real, has_true)

        # Ablation 1: Zero out img_per_joint after cross-attention
        # (manually run rot_head with zeroed image features)
        rot_head = model.rot_head
        img_pj_real = rot_head._cross_attention(h, feat_maps_real, has_true)

        # Manually run with zeroed img_per_joint
        img_pj_zero = torch.zeros_like(img_pj_real)
        base_fused_zero = torch.cat([h, img_pj_zero], dim=-1)
        base_16_zero = base_fused_zero[:, rot_head.mano16_idx]

        cur_rot_zero = rot_head.mean_rot.unsqueeze(0).expand(B, -1, -1, -1)
        for ief_iter in range(rot_head.ief_iters):
            cur_6d = cur_rot_zero[..., :2].transpose(-1, -2).reshape(B, 16, 6)
            mlp_input = torch.cat([base_16_zero, cur_6d], dim=-1)
            from scripts.train_hybrid_rgb_gcn import gram_schmidt_6d
            delta_6d = rot_head.rot_mlp(mlp_input)
            delta_rot = gram_schmidt_6d(delta_6d)
            cur_rot_zero = delta_rot @ cur_rot_zero
        rot_ablated_img = cur_rot_zero

        # Ablation 2: Zero out GCN features, keep image
        gcn_zero = torch.zeros_like(h)
        img_pj_from_zero_gcn = rot_head._cross_attention(gcn_zero, feat_maps_real, has_true)
        base_fused_no_gcn = torch.cat([gcn_zero, img_pj_from_zero_gcn], dim=-1)
        base_16_no_gcn = base_fused_no_gcn[:, rot_head.mano16_idx]
        cur_rot_no_gcn = rot_head.mean_rot.unsqueeze(0).expand(B, -1, -1, -1)
        for ief_iter in range(rot_head.ief_iters):
            cur_6d = cur_rot_no_gcn[..., :2].transpose(-1, -2).reshape(B, 16, 6)
            mlp_input = torch.cat([base_16_no_gcn, cur_6d], dim=-1)
            delta_6d = rot_head.rot_mlp(mlp_input)
            delta_rot = gram_schmidt_6d(delta_6d)
            cur_rot_no_gcn = delta_rot @ cur_rot_no_gcn
        rot_ablated_gcn = cur_rot_no_gcn

    def rot_diff(r1, r2):
        R = r1 @ r2.transpose(-1, -2)
        trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
        cos_angle = ((trace - 1) / 2).clamp(-1, 1)
        return torch.acos(cos_angle).mean().item() * 180 / np.pi

    print(f"\n  {'Ablation':<50s} {'Rot diff from normal (°)':>25s}")
    print(f"  {'-'*75}")
    print(f"  {'Zero img_per_joint (keep GCN)':<50s} {rot_diff(rot_normal, rot_ablated_img):>25.6f}")
    print(f"  {'Zero GCN features (keep img)':<50s} {rot_diff(rot_normal, rot_ablated_gcn):>25.6f}")

    # Check norms
    print(f"\n  Feature norms in fused vector (first 5 samples):")
    base_fused_real = torch.cat([h, img_pj_real], dim=-1)
    gcn_dim = h.shape[-1]
    img_dim = img_pj_real.shape[-1]
    for i in range(min(5, B)):
        gcn_n = base_fused_real[i, :, :gcn_dim].norm(dim=-1).mean().item()
        img_n = base_fused_real[i, :, gcn_dim:].norm(dim=-1).mean().item()
        print(f"    Sample {i}: GCN norm={gcn_n:.4f}, IMG norm={img_n:.4f}, ratio={img_n/(gcn_n+1e-8):.4f}")


def audit_weight_magnitudes(model):
    """Check if cross-attention weights have been learned or are near init."""
    print("\n" + "=" * 70)
    print("AUDIT 4: Cross-attention weight magnitudes (learned vs init?)")
    print("=" * 70)

    rot_head = model.rot_head
    for name in ['q_proj', 'k_proj', 'v_proj', 'out_proj', 'global_proj']:
        layer = getattr(rot_head, name)
        if hasattr(layer, 'weight'):
            w = layer.weight
            print(f"  {name:20s}  shape={str(tuple(w.shape)):>20s}  "
                  f"norm={w.norm():.4f}  mean={w.mean():.6f}  std={w.std():.6f}")
            if hasattr(layer, 'bias') and layer.bias is not None:
                b = layer.bias
                print(f"  {'  .bias':20s}  shape={str(tuple(b.shape)):>20s}  "
                      f"norm={b.norm():.4f}  mean={b.mean():.6f}  std={b.std():.6f}")

    # Check attn_logit_scale
    scale = rot_head.attn_logit_scale
    print(f"\n  attn_logit_scale:    value={scale.item():.4f}  "
          f"exp(scale)={scale.exp().item():.4f}  "
          f"(effective temp = 1/exp(scale) = {1/scale.exp().item():.6f})")

    # Check rot_mlp first layer to see input contribution pattern
    mlp_w = rot_head.rot_mlp[0].weight  # First linear layer
    gcn_dim = model.rot_head.q_proj.in_features
    total_in = mlp_w.shape[1]
    # For IEF: input is [gcn(H) | img(proj_dim) | 6D_rot(6)]
    # but only MANO16 joints, so dims are at joint level
    print(f"\n  rot_mlp[0] input dim: {total_in}")
    print(f"    Expected: gcn_dim({gcn_dim}) + img_proj_dim + 6 (IEF rot feedback)")

    img_proj_dim = rot_head.out_proj.out_features
    print(f"    gcn_dim={gcn_dim}, img_proj_dim={img_proj_dim}")

    # Weight magnitude for GCN vs IMG input columns
    gcn_cols = mlp_w[:, :gcn_dim]
    img_cols = mlp_w[:, gcn_dim:gcn_dim + img_proj_dim]
    rot_cols = mlp_w[:, gcn_dim + img_proj_dim:]
    print(f"\n  rot_mlp[0] weight sensitivity by input group:")
    print(f"    GCN columns [{0}:{gcn_dim}]:          "
          f"mean_abs={gcn_cols.abs().mean():.6f}  norm={gcn_cols.norm():.4f}")
    print(f"    IMG columns [{gcn_dim}:{gcn_dim+img_proj_dim}]:          "
          f"mean_abs={img_cols.abs().mean():.6f}  norm={img_cols.norm():.4f}")
    print(f"    ROT columns [{gcn_dim+img_proj_dim}:{total_in}]:  "
          f"mean_abs={rot_cols.abs().mean():.6f}  norm={rot_cols.norm():.4f}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str,
                        default='models/semgcn_KoManoNet_v19_bestrot_13p8_SAFE.pth')
    parser.add_argument('--n-samples', type=int, default=100)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    model = load_model(args.checkpoint, device)
    lm, images = load_eval_data(device, n_samples=args.n_samples)
    print(f"Loaded {lm.shape[0]} samples, images {images.shape}")

    audit_feature_norms(model, lm, images, device)
    audit_prediction_comparison(model, lm, images, device)
    audit_ablation(model, lm, images, device)
    audit_weight_magnitudes(model)

    print("\n" + "=" * 70)
    print("AUDIT COMPLETE")
    print("=" * 70)
