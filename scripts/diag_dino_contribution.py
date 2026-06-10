"""
Diagnostic: Does DINOv2/RGB actually contribute to rotation predictions?

Runs v22 checkpoint in 4 modes:
  (a) Normal RGB + GT 2D landmarks
  (b) Zero RGB (all zeros) + GT 2D landmarks
  (c) Shuffled RGB (random permutation) + GT 2D landmarks
  (d) No images (images=None) + GT 2D landmarks

Compares mean geodesic rotation error for each mode.
Also prints cross-attention weight norms.
"""

import os, sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))

from train_hybrid_rgb_gcn import HybridRGBGCN, axis_angle_to_matrix

# ── Config ──────────────────────────────────────────────────────────────────
CKPT_PATH = os.path.join(PROJECT_ROOT, 'models', 'semgcn_hybrid_v22_dino_vertex_best_rot.pth')
LM_PATH = os.path.join(PROJECT_ROOT, 'data', 'landmarks_2d.npy')
ROT_PATH = os.path.join(PROJECT_ROOT, 'data', 'pose_params.npy')
IMG_DIR = os.path.join(PROJECT_ROOT, 'data', 'FreiHAND_eval', 'evaluation', 'rgb')
N_BASE = 32560
N_VAL = 3256
N_SAMPLES = 50  # first 50 val indices
DEVICE = 'cuda'

# ── Load checkpoint & detect architecture ────────────────────────────────────
print("=" * 70)
print("DIAGNOSTIC: DINOv2/RGB Contribution Check (v22)")
print("=" * 70)

ck = torch.load(CKPT_PATH, map_location='cpu', weights_only=False)
sd = ck.get('model_state_dict', ck)

# Detect architecture from checkpoint
gcn_hidden = ck.get('gcn_hidden', 450)
print(f"\nArchitecture detection:")
print(f"  gcn_hidden = {gcn_hidden}")

# Check IEF: rot_mlp.0.weight shape → (256, fused_dim)
rot_mlp0_shape = sd['rot_head.rot_mlp.0.weight'].shape
fused_dim = rot_mlp0_shape[1]
print(f"  rot_head.rot_mlp.0.weight shape = {rot_mlp0_shape}")

# Check CNN backbone type
if 'rot_head.k_proj.weight' in sd:
    img_dim = sd['rot_head.k_proj.weight'].shape[1]
    print(f"  rot_head.k_proj.weight shape = {sd['rot_head.k_proj.weight'].shape} → img_dim={img_dim}")
    if img_dim == 384:
        cnn_backbone = 'dinov2_s'
    elif img_dim == 768:
        cnn_backbone = 'dinov2_b'
    elif img_dim == 2048:
        cnn_backbone = 'resnet50'
    else:
        cnn_backbone = 'resnet18'
    print(f"  cnn_backbone = {cnn_backbone}")

# Detect img_proj_dim from q_proj output dim
img_proj_dim = sd['rot_head.q_proj.weight'].shape[0]
print(f"  img_proj_dim (attn_dim) = {img_proj_dim}")

# Check IEF iters: if fused_dim = gcn_hidden + img_proj_dim + 6, then IEF
expected_no_ief = gcn_hidden + img_proj_dim
expected_ief = gcn_hidden + img_proj_dim + 6
if fused_dim == expected_ief:
    ief_iters = ck.get('ief_iters', 3)  # default to 3 if not stored
    print(f"  IEF detected: fused_dim={fused_dim} = {gcn_hidden}+{img_proj_dim}+6")
    print(f"  ief_iters = {ief_iters}")
elif fused_dim == expected_no_ief:
    ief_iters = 1
    print(f"  No IEF: fused_dim={fused_dim} = {gcn_hidden}+{img_proj_dim}")
else:
    ief_iters = ck.get('ief_iters', 1)
    print(f"  fused_dim={fused_dim} (unexpected, using ief_iters={ief_iters})")

# Check residual_rot: mean_rot should be non-identity
mean_rot = sd.get('rot_head.mean_rot', None)
if mean_rot is not None:
    is_identity = torch.allclose(mean_rot, torch.eye(3).unsqueeze(0).expand(16, -1, -1), atol=1e-4)
    residual_rot = not is_identity
    print(f"  residual_rot = {residual_rot} (mean_rot {'is' if is_identity else 'is NOT'} identity)")
else:
    residual_rot = False
    print(f"  residual_rot = False (no mean_rot buffer)")

# ── Build model ──────────────────────────────────────────────────────────────
print(f"\nBuilding model: gcn_hidden={gcn_hidden}, backbone={cnn_backbone}, "
      f"img_proj_dim={img_proj_dim}, ief_iters={ief_iters}, residual_rot={residual_rot}")

gate_fusion = any('rot_head.gate_proj' in k for k in sd.keys())
aux_2d_head = any('rot_head.aux_2d_proj' in k for k in sd.keys())

model = HybridRGBGCN(
    gcn_hidden=gcn_hidden,
    img_proj_dim=img_proj_dim,
    pretrained_cnn=False,  # we'll load weights from checkpoint
    cnn_backbone=cnn_backbone,
    ief_iters=ief_iters,
    residual_rot=residual_rot,
    gate_fusion=gate_fusion,
    aux_2d_head=aux_2d_head,
)

# Load state dict
missing, unexpected = model.load_state_dict(sd, strict=False)
if missing:
    print(f"  Missing keys: {missing}")
if unexpected:
    print(f"  Unexpected keys: {unexpected}")
print(f"  Model loaded successfully.")

model.to(DEVICE)
model.eval()

# ── Load data ────────────────────────────────────────────────────────────────
print(f"\nLoading data...")
lm_all = np.load(LM_PATH)
rot_all = np.load(ROT_PATH)
print(f"  landmarks shape: {lm_all.shape}")
print(f"  pose_params shape: {rot_all.shape}")

# Val split
rng = np.random.RandomState(42)
perm = rng.permutation(N_BASE)
val_idx = perm[:N_VAL]
val_idx_sorted = np.sort(val_idx)

# Take first 50 val indices
sample_idx = val_idx_sorted[:N_SAMPLES]
print(f"  Using {N_SAMPLES} val samples, indices: {sample_idx[:10]}... to {sample_idx[-1]}")

# Landmarks
lm = lm_all[sample_idx]  # (50, 21, 2) or (50, 42)
if lm.ndim == 3:
    lm = lm.reshape(-1, 42)
lm_tensor = torch.tensor(lm, dtype=torch.float32).to(DEVICE)
print(f"  landmarks tensor: {lm_tensor.shape}")

# GT rotations (axis-angle → rotation matrix)
rot_aa = rot_all[sample_idx]  # (50, 48)
rot_aa_tensor = torch.tensor(rot_aa, dtype=torch.float32).to(DEVICE)
# Reshape to (50, 16, 3) for axis_angle_to_matrix
rot_aa_16 = rot_aa_tensor.reshape(-1, 16, 3)
gt_rot = axis_angle_to_matrix(rot_aa_16)  # (50, 16, 3, 3)
print(f"  GT rotation matrices: {gt_rot.shape}")

# Load images
print(f"\nLoading {N_SAMPLES} images from {IMG_DIR}...")
img_transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),  # converts to [0, 1]
])

images = []
for idx in sample_idx:
    img_path = os.path.join(IMG_DIR, f'{idx:08d}.jpg')
    if not os.path.exists(img_path):
        # Try .png
        img_path = os.path.join(IMG_DIR, f'{idx:08d}.png')
    img = Image.open(img_path).convert('RGB')
    img_t = img_transform(img)
    images.append(img_t)
images_tensor = torch.stack(images).to(DEVICE)  # (50, 3, 224, 224)
print(f"  Images tensor: {images_tensor.shape}, range [{images_tensor.min():.3f}, {images_tensor.max():.3f}]")


# ── Geodesic error computation ──────────────────────────────────────────────
def compute_geodesic_error(R_pred, R_gt, skip_wrist=True):
    """
    Compute per-joint geodesic error in degrees.
    R_pred, R_gt: (B, 16, 3, 3)
    Returns: mean error (degrees), per-joint errors (16,) in degrees
    """
    R_diff = R_pred.transpose(-1, -2) @ R_gt
    trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
    cos_angle = ((trace - 1.0) / 2.0).clamp(-1 + 1e-7, 1 - 1e-7)
    angles_rad = torch.acos(cos_angle)  # (B, 16)
    angles_deg = angles_rad * 180.0 / np.pi

    per_joint = angles_deg.mean(dim=0)  # (16,)
    if skip_wrist:
        mean_err = angles_deg[:, 1:].mean().item()  # skip wrist
    else:
        mean_err = angles_deg.mean().item()
    return mean_err, per_joint


# ── Run 4 modes ─────────────────────────────────────────────────────────────
print(f"\n{'=' * 70}")
print("Running forward pass in 4 modes...")
print(f"{'=' * 70}")

results = {}

with torch.no_grad():
    # (a) Normal RGB + GT 2D landmarks
    print("\n[Mode A] Normal RGB + GT landmarks...")
    has_image = torch.ones(N_SAMPLES, dtype=torch.bool, device=DEVICE)
    out_a = model(lm_tensor, images_tensor, has_image, return_rotations=True)
    rot_a = out_a[1]
    err_a, pj_a = compute_geodesic_error(rot_a, gt_rot)
    results['A: Normal RGB'] = (err_a, pj_a)
    print(f"  Mean geodesic error (no wrist): {err_a:.2f} deg")

    # (b) Zero RGB + GT 2D landmarks
    print("\n[Mode B] Zero RGB + GT landmarks...")
    zero_images = torch.zeros_like(images_tensor)
    out_b = model(lm_tensor, zero_images, has_image, return_rotations=True)
    rot_b = out_b[1]
    err_b, pj_b = compute_geodesic_error(rot_b, gt_rot)
    results['B: Zero RGB'] = (err_b, pj_b)
    print(f"  Mean geodesic error (no wrist): {err_b:.2f} deg")

    # (c) Shuffled RGB + GT 2D landmarks
    print("\n[Mode C] Shuffled RGB + GT landmarks...")
    perm_idx = torch.randperm(N_SAMPLES)
    shuffled_images = images_tensor[perm_idx]
    out_c = model(lm_tensor, shuffled_images, has_image, return_rotations=True)
    rot_c = out_c[1]
    err_c, pj_c = compute_geodesic_error(rot_c, gt_rot)
    results['C: Shuffled RGB'] = (err_c, pj_c)
    print(f"  Mean geodesic error (no wrist): {err_c:.2f} deg")

    # (d) No images (images=None)
    print("\n[Mode D] No images (None) + GT landmarks...")
    has_no_image = torch.zeros(N_SAMPLES, dtype=torch.bool, device=DEVICE)
    out_d = model(lm_tensor, images_tensor, has_no_image, return_rotations=True)
    rot_d = out_d[1]
    err_d, pj_d = compute_geodesic_error(rot_d, gt_rot)
    results['D: No images'] = (err_d, pj_d)
    print(f"  Mean geodesic error (no wrist): {err_d:.2f} deg")


# ── Comparison table ────────────────────────────────────────────────────────
print(f"\n{'=' * 70}")
print("COMPARISON TABLE: Mean Geodesic Error (degrees, wrist excluded)")
print(f"{'=' * 70}")
print(f"{'Mode':<25} {'Error (deg)':>12} {'vs Normal':>12} {'Delta':>10}")
print(f"{'-' * 59}")
for name, (err, _) in results.items():
    delta = err - err_a
    pct = (delta / err_a * 100) if err_a != 0 else 0
    print(f"{name:<25} {err:>12.2f} {err_a:>12.2f} {delta:>+10.2f} ({pct:>+.1f}%)")

# Per-joint breakdown
JOINT_NAMES = ['Wrist', 'I_MCP', 'I_PIP', 'I_DIP', 'M_MCP', 'M_PIP', 'M_DIP',
               'P_MCP', 'P_PIP', 'P_DIP', 'R_MCP', 'R_PIP', 'R_DIP',
               'T_CMC', 'T_MCP', 'T_DIP']

print(f"\n{'=' * 70}")
print("PER-JOINT GEODESIC ERROR (degrees)")
print(f"{'=' * 70}")
header = f"{'Joint':<10}"
for name in results:
    short = name.split(':')[0]
    header += f" {short:>10}"
header += f" {'A-D diff':>10}"
print(header)
print(f"{'-' * (10 + 11 * (len(results) + 1))}")

for j in range(16):
    row = f"{JOINT_NAMES[j]:<10}"
    vals = []
    for name, (_, pj) in results.items():
        val = pj[j].item()
        vals.append(val)
        row += f" {val:>10.1f}"
    # Diff between A and D
    diff = vals[0] - vals[3]
    row += f" {diff:>+10.1f}"
    print(row)


# ── Cross-attention weight norms ─────────────────────────────────────────────
print(f"\n{'=' * 70}")
print("CROSS-ATTENTION WEIGHT NORMS (from checkpoint)")
print(f"{'=' * 70}")

weight_keys = [
    'rot_head.q_proj.weight',
    'rot_head.k_proj.weight',
    'rot_head.v_proj.weight',
    'rot_head.out_proj.weight',
    'rot_head.global_proj.0.weight',
]

for key in weight_keys:
    if key in sd:
        w = sd[key]
        norm = w.norm().item()
        frob = w.norm(p='fro').item()
        mean_abs = w.abs().mean().item()
        print(f"  {key:<40} shape={str(list(w.shape)):>15}  "
              f"L2={norm:>8.4f}  Frobenius={frob:>8.4f}  mean|w|={mean_abs:.6f}")
    else:
        print(f"  {key:<40} NOT FOUND")

# Also check attention logit scale
if 'rot_head.attn_logit_scale' in sd:
    s = sd['rot_head.attn_logit_scale'].item()
    print(f"\n  rot_head.attn_logit_scale = {s:.4f} (effective temp = {np.exp(s):.4f})")

# Check if mean_rot is loaded
if 'rot_head.mean_rot' in sd:
    mr = sd['rot_head.mean_rot']
    print(f"\n  rot_head.mean_rot: shape={list(mr.shape)}, "
          f"max deviation from identity = {(mr - torch.eye(3).unsqueeze(0)).abs().max():.4f}")


# ── Summary ──────────────────────────────────────────────────────────────────
print(f"\n{'=' * 70}")
print("SUMMARY")
print(f"{'=' * 70}")
diff_zero = err_b - err_a
diff_shuffle = err_c - err_a
diff_none = err_d - err_a
print(f"  Normal RGB error:       {err_a:.2f} deg")
print(f"  Zero RGB error:         {err_b:.2f} deg  (delta: {diff_zero:+.2f} deg, {diff_zero/err_a*100:+.1f}%)")
print(f"  Shuffled RGB error:     {err_c:.2f} deg  (delta: {diff_shuffle:+.2f} deg, {diff_shuffle/err_a*100:+.1f}%)")
print(f"  No images error:        {err_d:.2f} deg  (delta: {diff_none:+.2f} deg, {diff_none/err_a*100:+.1f}%)")
print()
if abs(diff_none) < 1.0:
    print("  ** CONCLUSION: DINOv2/RGB has NEGLIGIBLE contribution (<1 deg difference).")
    print("     The model is essentially ignoring RGB features for rotation prediction.")
elif diff_none > 3.0:
    print("  ** CONCLUSION: DINOv2/RGB has SIGNIFICANT contribution (>3 deg difference).")
    print("     RGB features are being used meaningfully for rotation prediction.")
else:
    print(f"  ** CONCLUSION: DINOv2/RGB has MODERATE contribution ({diff_none:.1f} deg difference).")
    print("     RGB features provide some benefit but GCN dominates.")

print(f"\n{'=' * 70}")
print("Done.")
