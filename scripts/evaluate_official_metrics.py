#!/usr/bin/env python3
"""
Compute official hand pose/mesh metrics for paper reporting.

SOTA-comparable metrics (2D GT landmarks input):
  PA-MPJPE  — Procrustes-Aligned Mean Per Joint Position Error (mm)
  Raw MPJPE — Mean Per Joint Position Error without alignment (mm)

Internal metrics (Korean-shaped MANO template, not comparable to FreiHAND leaderboard):
  PA-MPVPE (Korean MANO)  — Procrustes-Aligned Mean Per Vertex Position Error (mm)
  F@5mm  (Korean MANO)    — Fraction of vertices within 5mm after alignment
  F@15mm (Korean MANO)    — Fraction of vertices within 15mm after alignment

NOTE: 2D landmarks used as input are GT (from FreiHAND annotations), not detected.
      This means PA-MPJPE measures the 3D lifting quality only, not end-to-end from images.
      For fair SOTA comparison, results should be reported as "GT 2D input" or with
      a detected-landmarks ablation.

Usage:
  python scripts/evaluate_official_metrics.py
  python scripts/evaluate_official_metrics.py --checkpoint models/semgcn_hybrid_v19_ief_best_rot.pth
"""
import os, sys, json, argparse, time
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))

from train_hybrid_rgb_gcn import HybridRGBGCN
from train_semgcn_dualhead import axis_angle_to_matrix
from generate_korean_mano_mesh import (load_korean_mano_template, forward_kinematics,
                                        lbs_skinning)

# Must match training script exactly
N_FREI_BASE = 32560
N_FREI_AUG_COPIES = 4
RANDOM_SEED = 42


def procrustes_align(S, T):
    """
    Procrustes: find s, R, t that minimizes ||s*R*S + t - T||^2.
    S, T: (N, 3)
    Returns aligned S.
    """
    mu_s = S.mean(axis=0)
    mu_t = T.mean(axis=0)
    s_c = S - mu_s
    t_c = T - mu_t

    H = s_c.T @ t_c
    U, D, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    sign = np.diag([1, 1, np.sign(d)])
    R = Vt.T @ sign @ U.T

    var_s = (s_c ** 2).sum()
    s = (D * np.diag(sign)).sum() / var_s

    t = mu_t - s * (R @ mu_s)
    aligned = s * (S @ R.T) + t
    return aligned


def compute_mesh_from_rotations(template, rotations):
    """
    Batch-free: (16, 3, 3) rotations -> (778, 3) posed vertices in mm.
    """
    world_T, posed_j = forward_kinematics(rotations, template['J'])
    posed_v = lbs_skinning(template['v_template'], template['weights'],
                           world_T, template['J'])
    return posed_v * 1000, posed_j * 1000  # meters -> mm


def f_score(errors, threshold):
    """Fraction of errors below threshold."""
    return (errors < threshold).mean()


def get_frei_val_indices(n_total):
    """
    Reproduce the exact same val split as train_hybrid_rgb_gcn.py.

    Training uses RandomState(42) permutation of N_FREI_BASE=32560 base poses,
    takes the first 10% (3256 bases) as val. Each base has 4 augmentation copies
    (i, i+32560, i+65120, i+97680). Val includes ALL copies of val bases.

    For evaluation we only use the ORIGINAL (non-augmented) val indices [0, N_FREI_BASE).
    """
    assert n_total >= N_FREI_BASE, \
        f'Expected at least {N_FREI_BASE} samples, got {n_total}'

    n_copies = n_total // N_FREI_BASE
    print(f'  Dataset: {n_total} total, {N_FREI_BASE} base poses, {n_copies}x copies')
    assert n_total == N_FREI_BASE * n_copies, \
        f'Dataset size {n_total} is not a multiple of N_FREI_BASE={N_FREI_BASE}'

    rng = np.random.RandomState(RANDOM_SEED)
    frei_base_perm = rng.permutation(N_FREI_BASE)
    n_frei_val = max(1, int(0.1 * N_FREI_BASE))  # 3256
    frei_val_bases = set(frei_base_perm[:n_frei_val])

    # Only use original (non-augmented) val indices for clean evaluation
    val_indices = sorted([b for b in range(N_FREI_BASE) if b in frei_val_bases])

    print(f'  Val split: {len(val_indices)} original base poses '
          f'(RandomState({RANDOM_SEED}), first {n_frei_val} of permutation)')
    return val_indices


def detect_architecture(sd, gcn_hidden=450, img_proj_dim=128):
    """
    Detect IEF iterations and residual rotation from checkpoint state dict keys.

    IEF detection: rot_mlp[0].weight input dim is (gcn_hidden + img_proj_dim + 6) for IEF,
                   (gcn_hidden + img_proj_dim) without IEF. The +6 is the 6D rotation feedback.
    Residual detection: rot_head.mean_rot is non-identity if residual_rot was used.
    """
    ief_iters = 1
    residual_rot = False

    base_fused_dim = gcn_hidden + img_proj_dim  # 578 for default settings

    # Detect IEF from rot_mlp input dimension
    for k, v in sd.items():
        if 'rot_head.rot_mlp.0.weight' in k:
            in_dim = v.shape[1]
            if in_dim == base_fused_dim + 6:  # +6 for 6D rotation feedback
                ief_iters = 3  # default IEF iterations
            break

    # Detect residual rotation from mean_rot buffer
    for k, v in sd.items():
        if 'rot_head.mean_rot' in k:
            # If mean_rot is not identity, residual_rot was used
            identity = torch.eye(3).unsqueeze(0).expand(16, -1, -1)
            if not torch.allclose(v.cpu(), identity, atol=1e-4):
                residual_rot = True
            break

    return ief_iters, residual_rot


def load_model_from_checkpoint(ckpt_path, device, ief_iters_override=None, pos_rgb_residual_override=None):
    """Load model with automatic architecture detection and detailed key reporting.

    Args:
        ief_iters_override: if provided, overrides auto-detected ief_iters
            (auto-detection defaults to 3 for any IEF model, but models trained
            with --ief-iters 5 need this override to 5).
        pos_rgb_residual_override: if provided, overrides auto-detection of
            pos_rgb_residual. Default behavior: auto-detect from state dict
            (True if any 'pos_head_rgb' keys are present).
    """
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    ck_name = os.path.basename(ckpt_path)
    sd = ck['model_state_dict']

    # Detect backbone
    has_dino = any('cnn.backbone' in k for k in sd.keys())
    if has_dino:
        # Detect ViT-S (384) vs ViT-B (768) from embed dim
        for k, v in sd.items():
            if 'cnn.backbone.blocks.0.attn.qkv.weight' in k:
                backbone = 'dinov2_b' if v.shape[1] == 768 else 'dinov2_s'
                break
        else:
            backbone = 'dinov2_s'
    else:
        backbone = 'resnet50'

    # Detect img_proj_dim
    img_proj_dim = 128
    for k, v in sd.items():
        if 'rot_head.q_proj.weight' in k:
            img_proj_dim = v.shape[0]
            break

    # Detect IEF and residual rotation
    gcn_hidden = ck.get('gcn_hidden', 450)
    ief_iters, residual_rot = detect_architecture(sd, gcn_hidden, img_proj_dim)
    if ief_iters_override is not None:
        ief_iters = ief_iters_override

    # Auto-detect pos_rgb_residual from state dict (M11+ models)
    has_pos_rgb = any('pos_head_rgb' in k for k in sd.keys())
    pos_rgb_residual = pos_rgb_residual_override if pos_rgb_residual_override is not None else has_pos_rgb

    # Detect gated fusion and aux heads from checkpoint keys
    gate_fusion = any('rot_head.gate_proj' in k for k in sd.keys())
    aux_2d_head = any('rot_head.aux_2d_proj' in k for k in sd.keys())
    aux_3d_head = any('rot_head.aux_3d_proj' in k for k in sd.keys())
    heatmap_25d = any('rot_head.heatmap_25d_proj' in k for k in sd.keys())

    print(f'\n  Checkpoint: {ck_name}')
    print(f'    Epoch: {ck.get("epoch", "?")}, '
          f'Rot: {ck.get("rot_err_deg", "?")}, '
          f'MPJPE: {ck.get("mpjpe", "?")}')
    print(f'    Backbone: {backbone}, img_proj_dim: {img_proj_dim}')
    print(f'    IEF iters: {ief_iters}, residual_rot: {residual_rot}')
    if gate_fusion or aux_2d_head or aux_3d_head or heatmap_25d:
        print(f'    gate_fusion={gate_fusion} aux_2d={aux_2d_head} '
              f'aux_3d={aux_3d_head} hm25d={heatmap_25d}')

    print(f'    pos_rgb_residual: {pos_rgb_residual}')

    model = HybridRGBGCN(
        gcn_hidden=ck.get('gcn_hidden', 450),
        img_proj_dim=img_proj_dim,
        cnn_backbone=backbone,
        ief_iters=ief_iters,
        residual_rot=residual_rot,
        gate_fusion=gate_fusion,
        aux_2d_head=aux_2d_head,
        aux_3d_head=aux_3d_head,
        heatmap_25d_head=heatmap_25d,
        pos_rgb_residual=pos_rgb_residual,
    ).to(device)

    # Load state dict with detailed reporting
    new_sd = model.state_dict()
    loaded_keys = []
    skipped_missing = []  # in checkpoint but not in model
    skipped_shape = []    # shape mismatch
    missing_in_ckpt = []  # in model but not in checkpoint

    for k in sd:
        if k not in new_sd:
            skipped_missing.append(k)
        elif sd[k].shape != new_sd[k].shape:
            skipped_shape.append((k, sd[k].shape, new_sd[k].shape))
        else:
            new_sd[k] = sd[k]
            loaded_keys.append(k)

    for k in new_sd:
        if k not in sd:
            missing_in_ckpt.append(k)

    model.load_state_dict(new_sd)
    model.eval()

    print(f'    Loaded: {len(loaded_keys)}/{len(sd)} checkpoint keys')

    if skipped_missing:
        print(f'    Skipped (not in model): {len(skipped_missing)}')
        for k in skipped_missing:
            print(f'      - {k}')

    if skipped_shape:
        print(f'    Skipped (shape mismatch): {len(skipped_shape)}')
        for k, ck_shape, model_shape in skipped_shape:
            print(f'      - {k}: ckpt {list(ck_shape)} vs model {list(model_shape)}')

    if missing_in_ckpt:
        n_buffers = sum(1 for k in missing_in_ckpt
                       if 'num_batches_tracked' in k or 'running_' in k)
        n_other = len(missing_in_ckpt) - n_buffers
        if n_other > 0:
            print(f'    Missing from checkpoint (using init): {n_other}')
            for k in missing_in_ckpt:
                if 'num_batches_tracked' not in k and 'running_' not in k:
                    print(f'      - {k}')

    total_skipped = len(skipped_missing) + len(skipped_shape)
    if total_skipped > 0:
        print(f'    WARNING: {total_skipped} keys skipped — results may be unreliable!')

    return model, ck, ck_name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--split', type=str, default='val',
                        choices=['val', 'all'])
    parser.add_argument('--no-images', action='store_true',
                        help='Disable image input (landmark-only ablation). '
                             'Tests GCN contribution without DINOv2 features.')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── Load data ────────────────────────────────────────────────────
    lm = np.load(os.path.join(PROJECT_ROOT, 'data', 'landmarks_2d.npy')).astype(np.float32)
    with open(os.path.join(PROJECT_ROOT, 'data', 'training_xyz.json')) as f:
        xyz = json.load(f)
    j3d = np.array(xyz, dtype=np.float32) * 1000.0  # mm
    j3d -= j3d[:, 0:1]

    gt_pose = np.load(os.path.join(PROJECT_ROOT, 'data', 'pose_params.npy')).astype(np.float32)
    gt_rot_all = axis_angle_to_matrix(
        torch.from_numpy(gt_pose.reshape(-1, 16, 3))).numpy()

    n_total = len(lm)
    print(f'Data loaded: {n_total} total samples')

    # ── Compute val split (must match training script exactly) ───────
    if args.split == 'val':
        indices = get_frei_val_indices(n_total)
    else:
        indices = list(range(N_FREI_BASE))
        print(f'All original base poses: {len(indices)} (no augmented copies)')

    # ── Load Korean-shaped MANO template ─────────────────────────────
    template = load_korean_mano_template()
    print(f'  Template: {len(template["v_template"])} verts (Korean-shaped MANO)')

    # ── Load model ───────────────────────────────────────────────────
    ckpt_path = args.checkpoint
    if not ckpt_path:
        candidates = [
            'semgcn_hybrid_v19_ief_best_rot.pth',
            'semgcn_hybrid_v19_ief.pth',
            'semgcn_hybrid_v18_dino_frozen.pth',
            'semgcn_hybrid_v18_dino_frozen_best_rot.pth',
        ]
        for c in candidates:
            p = os.path.join(PROJECT_ROOT, 'models', c)
            if os.path.exists(p):
                ckpt_path = p
                break

    if not ckpt_path:
        print('ERROR: No checkpoint found. Specify with --checkpoint')
        sys.exit(1)

    model, ck, ck_name = load_model_from_checkpoint(ckpt_path, device)

    # ── Load images if available ─────────────────────────────────────
    from torchvision import transforms as T
    from PIL import Image
    img_dir = os.path.join(PROJECT_ROOT, 'data', 'training', 'rgb')
    has_images = os.path.isdir(img_dir) and not args.no_images
    if args.no_images:
        print(f'  Images: DISABLED (--no-images, landmark-only ablation)')
        print(f'  Input: GT 2D landmarks ONLY (no RGB, tests GCN without DINOv2)')
    else:
        print(f'  Images: {"available" if has_images else "NOT available (landmark-only mode)"}')
        print(f'  Input: GT 2D landmarks + RGB images')

    # ── Run evaluation ───────────────────────────────────────────────
    all_pa_mpjpe = []
    all_raw_mpjpe = []
    all_pa_mpvpe = []
    all_vert_errors = []
    all_rot_errors = []
    all_per_joint_rot = []  # (N, 15)

    t0 = time.time()
    n_batches = (len(indices) + args.batch_size - 1) // args.batch_size

    for bi in range(n_batches):
        batch_idx = indices[bi * args.batch_size : (bi + 1) * args.batch_size]

        lm_batch = torch.from_numpy(lm[batch_idx]).float().to(device)

        # Load images
        if has_images:
            imgs = []
            has_img_flags = []
            for idx in batch_idx:
                img_path = os.path.join(img_dir, f'{idx:08d}.jpg')
                if os.path.exists(img_path):
                    img = T.ToTensor()(Image.open(img_path).convert('RGB'))
                    imgs.append(img)
                    has_img_flags.append(True)
                else:
                    imgs.append(torch.zeros(3, 224, 224))
                    has_img_flags.append(False)
            img_batch = torch.stack(imgs).to(device)
            has_img_batch = torch.tensor(has_img_flags).to(device)
        else:
            img_batch = torch.zeros(len(batch_idx), 3, 224, 224).to(device)
            has_img_batch = torch.zeros(len(batch_idx), dtype=torch.bool).to(device)

        with torch.no_grad():
            model_out = model(lm_batch, images=img_batch,
                              has_image=has_img_batch,
                              return_rotations=True)
            pos_pred, rot_pred = model_out[0], model_out[1]

        pred_j = pos_pred.cpu().numpy().reshape(-1, 21, 3)  # mm, wrist-relative
        pred_r = rot_pred.cpu().numpy()  # (B, 16, 3, 3)

        for i, idx in enumerate(batch_idx):
            gt_j = j3d[idx]  # (21, 3) mm
            gt_r = gt_rot_all[idx]  # (16, 3, 3)
            pj = pred_j[i]
            pr = pred_r[i]

            # ── Raw MPJPE ──
            raw_mpjpe = np.linalg.norm(pj - gt_j, axis=1).mean()
            all_raw_mpjpe.append(raw_mpjpe)

            # ── PA-MPJPE (Procrustes-aligned joints) ──
            pj_aligned = procrustes_align(pj, gt_j)
            pa_mpjpe = np.linalg.norm(pj_aligned - gt_j, axis=1).mean()
            all_pa_mpjpe.append(pa_mpjpe)

            # ── Rotation error (per-joint geodesic, skip wrist) ──
            joint_rot_errs = []
            for jj in range(1, 16):
                R_diff = pr[jj].T @ gt_r[jj]
                trace = R_diff[0,0] + R_diff[1,1] + R_diff[2,2]
                err = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
                joint_rot_errs.append(err)
            all_rot_errors.append(np.mean(joint_rot_errs))
            all_per_joint_rot.append(joint_rot_errs)

            # ── Mesh metrics (Korean MANO only — NOT comparable to FreiHAND leaderboard) ──
            gt_verts, _ = compute_mesh_from_rotations(template, gt_r)
            pred_verts, _ = compute_mesh_from_rotations(template, pr)

            pred_verts_aligned = procrustes_align(pred_verts, gt_verts)
            vert_errors = np.linalg.norm(pred_verts_aligned - gt_verts, axis=1)
            all_pa_mpvpe.append(vert_errors.mean())
            all_vert_errors.append(vert_errors)

        if (bi + 1) % 5 == 0 or bi == n_batches - 1:
            elapsed = time.time() - t0
            done = min((bi + 1) * args.batch_size, len(indices))
            eta = elapsed / done * (len(indices) - done) if done > 0 else 0
            print(f'  [{bi+1}/{n_batches}] {done}/{len(indices)} samples, '
                  f'{elapsed:.0f}s elapsed, ~{eta:.0f}s remaining')

    # ── Aggregate results ────────────────────────────────────────────
    all_vert_errors = np.concatenate(all_vert_errors)
    per_joint_rot = np.array(all_per_joint_rot)  # (N, 15)

    JOINT_NAMES = ['I_MCP','I_PIP','I_DIP','M_MCP','M_PIP','M_DIP',
                   'P_MCP','P_PIP','P_DIP','R_MCP','R_PIP','R_DIP',
                   'T_CMC','T_MCP','T_IP']

    pa_mpjpe_mean = float(np.mean(all_pa_mpjpe))
    raw_mpjpe_mean = float(np.mean(all_raw_mpjpe))
    pa_mpvpe_mean = float(np.mean(all_pa_mpvpe))
    f5 = float(f_score(all_vert_errors, 5))
    f15 = float(f_score(all_vert_errors, 15))
    rot_mean = float(np.mean(all_rot_errors))
    rot_median = float(np.median(all_rot_errors))

    # ── Print results ────────────────────────────────────────────────
    print(f'\n{"="*65}')
    print(f'  EVALUATION RESULTS — {ck_name}')
    print(f'  Epoch: {ck.get("epoch","?")}, Split: {args.split} '
          f'({len(indices)} base poses, seed={RANDOM_SEED})')
    input_mode = 'GT 2D only (no images)' if args.no_images else 'GT 2D + RGB'
    print(f'  Input: {input_mode}')
    print(f'{"="*65}')

    # ── Table 1: SOTA-Comparable Metrics ─────────────────────────────
    print(f'\n  ┌─────────────────────────────────────────────────────────┐')
    print(f'  │ TABLE 1: SOTA-Comparable (GT 2D landmarks → 3D joints)  │')
    print(f'  ├───────────────┬─────────────────────────────────────────┤')
    print(f'  │ PA-MPJPE      │ {pa_mpjpe_mean:6.2f} mm                              │')
    print(f'  │ Raw MPJPE     │ {raw_mpjpe_mean:6.2f} mm                              │')
    print(f'  │ Rot Error     │ {rot_mean:5.1f}° (mean)  {rot_median:5.1f}° (median)         │')
    print(f'  └───────────────┴─────────────────────────────────────────┘')
    print(f'  * PA-MPJPE is comparable to FreiHAND/InterHand leaderboards')
    print(f'  * "GT 2D" = oracle input, not end-to-end from RGB detection')

    # ── Table 2: Internal Metrics (Korean MANO) ──────────────────────
    print(f'\n  ┌─────────────────────────────────────────────────────────┐')
    print(f'  │ TABLE 2: Internal (Korean-shaped MANO, {len(template["v_template"])} verts)       │')
    print(f'  ├───────────────┬─────────────────────────────────────────┤')
    print(f'  │ PA-MPVPE      │ {pa_mpvpe_mean:6.2f} mm                              │')
    print(f'  │ F@5mm         │ {f5*100:5.1f}%                                    │')
    print(f'  │ F@15mm        │ {f15*100:5.1f}%                                    │')
    print(f'  └───────────────┴─────────────────────────────────────────┘')
    print(f'  * Mesh = Korean-shaped MANO (custom betas, 778v)')
    print(f'  * NOT comparable to FreiHAND official MPVPE (different mesh topology)')
    print(f'  * Measures rotation quality through mesh surface error')

    # ── Per-Joint Rotation Error ─────────────────────────────────────
    print(f'\n  Per-Joint Rotation Error (°):')
    for ji, name in enumerate(JOINT_NAMES):
        mean_e = per_joint_rot[:, ji].mean()
        med_e = np.median(per_joint_rot[:, ji])
        print(f'    {name:8s}: mean={mean_e:5.1f}°  median={med_e:5.1f}°')

    # ── Percentile breakdown ─────────────────────────────────────────
    pa_arr = np.array(all_pa_mpjpe)
    print(f'\n  PA-MPJPE Percentiles:')
    for p in [25, 50, 75, 90, 95]:
        print(f'    P{p:2d}: {np.percentile(pa_arr, p):6.2f} mm')

    mpvpe_arr = np.array(all_pa_mpvpe)
    print(f'\n  PA-MPVPE (Korean MANO) Percentiles:')
    for p in [25, 50, 75, 90, 95]:
        print(f'    P{p:2d}: {np.percentile(mpvpe_arr, p):6.2f} mm')

    # ── Save results ─────────────────────────────────────────────────
    results = {
        'checkpoint': ck_name,
        'epoch': ck.get('epoch', -1),
        'split': args.split,
        'n_samples': len(indices),
        'val_split_seed': RANDOM_SEED,
        'val_split_method': 'RandomState(42) permutation of 32560 base poses, first 10%',
        'input_type': input_mode,
        'sota_comparable': {
            'pa_mpjpe_mm': pa_mpjpe_mean,
            'raw_mpjpe_mm': raw_mpjpe_mean,
            'mean_rot_err_deg': rot_mean,
            'median_rot_err_deg': rot_median,
        },
        'internal_korean_mano': {
            'pa_mpvpe_mm': pa_mpvpe_mean,
            'f_at_5mm': f5,
            'f_at_15mm': f15,
            'template': 'korean_mano_template.npz (778 verts, custom betas)',
            'note': 'NOT comparable to FreiHAND official MPVPE',
        },
        'per_joint_rot_deg': {name: float(per_joint_rot[:, ji].mean())
                              for ji, name in enumerate(JOINT_NAMES)},
    }

    os.makedirs(os.path.join(PROJECT_ROOT, 'outputs'), exist_ok=True)
    out_path = os.path.join(PROJECT_ROOT, 'outputs',
                            f'metrics_{ck_name.replace(".pth","")}.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\n  Results saved: {out_path}')


if __name__ == '__main__':
    main()
