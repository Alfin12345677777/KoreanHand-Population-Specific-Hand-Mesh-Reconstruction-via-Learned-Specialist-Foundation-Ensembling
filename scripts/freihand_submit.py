#!/usr/bin/env python3
"""
FreiHAND Official Test Evaluation Pipeline
==========================================

Full pipeline: test image → MediaPipe 2D → model → rotations → MANO vertices → pred.json

This gives us a REAL, comparable number on the official FreiHAND test set.

Output: pred.json with [xyz_pred_list (21,3), verts_pred_list (778,3)] in meters.
"""

import os
import sys
import json
import argparse
import pickle
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from scripts.train_hybrid_rgb_gcn import (
    HybridRGBGCN, fk_batch_transforms, lbs_batch, FK_PARENTS,
    GCN_HIDDEN
)

# ── Joint order mapping ──────────────────────────────────────────────
# MANO joint order → MediaPipe order (used during training)
MANO_TO_MP = [
    0, 13, 14, 15, 20,   # wrist, thumb
    1, 2, 3, 16,          # index
    4, 5, 6, 17,          # middle
    10, 11, 12, 19,       # ring
    7, 8, 9, 18,          # pinky
]

# Inverse: MediaPipe order → MANO order
MP_TO_MANO = [0] * 21
for mp_idx, mano_idx in enumerate(MANO_TO_MP):
    MP_TO_MANO[mano_idx] = mp_idx


def detect_2d_landmarks(image_dir, n_images):
    """Run MediaPipe on all test images to get 2D landmarks."""
    import mediapipe as mp

    model_path = os.path.join(PROJECT_ROOT, 'models', 'hand_landmarker.task')
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        num_hands=1,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
    )
    detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

    landmarks_list = []
    failed = []

    for idx in tqdm(range(n_images), desc="MediaPipe 2D detection"):
        img_path = os.path.join(image_dir, f"{idx:08d}.jpg")
        if not os.path.exists(img_path):
            img_path = os.path.join(image_dir, f"{idx:08d}.png")

        mp_img = mp.Image.create_from_file(img_path)
        w, h = mp_img.width, mp_img.height

        result = detector.detect(mp_img)

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            lm = np.array([[l.x * w, l.y * h] for l in hand], dtype=np.float32)
            landmarks_list.append(lm)  # (21, 2) in pixel coords
        else:
            # Fallback: use image center as rough estimate
            # This will produce bad results for these samples
            lm = np.zeros((21, 2), dtype=np.float32)
            lm[:, 0] = w / 2
            lm[:, 1] = h / 2
            landmarks_list.append(lm)
            failed.append(idx)

    detector.close()
    print(f"MediaPipe: {n_images - len(failed)}/{n_images} detected, {len(failed)} failed")
    if failed:
        print(f"  Failed indices (first 20): {failed[:20]}")

    return np.array(landmarks_list), failed


def normalize_landmarks(lm_2d):
    """Normalize 2D landmarks to wrist-relative, palm-scaled (matching training)."""
    # lm_2d: (N, 21, 2) pixel coordinates
    # Training uses: wrist-centered, scaled by palm length, flattened to 42-dim
    N = lm_2d.shape[0]

    # Center on wrist
    wrist = lm_2d[:, 0:1, :]  # (N, 1, 2)
    lm_centered = lm_2d - wrist  # (N, 21, 2)

    # Scale by wrist→middle fingertip distance (joint 12 in MediaPipe) — matches training
    scale = np.linalg.norm(lm_centered[:, 12, :], axis=-1, keepdims=True)  # (N, 1)
    scale = np.maximum(scale, 1e-6)
    lm_normed = lm_centered / scale[:, :, np.newaxis]  # (N, 21, 2)

    # Flatten to (N, 42)
    return lm_normed.reshape(N, -1).astype(np.float32)


def load_standard_mano():
    """Load standard MANO model (not Korean)."""
    mano_path = os.path.join(PROJECT_ROOT, 'models', 'MANO_RIGHT.pkl')
    with open(mano_path, 'rb') as f:
        mano = pickle.load(f, encoding='latin1')

    v_template = np.array(mano['v_template'], dtype=np.float32)  # (778, 3) meters
    weights = np.array(mano['weights'], dtype=np.float32)         # (778, 16)
    J = np.array(mano['J'], dtype=np.float32)                     # (16, 3) meters
    J_regressor = np.array(mano['J_regressor'].todense(), dtype=np.float32)  # (16, 778)

    print(f"Standard MANO: {v_template.shape[0]} verts, "
          f"range x=[{v_template[:,0].min():.4f},{v_template[:,0].max():.4f}]")

    return v_template, weights, J, J_regressor


def predict_mano_vertices(model, lm_normed, images, device,
                          mano_verts, mano_weights, mano_J, batch_size=64):
    """
    Run model inference and generate standard MANO vertices.

    Pipeline: 2D landmarks → model → rotations → FK/LBS with standard MANO → vertices
    """
    model.eval()
    N = lm_normed.shape[0]

    mano_verts_t = torch.from_numpy(mano_verts).to(device)
    mano_weights_t = torch.from_numpy(mano_weights).to(device)
    mano_J_t = torch.from_numpy(mano_J).to(device)

    all_xyz = []     # (N, 21, 3) in meters, MANO joint order
    all_verts = []   # (N, 778, 3) in meters

    with torch.no_grad():
        for start in tqdm(range(0, N, batch_size), desc="Model inference"):
            end = min(start + batch_size, N)

            lm_b = torch.from_numpy(lm_normed[start:end]).to(device)
            img_b = images[start:end].to(device) if images is not None else None

            B = lm_b.shape[0]
            has_img = torch.ones(B, dtype=torch.bool, device=device) if img_b is not None else \
                      torch.zeros(B, dtype=torch.bool, device=device)

            # Model forward
            if img_b is not None:
                pos_pred, rot_pred = model(
                    lm_b, images=img_b, has_image=has_img, return_rotations=True)
            else:
                pos_pred, rot_pred = model(
                    lm_b, has_image=has_img, return_rotations=True)

            # rot_pred: (B, 16, 3, 3) rotation matrices
            # pos_pred: (B, 21, 3) in mm, MediaPipe order

            # FK + LBS with standard MANO template
            world_T, posed_joints = fk_batch_transforms(rot_pred, mano_J_t)
            posed_verts = lbs_batch(mano_verts_t, mano_weights_t, world_T, mano_J_t)

            # posed_joints: (B, 16, 3) in meters (MANO 16-joint order)
            # We need 21 joints — add fingertips from J_regressor on posed verts
            # Actually, FreiHAND expects 21 joints. Use position head output instead
            # (converted from mm to meters, reordered from MP to MANO)

            # Position head output: (B, 63) mm, MediaPipe order (flattened)
            # FreiHAND evaluation_xyz is also in MediaPipe order — no reorder needed
            xyz_mp = pos_pred.cpu().numpy().reshape(-1, 21, 3) / 1000.0  # mm → meters

            all_xyz.append(xyz_mp)
            all_verts.append(posed_verts.cpu().numpy())

    xyz_all = np.concatenate(all_xyz, axis=0)       # (N, 21, 3) meters
    verts_all = np.concatenate(all_verts, axis=0)    # (N, 778, 3) meters

    return xyz_all, verts_all


def load_test_images(image_dir, n_images, transform=None):
    """Load test images as tensors for DINOv2."""
    from torchvision import transforms as T

    if transform is None:
        transform = T.ToTensor()

    imgs = []
    for idx in tqdm(range(n_images), desc="Loading test images"):
        img_path = os.path.join(image_dir, f"{idx:08d}.jpg")
        if not os.path.exists(img_path):
            img_path = os.path.join(image_dir, f"{idx:08d}.png")
        img = Image.open(img_path).convert('RGB')
        # Resize to 224x224 (model input size)
        img = img.resize((224, 224), Image.BILINEAR)
        imgs.append(transform(img))

    return torch.stack(imgs)  # (N, 3, 224, 224)


def local_evaluate(pred_xyz, pred_verts, gt_path):
    """Run local evaluation if GT annotations are available."""
    from scipy.linalg import orthogonal_procrustes

    xyz_gt_file = os.path.join(gt_path, 'evaluation_xyz.json')
    verts_gt_file = os.path.join(gt_path, 'evaluation_verts.json')

    if not os.path.exists(xyz_gt_file):
        print("GT annotations not found, skipping local eval")
        return

    with open(xyz_gt_file) as f:
        xyz_gt_list = json.load(f)
    with open(verts_gt_file) as f:
        verts_gt_list = json.load(f)

    N = len(xyz_gt_list)
    print(f"\nLocal evaluation on {N} samples:")

    # PA-MPJPE (Procrustes-aligned)
    errors_aligned = []
    errors_raw = []
    vert_errors_aligned = []

    for i in range(N):
        gt_xyz = np.array(xyz_gt_list[i])    # (21, 3) meters
        pr_xyz = pred_xyz[i]                   # (21, 3) meters

        # Raw MPJPE — wrist-align both (model output is wrist-centered, GT is in camera frame)
        gt_wr = gt_xyz - gt_xyz[0:1]
        pr_wr = pr_xyz - pr_xyz[0:1]
        raw_err = np.linalg.norm(gt_wr - pr_wr, axis=-1).mean()
        errors_raw.append(raw_err)

        # Procrustes alignment
        t1 = gt_xyz.mean(0)
        t2 = pr_xyz.mean(0)
        m1 = gt_xyz - t1
        m2 = pr_xyz - t2
        s1 = np.linalg.norm(m1) + 1e-8
        s2 = np.linalg.norm(m2) + 1e-8
        m1 /= s1
        m2 /= s2
        R, s = orthogonal_procrustes(m1, m2)
        pr_aligned = m2 @ R.T * s * s1 + t1

        pa_err = np.linalg.norm(gt_xyz - pr_aligned, axis=-1).mean()
        errors_aligned.append(pa_err)

        # Vertex alignment
        gt_v = np.array(verts_gt_list[i])
        pr_v = pred_verts[i]
        if pr_v.shape[0] == gt_v.shape[0]:
            tv1 = gt_v.mean(0)
            tv2 = pr_v.mean(0)
            vm1 = gt_v - tv1
            vm2 = pr_v - tv2
            vs1 = np.linalg.norm(vm1) + 1e-8
            vs2 = np.linalg.norm(vm2) + 1e-8
            vm1 /= vs1
            vm2 /= vs2
            vR, vs = orthogonal_procrustes(vm1, vm2)
            vp_aligned = vm2 @ vR.T * vs * vs1 + tv1
            vert_err = np.linalg.norm(gt_v - vp_aligned, axis=-1).mean()
            vert_errors_aligned.append(vert_err)

    pa_mpjpe = np.mean(errors_aligned) * 1000  # meters → mm
    raw_mpjpe = np.mean(errors_raw) * 1000
    pa_mpvpe = np.mean(vert_errors_aligned) * 1000 if vert_errors_aligned else float('nan')

    print(f"  PA-MPJPE:  {pa_mpjpe:.2f} mm")
    print(f"  Raw MPJPE: {raw_mpjpe:.2f} mm")
    print(f"  PA-MPVPE:  {pa_mpvpe:.2f} mm")

    return {
        'pa_mpjpe_mm': pa_mpjpe,
        'raw_mpjpe_mm': raw_mpjpe,
        'pa_mpvpe_mm': pa_mpvpe,
    }


def main():
    parser = argparse.ArgumentParser(description='FreiHAND official test evaluation')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--eval-dir', type=str, default='data/FreiHAND_eval',
                        help='Path to FreiHAND evaluation directory')
    parser.add_argument('--output', type=str, default='outputs/freihand_pred.json',
                        help='Output prediction JSON')
    parser.add_argument('--no-images', action='store_true',
                        help='Landmarks only (no RGB)')
    parser.add_argument('--gt-2d', action='store_true',
                        help='Use GT 2D landmarks from annotations (not MediaPipe)')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--landmarks-cache', type=str, default=None,
                        help='Path to save/load cached MediaPipe landmarks')
    parser.add_argument('--eval-all-modes', action='store_true',
                        help='Run all 4 input modes: GT/MP x +/-RGB and report comparison')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ── Find test images ──────────────────────────────────────────────
    eval_dir = os.path.join(PROJECT_ROOT, args.eval_dir)
    img_dir = os.path.join(eval_dir, 'evaluation', 'rgb')
    if not os.path.exists(img_dir):
        img_dir = os.path.join(eval_dir, 'rgb')
    if not os.path.exists(img_dir):
        # Try flat directory
        test_imgs = sorted([f for f in os.listdir(eval_dir) if f.endswith(('.jpg','.png'))])
        if test_imgs:
            img_dir = eval_dir
        else:
            print(f"ERROR: No test images found in {eval_dir}")
            print(f"  Tried: {eval_dir}/evaluation/rgb, {eval_dir}/rgb, {eval_dir}/*.jpg")
            sys.exit(1)

    test_imgs = sorted([f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))])
    n_images = len(test_imgs)
    print(f"Found {n_images} test images in {img_dir}")

    # ── 2D Landmarks ──────────────────────────────────────────────────
    if args.gt_2d:
        # Load GT 2D from evaluation annotations
        k_file = os.path.join(eval_dir, 'evaluation_K.json')
        xyz_file = os.path.join(eval_dir, 'evaluation_xyz.json')
        if os.path.exists(k_file) and os.path.exists(xyz_file):
            with open(k_file) as f:
                K_list = json.load(f)
            with open(xyz_file) as f:
                xyz_list = json.load(f)
            # Project 3D → 2D using camera intrinsics
            lm_2d = []
            for i in range(n_images):
                K = np.array(K_list[i])
                xyz = np.array(xyz_list[i])  # (21, 3) meters, already MediaPipe order
                # FreiHAND xyz is already in MediaPipe-compatible order (4 joints/finger)
                # No reorder needed
                proj = (K @ xyz.T).T  # (21, 3)
                uv = proj[:, :2] / proj[:, 2:3]
                lm_2d.append(uv)
            lm_2d = np.array(lm_2d, dtype=np.float32)
            print(f"GT 2D landmarks projected from 3D+K ({lm_2d.shape})")
        else:
            print("ERROR: GT 2D requested but evaluation_K.json / evaluation_xyz.json not found")
            sys.exit(1)
    else:
        # Detect with MediaPipe
        cache = args.landmarks_cache or os.path.join(eval_dir, 'mediapipe_2d_cache.npy')
        if os.path.exists(cache):
            lm_2d = np.load(cache)
            print(f"Loaded cached MediaPipe landmarks: {lm_2d.shape}")
        else:
            lm_2d, failed = detect_2d_landmarks(img_dir, n_images)
            np.save(cache, lm_2d)
            print(f"Saved MediaPipe cache to {cache}")

    # Normalize to model input format
    lm_normed = normalize_landmarks(lm_2d)
    print(f"Normalized landmarks: {lm_normed.shape}")

    # ── Load model ────────────────────────────────────────────────────
    ck = torch.load(os.path.join(PROJECT_ROOT, args.checkpoint),
                    map_location=device, weights_only=False)
    sd = ck['model_state_dict']

    # Detect architecture from checkpoint
    gcn_hidden = ck.get('gcn_hidden', GCN_HIDDEN)
    img_proj_dim = sd['rot_head.k_proj.weight'].shape[0]
    in_dim = sd['rot_head.rot_mlp.0.weight'].shape[1]
    base_fused = gcn_hidden + img_proj_dim
    ief_iters = 3 if in_dim == base_fused + 6 else 1
    has_mean_rot = 'rot_head.mean_rot' in sd
    residual = has_mean_rot and not torch.allclose(
        sd['rot_head.mean_rot'].cpu(),
        torch.eye(3).unsqueeze(0).expand(16, -1, -1))

    print(f"Architecture: gcn_hidden={gcn_hidden}, img_proj_dim={img_proj_dim}, "
          f"ief_iters={ief_iters}, residual={residual}")

    model = HybridRGBGCN(
        gcn_hidden=gcn_hidden,
        cnn_backbone='dinov2_s',
        img_proj_dim=img_proj_dim,
        ief_iters=ief_iters,
        residual_rot=residual,
    ).to(device)
    model.load_state_dict(sd)
    model.eval()
    print(f"Model loaded from {args.checkpoint} (epoch {ck.get('epoch','?')})")

    # ── Load images ───────────────────────────────────────────────────
    images = None
    if not args.no_images:
        images = load_test_images(img_dir, n_images)
        print(f"Images loaded: {images.shape}")

    # ── Load standard MANO ────────────────────────────────────────────
    mano_verts, mano_weights, mano_J, mano_J_reg = load_standard_mano()

    # ── Run inference ─────────────────────────────────────────────────
    xyz_pred, verts_pred = predict_mano_vertices(
        model, lm_normed, images, device,
        mano_verts, mano_weights, mano_J,
        batch_size=args.batch_size)

    print(f"Predictions: xyz={xyz_pred.shape}, verts={verts_pred.shape}")
    print(f"  xyz range: [{xyz_pred.min():.4f}, {xyz_pred.max():.4f}] meters")
    print(f"  verts range: [{verts_pred.min():.4f}, {verts_pred.max():.4f}] meters")

    # ── Save pred.json ────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    pred = [xyz_pred.tolist(), verts_pred.tolist()]
    with open(os.path.join(PROJECT_ROOT, args.output), 'w') as f:
        json.dump(pred, f)
    print(f"Saved predictions to {args.output}")

    # ── Local evaluation (if GT available) ────────────────────────────
    gt_path = eval_dir
    local_evaluate(xyz_pred, verts_pred, gt_path)

    if not args.eval_all_modes:
        print("\nDone! To submit to CodaLab:")
        print(f"  cd {os.path.dirname(os.path.abspath(args.output))}")
        print(f"  zip -j pred.zip {os.path.basename(args.output)}")
        print(f"  Upload pred.zip to https://competitions.codalab.org/competitions/21238")


def eval_all_modes(args):
    """Run all 4 input mode combinations and report comparison table."""
    from scipy.linalg import orthogonal_procrustes

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    eval_dir = os.path.join(PROJECT_ROOT, args.eval_dir)
    img_dir = os.path.join(eval_dir, 'evaluation', 'rgb')
    if not os.path.exists(img_dir):
        img_dir = os.path.join(eval_dir, 'rgb')

    test_imgs = sorted([f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))])
    n_images = len(test_imgs)

    # Load GT 2D landmarks
    k_file = os.path.join(eval_dir, 'evaluation_K.json')
    xyz_file = os.path.join(eval_dir, 'evaluation_xyz.json')
    with open(k_file) as f:
        K_list = json.load(f)
    with open(xyz_file) as f:
        xyz_list = json.load(f)
    gt_lm_2d = []
    for i in range(n_images):
        K = np.array(K_list[i])
        xyz = np.array(xyz_list[i])
        proj = (K @ xyz.T).T
        uv = proj[:, :2] / proj[:, 2:3]
        gt_lm_2d.append(uv)
    gt_lm_2d = np.array(gt_lm_2d, dtype=np.float32)
    gt_lm_normed = normalize_landmarks(gt_lm_2d)
    print(f"GT 2D landmarks: {gt_lm_normed.shape}")

    # Load MediaPipe 2D landmarks
    cache = args.landmarks_cache or os.path.join(eval_dir, 'mediapipe_2d_cache.npy')
    if os.path.exists(cache):
        mp_lm_2d = np.load(cache)
        print(f"MediaPipe 2D landmarks (cached): {mp_lm_2d.shape}")
    else:
        mp_lm_2d, failed = detect_2d_landmarks(img_dir, n_images)
        np.save(cache, mp_lm_2d)
    mp_lm_normed = normalize_landmarks(mp_lm_2d)

    # Identify failed MediaPipe detections
    mp_valid = np.array([not np.all(mp_lm_2d[i] == mp_lm_2d[i, 0:1])
                         for i in range(n_images)])
    n_valid = mp_valid.sum()
    print(f"MediaPipe: {n_valid}/{n_images} valid ({n_valid/n_images*100:.1f}%)")

    # Load images
    images = load_test_images(img_dir, n_images)
    print(f"Images loaded: {images.shape}")

    # Load model
    sd = torch.load(os.path.join(PROJECT_ROOT, args.checkpoint), map_location='cpu')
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
    print(f"Model loaded (epoch {epoch})")

    # Load standard MANO
    mano_verts, mano_weights, mano_J, _ = load_standard_mano()

    # Load GT for evaluation
    gt_xyz = np.array(xyz_list)
    with open(os.path.join(eval_dir, 'evaluation_verts.json')) as f:
        gt_verts_list = json.load(f)

    def compute_pa_mpjpe(pred_xyz, gt_xyz, mask=None):
        """Compute PA-MPJPE with optional mask."""
        errors = []
        for i in range(len(gt_xyz)):
            if mask is not None and not mask[i]:
                continue
            gt = np.array(gt_xyz[i]) if isinstance(gt_xyz[i], list) else gt_xyz[i]
            pr = pred_xyz[i]
            t1 = gt.mean(0); t2 = pr.mean(0)
            m1 = gt - t1; m2 = pr - t2
            s1 = np.linalg.norm(m1) + 1e-8; s2 = np.linalg.norm(m2) + 1e-8
            m1 /= s1; m2 /= s2
            R, s = orthogonal_procrustes(m1, m2)
            pr_al = m2 @ R.T * s * s1 + t1
            errors.append(np.linalg.norm(gt - pr_al, axis=-1).mean() * 1000)
        return np.mean(errors), np.median(errors), errors

    # Run all 4 modes
    modes = [
        ('A. GT 2D only',        gt_lm_normed, None),
        ('B. GT 2D + RGB',       gt_lm_normed, images),
        ('C. MediaPipe 2D only', mp_lm_normed, None),
        ('D. MediaPipe 2D + RGB', mp_lm_normed, images),
    ]

    results = {}
    for mode_name, lm, imgs in modes:
        print(f"\n--- {mode_name} ---")
        xyz_pred, verts_pred = predict_mano_vertices(
            model, lm, imgs, device,
            mano_verts, mano_weights, mano_J,
            batch_size=args.batch_size)

        mean_pa, med_pa, all_err = compute_pa_mpjpe(xyz_pred, gt_xyz)
        # MediaPipe detected-only
        if 'MediaPipe' in mode_name:
            mean_det, med_det, _ = compute_pa_mpjpe(xyz_pred, gt_xyz, mask=mp_valid)
            results[mode_name] = {
                'pa_mpjpe_all': mean_pa, 'pa_mpjpe_med': med_pa,
                'pa_mpjpe_det': mean_det, 'pa_mpjpe_det_med': med_det,
            }
            print(f"  PA-MPJPE (all):      {mean_pa:.2f} mm  (median: {med_pa:.2f})")
            print(f"  PA-MPJPE (detected): {mean_det:.2f} mm  (median: {med_det:.2f})")
        else:
            results[mode_name] = {
                'pa_mpjpe_all': mean_pa, 'pa_mpjpe_med': med_pa,
            }
            print(f"  PA-MPJPE: {mean_pa:.2f} mm  (median: {med_pa:.2f})")

    # Print comparison table
    print("\n" + "=" * 65)
    print("FreiHAND Official Test Set — 4-Mode Comparison")
    print("=" * 65)
    print(f"{'Mode':<25s} {'PA-MPJPE':>10s} {'Median':>10s} {'Det-only':>10s}")
    print("-" * 65)
    for mode_name in [m[0] for m in modes]:
        r = results[mode_name]
        det = f"{r.get('pa_mpjpe_det', 0):.2f}" if 'pa_mpjpe_det' in r else '—'
        print(f"{mode_name:<25s} {r['pa_mpjpe_all']:>9.2f}mm {r['pa_mpjpe_med']:>9.2f}mm {det:>10s}")
    print("=" * 65)
    print(f"MediaPipe detection rate: {n_valid}/{n_images} ({n_valid/n_images*100:.1f}%)")

    return results


if __name__ == '__main__':
    # Quick pre-check for --eval-all-modes before main() parses
    if '--eval-all-modes' in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument('--checkpoint', type=str, required=True)
        parser.add_argument('--eval-dir', type=str, default='data/FreiHAND_eval')
        parser.add_argument('--output', type=str, default='outputs/freihand_pred.json')
        parser.add_argument('--batch-size', type=int, default=64)
        parser.add_argument('--landmarks-cache', type=str, default=None)
        parser.add_argument('--eval-all-modes', action='store_true')
        eval_all_modes(parser.parse_args())
    else:
        main()
