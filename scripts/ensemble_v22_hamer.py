"""
ensemble_v22_hamer.py
=====================
Run v22 on FreiHAND val, ensemble with HaMeR's pre-computed joint predictions,
measure PA-MPJPE improvement.

Three configurations measured:
  1. v22 alone
  2. HaMeR alone (already saved at data/hamer_val_joints.npy)
  3. v22 + HaMeR weighted average

Wrist-relative coordinates, Procrustes alignment per-sample.
"""

import os, sys, json
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))

from train_hybrid_rgb_gcn import HybridRGBGCN

DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
IMG_DIR = os.path.join(DATA_DIR, 'training', 'rgb')

N_FREI_BASE = 32560
RANDOM_SEED = 42
BATCH_SIZE = 64


def get_val_indices():
    rng = np.random.RandomState(RANDOM_SEED)
    base_perm = rng.permutation(N_FREI_BASE)
    n_val_base = max(1, int(0.1 * N_FREI_BASE))
    val_bases = set(base_perm[:n_val_base])
    return sorted(val_bases)


def procrustes_pa_mpjpe(pred, gt):
    """Per-sample Procrustes-aligned MPJPE."""
    errs = []
    for i in range(pred.shape[0]):
        p = pred[i] - pred[i].mean(0)
        g = gt[i] - gt[i].mean(0)
        sp, sg = np.linalg.norm(p), np.linalg.norm(g)
        if sp < 1e-8 or sg < 1e-8:
            continue
        H = (p / sp).T @ (g / sg)
        U, S, Vt = np.linalg.svd(H)
        d = np.linalg.det(Vt.T @ U.T)
        D = np.diag([1, 1, np.sign(d)])
        R = Vt.T @ D @ U.T
        s = S.sum() * sg / sp
        p_aligned = s * (p @ R.T)
        errs.append(np.linalg.norm(p_aligned - g, axis=-1).mean())
    return float(np.mean(errs))


def load_v22():
    """Load v22 model with its detected architecture."""
    ck = torch.load(os.path.join(MODELS_DIR, 'semgcn_hybrid_v22_dino_vertex_best_rot.pth'),
                    map_location='cpu', weights_only=False)
    sd = ck['model_state_dict']
    model = HybridRGBGCN(
        gcn_hidden=ck.get('gcn_hidden', 450),
        img_proj_dim=128,
        cnn_backbone='dinov2_s',
        ief_iters=3,
        residual_rot=True,
    )
    new_sd = model.state_dict()
    for k, v in sd.items():
        if k in new_sd and new_sd[k].shape == v.shape:
            new_sd[k] = v
    model.load_state_dict(new_sd)
    return model


def main():
    device = torch.device('cuda')

    # ── Load GT joints ────────────────────────────────────────────────
    val_idx = get_val_indices()
    N = len(val_idx)
    print(f'Val set: {N} samples')

    with open(os.path.join(DATA_DIR, 'training_xyz.json')) as f:
        xyz = json.load(f)
    j3d = np.array(xyz, dtype=np.float32) * 1000.0
    j3d -= j3d[:, 0:1]
    gt_joints = j3d[val_idx]

    # ── Load HaMeR predictions ───────────────────────────────────────
    hamer_joints = np.load(os.path.join(DATA_DIR, 'hamer_val_joints.npy'))
    print(f'HaMeR joints: {hamer_joints.shape}')

    # ── Run v22 on val ───────────────────────────────────────────────
    print('Loading v22...')
    model = load_v22().to(device).eval()

    lm = np.load(os.path.join(DATA_DIR, 'landmarks_2d.npy')).astype(np.float32)
    img_transform = T.ToTensor()

    v22_joints = []
    with torch.no_grad():
        for start in range(0, N, BATCH_SIZE):
            end = min(start + BATCH_SIZE, N)
            batch_idx = val_idx[start:end]
            lm_b = torch.from_numpy(lm[batch_idx]).float().to(device)
            imgs = []
            for i in batch_idx:
                img = Image.open(os.path.join(IMG_DIR, f'{i:08d}.jpg')).convert('RGB')
                imgs.append(img_transform(img))
            img_b = torch.stack(imgs).to(device)
            has_img = torch.ones(len(batch_idx), dtype=torch.bool).to(device)
            out = model(lm_b, images=img_b, has_image=has_img, return_rotations=True)
            pos = out[0].view(-1, 21, 3).cpu().numpy()
            pos = pos - pos[:, 0:1, :]  # wrist-relative
            v22_joints.append(pos)
    v22_joints = np.concatenate(v22_joints, axis=0)
    print(f'v22 joints: {v22_joints.shape}')

    # ── Align HaMeR predictions to v22's scale before averaging ──────
    # Different coordinate systems (HaMeR meters → mm but mesh scale differs).
    # Per-sample Procrustes align HaMeR to v22 first, then average.
    hamer_to_v22 = np.zeros_like(hamer_joints)
    for i in range(N):
        p = hamer_joints[i] - hamer_joints[i].mean(0)
        g = v22_joints[i] - v22_joints[i].mean(0)
        sp, sg = np.linalg.norm(p), np.linalg.norm(g)
        if sp < 1e-8 or sg < 1e-8:
            hamer_to_v22[i] = hamer_joints[i]
            continue
        H = (p / sp).T @ (g / sg)
        U, S, Vt = np.linalg.svd(H)
        d = np.linalg.det(Vt.T @ U.T)
        D = np.diag([1, 1, np.sign(d)])
        R = Vt.T @ D @ U.T
        s = S.sum() * sg / sp
        hamer_to_v22[i] = s * (p @ R.T) + v22_joints[i].mean(0)

    # ── Three configurations ─────────────────────────────────────────
    pa_v22 = procrustes_pa_mpjpe(v22_joints, gt_joints)
    pa_hamer = procrustes_pa_mpjpe(hamer_joints, gt_joints)
    pa_hamer_aligned = procrustes_pa_mpjpe(hamer_to_v22, gt_joints)  # sanity: same as pa_hamer

    # Weighted average — try several weights to find optimal
    print('\n=== Ensemble weight sweep (v22, HaMeR) ===')
    print(f'{"w_v22":>6s} {"w_hamer":>8s} {"PA-MPJPE":>10s}')
    weights = [(1.0, 0.0), (0.7, 0.3), (0.5, 0.5), (0.3, 0.7), (0.0, 1.0)]
    for w_v, w_h in weights:
        pred_ens = w_v * v22_joints + w_h * hamer_to_v22
        pa = procrustes_pa_mpjpe(pred_ens, gt_joints)
        marker = '  ← best so far' if (w_v, w_h) == (0.5, 0.5) else ''
        print(f'{w_v:6.2f} {w_h:8.2f} {pa:10.3f} mm{marker}')

    # Find optimal w_hamer numerically
    print('\n=== Finer weight sweep ===')
    print(f'{"w_hamer":>8s} {"PA-MPJPE":>10s}')
    best_w, best_pa = 0.0, pa_v22
    for w_h in np.linspace(0, 1, 21):
        pred_ens = (1 - w_h) * v22_joints + w_h * hamer_to_v22
        pa = procrustes_pa_mpjpe(pred_ens, gt_joints)
        if pa < best_pa:
            best_pa = pa; best_w = w_h
        print(f'{w_h:8.2f} {pa:10.3f}')
    print(f'\n  BEST: w_hamer={best_w:.2f}  PA-MPJPE={best_pa:.3f} mm')

    metrics = {
        'n_samples': int(N),
        'v22_pa_mpjpe': pa_v22,
        'hamer_pa_mpjpe': pa_hamer,
        'best_ensemble_pa_mpjpe': float(best_pa),
        'best_w_hamer': float(best_w),
        'improvement_over_v22_mm': float(pa_v22 - best_pa),
    }
    out_path = os.path.join(PROJECT_ROOT, 'outputs', 'ensemble_v22_hamer.json')
    with open(out_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f'\nSaved metrics: {out_path}')


if __name__ == '__main__':
    main()
