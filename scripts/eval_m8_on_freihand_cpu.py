"""
eval_m8_on_freihand_cpu.py
==========================
Evaluate the M8 Korean specialist on FreiHAND eval (3,960 frames) using CPU.

Replaces the stale "14.10 mm" number in the paper (which came from the
failed LoRA v1 eval data) with a fresh, verified measurement of the actual
M8 checkpoint on FreiHAND.

Inputs:
  - models/semgcn_hybrid_m8_fresh_rot_best_rot.pth
  - data/FreiHAND_eval/evaluation/rgb/{:08d}.jpg
  - data/FreiHAND_eval/mediapipe_2d_cache.npy
  - data/FreiHAND_eval/evaluation_xyz.json (GT joints in meters)

Output:
  outputs/m8_freihand_eval.json
"""
import os, sys, json
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T
from scipy.linalg import orthogonal_procrustes
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))
from evaluate_official_metrics import load_model_from_checkpoint

device = torch.device('cpu')   # CPU only (GPUs busy)
print(f'Device: {device}')

print('Loading M8 specialist...')
ckpt = os.path.join(PROJECT_ROOT, 'models/semgcn_hybrid_m8_fresh_rot_best_rot.pth')
model, _, _ = load_model_from_checkpoint(ckpt, device, ief_iters_override=3)
model.eval()

print('Loading FreiHAND eval data...')
FH = os.path.join(PROJECT_ROOT, 'data/FreiHAND_eval')

# 2D landmarks: pre-cached as (3960, 21, 2) in pixel coords on 224x224 image
lm_px = np.load(os.path.join(FH, 'mediapipe_2d_cache.npy')).astype(np.float32)
print(f'  landmarks2d: {lm_px.shape}')

# Normalize landmarks (wrist-relative, scaled by mid-finger reach)
# Match the convention M8 was trained on (see evaluate_official_metrics.py)
def normalize_landmarks(lm_2d_px):
    """Returns (N, 42) wrist-relative + mid-finger-reach-normalized."""
    wrist = lm_2d_px[:, 0:1, :]
    rel = lm_2d_px - wrist
    # mid finger reach = distance from wrist to MIDDLE_MCP (index 9)
    middle_mcp = rel[:, 9, :]
    reach = np.linalg.norm(middle_mcp, axis=-1, keepdims=True) + 1e-6
    rel_n = rel / reach[..., None]
    return rel_n.reshape(rel_n.shape[0], -1)

lm_norm = normalize_landmarks(lm_px)
print(f'  normalized: {lm_norm.shape}')

# GT joints (in m, MANO 21-joint convention)
print('Loading GT joints...')
with open(os.path.join(FH, 'evaluation_xyz.json')) as f:
    gt_xyz = np.array(json.load(f), dtype=np.float32)  # (3960, 21, 3) in m
gt_xyz_mm = gt_xyz * 1000.0  # mm
print(f'  GT joints: {gt_xyz_mm.shape}')

# Image transform
tfm = T.Compose([T.Resize((224, 224)), T.ToTensor()])
img_dir = os.path.join(FH, 'evaluation/rgb')


def pa_mpjpe(p, g):
    p = p.astype(np.float64); g = g.astype(np.float64)
    t1 = g.mean(0); t2 = p.mean(0)
    m1 = g - t1; m2 = p - t2
    s1 = np.linalg.norm(m1) + 1e-8; s2 = np.linalg.norm(m2) + 1e-8
    R, s = orthogonal_procrustes(m1 / s1, m2 / s2)
    return np.linalg.norm(g - ((m2 / s2) @ R.T * s * s1 + t1), axis=-1).mean()


def main():
    N = len(gt_xyz_mm)
    pred_joints = np.zeros((N, 21, 3), dtype=np.float32)
    pred_rots = np.zeros((N, 16, 3, 3), dtype=np.float32)

    BATCH = 4   # CPU — keep batch small to avoid OOM
    with torch.no_grad():
        for s in tqdm(range(0, N, BATCH), desc='Inference (CPU)'):
            e = min(s + BATCH, N)
            lm_b = torch.from_numpy(lm_norm[s:e]).to(device).float()
            imgs = []
            for i in range(s, e):
                p = os.path.join(img_dir, f'{i:08d}.jpg')
                img = Image.open(p).convert('RGB')
                imgs.append(tfm(img))
            img_b = torch.stack(imgs).to(device)
            has_img = torch.ones(e - s, dtype=torch.bool, device=device)
            pos, rot = model(lm_b, images=img_b, has_image=has_img, return_rotations=True)
            pred_joints[s:e] = pos.cpu().numpy().reshape(-1, 21, 3)
            pred_rots[s:e]   = rot.cpu().numpy()

    print('\nComputing PA-MPJPE...')
    pred_j_w = pred_joints - pred_joints[:, 0:1]
    gt_j_w = gt_xyz_mm - gt_xyz_mm[:, 0:1]
    errs = np.array([pa_mpjpe(pred_j_w[i], gt_j_w[i]) for i in tqdm(range(N), desc='PA align')])

    results = {
        'checkpoint': 'semgcn_hybrid_m8_fresh_rot_best_rot.pth',
        'dataset': 'FreiHAND eval (3,960 frames)',
        'pa_mpjpe_mm': {
            'mean': float(errs.mean()),
            'median': float(np.median(errs)),
            'p90': float(np.percentile(errs, 90)),
            'p99': float(np.percentile(errs, 99)),
        },
        'f_at_eps_mm': {
            'f5': float((errs < 5).mean() * 100),
            'f10': float((errs < 10).mean() * 100),
            'f15': float((errs < 15).mean() * 100),
        },
        'n_samples': N,
    }
    np.save(os.path.join(PROJECT_ROOT, 'outputs/m8_freihand_pred_joints.npy'), pred_joints)
    np.save(os.path.join(PROJECT_ROOT, 'outputs/m8_freihand_pred_rotations.npy'), pred_rots)
    with open(os.path.join(PROJECT_ROOT, 'outputs/m8_freihand_eval.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print('\n=== M8 specialist on FreiHAND eval (CPU) ===')
    print(f'  PA-MPJPE mean:   {results["pa_mpjpe_mm"]["mean"]:.2f} mm')
    print(f'  PA-MPJPE median: {results["pa_mpjpe_mm"]["median"]:.2f} mm')
    print(f'  PA-MPJPE p90:    {results["pa_mpjpe_mm"]["p90"]:.2f} mm')
    print(f'  F@5mm:           {results["f_at_eps_mm"]["f5"]:.1f}%')
    print(f'  F@15mm:          {results["f_at_eps_mm"]["f15"]:.1f}%')
    print(f'\n  Saved -> outputs/m8_freihand_eval.json')
    print(f'  Saved -> outputs/m8_freihand_pred_joints.npy')


if __name__ == '__main__':
    main()
