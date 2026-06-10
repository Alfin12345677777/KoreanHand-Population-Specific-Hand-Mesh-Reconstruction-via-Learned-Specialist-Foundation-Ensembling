"""
eval_cross_dataset.py
======================
Evaluate a checkpoint on cross-dataset test splits to demonstrate generalization
beyond Korean. Reports PA-MPJPE per dataset.

Usage:
  CUDA_VISIBLE_DEVICES=1 my_venv/bin/python scripts/eval_cross_dataset.py \\
      --checkpoint models/semgcn_hybrid_m8_fresh_rot_best_rot.pth
"""
import os, sys, argparse
import numpy as np
import torch
from scipy.linalg import orthogonal_procrustes

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))
from evaluate_official_metrics import load_model_from_checkpoint


def pa_mpjpe(p, g):
    """PA-MPJPE on a single sample: (21, 3) preds vs (21, 3) GT."""
    p = p.astype(np.float64); g = g.astype(np.float64)
    t1 = g.mean(0); t2 = p.mean(0)
    m1 = g - t1; m2 = p - t2
    s1 = np.linalg.norm(m1) + 1e-8
    s2 = np.linalg.norm(m2) + 1e-8
    R, s = orthogonal_procrustes(m1 / s1, m2 / s2)
    p_al = (m2 / s2) @ R.T * s * s1 + t1
    return np.linalg.norm(g - p_al, axis=-1).mean()


def eval_dataset(model, device, landmarks, joints_gt, indices, batch_size=128, name=''):
    """Run model on landmark inputs only, compute PA-MPJPE."""
    landmarks = landmarks[indices]
    joints_gt = joints_gt[indices]
    N = len(landmarks)
    print(f'\n=== {name}: {N} val frames ===')

    errs = []
    has_img = torch.zeros(batch_size, dtype=torch.bool, device=device)
    with torch.no_grad():
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            lm_b = torch.from_numpy(landmarks[s:e]).to(device).float()
            # No images for cross-dataset eval — landmarks only
            out = model(lm_b, has_image=has_img[:e-s], return_rotations=True)
            j_pred = out[0].cpu().numpy().reshape(-1, 21, 3) if isinstance(out, tuple) else \
                     out['pos'].cpu().numpy().reshape(-1, 21, 3)
            # Wrist-align both
            j_pred = j_pred - j_pred[:, 0:1]
            j_gt = joints_gt[s:e] - joints_gt[s:e][:, 0:1]
            for i in range(e - s):
                errs.append(pa_mpjpe(j_pred[i], j_gt[i]))

    errs = np.array(errs)
    print(f'  PA-MPJPE  mean={errs.mean():.2f}  median={np.median(errs):.2f}  p90={np.percentile(errs,90):.2f}')
    print(f'  F@5mm    {(errs<5).mean()*100:.1f}%')
    print(f'  F@15mm   {(errs<15).mean()*100:.1f}%')
    return {
        'name': name,
        'n_samples': N,
        'pa_mpjpe_mean': float(errs.mean()),
        'pa_mpjpe_median': float(np.median(errs)),
        'pa_mpjpe_p90': float(np.percentile(errs, 90)),
        'f5_pct': float((errs < 5).mean() * 100),
        'f15_pct': float((errs < 15).mean() * 100),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out', default='outputs/cross_dataset_eval.json')
    ap.add_argument('--ief-iters', type=int, default=None,
                    help='Override auto-detected IEF iters (use 5 for models trained with --ief-iters 5)')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, _, _ = load_model_from_checkpoint(
        args.checkpoint, device, ief_iters_override=args.ief_iters)
    model.eval()

    results = {'checkpoint': os.path.basename(args.checkpoint)}

    # HO-3D val
    ho_lm = np.load(os.path.join(PROJECT_ROOT, 'data/ho3d_landmarks.npy'))
    ho_j = np.load(os.path.join(PROJECT_ROOT, 'data/ho3d_joints_3d.npy'))
    ho_idx = np.load(os.path.join(PROJECT_ROOT, 'data/ho3d_val_indices.npy'))
    print(f'HO-3D landmarks shape: {ho_lm.shape}, joints shape: {ho_j.shape}, val indices: {len(ho_idx)}')
    results['HO3D'] = eval_dataset(model, device, ho_lm, ho_j, ho_idx, name='HO-3D val')

    # DexYCB val
    dex_lm = np.load(os.path.join(PROJECT_ROOT, 'data/dexycb_landmarks.npy'))
    dex_j  = np.load(os.path.join(PROJECT_ROOT, 'data/dexycb_joints_3d.npy'))
    dex_idx = np.load(os.path.join(PROJECT_ROOT, 'data/dexycb_val_indices.npy'))
    print(f'DexYCB landmarks shape: {dex_lm.shape}, joints shape: {dex_j.shape}, val indices: {len(dex_idx)}')
    results['DexYCB'] = eval_dataset(model, device, dex_lm, dex_j, dex_idx, name='DexYCB val')

    # Summary
    print('\n=== CROSS-DATASET SUMMARY ===')
    print(f'{"Dataset":<14s}  {"N":>6s}  {"PA-MPJPE":>9s}  {"F@5":>6s}  {"F@15":>6s}')
    for k in ['HO3D', 'DexYCB']:
        r = results[k]
        print(f'  {r["name"]:<12s}  {r["n_samples"]:>6d}  {r["pa_mpjpe_mean"]:>9.2f}  {r["f5_pct"]:>5.1f}%  {r["f15_pct"]:>5.1f}%')

    import json
    out_path = args.out if os.path.isabs(args.out) else os.path.join(PROJECT_ROOT, args.out)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nSaved -> {out_path}')


if __name__ == '__main__':
    main()
