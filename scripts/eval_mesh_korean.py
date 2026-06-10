"""
eval_mesh_korean.py
====================
Compute mesh quality metrics (MPVPE, F@5mm, F@15mm) on the Korean test set
using LBS with the Korean MANO template + predicted rotations.

Usage:
  my_venv/bin/python scripts/eval_mesh_korean.py \\
      --checkpoint models/semgcn_hybrid_m7_full_fix_best_rot.pth \\
      --n-samples 3000

Outputs JSON summary and prints headline numbers.
"""
import argparse, json, os, sys, pickle
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))
from eval_on_korean_test import load_model_from_checkpoint


def load_korean_template(template_path=None):
    """Load MANO template + parents. template_path=None defaults to Korean."""
    if template_path is None:
        template_path = os.path.join(PROJECT_ROOT, 'models', 'korean_mano_template.npz')
    if not os.path.isabs(template_path):
        template_path = os.path.join(PROJECT_ROOT, template_path)
    tpl = np.load(template_path, allow_pickle=True)
    v_template = tpl['v_template'].astype(np.float32)
    weights = tpl['weights'].astype(np.float32)
    J_regressor = tpl['J_regressor'].astype(np.float32)
    # Kintree from standard MANO (same across all our templates)
    # Hardcode the MANO parents to avoid chumpy dependency
    parents = np.array([-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14], dtype=np.int64)
    print(f'  Loaded template from {os.path.basename(template_path)}')
    return v_template, weights, J_regressor, parents


def lbs(rot_b16, v_template, weights, J_regressor, parents):
    """rot_b16: (B, 16, 3, 3). Returns vertices (B, 778, 3) in same units as v_template."""
    B = rot_b16.shape[0]
    J = J_regressor @ v_template
    G = np.zeros((B, 16, 4, 4), dtype=np.float32)
    G[:, 0, :3, :3] = rot_b16[:, 0]; G[:, 0, :3, 3] = J[0]; G[:, 0, 3, 3] = 1
    for i in range(1, 16):
        p = parents[i]
        Gi = np.zeros((B, 4, 4), dtype=np.float32)
        Gi[:, :3, :3] = rot_b16[:, i]; Gi[:, :3, 3] = J[i] - J[p]; Gi[:, 3, 3] = 1
        G[:, i] = np.einsum('bij,bjk->bik', G[:, p], Gi)
    for i in range(16):
        G[:, i, :3, 3] -= np.einsum('bij,j->bi', G[:, i, :3, :3], J[i])
    T_b = np.einsum('vj,bjpq->bvpq', weights, G)
    v_h = np.concatenate([v_template, np.ones((778, 1), dtype=np.float32)], axis=1)
    return np.einsum('bvpq,vq->bvp', T_b, v_h)[..., :3]


def procrustes_err_arr(p, g):
    p = p - p.mean(0); g = g - g.mean(0)
    sp, sg = np.linalg.norm(p), np.linalg.norm(g)
    if sp < 1e-8 or sg < 1e-8: return np.zeros(len(p))
    H = (p / sp).T @ (g / sg)
    U, S, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    s = S.sum() * sg / sp
    return np.linalg.norm(s * (p @ R.T) - g, axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--n-samples', type=int, default=3000)
    ap.add_argument('--data-dir', default=os.path.join(PROJECT_ROOT, 'data', 'aihub_korean_test'))
    ap.add_argument('--template', default=None,
                    help='Path to MANO template .npz (default: korean_mano_template.npz). '
                         'Use models/handy_mano_template.npz or standard_mano_template.npz to ablate.')
    ap.add_argument('--out', default=None, help='Output JSON path (default: stem of checkpoint + _mesh.json)')
    args = ap.parse_args()

    device = torch.device('cuda')
    v_template, weights, J_regressor, parents = load_korean_template(args.template)

    lm = torch.from_numpy(np.load(os.path.join(args.data_dir, 'landmarks2d.npy'))).float()
    rot_gt = np.load(os.path.join(args.data_dir, 'rotations.npy')).astype(np.float32)
    N = min(args.n_samples, len(lm))
    img_dir = os.path.join(args.data_dir, 'rgb')

    model, _, _ = load_model_from_checkpoint(args.checkpoint, device)
    model.eval()
    tfm = T.Compose([T.Resize((224, 224)), T.ToTensor()])

    print(f'Predicting rotations on {N} Korean test samples...')
    preds_rot = []
    with torch.no_grad():
        for i in range(0, N, 32):
            b = list(range(i, min(i + 32, N)))
            b_lm = lm[b].to(device)
            b_img = torch.stack([tfm(Image.open(os.path.join(img_dir, f'{j:06d}.jpg')).convert('RGB'))
                                 for j in b]).to(device)
            out = model(b_lm, images=b_img,
                        has_image=torch.ones(len(b), device=device),
                        return_rotations=True)
            pred = out[1] if isinstance(out, tuple) else out['rotations']
            preds_rot.append(pred.cpu().numpy())
    preds_rot = np.concatenate(preds_rot, axis=0)
    gts_rot = rot_gt[:N]

    print('Running LBS for predicted and GT meshes...')
    verts_pred = lbs(preds_rot, v_template, weights, J_regressor, parents) * 1000  # m → mm
    verts_gt = lbs(gts_rot, v_template, weights, J_regressor, parents) * 1000

    mpvpe = np.zeros(N); f5 = np.zeros(N); f15 = np.zeros(N)
    for k in range(N):
        d = procrustes_err_arr(verts_pred[k], verts_gt[k])
        mpvpe[k] = d.mean(); f5[k] = (d < 5).mean(); f15[k] = (d < 15).mean()

    results = {
        'checkpoint': args.checkpoint,
        'n_samples': N,
        'mpvpe_mean_mm': float(mpvpe.mean()),
        'mpvpe_median_mm': float(np.median(mpvpe)),
        'mpvpe_p90_mm': float(np.percentile(mpvpe, 90)),
        'f_at_5mm': float(f5.mean()),
        'f_at_15mm': float(f15.mean()),
    }

    out_path = args.out or args.checkpoint.replace('.pth', '_mesh.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f'\n=== Mesh quality on Korean test (N={N}) ===')
    print(f'  Checkpoint:  {os.path.basename(args.checkpoint)}')
    print(f'  MPVPE (PA):  {results["mpvpe_mean_mm"]:.2f} mm  (median {results["mpvpe_median_mm"]:.2f}, p90 {results["mpvpe_p90_mm"]:.2f})')
    print(f'  F@5mm:       {results["f_at_5mm"]*100:.1f}%')
    print(f'  F@15mm:      {results["f_at_15mm"]*100:.1f}%')
    print(f'  Saved -> {out_path}')


if __name__ == '__main__':
    main()
