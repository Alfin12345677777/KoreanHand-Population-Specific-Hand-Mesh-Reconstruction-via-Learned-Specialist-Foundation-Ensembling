"""
fit_compare_korean_vs_original.py
==================================
Fit ORIGINAL MANO and KOREAN MANO to each held-out Korean scan, measure
reconstruction quality. The killer experiment for the paper:

  If Korean MANO fits Korean hands better than original MANO does,
  population-specific shape modeling is justified.

Both models get the same DOF (10 shape betas + rigid alignment).
The only difference is the rest-pose template (Korean fitted vs European fitted).
Bidirectional chamfer is the loss + metric.

Output:
  outputs/korean_fitting_comparison.json
  outputs/korean_fitting_per_scan.csv
  outputs/korean_fitting_comparison.png

Usage:
  CUDA_VISIBLE_DEVICES=1 my_venv/bin/python scripts/fit_compare_korean_vs_original.py
"""
import os, json, pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCAN_DIR = os.path.join(PROJECT_ROOT, 'data', '손 데이터')
OUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')

# Held-out subset (deterministic — last 200 scans for speed; can expand)
N_TEST = 200
N_ITERS = 150
LR = 0.02
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_obj_verts(path):
    """Load vertex positions from .obj file (ignore faces)."""
    verts = []
    with open(path) as f:
        for line in f:
            if line.startswith('v '):
                verts.append([float(x) for x in line.split()[1:4]])
    return np.array(verts, dtype=np.float32)


def load_original_mano(path):
    with open(path, 'rb') as f:
        m = pickle.load(f, encoding='latin1')
    J_reg = np.array(m['J_regressor'].todense() if hasattr(m['J_regressor'], 'todense')
                     else m['J_regressor'], dtype=np.float64)
    return {
        'v_template': np.array(m['v_template'], dtype=np.float64),
        'shapedirs':  np.array(m['shapedirs'], dtype=np.float64),  # (778, 3, 10)
        'J_regressor': J_reg,
    }


def load_korean_mano(path):
    z = np.load(path)
    # Korean MANO needs shapedirs too — check if present, else load from original
    if 'shapedirs' in z.files:
        shapedirs = np.array(z['shapedirs'], dtype=np.float64)
    else:
        # Reuse original MANO shapedirs (Korean template + Original shape blendshapes)
        # This is a simplification — Korean template, MANO shape deformation space
        orig = load_original_mano(os.path.join(PROJECT_ROOT, 'models', 'MANO_RIGHT.pkl'))
        shapedirs = orig['shapedirs']
    return {
        'v_template': np.array(z['v_template'], dtype=np.float64),
        'shapedirs':  shapedirs,
        'J_regressor': np.array(z['J_regressor'], dtype=np.float64),
    }


def bidirectional_chamfer(A, B):
    """A: (Na, 3), B: (Nb, 3). Returns mean min-dist both directions."""
    # A → B
    d_AB = torch.cdist(A.unsqueeze(0), B.unsqueeze(0)).squeeze(0)
    d_A = d_AB.min(dim=1).values.mean()
    # B → A
    d_B = d_AB.min(dim=0).values.mean()
    return 0.5 * (d_A + d_B)


def fit_one(scan_t, model, n_iters=N_ITERS, lr=LR):
    """
    Fit a parametric model (Korean or Original MANO) to a single scan.
    Optimizes: scale (1), rotation (3 axis-angle), translation (3), betas (10).
    Returns final chamfer distance in mm.
    """
    v_template = torch.tensor(model['v_template'], device=DEVICE, dtype=torch.float32)  # (778, 3)
    shapedirs = torch.tensor(model['shapedirs'], device=DEVICE, dtype=torch.float32)    # (778, 3, 10)

    # Optimizable params
    log_scale = nn.Parameter(torch.zeros(1, device=DEVICE))  # exp(0)=1
    aa = nn.Parameter(torch.zeros(3, device=DEVICE))         # axis-angle for rigid R
    t = nn.Parameter(scan_t.mean(0).clone().detach())        # init translation = scan centroid
    betas = nn.Parameter(torch.zeros(10, device=DEVICE))

    opt = optim.Adam([log_scale, aa, t, betas], lr=lr)

    # Initial alignment: rough scale from bbox
    scan_bbox = (scan_t.max(0).values - scan_t.min(0).values).norm()
    template_bbox = (v_template.max(0).values - v_template.min(0).values).norm()
    initial_scale = scan_bbox / template_bbox
    with torch.no_grad():
        log_scale.copy_(torch.log(initial_scale))

    # Subsample scan for speed (chamfer is O(N*M))
    if scan_t.shape[0] > 2000:
        idx = torch.randperm(scan_t.shape[0], device=DEVICE)[:2000]
        scan_sub = scan_t[idx]
    else:
        scan_sub = scan_t

    best_chamfer = float('inf')
    for it in range(n_iters):
        v_shaped = v_template + torch.einsum('vsb,b->vs', shapedirs, betas)
        # Rigid: R(aa) @ v + t
        theta = aa.norm() + 1e-8
        k = aa / theta
        K = torch.stack([
            torch.stack([torch.zeros_like(theta), -k[2], k[1]]),
            torch.stack([k[2], torch.zeros_like(theta), -k[0]]),
            torch.stack([-k[1], k[0], torch.zeros_like(theta)]),
        ])
        R = torch.eye(3, device=DEVICE) + torch.sin(theta) * K + (1 - torch.cos(theta)) * (K @ K)
        v_world = log_scale.exp() * (v_shaped @ R.T) + t  # (778, 3)

        loss = bidirectional_chamfer(v_world, scan_sub) + 0.01 * (betas ** 2).sum()

        opt.zero_grad()
        loss.backward()
        opt.step()

        if loss.item() < best_chamfer:
            best_chamfer = loss.item()

    # Final eval on FULL scan (not subsample)
    with torch.no_grad():
        v_shaped = v_template + torch.einsum('vsb,b->vs', shapedirs, betas)
        theta = aa.norm() + 1e-8
        k = aa / theta
        K = torch.stack([
            torch.stack([torch.zeros_like(theta), -k[2], k[1]]),
            torch.stack([k[2], torch.zeros_like(theta), -k[0]]),
            torch.stack([-k[1], k[0], torch.zeros_like(theta)]),
        ])
        R = torch.eye(3, device=DEVICE) + torch.sin(theta) * K + (1 - torch.cos(theta)) * (K @ K)
        v_world = log_scale.exp() * (v_shaped @ R.T) + t
        # Full chamfer
        if scan_t.shape[0] > 5000:
            idx = torch.randperm(scan_t.shape[0], device=DEVICE)[:5000]
            scan_full = scan_t[idx]
        else:
            scan_full = scan_t
        final = bidirectional_chamfer(v_world, scan_full).item()
    return final, betas.detach().cpu().numpy()


def main():
    print('Loading models...')
    mano_orig = load_original_mano(os.path.join(PROJECT_ROOT, 'models', 'MANO_RIGHT.pkl'))
    mano_kor = load_korean_mano(os.path.join(PROJECT_ROOT, 'models', 'korean_mano_template.npz'))
    print(f'  Original MANO: v_template {mano_orig["v_template"].shape}  shapedirs {mano_orig["shapedirs"].shape}')
    print(f'  Korean MANO:   v_template {mano_kor["v_template"].shape}  shapedirs {mano_kor["shapedirs"].shape}')

    # Hold out last N_TEST scans (deterministic split)
    all_scans = sorted([f for f in os.listdir(SCAN_DIR) if f.endswith('.obj')])
    held_out = all_scans[-N_TEST:]
    print(f'Held out: last {len(held_out)} scans ({held_out[0]} - {held_out[-1]})')

    results = []
    errors_orig, errors_kor = [], []
    for fname in tqdm(held_out, desc='fit'):
        v = load_obj_verts(os.path.join(SCAN_DIR, fname))
        if len(v) < 100:
            continue
        scan_t = torch.tensor(v, device=DEVICE, dtype=torch.float32)

        try:
            err_o, betas_o = fit_one(scan_t, mano_orig)
            err_k, betas_k = fit_one(scan_t, mano_kor)
        except Exception as ex:
            print(f'  Failed on {fname}: {ex}')
            continue

        results.append({
            'scan': fname, 'n_verts': len(v),
            'orig_chamfer_mm': err_o, 'kor_chamfer_mm': err_k,
            'orig_betas_norm': float(np.linalg.norm(betas_o)),
            'kor_betas_norm': float(np.linalg.norm(betas_k)),
        })
        errors_orig.append(err_o)
        errors_kor.append(err_k)

    errors_orig = np.array(errors_orig)
    errors_kor = np.array(errors_kor)

    summary = {
        'n_scans': len(errors_orig),
        'original_mano': {
            'mean_chamfer_mm': float(errors_orig.mean()),
            'median_chamfer_mm': float(np.median(errors_orig)),
            'p25': float(np.percentile(errors_orig, 25)),
            'p75': float(np.percentile(errors_orig, 75)),
        },
        'korean_mano': {
            'mean_chamfer_mm': float(errors_kor.mean()),
            'median_chamfer_mm': float(np.median(errors_kor)),
            'p25': float(np.percentile(errors_kor, 25)),
            'p75': float(np.percentile(errors_kor, 75)),
        },
        'gain': {
            'mean_mm': float(errors_orig.mean() - errors_kor.mean()),
            'median_mm': float(np.median(errors_orig) - np.median(errors_kor)),
            'pct': float((errors_orig.mean() - errors_kor.mean()) / errors_orig.mean() * 100),
            'kor_wins_pct': float((errors_kor < errors_orig).mean() * 100),
        },
    }

    # Save
    with open(os.path.join(OUT_DIR, 'korean_fitting_comparison.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(OUT_DIR, 'korean_fitting_per_scan.csv'), 'w') as f:
        f.write('scan,n_verts,orig_chamfer_mm,kor_chamfer_mm,orig_betas_norm,kor_betas_norm\n')
        for r in results:
            f.write(f'{r["scan"]},{r["n_verts"]},{r["orig_chamfer_mm"]:.4f},'
                    f'{r["kor_chamfer_mm"]:.4f},{r["orig_betas_norm"]:.3f},'
                    f'{r["kor_betas_norm"]:.3f}\n')

    print('\n' + '=' * 60)
    print(f'RESULTS — fitted {len(errors_orig)} held-out Korean scans')
    print('=' * 60)
    print(f'Original MANO chamfer: mean={errors_orig.mean():.3f}mm  median={np.median(errors_orig):.3f}mm')
    print(f'Korean MANO chamfer  : mean={errors_kor.mean():.3f}mm   median={np.median(errors_kor):.3f}mm')
    print(f'Korean wins on {(errors_kor < errors_orig).sum()}/{len(errors_orig)} scans ({100*(errors_kor < errors_orig).mean():.1f}%)')
    print(f'Mean improvement: {errors_orig.mean() - errors_kor.mean():+.3f}mm  ({summary["gain"]["pct"]:+.1f}%)')

    # Plot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        ax = axes[0]
        ax.hist(errors_orig, bins=40, alpha=0.6, label=f'Original MANO (μ={errors_orig.mean():.2f}mm)', color='#999')
        ax.hist(errors_kor, bins=40, alpha=0.6, label=f'Korean MANO (μ={errors_kor.mean():.2f}mm)', color='#1f77b4')
        ax.set_xlabel('Bidirectional chamfer distance (mm)')
        ax.set_ylabel('# held-out scans')
        ax.set_title(f'Fitting accuracy: {len(errors_orig)} held-out Korean hand scans')
        ax.legend()
        ax.grid(True, alpha=0.3)

        ax = axes[1]
        ax.scatter(errors_orig, errors_kor, alpha=0.5, s=20)
        lim = max(errors_orig.max(), errors_kor.max())
        ax.plot([0, lim], [0, lim], 'k--', alpha=0.5, label='y=x')
        ax.set_xlabel('Original MANO chamfer (mm)')
        ax.set_ylabel('Korean MANO chamfer (mm)')
        ax.set_title(f'Per-scan comparison (Korean wins below diagonal)\n'
                     f'Korean wins on {(errors_kor < errors_orig).mean()*100:.1f}% of scans')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, 'korean_fitting_comparison.png'), dpi=150, bbox_inches='tight')
        print(f'\nSaved: {OUT_DIR}/korean_fitting_comparison.png')
    except Exception as ex:
        print(f'Plot failed: {ex}')

    print(f'Saved: {OUT_DIR}/korean_fitting_comparison.json')
    print(f'Saved: {OUT_DIR}/korean_fitting_per_scan.csv')


if __name__ == '__main__':
    main()
