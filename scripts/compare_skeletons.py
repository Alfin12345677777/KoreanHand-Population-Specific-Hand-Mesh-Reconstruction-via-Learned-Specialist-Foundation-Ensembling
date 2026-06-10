"""
compare_skeletons.py
====================
Visualize SemGCN predicted vs GT 3D skeletons for 4 pose categories:
  fist, mid-curl, mild-curl, rest (open hand)

Usage:
  my_venv/bin/python scripts/compare_skeletons.py
"""

import os, sys, json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

sys.path.insert(0, os.path.dirname(__file__))
from train_semgcn_lifter import SemGCNLifter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
OUT_DIR    = os.path.join(PROJECT_ROOT, 'outputs', 'compare')

FREIHAND_LM   = os.path.join(DATA_DIR, 'landmarks_2d.npy')
FREIHAND_XYZ  = os.path.join(DATA_DIR, 'training_xyz.json')
HO3D_LM       = os.path.join(DATA_DIR, 'ho3d_landmarks.npy')
HO3D_J3D      = os.path.join(DATA_DIR, 'ho3d_joints_3d.npy')
CHECKPOINT     = os.path.join(MODELS_DIR, 'semgcn_gcn_v3.pth')

BONES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
]

FINGER_COLORS = ['#e74c3c', '#e67e22', '#2ecc71', '#3498db', '#9b59b6']
FINGER_BONES = [
    [(0,1),(1,2),(2,3),(3,4)],
    [(0,5),(5,6),(6,7),(7,8)],
    [(0,9),(9,10),(10,11),(11,12)],
    [(0,13),(13,14),(14,15),(15,16)],
    [(0,17),(17,18),(18,19),(19,20)],
]

RANDOM_SEED = 42


def compute_curl(j3d):
    """Compute curl score per sample — higher = more curled (fist-like)."""
    # Sum of angles at MCP, PIP joints for 4 fingers (excl thumb)
    finger_chains = [
        [5,6,7,8], [9,10,11,12], [13,14,15,16], [17,18,19,20]
    ]
    curls = np.zeros(len(j3d))
    for chain in finger_chains:
        for i in range(len(chain)-2):
            a, b, c = chain[i], chain[i+1], chain[i+2]
            v1 = j3d[:, b] - j3d[:, a]
            v2 = j3d[:, c] - j3d[:, b]
            v1n = v1 / (np.linalg.norm(v1, axis=-1, keepdims=True) + 1e-8)
            v2n = v2 / (np.linalg.norm(v2, axis=-1, keepdims=True) + 1e-8)
            cos = np.clip((v1n * v2n).sum(-1), -1, 1)
            curls += np.arccos(cos)
    return curls


def plot_skeleton_3d(ax, j3d, color_alpha=1.0, marker='o', marker_size=20, label_prefix=''):
    """Plot 3D hand skeleton on axis."""
    for fi, bones in enumerate(FINGER_BONES):
        c = FINGER_COLORS[fi]
        for a, b in bones:
            ax.plot([j3d[a,0], j3d[b,0]],
                    [j3d[a,1], j3d[b,1]],
                    [j3d[a,2], j3d[b,2]],
                    color=c, alpha=color_alpha, linewidth=2.5 if color_alpha > 0.5 else 1.5)
    ax.scatter(j3d[:,0], j3d[:,1], j3d[:,2],
               c='white', s=marker_size, alpha=color_alpha,
               marker=marker, zorder=5, edgecolors='gray', linewidth=0.5)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load checkpoint
    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    gcn_hidden = ckpt.get('gcn_hidden', 256)
    model = SemGCNLifter(gcn_hidden=gcn_hidden)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()
    print(f'SemGCN: epoch={ckpt.get("epoch","?")}, MPJPE={ckpt.get("mpjpe",0):.2f}mm, hidden={gcn_hidden}')

    # Load data (same merge as training)
    print('Loading data ...')
    lm_frei = np.load(FREIHAND_LM).astype(np.float32)
    with open(FREIHAND_XYZ) as f:
        xyz = json.load(f)
    j3d_frei = np.array(xyz, dtype=np.float32) * 1000.0
    j3d_frei -= j3d_frei[:, 0:1]

    parts_lm, parts_j3d = [lm_frei], [j3d_frei]
    if os.path.exists(HO3D_LM):
        lm_ho3d = np.load(HO3D_LM).astype(np.float32)
        j3d_ho3d = np.load(HO3D_J3D).astype(np.float32)
        parts_lm.append(lm_ho3d)
        parts_j3d.append(j3d_ho3d)

    lm_all = np.concatenate(parts_lm, axis=0)
    j3d_all = np.concatenate(parts_j3d, axis=0)
    N = len(lm_all)

    # Use same val split as training
    idx = np.random.RandomState(RANDOM_SEED).permutation(N)
    n_val = max(1, int(0.1 * N))
    val_idx = idx[N - n_val:]

    lm_val = lm_all[val_idx]
    j3d_val = j3d_all[val_idx]

    # Compute curl for val set
    curls = compute_curl(j3d_val)

    # Sort by curl and pick samples from each quartile
    sorted_i = np.argsort(curls)
    n = len(sorted_i)

    categories = {
        'Rest (Open)':   sorted_i[int(n * 0.05)],   # low curl
        'Mild Curl':     sorted_i[int(n * 0.35)],   # ~35th percentile
        'Mid Curl':      sorted_i[int(n * 0.65)],   # ~65th percentile
        'Fist (Closed)': sorted_i[int(n * 0.95)],   # high curl
    }

    # Normalize landmarks (wrist-relative, same as training)
    lm_val_wr = lm_val.reshape(-1, 21, 2).copy()
    lm_val_wr -= lm_val_wr[:, 0:1]
    lm_val_wr = lm_val_wr.reshape(-1, 42)

    # Run inference on selected samples
    sample_indices = list(categories.values())
    lm_batch = torch.from_numpy(lm_val_wr[sample_indices]).to(device)
    with torch.no_grad():
        pred_batch = model(lm_batch).cpu().numpy().reshape(-1, 21, 3)

    gt_batch = j3d_val[sample_indices].reshape(-1, 21, 3)

    # Compute per-sample MPJPE
    mpjpes = np.linalg.norm(pred_batch - gt_batch, axis=-1).mean(axis=-1)

    # ── Plot ──────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(20, 10), facecolor='#111111')
    fig.suptitle('SemGCN v3 (8.24mm) — Predicted vs GT Skeletons\n'
                 'Solid = Prediction, Faded = Ground Truth',
                 color='white', fontsize=14, y=0.98)

    cat_names = list(categories.keys())

    for col, name in enumerate(cat_names):
        si = sample_indices[col]
        gt = gt_batch[col]
        pred = pred_batch[col]
        err = mpjpes[col]
        curl_val = curls[si]

        # Front view (XY)
        ax1 = fig.add_subplot(2, 4, col + 1, projection='3d')
        ax1.set_facecolor('#1a1a1a')
        plot_skeleton_3d(ax1, gt, color_alpha=0.3, marker='o', marker_size=15)
        plot_skeleton_3d(ax1, pred, color_alpha=1.0, marker='s', marker_size=20)
        ax1.set_title(f'{name}\nMPJPE: {err:.1f}mm | curl: {curl_val:.1f}',
                      color='white', fontsize=10)
        ax1.view_init(elev=15, azim=-70)
        ax1.set_axis_off()

        # Set equal aspect
        all_pts = np.vstack([gt, pred])
        c = all_pts.mean(0)
        r = max(all_pts.ptp(0)) * 0.6
        ax1.set_xlim(c[0]-r, c[0]+r)
        ax1.set_ylim(c[1]-r, c[1]+r)
        ax1.set_zlim(c[2]-r, c[2]+r)

        # Side view (YZ)
        ax2 = fig.add_subplot(2, 4, 4 + col + 1, projection='3d')
        ax2.set_facecolor('#1a1a1a')
        plot_skeleton_3d(ax2, gt, color_alpha=0.3, marker='o', marker_size=15)
        plot_skeleton_3d(ax2, pred, color_alpha=1.0, marker='s', marker_size=20)
        ax2.set_title('Side View', color='gray', fontsize=9)
        ax2.view_init(elev=15, azim=0)
        ax2.set_axis_off()
        ax2.set_xlim(c[0]-r, c[0]+r)
        ax2.set_ylim(c[1]-r, c[1]+r)
        ax2.set_zlim(c[2]-r, c[2]+r)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = os.path.join(OUT_DIR, 'semgcn_v3_skeleton_comparison.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='#111111')
    plt.close()

    print(f'\nSaved → {out_path}')
    print(f'\nPer-category results:')
    for col, name in enumerate(cat_names):
        print(f'  {name:18s}  MPJPE: {mpjpes[col]:.1f}mm  curl: {curls[sample_indices[col]]:.1f}')


if __name__ == '__main__':
    main()
