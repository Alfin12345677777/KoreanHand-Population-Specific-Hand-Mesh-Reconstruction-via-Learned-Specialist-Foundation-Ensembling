"""
compare_gcn_vs_dualhead.py
==========================
Side-by-side skeleton comparison: GT vs gcn_v3 vs dh_v1
Layout: 3 rows (GT / gcn_v3 / dh_v1) × 4 cols (Rest / Mild / Mid / Fist)
Front view + side view per cell → 3×8 grid total

Usage:
  my_venv/bin/python scripts/compare_gcn_vs_dualhead.py
"""

import os, sys, json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

sys.path.insert(0, os.path.dirname(__file__))
from train_semgcn_lifter   import SemGCNLifter
from train_semgcn_dualhead import SemGCNDualHead

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR   = os.path.join(PROJECT_ROOT, 'models')
OUT_DIR      = os.path.join(PROJECT_ROOT, 'outputs', 'compare')

FREIHAND_LM  = os.path.join(DATA_DIR, 'landmarks_2d.npy')
FREIHAND_XYZ = os.path.join(DATA_DIR, 'training_xyz.json')
HO3D_LM      = os.path.join(DATA_DIR, 'ho3d_landmarks.npy')
HO3D_J3D     = os.path.join(DATA_DIR, 'ho3d_joints_3d.npy')

GCN_V3_CKPT = os.path.join(MODELS_DIR, 'semgcn_gcn_v3.pth')
DH_V1_CKPT  = os.path.join(MODELS_DIR, 'semgcn_dh_v1.pth')

RANDOM_SEED = 42

FINGER_COLORS = ['#e74c3c', '#e67e22', '#2ecc71', '#3498db', '#9b59b6']
FINGER_BONES  = [
    [(0,1),(1,2),(2,3),(3,4)],
    [(0,5),(5,6),(6,7),(7,8)],
    [(0,9),(9,10),(10,11),(11,12)],
    [(0,13),(13,14),(14,15),(15,16)],
    [(0,17),(17,18),(18,19),(19,20)],
]


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_data():
    lm_frei = np.load(FREIHAND_LM).astype(np.float32)
    with open(FREIHAND_XYZ) as f:
        xyz = json.load(f)
    j3d_frei = np.array(xyz, dtype=np.float32) * 1000.0
    j3d_frei -= j3d_frei[:, 0:1]

    parts_lm, parts_j3d = [lm_frei], [j3d_frei]
    if os.path.exists(HO3D_LM):
        parts_lm.append(np.load(HO3D_LM).astype(np.float32))
        parts_j3d.append(np.load(HO3D_J3D).astype(np.float32))

    lm_all  = np.concatenate(parts_lm,  axis=0)
    j3d_all = np.concatenate(parts_j3d, axis=0)
    return lm_all, j3d_all


def val_split(lm_all, j3d_all):
    N = len(lm_all)
    idx = np.random.RandomState(RANDOM_SEED).permutation(N)
    n_val = max(1, int(0.1 * N))
    val_idx = idx[N - n_val:]
    return lm_all[val_idx], j3d_all[val_idx]


def wrist_rel(lm):
    lm = lm.reshape(-1, 21, 2).copy()
    lm -= lm[:, 0:1]
    return lm.reshape(-1, 42)


def compute_curl(j3d):
    chains = [[5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20]]
    curls = np.zeros(len(j3d))
    for chain in chains:
        for i in range(len(chain)-2):
            a, b, c = chain[i], chain[i+1], chain[i+2]
            v1 = j3d[:, b] - j3d[:, a]
            v2 = j3d[:, c] - j3d[:, b]
            v1n = v1 / (np.linalg.norm(v1, axis=-1, keepdims=True) + 1e-8)
            v2n = v2 / (np.linalg.norm(v2, axis=-1, keepdims=True) + 1e-8)
            curls += np.arccos(np.clip((v1n * v2n).sum(-1), -1, 1))
    return curls


def run_inference(model, lm_wr, device, batch_size=512):
    preds = []
    with torch.no_grad():
        for s in range(0, len(lm_wr), batch_size):
            b = torch.from_numpy(lm_wr[s:s+batch_size]).to(device)
            preds.append(model(b).cpu())
    return torch.cat(preds).view(-1, 21, 3).numpy()


def pick_categories(j3d_val, curls):
    s = np.argsort(curls)
    n = len(s)
    return {
        'Rest':     s[int(n * 0.05)],
        'Mild Curl': s[int(n * 0.35)],
        'Mid Curl':  s[int(n * 0.65)],
        'Fist':      s[int(n * 0.95)],
    }


def plot_skel(ax, j3d, alpha=1.0, lw=2.5):
    for fi, bones in enumerate(FINGER_BONES):
        c = FINGER_COLORS[fi]
        for a, b in bones:
            ax.plot([j3d[a,0], j3d[b,0]],
                    [j3d[a,1], j3d[b,1]],
                    [j3d[a,2], j3d[b,2]],
                    color=c, alpha=alpha, linewidth=lw)
    ax.scatter(j3d[:,0], j3d[:,1], j3d[:,2],
               c='white', s=18, alpha=alpha,
               edgecolors='gray', linewidth=0.4, zorder=5)


def set_limits(ax, joints_list):
    all_pts = np.vstack(joints_list)
    c = all_pts.mean(0)
    r = max(all_pts.ptp(0)) * 0.6
    ax.set_xlim(c[0]-r, c[0]+r)
    ax.set_ylim(c[1]-r, c[1]+r)
    ax.set_zlim(c[2]-r, c[2]+r)
    ax.set_axis_off()


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(OUT_DIR, exist_ok=True)

    # ── Load models ──
    ckpt_v3 = torch.load(GCN_V3_CKPT, map_location=device, weights_only=False)
    model_v3 = SemGCNLifter(gcn_hidden=ckpt_v3.get('gcn_hidden', 256))
    model_v3.load_state_dict(ckpt_v3['model_state_dict'])
    model_v3.to(device).eval()
    v3_mpjpe = ckpt_v3.get('mpjpe', 0)

    ckpt_dh = torch.load(DH_V1_CKPT, map_location=device, weights_only=False)
    model_dh = SemGCNDualHead(gcn_hidden=ckpt_dh.get('gcn_hidden', 256))
    model_dh.load_state_dict(ckpt_dh['model_state_dict'])
    model_dh.to(device).eval()
    dh_mpjpe  = ckpt_dh.get('mpjpe', 0)
    dh_roterr = ckpt_dh.get('rot_err', 0)

    print(f'gcn_v3: {v3_mpjpe:.2f}mm | dh_v1: {dh_mpjpe:.2f}mm / {dh_roterr:.1f}°')

    # ── Load data ──
    lm_all, j3d_all = load_data()
    lm_val, j3d_val = val_split(lm_all, j3d_all)
    lm_wr = wrist_rel(lm_val)
    curls = compute_curl(j3d_val)

    # ── Run inference ──
    print('Running gcn_v3 ...')
    pred_v3 = run_inference(model_v3, lm_wr, device)
    print('Running dh_v1 ...')
    pred_dh = run_inference(model_dh, lm_wr, device)

    # ── Pick samples ──
    cats = pick_categories(j3d_val, curls)
    cat_names = list(cats.keys())
    indices   = list(cats.values())

    gt_samps   = j3d_val[indices]   # (4, 21, 3)
    v3_samps   = pred_v3[indices]
    dh_samps   = pred_dh[indices]

    mpjpe_v3 = np.linalg.norm(v3_samps - gt_samps, axis=-1).mean(axis=-1)
    mpjpe_dh = np.linalg.norm(dh_samps - gt_samps, axis=-1).mean(axis=-1)

    # ── Plot: 3 rows × 8 cols (front+side per pose) ──
    # Row 0 = GT, Row 1 = gcn_v3, Row 2 = dh_v1
    # Each pose gets 2 columns: front view + side view
    n_poses = 4
    fig = plt.figure(figsize=(22, 11), facecolor='#0d0d0d')

    row_labels = [
        f'Ground Truth',
        f'gcn_v3  ({v3_mpjpe:.2f}mm overall)',
        f'dh_v1   ({dh_mpjpe:.2f}mm pos / {dh_roterr:.1f}° rot)',
    ]
    row_data = [gt_samps, v3_samps, dh_samps]
    row_alphas = [0.9, 1.0, 1.0]

    for row in range(3):
        for col in range(n_poses):
            j3d = row_data[row][col]
            gt  = gt_samps[col]

            err_str = ''
            if row == 1:
                err_str = f'  err={mpjpe_v3[col]:.1f}mm'
            elif row == 2:
                err_str = f'  err={mpjpe_dh[col]:.1f}mm'

            # Front view
            ax_f = fig.add_subplot(3, 8, row * 8 + col * 2 + 1, projection='3d')
            ax_f.set_facecolor('#1c1c1c')
            if row > 0:
                plot_skel(ax_f, gt, alpha=0.20, lw=1.2)   # faded GT underneath
            plot_skel(ax_f, j3d, alpha=row_alphas[row], lw=2.5)
            ax_f.view_init(elev=15, azim=-70)
            set_limits(ax_f, [gt, j3d])

            title_top = ''
            if row == 0:
                title_top = f'{cat_names[col]}\ncurl={curls[indices[col]]:.1f}'
            elif col == 0:
                title_top = ''
            ax_f.set_title(title_top + err_str,
                           color='white' if row == 0 else '#aaaaaa',
                           fontsize=8.5, pad=2)

            # Side view
            ax_s = fig.add_subplot(3, 8, row * 8 + col * 2 + 2, projection='3d')
            ax_s.set_facecolor('#1c1c1c')
            if row > 0:
                plot_skel(ax_s, gt, alpha=0.20, lw=1.2)
            plot_skel(ax_s, j3d, alpha=row_alphas[row], lw=2.5)
            ax_s.view_init(elev=15, azim=0)
            set_limits(ax_s, [gt, j3d])
            if row == 0 and col == 0:
                ax_s.set_title('side', color='gray', fontsize=7, pad=2)

        # Row label on left
        fig.text(0.01, 0.83 - row * 0.31, row_labels[row],
                 color='white', fontsize=9, va='center',
                 rotation=90, fontweight='bold')

    fig.suptitle('Skeleton Comparison — GT vs gcn_v3 (8.24mm) vs dh_v1 (11.19mm / 20.6° rot)\n'
                 'Solid = model output  |  Faded = GT (where visible)',
                 color='white', fontsize=12, y=1.01)

    plt.tight_layout(rect=[0.03, 0, 1, 1])
    out_path = os.path.join(OUT_DIR, 'gcn_vs_dualhead_comparison.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='#0d0d0d')
    plt.close()

    print(f'\nSaved → {out_path}')
    print('\nPer-pose MPJPE:')
    for i, name in enumerate(cat_names):
        print(f'  {name:10s}  gcn_v3={mpjpe_v3[i]:.1f}mm  dh_v1={mpjpe_dh[i]:.1f}mm')


if __name__ == '__main__':
    main()
