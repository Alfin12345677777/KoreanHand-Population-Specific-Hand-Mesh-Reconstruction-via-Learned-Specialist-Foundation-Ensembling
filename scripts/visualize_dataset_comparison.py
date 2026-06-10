"""
visualize_dataset_comparison.py
================================
Compare FreiHAND, HO3D, and MANO-Synthetic datasets across six dimensions:

  1. Finger curl score distribution  — is synthetic actually fist-biased?
  2. PCA of 2D landmarks             — does synthetic cover same input space?
  3. Middle-finger bone lengths       — are bone proportions matched?
  4. Z-depth range per sample         — 3D depth coverage
  5. Fingertip height (curl quality)  — how far fingertips curl toward palm
  6. Example poses                    — visual sanity check (3D skeletons)

Usage:
  my_venv/bin/python scripts/visualize_dataset_comparison.py
  my_venv/bin/python scripts/visualize_dataset_comparison.py --no-synth
"""

import os
import argparse
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.decomposition import PCA
from matplotlib.patches import Patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(PROJECT_ROOT, 'data')
OUTPUTS_DIR  = os.path.join(PROJECT_ROOT, 'outputs')

FREIHAND_LM_NPY   = os.path.join(DATA_DIR, 'landmarks_2d.npy')
FREIHAND_XYZ_JSON = os.path.join(DATA_DIR, 'training_xyz.json')
HO3D_LM_NPY       = os.path.join(DATA_DIR, 'ho3d_landmarks.npy')
HO3D_J3D_NPY      = os.path.join(DATA_DIR, 'ho3d_joints_3d.npy')
SYNTH_LM_NPY       = os.path.join(DATA_DIR, 'mano_synth_landmarks.npy')
SYNTH_J3D_NPY      = os.path.join(DATA_DIR, 'mano_synth_joints_3d.npy')

DARK_BG = '#0d1117'
COLORS  = {'FreiHAND': '#4ECDC4', 'HO3D': '#FF6B6B', 'Synthetic': '#F9CA24'}

FINGER_BONES_MP = [
    (1,2),(2,3),(3,4),
    (5,6),(6,7),(7,8),
    (9,10),(10,11),(11,12),
    (13,14),(14,15),(15,16),
    (17,18),(18,19),(19,20),
]
SKELETON_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
]
FINGER_COLORS = ['#e74c3c','#3498db','#2ecc71','#f39c12','#9b59b6']


# ---------------------------------------------------------------------------
# Feature computation helpers
# ---------------------------------------------------------------------------

def curl_score(j3d_all):
    """Sum of inter-bone angles for 4 non-thumb fingers.  0=straight, ~12=tight fist."""
    chains = [(5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20)]
    score  = np.zeros(len(j3d_all))
    for chain in chains:
        for i in range(len(chain) - 2):
            a, b, c = chain[i], chain[i+1], chain[i+2]
            v1 = j3d_all[:, b] - j3d_all[:, a]
            v2 = j3d_all[:, c] - j3d_all[:, b]
            n1 = np.linalg.norm(v1, axis=-1).clip(1e-8)
            n2 = np.linalg.norm(v2, axis=-1).clip(1e-8)
            cos_val = (v1 * v2).sum(-1) / (n1 * n2)
            score  += np.arccos(cos_val.clip(-1, 1))
    return score


def fingertip_heights(j3d_all):
    """Mean Y-position of 4 finger tips relative to palm center.
    Negative = tips below palm (curled toward palm = fist).
    Returns: (N,) where lower = more curled."""
    palm_y = j3d_all[:, [5, 9, 13, 17], 1].mean(axis=1)   # MCP knuckle line Y
    tip_y  = j3d_all[:, [8, 12, 16, 20], 1].mean(axis=1)  # fingertip Y
    return tip_y - palm_y  # negative = tips below MCPs = curled


def z_depth_range(j3d_all):
    """Per-sample Z range: max_z - min_z across all joints."""
    return j3d_all[:, :, 2].max(axis=1) - j3d_all[:, :, 2].min(axis=1)


def bone_lengths_finger(j3d_all, finger='middle'):
    """Returns (N, 3) bone lengths for the specified finger."""
    chains = {'thumb': [(1,2),(2,3),(3,4)],
              'index': [(5,6),(6,7),(7,8)],
              'middle': [(9,10),(10,11),(11,12)],
              'ring':  [(13,14),(14,15),(15,16)],
              'pinky': [(17,18),(18,19),(19,20)]}
    segs = chains[finger]
    return np.stack([np.linalg.norm(j3d_all[:, c] - j3d_all[:, p], axis=-1)
                     for p, c in segs], axis=1)


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def subsample(arr, n=5000, rng=None):
    if rng is None:
        rng = np.random.RandomState(42)
    idx = rng.choice(len(arr), min(n, len(arr)), replace=False)
    return arr[idx]


def draw_skeleton_3d(ax, j3d, color, alpha=0.8, lw=1.5):
    """Draw a 3D stick-figure on ax."""
    for i, (p, c) in enumerate(SKELETON_CONNECTIONS):
        finger = i // 4
        fc = FINGER_COLORS[finger % len(FINGER_COLORS)]
        xs = [j3d[p, 0], j3d[c, 0]]
        ys = [j3d[p, 1], j3d[c, 1]]
        zs = [j3d[p, 2], j3d[c, 2]]
        ax.plot(xs, ys, zs, color=fc, alpha=alpha, linewidth=lw)
    ax.scatter(j3d[:, 0], j3d[:, 1], j3d[:, 2],
               c=color, s=6, alpha=alpha, zorder=5)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-synth', action='store_true')
    parser.add_argument('--n-vis', type=int, default=4,
                        help='Poses to show per dataset in example panel')
    args = parser.parse_args()

    rng = np.random.RandomState(42)

    # ── Load datasets ──────────────────────────────────────────────────
    print('Loading datasets ...')
    lm_frei = np.load(FREIHAND_LM_NPY).astype(np.float32)
    with open(FREIHAND_XYZ_JSON) as f:
        xyz = json.load(f)
    j3d_frei = np.array(xyz, dtype=np.float32) * 1000.0
    j3d_frei = j3d_frei - j3d_frei[:, 0:1]
    print(f'  FreiHAND : {len(j3d_frei):6d} samples')

    lm_ho3d  = np.load(HO3D_LM_NPY).astype(np.float32)
    j3d_ho3d = np.load(HO3D_J3D_NPY).astype(np.float32)
    print(f'  HO3D     : {len(j3d_ho3d):6d} samples')

    has_synth = not args.no_synth and os.path.exists(SYNTH_LM_NPY)
    lm_synth, j3d_synth = None, None
    if has_synth:
        lm_synth  = np.load(SYNTH_LM_NPY).astype(np.float32)
        j3d_synth = np.load(SYNTH_J3D_NPY).astype(np.float32)
        print(f'  Synthetic: {len(j3d_synth):6d} samples')
    else:
        print('  Synthetic: not found (run preprocess_mano_synthetic.py first)')

    datasets = {'FreiHAND': (lm_frei, j3d_frei), 'HO3D': (lm_ho3d, j3d_ho3d)}
    if has_synth:
        datasets['Synthetic'] = (lm_synth, j3d_synth)

    # ── Compute features ───────────────────────────────────────────────
    print('Computing features ...')
    feats = {}
    for name, (lm, j3d) in datasets.items():
        feats[name] = {
            'curl':    curl_score(j3d),
            'tip_ht':  fingertip_heights(j3d),
            'z_range': z_depth_range(j3d),
            'bl_mid':  bone_lengths_finger(j3d, 'middle'),
            'lm':      lm,
            'j3d':     j3d,
        }

    # ── PCA on 2D landmarks ────────────────────────────────────────────
    print('Fitting PCA on landmarks ...')
    lm_pool = np.concatenate([subsample(feats[n]['lm'], 3000, rng)
                               for n in datasets], axis=0)
    pca = PCA(n_components=2, random_state=42)
    pca.fit(lm_pool)
    for name in datasets:
        sub_lm = subsample(feats[name]['lm'], 2000, rng)
        feats[name]['lm_pc'] = pca.transform(sub_lm)

    # ── Figure layout ──────────────────────────────────────────────────
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(22, 18), facecolor=DARK_BG)
    fig.suptitle('Dataset Distribution Comparison: FreiHAND vs HO3D vs MANO Synthetic',
                 fontsize=15, color='white', y=0.98, fontweight='bold')

    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.38, wspace=0.32,
                           left=0.06, right=0.97, top=0.94, bottom=0.04)

    ax_curl   = fig.add_subplot(gs[0, 0])
    ax_pca    = fig.add_subplot(gs[0, 1])
    ax_bone   = fig.add_subplot(gs[0, 2])
    ax_zdepth = fig.add_subplot(gs[0, 3])
    ax_tipht  = fig.add_subplot(gs[1, 0])

    # Example pose axes: n_datasets rows × n_vis cols of 3D skeletons
    pose_axes = []
    n_ds = len(datasets)
    gs_ex = gridspec.GridSpecFromSubplotSpec(
        n_ds, args.n_vis, subplot_spec=gs[1:, :],
        hspace=0.08, wspace=0.05)
    for row_i, name in enumerate(datasets.keys()):
        for col_i in range(args.n_vis):
            ax = fig.add_subplot(gs_ex[row_i, col_i], projection='3d')
            pose_axes.append((name, col_i, ax))

    # ── Panel 1: Curl score histograms ─────────────────────────────────
    ax = ax_curl
    ax.set_facecolor(DARK_BG)
    bins = np.linspace(0, 12, 50)
    for name, (lm, j3d) in datasets.items():
        curl = feats[name]['curl']
        ax.hist(curl, bins=bins, color=COLORS[name], alpha=0.55,
                label=f'{name} (n={len(curl):,})', density=True, linewidth=0)
        ax.axvline(np.median(curl), color=COLORS[name], linestyle='--', linewidth=1.5)
    ax.set_xlabel('Finger Curl Score (rad)', color='white')
    ax.set_ylabel('Density', color='white')
    ax.set_title('Curl Score Distribution\n(dashed = median)', color='white', fontsize=10)
    ax.legend(fontsize=7.5, framealpha=0.2)
    ax.tick_params(colors='white')
    ax.spines[:].set_color('#444')

    # ── Panel 2: PCA of 2D landmarks ───────────────────────────────────
    ax = ax_pca
    ax.set_facecolor(DARK_BG)
    for name in datasets:
        pc = feats[name]['lm_pc']
        ax.scatter(pc[:, 0], pc[:, 1], s=1.5, alpha=0.3,
                   color=COLORS[name], label=name, rasterized=True)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', color='white')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', color='white')
    ax.set_title('2D Landmark PCA\n(2000 pts/dataset)', color='white', fontsize=10)
    ax.legend(fontsize=7.5, framealpha=0.2, markerscale=4)
    ax.tick_params(colors='white')
    ax.spines[:].set_color('#444')

    # ── Panel 3: Middle-finger bone lengths (violin) ───────────────────
    ax = ax_bone
    ax.set_facecolor(DARK_BG)
    seg_labels = ['MCP→PIP', 'PIP→DIP', 'DIP→TIP']
    positions_base = [1, 2, 3]
    offsets = np.linspace(-0.25, 0.25, len(datasets))
    for di, (name, (lm, j3d)) in enumerate(datasets.items()):
        bl = feats[name]['bl_mid']   # (N, 3)
        sub_idx = rng.choice(len(bl), min(3000, len(bl)), replace=False)
        bl_sub = bl[sub_idx]
        pos = [p + offsets[di] for p in positions_base]
        parts = ax.violinplot([bl_sub[:, i] for i in range(3)],
                              positions=pos, widths=0.22,
                              showmedians=True, showextrema=False)
        for pc_part in parts['bodies']:
            pc_part.set_facecolor(COLORS[name])
            pc_part.set_alpha(0.65)
        parts['cmedians'].set_color(COLORS[name])
        parts['cmedians'].set_linewidth(2)
    ax.set_xticks(positions_base)
    ax.set_xticklabels(seg_labels, color='white', fontsize=8)
    ax.set_ylabel('Bone Length (mm)', color='white')
    ax.set_title('Middle Finger Bone Lengths\n(violin = distribution)', color='white', fontsize=10)
    legend_patches = [Patch(color=COLORS[n], label=n, alpha=0.7) for n in datasets]
    ax.legend(handles=legend_patches, fontsize=7.5, framealpha=0.2)
    ax.tick_params(colors='white')
    ax.spines[:].set_color('#444')

    # ── Panel 4: Z-depth range ─────────────────────────────────────────
    ax = ax_zdepth
    ax.set_facecolor(DARK_BG)
    bins_z = np.linspace(0, 250, 60)
    for name, (lm, j3d) in datasets.items():
        zr = feats[name]['z_range']
        ax.hist(zr, bins=bins_z, color=COLORS[name], alpha=0.55,
                density=True, label=f'{name} μ={np.mean(zr):.0f}mm', linewidth=0)
        ax.axvline(np.mean(zr), color=COLORS[name], linestyle='--', linewidth=1.5)
    ax.set_xlabel('Z Range per sample (mm)', color='white')
    ax.set_ylabel('Density', color='white')
    ax.set_title('3D Depth Coverage\n(max_Z − min_Z per sample)', color='white', fontsize=10)
    ax.legend(fontsize=7.5, framealpha=0.2)
    ax.tick_params(colors='white')
    ax.spines[:].set_color('#444')

    # ── Panel 5: Fingertip height (curl quality) ───────────────────────
    ax = ax_tipht
    ax.set_facecolor(DARK_BG)
    bins_tip = np.linspace(-120, 120, 60)
    for name, (lm, j3d) in datasets.items():
        th = feats[name]['tip_ht']
        ax.hist(th, bins=bins_tip, color=COLORS[name], alpha=0.55, density=True,
                label=f'{name} med={np.median(th):.0f}mm', linewidth=0)
        ax.axvline(np.median(th), color=COLORS[name], linestyle='--', linewidth=1.5)
    ax.axvline(0, color='white', linestyle=':', linewidth=1, alpha=0.4)
    ax.set_xlabel('Fingertip Y offset from knuckle (mm)\nnegative = curled toward palm', color='white')
    ax.set_ylabel('Density', color='white')
    ax.set_title('Fingertip Height (Curl Quality)\n(more negative = more fist-like)', color='white', fontsize=10)
    ax.legend(fontsize=7.5, framealpha=0.2)
    ax.tick_params(colors='white')
    ax.spines[:].set_color('#444')

    # ── Panels 6+: Example 3D poses ────────────────────────────────────
    for name, col_i, ax3d in pose_axes:
        j3d_ds = feats[name]['j3d']
        curl_ds = feats[name]['curl']
        # Select pose based on column
        if col_i == 0:
            pick = np.argmax(curl_ds)
            subtitle = 'Most curled'
        elif col_i == 1:
            sorted_idx = np.argsort(curl_ds)
            pick = sorted_idx[len(sorted_idx) * 3 // 4]  # 75th percentile
            subtitle = '75th-pct curl'
        elif col_i == 2:
            pick = np.argmin(np.abs(curl_ds - np.median(curl_ds)))
            subtitle = 'Median curl'
        else:
            pick = rng.randint(len(j3d_ds))
            subtitle = 'Random'

        pose = j3d_ds[pick]
        ax3d.set_facecolor(DARK_BG)
        draw_skeleton_3d(ax3d, pose, COLORS[name])

        # Axis limits symmetric around 0
        r = 80
        ax3d.set_xlim(-r, r); ax3d.set_ylim(-r, r); ax3d.set_zlim(-r, r)
        ax3d.set_xticks([]); ax3d.set_yticks([]); ax3d.set_zticks([])
        ax3d.tick_params(colors='white')
        ax3d.xaxis.pane.fill = False
        ax3d.yaxis.pane.fill = False
        ax3d.zaxis.pane.fill = False
        ax3d.xaxis.pane.set_edgecolor('#222')
        ax3d.yaxis.pane.set_edgecolor('#222')
        ax3d.zaxis.pane.set_edgecolor('#222')

        if col_i == 0:
            ax3d.set_ylabel(name, color=COLORS[name], fontsize=9, fontweight='bold', labelpad=2)
        ax3d.set_title(f'{subtitle}\ncurl={curl_ds[pick]:.2f}', color='white', fontsize=7, pad=2)

    # ── Summary stats box ──────────────────────────────────────────────
    summary_lines = ['Dataset Statistics\n' + '─'*30]
    for name, (lm, j3d) in datasets.items():
        curl = feats[name]['curl']
        th   = feats[name]['tip_ht']
        zr   = feats[name]['z_range']
        bl   = feats[name]['bl_mid'][:, 0]  # MCP-PIP
        summary_lines.append(
            f'{name} (n={len(j3d):,})\n'
            f'  Curl: med={np.median(curl):.2f}  p90={np.percentile(curl,90):.2f}\n'
            f'  Tip height: med={np.median(th):.0f}mm\n'
            f'  Z range: med={np.median(zr):.0f}mm\n'
            f'  Mid MCP-PIP: med={np.median(bl):.1f}mm'
        )
    fig.text(0.01, 0.01, '\n'.join(summary_lines),
             fontsize=7.5, color='white', va='bottom', ha='left',
             family='monospace',
             bbox=dict(boxstyle='round', facecolor='#1c2128', alpha=0.85, edgecolor='#444'))

    # ── Save ───────────────────────────────────────────────────────────
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUTS_DIR, 'dataset_comparison.png')
    fig.savefig(out_path, dpi=130, bbox_inches='tight', facecolor=DARK_BG)
    print(f'\nSaved → {out_path}')


if __name__ == '__main__':
    main()
