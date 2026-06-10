"""
visualize_skeleton_overlay.py
=============================
High-quality 3D skeleton overlays: GT (blue) vs Predicted (red)
for fist, mid, curl, pinch poses. Multiple viewing angles.
"""

import os, sys, json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))

from train_hybrid_rgb_gcn import HybridRGBGCN
from train_semgcn_dualhead import axis_angle_to_matrix

EDGES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
]

FINGER_RANGES = {
    'thumb': range(0, 5),
    'index': range(5, 9),
    'middle': range(9, 13),
    'ring': range(13, 17),
    'pinky': range(17, 21),
}

GT_COLORS = {
    'thumb': '#1565C0', 'index': '#1976D2', 'middle': '#1E88E5',
    'ring': '#2196F3', 'pinky': '#42A5F5',
}
PRED_COLORS = {
    'thumb': '#C62828', 'index': '#D32F2F', 'middle': '#E53935',
    'ring': '#F44336', 'pinky': '#EF5350',
}

def get_finger(i, j):
    m = max(i, j)
    if m <= 4: return 'thumb'
    if m <= 8: return 'index'
    if m <= 12: return 'middle'
    if m <= 16: return 'ring'
    return 'pinky'


def draw_skeleton(ax, joints, colors, lw=3.0, alpha=1.0, joint_size=40, tip_size=80, label=None):
    for ei, (i, j) in enumerate(EDGES):
        finger = get_finger(i, j)
        c = colors[finger]
        ax.plot([joints[i,0], joints[j,0]],
                [joints[i,1], joints[j,1]],
                [joints[i,2], joints[j,2]],
                c=c, linewidth=lw, alpha=alpha, solid_capstyle='round')

    # All joints
    ax.scatter(joints[:,0], joints[:,1], joints[:,2],
               s=joint_size, c='#333333', zorder=5, alpha=alpha)
    # Wrist
    ax.scatter(joints[0:1,0], joints[0:1,1], joints[0:1,2],
               s=joint_size*2, c='#333333', zorder=6, alpha=alpha, marker='s')
    # Tips
    tips = [4, 8, 12, 16, 20]
    tip_c = list(colors.values())
    for ti, t in enumerate(tips):
        ax.scatter(joints[t:t+1,0], joints[t:t+1,1], joints[t:t+1,2],
                   s=tip_size, c=tip_c[ti], zorder=6, alpha=alpha,
                   marker='o', edgecolors='black', linewidths=0.5)


def set_axes(ax, joints, pad=1.3):
    mid = joints.mean(axis=0)
    r = (joints.max(axis=0) - joints.min(axis=0)).max() / 2 * pad
    ax.set_xlim(mid[0]-r, mid[0]+r)
    ax.set_ylim(mid[1]-r, mid[1]+r)
    ax.set_zlim(mid[2]-r, mid[2]+r)
    ax.set_xlabel('X', fontsize=8, labelpad=-2)
    ax.set_ylabel('Y', fontsize=8, labelpad=-2)
    ax.set_zlabel('Z', fontsize=8, labelpad=-2)
    ax.tick_params(labelsize=6)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('lightgray')
    ax.yaxis.pane.set_edgecolor('lightgray')
    ax.zaxis.pane.set_edgecolor('lightgray')
    ax.grid(True, alpha=0.2)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load data
    lm = np.load(os.path.join(PROJECT_ROOT, 'data', 'landmarks_2d.npy')).astype(np.float32)
    with open(os.path.join(PROJECT_ROOT, 'data', 'training_xyz.json')) as f:
        xyz = json.load(f)
    j3d = np.array(xyz, dtype=np.float32) * 1000.0
    j3d -= j3d[:, 0:1]

    # Find poses
    def curl_score(joints):
        chains = [[5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20]]
        scores = np.zeros(len(joints))
        for chain in chains:
            for k in range(len(chain)-2):
                a, b, c = chain[k], chain[k+1], chain[k+2]
                v1 = joints[:, b] - joints[:, a]
                v2 = joints[:, c] - joints[:, b]
                v1n = v1 / (np.linalg.norm(v1, axis=-1, keepdims=True) + 1e-8)
                v2n = v2 / (np.linalg.norm(v2, axis=-1, keepdims=True) + 1e-8)
                scores += np.arccos(np.clip((v1n * v2n).sum(-1), -1, 1))
        return scores

    curls = curl_score(j3d)
    sc = np.argsort(curls)
    thumb_idx_dist = np.linalg.norm(j3d[:, 4] - j3d[:, 8], axis=-1)

    poses = [
        ('Fist',  sc[-1]),
        ('Mid',   sc[len(curls)//2]),
        ('Curl',  sc[3*len(curls)//4]),
        ('Pinch', np.argsort(thumb_idx_dist)[0]),
    ]

    # Load model
    ckpt_path = os.path.join(PROJECT_ROOT, 'models', 'semgcn_hybrid_v13_clean_best_rot.pth')
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = HybridRGBGCN(gcn_hidden=ck.get('gcn_hidden', 450),
                         img_proj_dim=512, cnn_backbone='resnet50').to(device)
    sd = ck['model_state_dict']
    new_sd = model.state_dict()
    for k in sd:
        if k in new_sd and sd[k].shape == new_sd[k].shape:
            new_sd[k] = sd[k]
    model.load_state_dict(new_sd)
    model.eval()
    print(f'Model loaded: MPJPE={ck.get("mpjpe",0):.2f}mm  Rot={ck.get("rot_err_deg",0):.1f}°')

    from torchvision import transforms as T
    from PIL import Image
    img_dir = os.path.join(PROJECT_ROOT, 'data', 'training', 'rgb')

    # Run inference
    results = []
    for name, idx in poses:
        with torch.no_grad():
            lm_t = torch.from_numpy(lm[idx:idx+1]).float().to(device)
            img_path = os.path.join(img_dir, f'{idx:08d}.jpg')
            img = T.ToTensor()(Image.open(img_path).convert('RGB')).unsqueeze(0).to(device)
            has_img = torch.tensor([True]).to(device)
            pos_pred, _ = model(lm_t, images=img, has_image=has_img, return_rotations=True)
            pred = pos_pred.cpu().numpy().reshape(21, 3)

        gt = j3d[idx]
        mpjpe = np.linalg.norm(pred - gt, axis=-1).mean()
        results.append({'name': name, 'idx': idx, 'gt': gt, 'pred': pred, 'mpjpe': mpjpe})
        print(f'  {name}: MPJPE={mpjpe:.1f}mm')

    # ── Figure 1: Individual GT and Pred (4 poses × 2 rows) ──────
    fig = plt.figure(figsize=(22, 11), facecolor='white')
    fig.suptitle('3D Hand Skeleton — GT vs Predicted\n'
                 f'Model: v13_clean (MPJPE={ck.get("mpjpe",0):.1f}mm, Rot={ck.get("rot_err_deg",0):.1f}°)',
                 fontsize=18, fontweight='bold', y=0.98)

    for i, res in enumerate(results):
        ax1 = fig.add_subplot(2, 4, i+1, projection='3d')
        draw_skeleton(ax1, res['gt'], GT_COLORS)
        set_axes(ax1, res['gt'])
        ax1.set_title(f'GT — {res["name"]}', fontsize=14, fontweight='bold', color='#1565C0')
        ax1.view_init(elev=25, azim=-65)

        ax2 = fig.add_subplot(2, 4, i+5, projection='3d')
        draw_skeleton(ax2, res['pred'], PRED_COLORS)
        set_axes(ax2, res['gt'])
        ax2.set_title(f'Pred — {res["name"]}  (MPJPE={res["mpjpe"]:.1f}mm)',
                      fontsize=12, fontweight='bold', color='#C62828')
        ax2.view_init(elev=25, azim=-65)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    p1 = os.path.join(PROJECT_ROOT, 'outputs', 'skeleton_gt_vs_pred.png')
    fig.savefig(p1, dpi=150, bbox_inches='tight', facecolor='white')
    print(f'\nSaved: {p1}')
    plt.close()

    # ── Figure 2: Overlay (GT blue + Pred red) — 2 viewing angles ─
    fig2 = plt.figure(figsize=(24, 12), facecolor='white')
    fig2.suptitle('GT (Blue) vs Predicted (Red) — Overlay\n'
                  'Two viewing angles per pose',
                  fontsize=18, fontweight='bold', y=0.98)

    angles = [(25, -65), (10, 25)]  # front-ish, side-ish
    angle_labels = ['Front View', 'Side View']

    for i, res in enumerate(results):
        for r, (elev, azim) in enumerate(angles):
            ax = fig2.add_subplot(2, 4, r*4 + i + 1, projection='3d')
            draw_skeleton(ax, res['gt'], GT_COLORS, lw=3.0, alpha=0.85)
            draw_skeleton(ax, res['pred'], PRED_COLORS, lw=2.5, alpha=0.75)
            all_j = np.vstack([res['gt'], res['pred']])
            set_axes(ax, all_j)
            ax.view_init(elev=elev, azim=azim)

            title = f'{res["name"]}' if r == 0 else f'{res["name"]} ({angle_labels[r]})'
            if r == 0:
                title += f'\nMPJPE={res["mpjpe"]:.1f}mm'
            ax.set_title(title, fontsize=12, fontweight='bold')

    # Add legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0],[0], color='#1976D2', lw=3, label='Ground Truth'),
        Line2D([0],[0], color='#E53935', lw=3, label='Predicted'),
    ]
    fig2.legend(handles=legend_elements, loc='lower center', ncol=2,
               fontsize=14, frameon=True, fancybox=True, shadow=True)

    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    p2 = os.path.join(PROJECT_ROOT, 'outputs', 'skeleton_overlay.png')
    fig2.savefig(p2, dpi=150, bbox_inches='tight', facecolor='white')
    print(f'Saved: {p2}')
    plt.close()

    # ── Figure 3: Big single overlay per pose (high detail) ───────
    for i, res in enumerate(results):
        fig3 = plt.figure(figsize=(10, 8), facecolor='white')
        ax = fig3.add_subplot(111, projection='3d')

        draw_skeleton(ax, res['gt'], GT_COLORS, lw=4, alpha=0.9, joint_size=60, tip_size=120)
        draw_skeleton(ax, res['pred'], PRED_COLORS, lw=3, alpha=0.7, joint_size=50, tip_size=100)

        # Draw error lines between corresponding joints
        for jj in range(21):
            dist = np.linalg.norm(res['pred'][jj] - res['gt'][jj])
            if dist > 5:  # only show significant errors
                ax.plot([res['gt'][jj,0], res['pred'][jj,0]],
                        [res['gt'][jj,1], res['pred'][jj,1]],
                        [res['gt'][jj,2], res['pred'][jj,2]],
                        c='gray', linewidth=1, alpha=0.5, linestyle='--')

        all_j = np.vstack([res['gt'], res['pred']])
        set_axes(ax, all_j)
        ax.view_init(elev=25, azim=-65)
        ax.set_title(f'{res["name"]}  —  GT (Blue) vs Pred (Red)\n'
                     f'MPJPE = {res["mpjpe"]:.1f}mm',
                     fontsize=16, fontweight='bold')

        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0],[0], color='#1976D2', lw=3, label='Ground Truth'),
            Line2D([0],[0], color='#E53935', lw=3, label='Predicted'),
            Line2D([0],[0], color='gray', lw=1, linestyle='--', label='Error offset'),
        ]
        ax.legend(handles=legend_elements, fontsize=11, loc='upper left')

        p = os.path.join(PROJECT_ROOT, 'outputs', f'skeleton_{res["name"].lower()}_detail.png')
        fig3.savefig(p, dpi=150, bbox_inches='tight', facecolor='white')
        print(f'Saved: {p}')
        plt.close()

    print('\nAll done!')


if __name__ == '__main__':
    main()
