"""
visualize_gt_vs_pred.py
=======================
Generate 3D skeleton visualizations comparing GT vs model prediction
for specific hand poses (fist, mid-curl, curl, pinch).

Usage:
  my_venv/bin/python scripts/visualize_gt_vs_pred.py
"""

import os, sys, json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))

from train_hybrid_rgb_gcn import HybridRGBGCN
from train_semgcn_dualhead import (
    SemGraphConv, build_hand_adjacency, gram_schmidt_6d, axis_angle_to_matrix,
    MANO16_FROM_MP21,
)

# Skeleton edges (MediaPipe 21-joint)
EDGES = [
    (0,1),(1,2),(2,3),(3,4),       # thumb
    (0,5),(5,6),(6,7),(7,8),       # index
    (0,9),(9,10),(10,11),(11,12),  # middle
    (0,13),(13,14),(14,15),(15,16),# ring
    (0,17),(17,18),(18,19),(19,20),# pinky
]

FINGER_COLORS = {
    'thumb':  '#FF6B6B',
    'index':  '#4ECDC4',
    'middle': '#45B7D1',
    'ring':   '#96CEB4',
    'pinky':  '#FFEAA7',
}

def get_edge_color(i, j):
    if max(i,j) <= 4: return FINGER_COLORS['thumb']
    if 5 <= max(i,j) <= 8: return FINGER_COLORS['index']
    if 9 <= max(i,j) <= 12: return FINGER_COLORS['middle']
    if 13 <= max(i,j) <= 16: return FINGER_COLORS['ring']
    return FINGER_COLORS['pinky']


def plot_skeleton_3d(ax, joints, title, color_mode='finger', alpha=1.0, label=None):
    """Plot 21-joint hand skeleton in 3D."""
    joints = joints.copy()

    for (i, j) in EDGES:
        c = get_edge_color(i, j) if color_mode == 'finger' else color_mode
        ax.plot([joints[i,0], joints[j,0]],
                [joints[i,1], joints[j,1]],
                [joints[i,2], joints[j,2]],
                c=c, linewidth=2.5, alpha=alpha)

    ax.scatter(joints[:,0], joints[:,1], joints[:,2],
               s=30, c='black', zorder=5, alpha=alpha)
    # Highlight fingertips
    tips = [4, 8, 12, 16, 20]
    ax.scatter(joints[tips,0], joints[tips,1], joints[tips,2],
               s=60, c='red', zorder=6, alpha=alpha, marker='o')

    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')


def plot_overlay(ax, gt_joints, pred_joints, title):
    """Overlay GT (blue) and predicted (red) skeletons."""
    for (i, j) in EDGES:
        ax.plot([gt_joints[i,0], gt_joints[j,0]],
                [gt_joints[i,1], gt_joints[j,1]],
                [gt_joints[i,2], gt_joints[j,2]],
                c='#2196F3', linewidth=2.5, alpha=0.8)
        ax.plot([pred_joints[i,0], pred_joints[j,0]],
                [pred_joints[i,1], pred_joints[j,1]],
                [pred_joints[i,2], pred_joints[j,2]],
                c='#F44336', linewidth=2.5, alpha=0.8)

    ax.scatter(gt_joints[:,0], gt_joints[:,1], gt_joints[:,2],
               s=30, c='#2196F3', zorder=5, label='GT')
    ax.scatter(pred_joints[:,0], pred_joints[:,1], pred_joints[:,2],
               s=30, c='#F44336', zorder=5, marker='^', label='Pred')

    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.legend(fontsize=9, loc='upper right')


def set_equal_axes(ax, joints):
    """Set equal aspect ratio for 3D axes."""
    mid = joints.mean(axis=0)
    max_range = (joints.max(axis=0) - joints.min(axis=0)).max() / 2 * 1.3
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── Load data ─────────────────────────────────────────────────
    lm = np.load(os.path.join(PROJECT_ROOT, 'data', 'landmarks_2d.npy')).astype(np.float32)
    with open(os.path.join(PROJECT_ROOT, 'data', 'training_xyz.json')) as f:
        xyz = json.load(f)
    j3d = np.array(xyz, dtype=np.float32) * 1000.0
    j3d -= j3d[:, 0:1]  # wrist-centered

    gt_pose = np.load(os.path.join(PROJECT_ROOT, 'data', 'pose_params.npy')).astype(np.float32)
    gt_rot = axis_angle_to_matrix(torch.from_numpy(gt_pose.reshape(-1, 16, 3))).numpy()

    # ── Find specific poses ───────────────────────────────────────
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
                angles = np.arccos(np.clip((v1n * v2n).sum(-1), -1, 1))
                scores += angles
        return scores

    curls = curl_score(j3d)
    sorted_curl = np.argsort(curls)

    fist_idx = sorted_curl[-1]
    mid_idx = sorted_curl[len(curls)//2]
    curl_idx = sorted_curl[3 * len(curls) // 4]  # 75th percentile curl

    # Pinch: thumb tip close to index tip
    thumb_idx_dist = np.linalg.norm(j3d[:, 4] - j3d[:, 8], axis=-1)
    pinch_idx = np.argsort(thumb_idx_dist)[0]

    pose_configs = [
        ('Fist', fist_idx),
        ('Mid Curl', mid_idx),
        ('Curl', curl_idx),
        ('Pinch', pinch_idx),
    ]
    print("Selected samples:")
    for name, idx in pose_configs:
        print(f"  {name}: idx={idx}  curl={curls[idx]:.2f}  thumb-idx={thumb_idx_dist[idx]:.1f}mm")

    # ── Load model ────────────────────────────────────────────────
    ckpt_path = os.path.join(PROJECT_ROOT, 'models', 'semgcn_hybrid_v6_best_rot.pth')
    print(f"\nLoading model: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    print(f"  MPJPE: {ck.get('mpjpe', '?'):.2f}mm  Rot: {ck.get('rot_err_deg', '?'):.1f}°")

    model = HybridRGBGCN(gcn_hidden=ck.get('gcn_hidden', 450)).to(device)
    # Load with partial match (old checkpoints may have different rot_head architecture)
    pretrained_sd = ck['model_state_dict']
    new_sd = model.state_dict()
    loaded, skipped = [], []
    for key in pretrained_sd:
        if key in new_sd and pretrained_sd[key].shape == new_sd[key].shape:
            new_sd[key] = pretrained_sd[key]
            loaded.append(key)
        else:
            skipped.append(key)
    model.load_state_dict(new_sd)
    if skipped:
        print(f"  Loaded {len(loaded)}/{len(pretrained_sd)} weights (skipped {len(skipped)} mismatched rot_head keys)")
    model.eval()

    # ── Load images for CNN ───────────────────────────────────────
    from torchvision import transforms as T
    from PIL import Image
    img_dir = os.path.join(PROJECT_ROOT, 'data', 'training', 'rgb')
    img_transform = T.Compose([T.ToTensor()])

    # ── Run inference ─────────────────────────────────────────────
    results = []
    with torch.no_grad():
        for name, idx in pose_configs:
            lm_t = torch.from_numpy(lm[idx:idx+1]).float().to(device)

            # Load image
            img_path = os.path.join(img_dir, f'{idx:08d}.jpg')
            if os.path.exists(img_path):
                img = img_transform(Image.open(img_path).convert('RGB')).unsqueeze(0).to(device)
                has_img = torch.tensor([True]).to(device)
            else:
                img = torch.zeros(1, 3, 224, 224).to(device)
                has_img = torch.tensor([False]).to(device)

            pos_pred, rot_pred = model(lm_t, images=img, has_image=has_img,
                                       return_rotations=True)

            pred_j3d = pos_pred.cpu().numpy().reshape(21, 3)
            pred_rot = rot_pred.cpu().numpy().reshape(16, 3, 3)
            gt_j = j3d[idx]
            gt_r = gt_rot[idx]

            # Per-joint position error
            pjpe = np.linalg.norm(pred_j3d - gt_j, axis=-1)

            # Per-joint rotation error (degrees)
            rot_errs = []
            for jj in range(1, 16):  # skip wrist
                R_diff = pred_rot[jj].T @ gt_r[jj]
                trace = R_diff[0,0] + R_diff[1,1] + R_diff[2,2]
                angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
                rot_errs.append(np.degrees(angle))

            results.append({
                'name': name, 'idx': idx,
                'gt_j3d': gt_j, 'pred_j3d': pred_j3d,
                'gt_rot': gt_r, 'pred_rot': pred_rot,
                'mpjpe': pjpe.mean(), 'rot_err': np.mean(rot_errs),
                'pjpe_per_joint': pjpe, 'rot_per_joint': rot_errs,
            })
            print(f"  {name}: MPJPE={pjpe.mean():.1f}mm  Rot={np.mean(rot_errs):.1f}°")

    # ── Figure 1: GT vs Pred skeletons (2 rows × 4 cols) ─────────
    fig = plt.figure(figsize=(24, 12))
    fig.suptitle('GT vs Predicted 3D Hand Skeletons\n'
                 'Model: hybrid_v6_best_rot (MPJPE=12.1mm, Rot=18.3°)',
                 fontsize=16, fontweight='bold', y=0.98)

    for i, res in enumerate(results):
        # GT
        ax1 = fig.add_subplot(2, 4, i+1, projection='3d')
        plot_skeleton_3d(ax1, res['gt_j3d'],
                        f"GT — {res['name']}")
        set_equal_axes(ax1, res['gt_j3d'])
        ax1.view_init(elev=20, azim=-60)

        # Prediction
        ax2 = fig.add_subplot(2, 4, i+5, projection='3d')
        plot_skeleton_3d(ax2, res['pred_j3d'],
                        f"Pred — {res['name']}\n"
                        f"MPJPE={res['mpjpe']:.1f}mm  Rot={res['rot_err']:.1f}°")
        set_equal_axes(ax2, res['gt_j3d'])  # same scale as GT
        ax2.view_init(elev=20, azim=-60)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out1 = os.path.join(PROJECT_ROOT, 'outputs', 'gt_vs_pred_skeletons.png')
    fig.savefig(out1, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {out1}")
    plt.close()

    # ── Figure 2: Overlay (GT blue + Pred red) ───────────────────
    fig2 = plt.figure(figsize=(24, 7))
    fig2.suptitle('GT (Blue) vs Predicted (Red) — Overlay',
                  fontsize=16, fontweight='bold', y=1.02)

    for i, res in enumerate(results):
        ax = fig2.add_subplot(1, 4, i+1, projection='3d')
        plot_overlay(ax, res['gt_j3d'], res['pred_j3d'],
                    f"{res['name']}\n"
                    f"MPJPE={res['mpjpe']:.1f}mm  Rot={res['rot_err']:.1f}°")
        set_equal_axes(ax, np.vstack([res['gt_j3d'], res['pred_j3d']]))
        ax.view_init(elev=20, azim=-60)

    plt.tight_layout()
    out2 = os.path.join(PROJECT_ROOT, 'outputs', 'gt_vs_pred_overlay.png')
    fig2.savefig(out2, dpi=150, bbox_inches='tight')
    print(f"Saved: {out2}")
    plt.close()

    # ── Figure 3: Per-joint error bar chart ───────────────────────
    joint_names = ['Wrist','T_MCP','T_IP','T_TIP','T_Tip',
                   'I_MCP','I_PIP','I_DIP','I_Tip',
                   'M_MCP','M_PIP','M_DIP','M_Tip',
                   'R_MCP','R_PIP','R_DIP','R_Tip',
                   'P_MCP','P_PIP','P_DIP','P_Tip']

    fig3, axes = plt.subplots(2, 1, figsize=(16, 10))
    fig3.suptitle('Per-Joint Error Analysis', fontsize=16, fontweight='bold')

    # Position error
    ax = axes[0]
    x = np.arange(21)
    width = 0.2
    for i, res in enumerate(results):
        ax.bar(x + i*width, res['pjpe_per_joint'], width,
               label=res['name'], alpha=0.8)
    ax.set_ylabel('Position Error (mm)')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(joint_names, rotation=45, ha='right', fontsize=8)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # Rotation error (joints 1-15)
    ax2 = axes[1]
    mano_names = ['Wrist','I_MCP','I_PIP','I_DIP',
                  'M_MCP','M_PIP','M_DIP',
                  'P_MCP','P_PIP','P_DIP',
                  'R_MCP','R_PIP','R_DIP',
                  'T_MCP','T_PIP','T_DIP']
    x2 = np.arange(15)
    for i, res in enumerate(results):
        ax2.bar(x2 + i*width, res['rot_per_joint'], width,
                label=res['name'], alpha=0.8)
    ax2.set_ylabel('Rotation Error (degrees)')
    ax2.set_xticks(x2 + width * 1.5)
    ax2.set_xticklabels(mano_names[1:], rotation=45, ha='right', fontsize=8)
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    out3 = os.path.join(PROJECT_ROOT, 'outputs', 'per_joint_errors.png')
    fig3.savefig(out3, dpi=150, bbox_inches='tight')
    print(f"Saved: {out3}")
    plt.close()

    # ── Print summary table ──────────────────────────────────────
    print("\n" + "="*60)
    print(f"{'Pose':<12} {'MPJPE(mm)':<12} {'Rot(deg)':<12} {'Sample':<8}")
    print("-"*60)
    for res in results:
        print(f"{res['name']:<12} {res['mpjpe']:<12.1f} {res['rot_err']:<12.1f} {res['idx']:<8}")
    print("="*60)


if __name__ == '__main__':
    main()
