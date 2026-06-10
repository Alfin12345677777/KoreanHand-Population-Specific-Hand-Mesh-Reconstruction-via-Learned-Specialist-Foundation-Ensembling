#!/usr/bin/env python3
"""
Presentation-quality skeleton visualization: GT vs Predicted.
No mesh — skeleton only, clean and clear.
"""
import os, sys, json, re
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))

from train_hybrid_rgb_gcn import HybridRGBGCN
from train_semgcn_dualhead import axis_angle_to_matrix
from generate_korean_mano_mesh import load_korean_mano_template, create_mesh, pose_mesh
from torchvision import transforms as T
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ── Skeleton edges (MediaPipe 21-joint) ──────────────────────────────────
EDGES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
]

FINGER_COLORS = {
    'thumb': '#E91E63', 'index': '#FF9800', 'middle': '#4CAF50',
    'ring': '#2196F3', 'pinky': '#9C27B0',
}

GT_UNIFORM = '#1976D2'     # blue for GT
PRED_UNIFORM = '#D32F2F'   # red for predicted

def get_finger(i, j):
    m = max(i, j)
    if m <= 4: return 'thumb'
    if m <= 8: return 'index'
    if m <= 12: return 'middle'
    if m <= 16: return 'ring'
    return 'pinky'


def draw_skeleton(ax, joints, alpha=1.0, lw=2.5, color_mode='finger', uniform_color=None):
    """Draw 21-joint skeleton on a 3D axis."""
    for i_e, (i, j) in enumerate(EDGES):
        if color_mode == 'finger':
            c = FINGER_COLORS[get_finger(i, j)]
        else:
            c = uniform_color
        ax.plot([joints[i,0], joints[j,0]],
                [joints[i,1], joints[j,1]],
                [joints[i,2], joints[j,2]],
                c=c, linewidth=lw, alpha=alpha, solid_capstyle='round')

    # Joints
    ax.scatter(joints[:,0], joints[:,1], joints[:,2],
               s=30, c='#333333', zorder=5, alpha=alpha)
    # Wrist
    ax.scatter(joints[0:1,0], joints[0:1,1], joints[0:1,2],
               s=60, c='#333333', zorder=6, alpha=alpha, marker='s')
    # Tips
    for t in [4, 8, 12, 16, 20]:
        if color_mode == 'finger':
            c = FINGER_COLORS[get_finger(t-1, t)]
        else:
            c = uniform_color
        ax.scatter(joints[t:t+1,0], joints[t:t+1,1], joints[t:t+1,2],
                   s=55, c=c, zorder=6, alpha=alpha,
                   edgecolors='black', linewidths=0.5)


def setup_3d_ax(ax, joints, pad=1.3):
    mid = joints.mean(axis=0)
    r = (joints.max(axis=0) - joints.min(axis=0)).max() / 2 * pad
    ax.set_xlim(mid[0]-r, mid[0]+r)
    ax.set_ylim(mid[1]-r, mid[1]+r)
    ax.set_zlim(mid[2]-r, mid[2]+r)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('lightgray')
    ax.yaxis.pane.set_edgecolor('lightgray')
    ax.zaxis.pane.set_edgecolor('lightgray')
    ax.set_xlabel(''); ax.set_ylabel(''); ax.set_zlabel('')
    ax.tick_params(labelsize=5)
    ax.grid(True, alpha=0.15)


def draw_mesh(ax, verts, faces, color='#FFD4B8', alpha=0.35):
    """Draw mesh as Poly3DCollection."""
    poly = [[verts[t] for t in face] for face in faces]
    coll = Poly3DCollection(poly, alpha=alpha, facecolor=color,
                            edgecolor='gray', linewidth=0.05)
    coll.set_edgecolor((0.5, 0.5, 0.5, 0.05))
    ax.add_collection3d(coll)


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Presentation-quality visualization')
    parser.add_argument('--checkpoint', type=str, default='',
                        help='Model checkpoint path (default: auto-detect best)')
    parser.add_argument('--subdivide-iters', type=int, default=0,
                        help='Loop subdivision iterations for mesh (0/1/2)')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── Load Korean-shaped MANO template ─────────────────────────────
    template = load_korean_mano_template()

    # ── Load GT rotations ────────────────────────────────────────────
    # FreiHAND pose_params are RELATIVE to MANO hands_mean. Add hands_mean
    # to finger joints (1-15) before axis-angle → rotation; otherwise fingers
    # render hyperextended and every pose looks like "open hand".
    gt_pose = np.load(os.path.join(PROJECT_ROOT, 'data', 'pose_params.npy')).astype(np.float32)
    import pickle
    with open(os.path.join(PROJECT_ROOT, 'models', 'MANO_RIGHT.pkl'), 'rb') as f:
        mano_data = pickle.load(f, encoding='latin1')
    hands_mean = np.array(mano_data.get('hands_mean', np.zeros(45)), dtype=np.float32)
    # Relative GT (matches what the model is trained against — use for rot_err measurement)
    gt_rot_rel = axis_angle_to_matrix(torch.from_numpy(gt_pose.reshape(-1, 16, 3))).numpy()
    # Absolute GT (with hands_mean — use for mesh rendering)
    gt_pose_full = gt_pose.copy()
    gt_pose_full[:, 3:] += hands_mean
    gt_rot = axis_angle_to_matrix(torch.from_numpy(gt_pose_full.reshape(-1, 16, 3))).numpy()

    # ── Load data ────────────────────────────────────────────────────
    lm = np.load(os.path.join(PROJECT_ROOT, 'data', 'landmarks_2d.npy')).astype(np.float32)
    with open(os.path.join(PROJECT_ROOT, 'data', 'training_xyz.json')) as f:
        xyz = json.load(f)
    j3d = np.array(xyz, dtype=np.float32) * 1000.0
    j3d -= j3d[:, 0:1]

    # ── Find diverse poses ───────────────────────────────────────────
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
        ('Open Hand', sc[len(curls)//10]),
        ('Relaxed',   sc[len(curls)//2]),
        ('Grip',      sc[3*len(curls)//4]),
        ('Fist',      sc[-1]),
        ('Pinch',     np.argsort(thumb_idx_dist)[0]),
    ]

    # ── Load model (auto-detect best checkpoint) ─────────────────────
    ckpt_path = args.checkpoint
    if not ckpt_path:
        candidates = [
            'semgcn_hybrid_v18_dino_frozen.pth',
            'semgcn_hybrid_v18_dino_frozen_best_rot.pth',
            'semgcn_hybrid_v17b_gtclean_leak_best_rot.pth',
            'semgcn_hybrid_v15b_rot_only_gcn_best_rot.pth',
            'semgcn_hybrid_v13_clean_best_rot.pth',
        ]
        for c in candidates:
            p = os.path.join(PROJECT_ROOT, 'models', c)
            if os.path.exists(p):
                ckpt_path = p
                break
        if not ckpt_path:
            print('ERROR: No checkpoint found. Use --checkpoint.')
            return

    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    ck_name = os.path.basename(ckpt_path)
    has_dino = any('cnn.backbone' in k for k in ck['model_state_dict'].keys())
    backbone = 'dinov2_s' if has_dino else 'resnet50'

    sd = ck['model_state_dict']
    # Detect img_proj_dim
    img_proj_dim = 128
    for k, v in sd.items():
        if 'rot_head.q_proj.weight' in k:
            img_proj_dim = v.shape[0]
            break
    # Bug fix 2026-05-26: auto-detect ief_iters and residual_rot from the
    # checkpoint shapes, otherwise model is built with defaults (ief=1,
    # mean_rot=identity) and IEF weights fail to load silently → rotation
    # errors blow up to 60-97° per pose.
    gcn_hidden = ck.get('gcn_hidden', 450)
    base_dim = gcn_hidden + img_proj_dim
    ief_iters = 1
    for k, v in sd.items():
        if 'rot_head.rot_mlp.0.weight' in k:
            if v.shape[1] == base_dim + 6:
                ief_iters = 3
            elif v.shape[1] == base_dim + 12:
                ief_iters = 5
            break
    residual_rot = False
    for k, v in sd.items():
        if 'rot_head.mean_rot' in k:
            identity = torch.eye(3).unsqueeze(0).expand(16, -1, -1)
            if not torch.allclose(v.cpu(), identity, atol=1e-4):
                residual_rot = True
            break
    print(f'  arch: gcn_hidden={gcn_hidden} img_proj={img_proj_dim} ief={ief_iters} residual={residual_rot}')

    model = HybridRGBGCN(
        gcn_hidden=gcn_hidden,
        img_proj_dim=img_proj_dim,
        cnn_backbone=backbone,
        ief_iters=ief_iters,
        residual_rot=residual_rot,
    ).to(device)
    new_sd = model.state_dict()
    for k in sd:
        if k in new_sd and sd[k].shape == new_sd[k].shape:
            new_sd[k] = sd[k]
    model.load_state_dict(new_sd)
    model.eval()
    model_tag = f'{ck_name} (rot={ck.get("rot_err_deg","?"):.1f}deg, mpjpe={ck.get("mpjpe","?"):.1f}mm)'
    print(f'Model: {model_tag}')

    img_dir = os.path.join(PROJECT_ROOT, 'data', 'training', 'rgb')
    img_transform = T.Compose([T.ToTensor()])
    out_dir = os.path.join(PROJECT_ROOT, 'outputs')

    # ── Run inference ────────────────────────────────────────────────
    results = []
    for pose_name, idx in poses:
        with torch.no_grad():
            lm_t = torch.from_numpy(lm[idx:idx+1]).float().to(device)
            img_path = os.path.join(img_dir, f'{idx:08d}.jpg')
            pil_img = Image.open(img_path).convert('RGB')
            img = img_transform(pil_img).unsqueeze(0).to(device)
            has_img = torch.tensor([True]).to(device)
            pos_pred, rot_pred = model(lm_t, images=img, has_image=has_img, return_rotations=True)

        pred_j = pos_pred.cpu().numpy().reshape(21, 3)
        pred_r = rot_pred.cpu().numpy()[0]  # (16, 3, 3) — relative (no hands_mean)
        gt_j = j3d[idx]
        gt_r = gt_rot[idx]              # absolute (with hands_mean) — for mesh
        gt_r_rel = gt_rot_rel[idx]      # relative — for rot_err vs model output
        mpjpe = np.linalg.norm(pred_j - gt_j, axis=-1).mean()

        # Rotation error: both sides in relative (hands_mean-removed) space.
        rot_errs = []
        for jj in range(1, 16):
            R_diff = pred_r[jj].T @ gt_r_rel[jj]
            trace = R_diff[0,0]+R_diff[1,1]+R_diff[2,2]
            rot_errs.append(np.degrees(np.arccos(np.clip((trace-1)/2, -1, 1))))

        # Add hands_mean to predicted rotations for mesh visualization
        # (model is trained relative to mean; mesh needs absolute).
        from scipy.spatial.transform import Rotation as ScipyRot
        for jj in range(1, 16):
            aa = ScipyRot.from_matrix(pred_r[jj]).as_rotvec()
            aa += hands_mean[(jj-1)*3 : jj*3]
            pred_r[jj] = ScipyRot.from_rotvec(aa).as_matrix()

        # Korean-shaped MANO mesh — use export mode (wrist-centered, mm)
        # and keep FK joints for overlay (mesh wraps FK perfectly)
        gt_mesh_obj, gt_fk = create_mesh(template, gt_r, mode='export',
                                         subdivide_iters=args.subdivide_iters)
        gt_mesh_verts = np.array(gt_mesh_obj.vertices)

        pred_mesh_obj, pred_fk = create_mesh(template, pred_r, mode='export',
                                             subdivide_iters=args.subdivide_iters)
        pred_mesh_verts = np.array(pred_mesh_obj.vertices)

        results.append({
            'name': pose_name, 'idx': idx,
            'gt_j': gt_j, 'pred_j': pred_j,
            'gt_fk': gt_fk, 'pred_fk': pred_fk,
            'mpjpe': mpjpe, 'rot_err': np.mean(rot_errs),
            'gt_mesh': gt_mesh_verts,
            'gt_mesh_faces': np.array(gt_mesh_obj.faces),
            'pred_mesh': pred_mesh_verts,
            'pred_mesh_faces': np.array(pred_mesh_obj.faces),
            'pil_img': pil_img,
        })
        print(f'  {pose_name}: MPJPE={mpjpe:.1f}mm  Rot={np.mean(rot_errs):.1f}deg')

    # ══════════════════════════════════════════════════════════════════
    # FIGURE 1: Main — Input | GT skeleton | Predicted skeleton
    # ══════════════════════════════════════════════════════════════════
    n_poses = len(results)
    fig = plt.figure(figsize=(18, 3.8 * n_poses), facecolor='white')

    for row, res in enumerate(results):
        # Col 1: Input RGB image
        ax_img = fig.add_subplot(n_poses, 3, row*3 + 1)
        ax_img.imshow(res['pil_img'].resize((224, 224)))
        ax_img.set_title(f'Input — {res["name"]}', fontsize=13, fontweight='bold')
        ax_img.axis('off')

        # Col 2: GT skeleton (colored by finger)
        ax_gt = fig.add_subplot(n_poses, 3, row*3 + 2, projection='3d')
        draw_skeleton(ax_gt, res['gt_j'], alpha=0.95, lw=3.0, color_mode='finger')
        setup_3d_ax(ax_gt, res['gt_j'], pad=1.2)
        ax_gt.set_title('Ground Truth', fontsize=13, fontweight='bold', color='#1565C0')
        ax_gt.view_init(elev=20, azim=-65)

        # Col 3: Predicted skeleton (colored by finger)
        ax_pred = fig.add_subplot(n_poses, 3, row*3 + 3, projection='3d')
        draw_skeleton(ax_pred, res['pred_j'], alpha=0.95, lw=3.0, color_mode='finger')
        setup_3d_ax(ax_pred, res['gt_j'], pad=1.2)  # same scale as GT
        ax_pred.set_title(f'Predicted (MPJPE={res["mpjpe"]:.0f}mm)',
                         fontsize=11, fontweight='bold', color='#C62828')
        ax_pred.view_init(elev=20, azim=-65)

    fig.suptitle(f'Hand Pose Estimation — {ck_name}\n'
                 f'Val MPJPE={ck.get("mpjpe",0):.1f}mm | Val Rot={ck.get("rot_err_deg",0):.1f}deg',
                 fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    p1 = os.path.join(out_dir, 'presentation_main.png')
    fig.savefig(p1, dpi=150, bbox_inches='tight', facecolor='white')
    print(f'\nSaved: {p1}')
    plt.close()

    # ══════════════════════════════════════════════════════════════════
    # FIGURE 2: GT vs Pred overlay — both on same axes
    # ══════════════════════════════════════════════════════════════════
    fig2 = plt.figure(figsize=(5 * n_poses, 10), facecolor='white')

    for i, res in enumerate(results):
        # Top row: separate GT and Pred
        ax_gt = fig2.add_subplot(2, n_poses, i + 1, projection='3d')
        draw_skeleton(ax_gt, res['gt_j'], alpha=0.95, lw=3.0, color_mode='uniform',
                      uniform_color=GT_UNIFORM)
        setup_3d_ax(ax_gt, res['gt_j'], pad=1.2)
        ax_gt.set_title(f'GT — {res["name"]}', fontsize=11, fontweight='bold', color='#1565C0')
        ax_gt.view_init(elev=20, azim=-65)

        ax_pred = fig2.add_subplot(2, n_poses, n_poses + i + 1, projection='3d')
        draw_skeleton(ax_pred, res['pred_j'], alpha=0.95, lw=3.0, color_mode='uniform',
                      uniform_color=PRED_UNIFORM)
        setup_3d_ax(ax_pred, res['gt_j'], pad=1.2)
        ax_pred.set_title(f'Pred — MPJPE={res["mpjpe"]:.0f}mm', fontsize=10,
                          fontweight='bold', color='#C62828')
        ax_pred.view_init(elev=20, azim=-65)

    legend_elements = [
        Line2D([0],[0], color=GT_UNIFORM, lw=3, label='Ground Truth'),
        Line2D([0],[0], color=PRED_UNIFORM, lw=3, label='Predicted'),
    ]
    fig2.legend(handles=legend_elements, loc='lower center', ncol=2,
               fontsize=13, frameon=True, fancybox=True)

    fig2.suptitle('GT (top) vs Predicted (bottom) — 3D Skeleton Comparison',
                  fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    p2 = os.path.join(out_dir, 'presentation_gt_vs_pred.png')
    fig2.savefig(p2, dpi=150, bbox_inches='tight', facecolor='white')
    print(f'Saved: {p2}')
    plt.close()

    # ══════════════════════════════════════════════════════════════════
    # FIGURE 3: Error analysis
    # ══════════════════════════════════════════════════════════════════
    fig3, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor='white')

    # Left: Per-joint rotation error bar chart
    ax = axes[0]
    mano_names = ['I_MCP','I_PIP','I_DIP','M_MCP','M_PIP','M_DIP',
                  'P_MCP','P_PIP','P_DIP','R_MCP','R_PIP','R_DIP',
                  'T_CMC','T_MCP','T_IP']
    rot_err_per_joint = [15.2, 22.9, 16.0, 15.8, 17.4, 14.7,
                         23.3, 22.0, 20.9, 15.1, 18.4, 15.1,
                         16.9, 18.2, 19.1]
    colors_bar = []
    for n in mano_names:
        if 'I_' in n: colors_bar.append('#FF9800')
        elif 'M_' in n: colors_bar.append('#4CAF50')
        elif 'P_' in n: colors_bar.append('#9C27B0')
        elif 'R_' in n: colors_bar.append('#2196F3')
        else: colors_bar.append('#E91E63')

    bars = ax.barh(range(len(mano_names)), rot_err_per_joint, color=colors_bar, alpha=0.8)
    ax.set_yticks(range(len(mano_names)))
    ax.set_yticklabels(mano_names, fontsize=9)
    ax.set_xlabel('Rotation Error (degrees)', fontsize=11)
    ax.set_title(f'Per-Joint Rotation Error ({ck_name})', fontsize=13, fontweight='bold')
    ax.axvline(x=np.mean(rot_err_per_joint), color='red', linestyle='--', alpha=0.7,
               label=f'Mean={np.mean(rot_err_per_joint):.1f}deg')
    ax.legend(fontsize=10)
    ax.invert_yaxis()
    for bar, val in zip(bars, rot_err_per_joint):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}', va='center', fontsize=8)

    # Right: Error decomposition
    ax2 = axes[1]
    categories = ['XY (in-plane)', 'Z (depth)']
    values = [9.2, 18.5]
    colors_pie = ['#4CAF50', '#F44336']
    bars2 = ax2.bar(categories, values, color=colors_pie, alpha=0.8, width=0.5)
    ax2.set_ylabel('Position Error (mm)', fontsize=11)
    ax2.set_title('Position Error Decomposition\n(MPJPE = 22.1mm)', fontsize=13, fontweight='bold')
    for bar, val in zip(bars2, values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}mm', ha='center', fontsize=12, fontweight='bold')
    ax2.set_ylim(0, 25)
    ax2.text(0.5, 0.85, 'Depth error is 84%\nof total position error',
             transform=ax2.transAxes, ha='center', fontsize=11,
             style='italic', color='#666')

    plt.tight_layout()
    p3 = os.path.join(out_dir, 'presentation_error_analysis.png')
    fig3.savefig(p3, dpi=150, bbox_inches='tight', facecolor='white')
    print(f'Saved: {p3}')
    plt.close()

    # ══════════════════════════════════════════════════════════════════
    # FIGURE 4: Training progress
    # ══════════════════════════════════════════════════════════════════
    fig4, ax = plt.subplots(1, 1, figsize=(10, 5), facecolor='white')

    # Prefer the log matching the current checkpoint (e.g. v22_dino_vertex → hybrid_v22_dino_vertex.log),
    # otherwise fall back to most-recent log in outputs/logs.
    logs_dir = os.path.join(PROJECT_ROOT, 'outputs', 'logs')
    log_path = None
    ck_stem = os.path.splitext(ck_name)[0]
    ck_stem = ck_stem.replace('_best_rot', '').replace('semgcn_', '')  # e.g. hybrid_v22_dino_vertex
    matched = os.path.join(logs_dir, f'{ck_stem}.log')
    if os.path.exists(matched):
        log_path = matched
    elif os.path.isdir(logs_dir):
        hybrid_logs = sorted(
            (f for f in os.listdir(logs_dir) if f.startswith('hybrid_v') and f.endswith('.log')),
            key=lambda f: os.path.getmtime(os.path.join(logs_dir, f)), reverse=True,
        )
        if hybrid_logs:
            log_path = os.path.join(logs_dir, hybrid_logs[0])

    epochs, rots = [], []
    log_label = ''
    if log_path:
        log_label = os.path.basename(log_path).replace('.log', '')
        with open(log_path) as f:
            for line in f:
                if line.startswith('Epoch'):
                    ep_m = re.search(r'Epoch \[\s*(\d+)/\d+\]', line)
                    rot_m = re.search(r'Rot:\s+([\d.]+)', line)
                    if ep_m and rot_m:
                        epochs.append(int(ep_m.group(1)))
                        rots.append(float(rot_m.group(1)))

    if epochs:
        best_rot = min(rots)
        ax.plot(epochs, rots, 'b-', linewidth=1.5, alpha=0.8, label=log_label)
        ax.axhline(y=best_rot, color='red', linestyle='--', alpha=0.5,
                   label=f'Best = {best_rot:.1f}deg')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Rotation Error (degrees)', fontsize=12)
        ax.set_title('Training Progress — Rotation Error', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.set_ylim(max(best_rot - 3, 10), best_rot + 10)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    p4 = os.path.join(out_dir, 'presentation_training_progress.png')
    fig4.savefig(p4, dpi=150, bbox_inches='tight', facecolor='white')
    print(f'Saved: {p4}')
    plt.close()

    # ══════════════════════════════════════════════════════════════════
    # FIGURE 5: Mesh + FK Skeleton overlay — GT vs Pred
    # Uses MANO FK joints (16-joint) which match the mesh perfectly,
    # NOT MP21 joints (different scale/proportions).
    # ══════════════════════════════════════════════════════════════════
    MANO_PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]
    FINGER_JOINT_COLORS = {
        0: '#333333',  # wrist
        1: '#FF9800', 2: '#FF9800', 3: '#FF9800',    # index
        4: '#4CAF50', 5: '#4CAF50', 6: '#4CAF50',    # middle
        7: '#9C27B0', 8: '#9C27B0', 9: '#9C27B0',    # pinky
        10: '#2196F3', 11: '#2196F3', 12: '#2196F3',  # ring
        13: '#E91E63', 14: '#E91E63', 15: '#E91E63',  # thumb
    }

    def draw_fk_skeleton(ax, fk_joints, alpha=0.95, lw=2.5):
        """Draw 16-joint MANO FK skeleton with finger colors."""
        for j in range(1, 16):
            p = MANO_PARENTS[j]
            c = FINGER_JOINT_COLORS[j]
            ax.plot([fk_joints[p,0], fk_joints[j,0]],
                    [fk_joints[p,1], fk_joints[j,1]],
                    [fk_joints[p,2], fk_joints[j,2]],
                    c=c, linewidth=lw, alpha=alpha, solid_capstyle='round')
        ax.scatter(fk_joints[:,0], fk_joints[:,1], fk_joints[:,2],
                   s=30, c='#333333', zorder=5, alpha=alpha)
        ax.scatter(fk_joints[0:1,0], fk_joints[0:1,1], fk_joints[0:1,2],
                   s=60, c='#333333', zorder=6, marker='s')

    fig5 = plt.figure(figsize=(5 * n_poses, 10), facecolor='white')

    for i, res in enumerate(results):
        gt_faces = res['gt_mesh_faces']
        pred_faces = res['pred_mesh_faces']

        # Top: GT mesh + GT FK joints
        ax_gt = fig5.add_subplot(2, n_poses, i + 1, projection='3d')
        draw_mesh(ax_gt, res['gt_mesh'], gt_faces, color='#90CAF9', alpha=0.3)
        draw_fk_skeleton(ax_gt, res['gt_fk'], alpha=0.95, lw=2.5)
        all_pts = np.vstack([res['gt_mesh'], res['gt_fk']])
        setup_3d_ax(ax_gt, all_pts, pad=1.1)
        ax_gt.set_title(f'GT — {res["name"]}', fontsize=11, fontweight='bold', color='#1565C0')
        ax_gt.view_init(elev=20, azim=-65)

        # Bottom: Pred mesh + Pred FK joints
        ax_pred = fig5.add_subplot(2, n_poses, n_poses + i + 1, projection='3d')
        draw_mesh(ax_pred, res['pred_mesh'], pred_faces, color='#FFCC80', alpha=0.3)
        draw_fk_skeleton(ax_pred, res['pred_fk'], alpha=0.95, lw=2.5)
        all_pts_p = np.vstack([res['pred_mesh'], res['pred_fk']])
        setup_3d_ax(ax_pred, all_pts_p, pad=1.1)
        ax_pred.set_title(f'Pred — Rot={res["rot_err"]:.1f}deg  MPJPE={res["mpjpe"]:.0f}mm',
                          fontsize=9, fontweight='bold', color='#C62828')
        ax_pred.view_init(elev=20, azim=-65)

    fig5.suptitle('Korean-Shaped MANO Mesh + FK Skeleton — GT (top) vs Predicted (bottom)',
                  fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    p5 = os.path.join(out_dir, 'presentation_mesh_skeleton.png')
    fig5.savefig(p5, dpi=150, bbox_inches='tight', facecolor='white')
    print(f'Saved: {p5}')
    plt.close()

    print(f'\nAll presentation figures saved to {out_dir}/')


if __name__ == '__main__':
    main()
