"""
analyze_fist_error.py
=====================
Detailed per-joint and per-bone error analysis for SemGCN fist prediction.
Generates visualization + suggests fine-tuning strategy.

Usage:
  my_venv/bin/python scripts/analyze_fist_error.py
"""

import os, sys, json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, os.path.dirname(__file__))
from train_semgcn_lifter import SemGCNLifter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
OUT_DIR    = os.path.join(PROJECT_ROOT, 'outputs', 'compare')
CHECKPOINT = os.path.join(MODELS_DIR, 'semgcn_gcn_v3.pth')

FREIHAND_LM  = os.path.join(DATA_DIR, 'landmarks_2d.npy')
FREIHAND_XYZ = os.path.join(DATA_DIR, 'training_xyz.json')
HO3D_LM      = os.path.join(DATA_DIR, 'ho3d_landmarks.npy')
HO3D_J3D     = os.path.join(DATA_DIR, 'ho3d_joints_3d.npy')

BONES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
]

JOINT_NAMES = [
    'Wrist',
    'ThCMC','ThMCP','ThIP','ThTip',
    'IdxMCP','IdxPIP','IdxDIP','IdxTip',
    'MidMCP','MidPIP','MidDIP','MidTip',
    'RngMCP','RngPIP','RngDIP','RngTip',
    'PnkMCP','PnkPIP','PnkDIP','PnkTip',
]

FINGER_NAMES = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
FINGER_JOINTS = [
    [1,2,3,4],
    [5,6,7,8],
    [9,10,11,12],
    [13,14,15,16],
    [17,18,19,20],
]
FINGER_COLORS = ['#e74c3c', '#e67e22', '#2ecc71', '#3498db', '#9b59b6']
JOINT_TYPES = ['MCP', 'PIP', 'DIP', 'Tip']

RANDOM_SEED = 42


def compute_curl(j3d):
    finger_chains = [[5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20]]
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


def compute_bone_angle(j3d, parent, child, grandchild):
    """Compute bend angle at joint 'child' between bones parent→child and child→grandchild."""
    v1 = j3d[child] - j3d[parent]
    v2 = j3d[grandchild] - j3d[child]
    v1n = v1 / (np.linalg.norm(v1) + 1e-8)
    v2n = v2 / (np.linalg.norm(v2) + 1e-8)
    cos = np.clip(np.dot(v1n, v2n), -1, 1)
    return np.degrees(np.arccos(cos))


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load model
    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    gcn_hidden = ckpt.get('gcn_hidden', 256)
    model = SemGCNLifter(gcn_hidden=gcn_hidden)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()

    # Load data
    lm_frei = np.load(FREIHAND_LM).astype(np.float32)
    with open(FREIHAND_XYZ) as f:
        xyz = json.load(f)
    j3d_frei = np.array(xyz, dtype=np.float32) * 1000.0
    j3d_frei -= j3d_frei[:, 0:1]

    parts_lm, parts_j3d = [lm_frei], [j3d_frei]
    if os.path.exists(HO3D_LM):
        parts_lm.append(np.load(HO3D_LM).astype(np.float32))
        parts_j3d.append(np.load(HO3D_J3D).astype(np.float32))

    lm_all = np.concatenate(parts_lm, axis=0)
    j3d_all = np.concatenate(parts_j3d, axis=0)
    N = len(lm_all)

    idx = np.random.RandomState(RANDOM_SEED).permutation(N)
    n_val = max(1, int(0.1 * N))
    val_idx = idx[N - n_val:]
    lm_val = lm_all[val_idx]
    j3d_val = j3d_all[val_idx]

    # Find the fist sample (same as export script)
    curls = compute_curl(j3d_val)
    fist_idx = np.argsort(curls)[-1]  # highest curl = tightest fist

    # Get prediction
    lm_wr = lm_val[fist_idx].reshape(21, 2).copy()
    lm_wr -= lm_wr[0:1]
    lm_t = torch.from_numpy(lm_wr.reshape(1, 42)).to(device)
    with torch.no_grad():
        pred = model(lm_t).cpu().numpy().reshape(21, 3)
    gt = j3d_val[fist_idx].reshape(21, 3)

    # ── Per-joint error ──
    per_joint_err = np.linalg.norm(pred - gt, axis=-1)
    per_joint_xyz = pred - gt  # signed error per axis

    print('=' * 70)
    print(f'FIST POSE ERROR ANALYSIS (SemGCN v3, 8.24mm avg)')
    print(f'Overall MPJPE: {per_joint_err.mean():.1f}mm')
    print('=' * 70)
    print(f'\n{"Joint":<12} {"Error(mm)":>10} {"X_err":>8} {"Y_err":>8} {"Z_err":>8}')
    print('-' * 50)
    for j in range(21):
        print(f'{JOINT_NAMES[j]:<12} {per_joint_err[j]:>10.1f} '
              f'{per_joint_xyz[j,0]:>8.1f} {per_joint_xyz[j,1]:>8.1f} {per_joint_xyz[j,2]:>8.1f}')

    # ── Per-bone length error ──
    print(f'\n{"Bone":<18} {"GT len":>8} {"Pred len":>9} {"Err(mm)":>9} {"Err(%)":>8}')
    print('-' * 56)
    bone_errs = []
    for p, c in BONES:
        gt_len = np.linalg.norm(gt[c] - gt[p])
        pred_len = np.linalg.norm(pred[c] - pred[p])
        err = pred_len - gt_len
        pct = 100 * err / (gt_len + 1e-8)
        bone_errs.append((p, c, gt_len, pred_len, err, pct))
        name = f'{JOINT_NAMES[p]}→{JOINT_NAMES[c]}'
        print(f'{name:<18} {gt_len:>8.1f} {pred_len:>9.1f} {err:>+9.1f} {pct:>+8.1f}%')

    # ── Per-joint bend angle comparison ──
    print(f'\n{"Joint":<12} {"GT angle":>10} {"Pred angle":>11} {"Diff":>8}')
    print('-' * 45)
    angle_data = []
    for fi, joints in enumerate(FINGER_JOINTS):
        chain = [0] + joints  # wrist + finger joints
        for i in range(1, len(chain) - 1):
            parent, child, grandchild = chain[i-1], chain[i], chain[i+1]
            gt_angle = compute_bone_angle(gt, parent, child, grandchild)
            pred_angle = compute_bone_angle(pred, parent, child, grandchild)
            diff = pred_angle - gt_angle
            jname = JOINT_NAMES[child]
            angle_data.append((fi, jname, gt_angle, pred_angle, diff))
            print(f'{jname:<12} {gt_angle:>10.1f}° {pred_angle:>11.1f}° {diff:>+8.1f}°')

    # ── Fingertip distance from wrist (curl measure) ──
    print(f'\n{"Finger":<12} {"GT tip dist":>12} {"Pred tip dist":>14} {"Diff":>8}')
    print('-' * 50)
    tip_ids = [4, 8, 12, 16, 20]
    for fi, tip in enumerate(tip_ids):
        gt_d = np.linalg.norm(gt[tip])
        pred_d = np.linalg.norm(pred[tip])
        diff = pred_d - gt_d
        print(f'{FINGER_NAMES[fi]:<12} {gt_d:>12.1f}mm {pred_d:>14.1f}mm {diff:>+8.1f}mm')

    # ═══════════════════════════════════════════════════════════════════
    # VISUALIZATION
    # ═══════════════════════════════════════════════════════════════════
    fig = plt.figure(figsize=(22, 16), facecolor='#111111')
    fig.suptitle('SemGCN v3 — Fist Pose Error Analysis\n'
                 f'Overall MPJPE: {per_joint_err.mean():.1f}mm',
                 color='white', fontsize=14, y=0.98)

    # ── Panel 1: Per-joint position error bar chart ──
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.set_facecolor('#1a1a1a')
    colors_per_joint = []
    for j in range(21):
        if j == 0:
            colors_per_joint.append('#888888')
        else:
            for fi, joints in enumerate(FINGER_JOINTS):
                if j in joints:
                    colors_per_joint.append(FINGER_COLORS[fi])
                    break
    bars = ax1.barh(range(21), per_joint_err, color=colors_per_joint, edgecolor='none')
    ax1.set_yticks(range(21))
    ax1.set_yticklabels(JOINT_NAMES, fontsize=7, color='white')
    ax1.set_xlabel('Error (mm)', color='gray')
    ax1.set_title('Per-Joint Position Error', color='white', fontsize=11)
    ax1.axvline(per_joint_err.mean(), color='#F9CA24', linestyle='--', linewidth=1,
                label=f'Mean: {per_joint_err.mean():.1f}mm')
    ax1.legend(fontsize=8, loc='lower right')
    ax1.tick_params(colors='gray')
    ax1.invert_yaxis()

    # ── Panel 2: XYZ error breakdown per joint ──
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.set_facecolor('#1a1a1a')
    x = np.arange(21)
    w = 0.25
    ax2.bar(x - w, np.abs(per_joint_xyz[:, 0]), w, color='#e74c3c', label='|X| err', alpha=0.8)
    ax2.bar(x,     np.abs(per_joint_xyz[:, 1]), w, color='#2ecc71', label='|Y| err', alpha=0.8)
    ax2.bar(x + w, np.abs(per_joint_xyz[:, 2]), w, color='#3498db', label='|Z| err', alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(JOINT_NAMES, rotation=90, fontsize=6, color='white')
    ax2.set_ylabel('Error (mm)', color='gray')
    ax2.set_title('X/Y/Z Error Breakdown', color='white', fontsize=11)
    ax2.legend(fontsize=8)
    ax2.tick_params(colors='gray')

    # ── Panel 3: Bend angle comparison (GT vs Pred) ──
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.set_facecolor('#1a1a1a')
    jnames = [d[1] for d in angle_data]
    gt_angles = [d[2] for d in angle_data]
    pred_angles = [d[3] for d in angle_data]
    fi_colors = [FINGER_COLORS[d[0]] for d in angle_data]
    x = np.arange(len(jnames))
    ax3.bar(x - 0.2, gt_angles, 0.35, color='white', alpha=0.3, label='GT bend angle')
    ax3.bar(x + 0.2, pred_angles, 0.35, color=fi_colors, alpha=0.9, label='Pred bend angle')
    ax3.set_xticks(x)
    ax3.set_xticklabels(jnames, rotation=45, fontsize=7, color='white')
    ax3.set_ylabel('Angle (°)', color='gray')
    ax3.set_title('Bend Angle: GT vs Prediction\n(higher = more curled)', color='white', fontsize=11)
    ax3.legend(fontsize=8)
    ax3.tick_params(colors='gray')

    # ── Panel 4: Bone length error ──
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.set_facecolor('#1a1a1a')
    bone_names = [f'{JOINT_NAMES[p]}→{JOINT_NAMES[c]}' for p, c, *_ in bone_errs]
    bone_pct = [d[5] for d in bone_errs]
    bone_colors = []
    for p, c, *_ in bone_errs:
        col = '#888888'
        for fi, joints in enumerate(FINGER_JOINTS):
            if c in joints:
                col = FINGER_COLORS[fi]
                break
        bone_colors.append(col)
    ax4.barh(range(len(bone_names)), bone_pct, color=bone_colors, edgecolor='none')
    ax4.set_yticks(range(len(bone_names)))
    ax4.set_yticklabels(bone_names, fontsize=6, color='white')
    ax4.set_xlabel('Bone Length Error (%)', color='gray')
    ax4.set_title('Bone Length Error', color='white', fontsize=11)
    ax4.axvline(0, color='gray', linewidth=0.5)
    ax4.tick_params(colors='gray')
    ax4.invert_yaxis()

    # ── Panel 5: Fingertip distance from wrist ──
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.set_facecolor('#1a1a1a')
    gt_tips = [np.linalg.norm(gt[t]) for t in tip_ids]
    pred_tips = [np.linalg.norm(pred[t]) for t in tip_ids]
    x = np.arange(5)
    ax5.bar(x - 0.2, gt_tips, 0.35, color='white', alpha=0.3, label='GT')
    ax5.bar(x + 0.2, pred_tips, 0.35, color=FINGER_COLORS, alpha=0.9, label='Pred')
    ax5.set_xticks(x)
    ax5.set_xticklabels(FINGER_NAMES, color='white')
    ax5.set_ylabel('Distance from wrist (mm)', color='gray')
    ax5.set_title('Fingertip-to-Wrist Distance\n(lower = more curled)', color='white', fontsize=11)
    ax5.legend(fontsize=8)
    ax5.tick_params(colors='gray')

    # ── Panel 6: 3D skeleton overlay with error arrows ──
    ax6 = fig.add_subplot(2, 3, 6, projection='3d')
    ax6.set_facecolor('#1a1a1a')
    # Plot GT skeleton (faded)
    for fi, joints in enumerate(FINGER_JOINTS):
        chain = [0] + joints
        for i in range(len(chain)-1):
            a, b = chain[i], chain[i+1]
            ax6.plot([gt[a,0],gt[b,0]], [gt[a,2],gt[b,2]], [gt[a,1],gt[b,1]],
                     color=FINGER_COLORS[fi], alpha=0.3, linewidth=2)
            ax6.plot([pred[a,0],pred[b,0]], [pred[a,2],pred[b,2]], [pred[a,1],pred[b,1]],
                     color=FINGER_COLORS[fi], alpha=1.0, linewidth=2)
    # Error lines (GT→Pred for each joint)
    for j in range(21):
        if per_joint_err[j] > 3:  # only show significant errors
            ax6.plot([gt[j,0], pred[j,0]], [gt[j,2], pred[j,2]], [gt[j,1], pred[j,1]],
                     color='#F9CA24', linewidth=1.5, alpha=0.7, linestyle='--')
    ax6.scatter(gt[:,0], gt[:,2], gt[:,1], c='white', s=15, alpha=0.3)
    ax6.scatter(pred[:,0], pred[:,2], pred[:,1], c='white', s=20, alpha=1.0, marker='s')
    ax6.set_title('3D Overlay (yellow dash = error > 3mm)', color='white', fontsize=10)
    all_pts = np.vstack([gt, pred])
    c = all_pts.mean(0)
    r = max(all_pts.ptp(0)) * 0.6
    ax6.set_xlim(c[0]-r, c[0]+r)
    ax6.set_ylim(c[2]-r, c[2]+r)
    ax6.set_zlim(c[1]-r, c[1]+r)
    ax6.view_init(elev=20, azim=-70)
    ax6.set_axis_off()

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = os.path.join(OUT_DIR, 'fist_error_analysis.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='#111111')
    plt.close()
    print(f'\nVisualization → {out_path}')

    # ── Summary & Recommendations ──
    print('\n' + '=' * 70)
    print('FINE-TUNING RECOMMENDATIONS')
    print('=' * 70)

    # Find worst joints
    worst_joints = np.argsort(per_joint_err)[::-1][:5]
    print(f'\nTop 5 worst joints:')
    for j in worst_joints:
        print(f'  {JOINT_NAMES[j]:<12} {per_joint_err[j]:.1f}mm  '
              f'(X:{per_joint_xyz[j,0]:+.1f} Y:{per_joint_xyz[j,1]:+.1f} Z:{per_joint_xyz[j,2]:+.1f})')

    # Check if tips are under-curled
    under_curled = []
    for d in angle_data:
        fi, jname, gt_a, pred_a, diff = d
        if diff < -10:  # prediction is >10° less curled than GT
            under_curled.append((jname, gt_a, pred_a, diff))

    if under_curled:
        print(f'\nUnder-curled joints (pred bends less than GT):')
        for jname, gt_a, pred_a, diff in under_curled:
            print(f'  {jname:<12} GT={gt_a:.0f}° Pred={pred_a:.0f}° (under by {-diff:.0f}°)')

    # Check Z-depth errors
    z_errs = np.abs(per_joint_xyz[:, 2])
    worst_z = np.argsort(z_errs)[::-1][:3]
    print(f'\nWorst Z-depth errors:')
    for j in worst_z:
        print(f'  {JOINT_NAMES[j]:<12} Z_err={per_joint_xyz[j,2]:+.1f}mm')


if __name__ == '__main__':
    main()
