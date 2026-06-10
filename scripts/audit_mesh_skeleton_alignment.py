#!/usr/bin/env python3
"""
Audit: Does the GT mesh wrap its own FK skeleton?
And does it align correctly to the MP21 (FreiHAND) skeleton?

4 panels per sample:
  1. GT mesh alone (canonical MANO space)
  2. GT mesh + its own MANO FK joints
  3. GT MP21/FreiHAND skeleton alone
  4. GT mesh + GT MP21 skeleton after Procrustes alignment

Two modes:
  - With GT wrist rotation
  - With wrist set to identity

Diagnostics printed:
  - MANO FK joint coordinate ranges
  - MP21 mapped joint coordinate ranges
  - Procrustes scale factor
  - Per-joint alignment error after Procrustes
  - Palm normal / finger direction angles after alignment
"""
import os, sys, json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))

from train_semgcn_dualhead import axis_angle_to_matrix
from generate_korean_mano_mesh import (load_korean_mano_template, forward_kinematics,
                                        lbs_skinning, pose_mesh, procrustes_align)

MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
OUT_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'orientation_audit')
os.makedirs(OUT_DIR, exist_ok=True)

PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]
JOINT_NAMES_16 = [
    'wrist', 'I_MCP', 'I_PIP', 'I_DIP',
    'M_MCP', 'M_PIP', 'M_DIP',
    'P_MCP', 'P_PIP', 'P_DIP',
    'R_MCP', 'R_PIP', 'R_DIP',
    'T_CMC', 'T_MCP', 'T_IP',
]

# MP21 -> MANO16 mapping
MANO16_FROM_MP21 = [0, 5,6,7, 9,10,11, 17,18,19, 13,14,15, 1,2,3]

# MP21 skeleton edges
MP21_EDGES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
]


def draw_mesh(ax, verts, faces, color='#FFD4B8', alpha=0.4, skip=2):
    poly = [[verts[t] for t in face] for face in faces[::skip]]
    coll = Poly3DCollection(poly, alpha=alpha, facecolor=color,
                            edgecolor='gray', linewidth=0.03)
    ax.add_collection3d(coll)


def draw_skeleton_16(ax, joints, color='red', lw=2, ms=25, label='MANO FK'):
    """Draw 16-joint MANO skeleton."""
    ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2],
               c=color, s=ms, zorder=5, label=label)
    ax.scatter(joints[0:1, 0], joints[0:1, 1], joints[0:1, 2],
               c='black', s=ms*2, zorder=6, marker='s')
    for j in range(1, 16):
        p = PARENTS[j]
        ax.plot([joints[p, 0], joints[j, 0]],
                [joints[p, 1], joints[j, 1]],
                [joints[p, 2], joints[j, 2]],
                color=color, linewidth=lw, alpha=0.8)


def draw_skeleton_21(ax, joints, color='blue', lw=2, ms=20, label='MP21'):
    """Draw 21-joint MediaPipe skeleton."""
    ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2],
               c=color, s=ms, zorder=5, label=label)
    ax.scatter(joints[0:1, 0], joints[0:1, 1], joints[0:1, 2],
               c='black', s=ms*2, zorder=6, marker='s')
    for i, j in MP21_EDGES:
        ax.plot([joints[i, 0], joints[j, 0]],
                [joints[i, 1], joints[j, 1]],
                [joints[i, 2], joints[j, 2]],
                color=color, linewidth=lw, alpha=0.8)


def setup_ax(ax, pts, pad=1.3):
    mid = pts.mean(axis=0)
    r = (pts.max(0) - pts.min(0)).max() / 2 * pad
    ax.set_xlim(mid[0]-r, mid[0]+r)
    ax.set_ylim(mid[1]-r, mid[1]+r)
    ax.set_zlim(mid[2]-r, mid[2]+r)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')


def compute_orientation(joints_16):
    """Compute finger dir and palm normal from 16-joint skeleton."""
    wrist = joints_16[0]
    mcp_idx = [1, 4, 7, 10]
    finger_dirs = [(joints_16[i] - wrist) for i in mcp_idx]
    finger_dirs = [d / (np.linalg.norm(d) + 1e-12) for d in finger_dirs]
    mean_finger = np.mean(finger_dirs, axis=0)
    mean_finger /= np.linalg.norm(mean_finger) + 1e-12

    thumb_dir = joints_16[13] - wrist
    thumb_dir /= np.linalg.norm(thumb_dir) + 1e-12

    palm_normal = np.cross(mean_finger, thumb_dir)
    palm_normal /= np.linalg.norm(palm_normal) + 1e-12

    return mean_finger, palm_normal


def run_audit(sample_idx, gt_rot_all, j3d_mp21, korean, wrist_mode='gt'):
    """Run full 4-panel audit for one sample."""
    gt_r = gt_rot_all[sample_idx].copy()  # (16, 3, 3)
    mp21 = j3d_mp21[sample_idx].copy()  # (21, 3) in mm, wrist-relative

    if wrist_mode == 'identity':
        gt_r[0] = np.eye(3)

    # ── Panel 1 & 2: Mesh + FK joints in canonical MANO space ──
    v_posed, fk_joints = pose_mesh(korean, gt_r)
    v_mm = v_posed * 1000  # meters -> mm
    fk_mm = fk_joints * 1000

    # ── Panel 3: MP21 skeleton ──
    # Already in mm, wrist-relative

    # ── Panel 4: Align mesh to MP21 ──
    # Step 1: Map MP21 to MANO16 ordering
    mp21_mapped = mp21[MANO16_FROM_MP21]  # (16, 3)

    # Step 2: Procrustes from MANO FK joints → mapped MP21 joints
    s, R, t = procrustes_align(fk_mm, mp21_mapped)

    # Step 3: Apply transform to mesh and FK joints
    v_aligned = s * (R @ v_mm.T).T + t
    fk_aligned = s * (R @ fk_mm.T).T + t

    # ── Diagnostics ──
    print(f'\n{"="*60}')
    print(f'Sample #{sample_idx}  (wrist_mode={wrist_mode})')
    print(f'{"="*60}')

    print(f'\n  MANO FK joints range (mm):')
    print(f'    X: [{fk_mm[:,0].min():.1f}, {fk_mm[:,0].max():.1f}]')
    print(f'    Y: [{fk_mm[:,1].min():.1f}, {fk_mm[:,1].max():.1f}]')
    print(f'    Z: [{fk_mm[:,2].min():.1f}, {fk_mm[:,2].max():.1f}]')

    print(f'\n  MP21 mapped joints range (mm):')
    print(f'    X: [{mp21_mapped[:,0].min():.1f}, {mp21_mapped[:,0].max():.1f}]')
    print(f'    Y: [{mp21_mapped[:,1].min():.1f}, {mp21_mapped[:,1].max():.1f}]')
    print(f'    Z: [{mp21_mapped[:,2].min():.1f}, {mp21_mapped[:,2].max():.1f}]')

    print(f'\n  Procrustes scale factor: {s:.4f}')
    print(f'  Procrustes rotation det: {np.linalg.det(R):.4f}')

    # Per-joint error after alignment
    per_joint_err = np.linalg.norm(fk_aligned - mp21_mapped, axis=1)
    print(f'\n  Per-joint alignment error after Procrustes (mm):')
    for ji in range(16):
        print(f'    {JOINT_NAMES_16[ji]:8s}: {per_joint_err[ji]:.2f} mm')
    print(f'    MEAN: {per_joint_err.mean():.2f} mm')

    # Orientation after alignment
    fk_finger_dir, fk_palm_normal = compute_orientation(fk_aligned)
    mp_finger_dir, mp_palm_normal = compute_orientation(mp21_mapped)

    dot_finger = np.dot(fk_finger_dir, mp_finger_dir)
    dot_palm = np.dot(fk_palm_normal, mp_palm_normal)
    print(f'\n  After alignment:')
    print(f'    Finger dir angle: {np.degrees(np.arccos(np.clip(dot_finger, -1, 1))):.1f}°')
    print(f'    Palm normal angle: {np.degrees(np.arccos(np.clip(dot_palm, -1, 1))):.1f}°')
    print(f'    FK finger dir:  [{fk_finger_dir[0]:+.3f}, {fk_finger_dir[1]:+.3f}, {fk_finger_dir[2]:+.3f}]')
    print(f'    MP finger dir:  [{mp_finger_dir[0]:+.3f}, {mp_finger_dir[1]:+.3f}, {mp_finger_dir[2]:+.3f}]')
    print(f'    FK palm normal: [{fk_palm_normal[0]:+.3f}, {fk_palm_normal[1]:+.3f}, {fk_palm_normal[2]:+.3f}]')
    print(f'    MP palm normal: [{mp_palm_normal[0]:+.3f}, {mp_palm_normal[1]:+.3f}, {mp_palm_normal[2]:+.3f}]')

    # ── Render 4-panel figure ──
    fig = plt.figure(figsize=(24, 6))

    # Panel 1: Mesh alone (canonical)
    ax1 = fig.add_subplot(1, 4, 1, projection='3d')
    draw_mesh(ax1, v_mm, korean['faces'])
    setup_ax(ax1, v_mm)
    ax1.set_title('1. GT Mesh\n(canonical MANO space)', fontsize=10, fontweight='bold')
    ax1.view_init(elev=15, azim=-60)

    # Panel 2: Mesh + its own FK joints
    ax2 = fig.add_subplot(1, 4, 2, projection='3d')
    draw_mesh(ax2, v_mm, korean['faces'])
    draw_skeleton_16(ax2, fk_mm, color='red', lw=2.5, ms=30)
    setup_ax(ax2, np.vstack([v_mm, fk_mm]))
    ax2.set_title('2. GT Mesh + MANO FK joints\n(should match perfectly)', fontsize=10, fontweight='bold')
    ax2.legend(fontsize=8)
    ax2.view_init(elev=15, azim=-60)

    # Panel 3: MP21 skeleton alone
    ax3 = fig.add_subplot(1, 4, 3, projection='3d')
    draw_skeleton_21(ax3, mp21, color='blue', lw=2.5, ms=25)
    setup_ax(ax3, mp21)
    ax3.set_title('3. GT MP21 skeleton\n(FreiHAND, mm, wrist-relative)', fontsize=10, fontweight='bold')
    ax3.legend(fontsize=8)
    ax3.view_init(elev=15, azim=-60)

    # Panel 4: Aligned mesh + FK + MP21
    ax4 = fig.add_subplot(1, 4, 4, projection='3d')
    draw_mesh(ax4, v_aligned, korean['faces'], alpha=0.3)
    draw_skeleton_16(ax4, fk_aligned, color='red', lw=2, ms=20, label='FK aligned')
    draw_skeleton_21(ax4, mp21, color='blue', lw=2, ms=15, label='MP21 GT')
    all_pts = np.vstack([v_aligned, fk_aligned, mp21])
    setup_ax(ax4, all_pts)
    ax4.set_title(f'4. Aligned mesh+FK → MP21\n(scale={s:.3f}, err={per_joint_err.mean():.1f}mm)',
                  fontsize=10, fontweight='bold')
    ax4.legend(fontsize=8)
    ax4.view_init(elev=15, azim=-60)

    tag = f'sample{sample_idx}_wrist{wrist_mode}'
    fig.suptitle(f'Mesh-Skeleton Alignment Audit — #{sample_idx} (wrist={wrist_mode})',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(OUT_DIR, f'alignment_audit_{tag}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'\n  Saved: {path}')

    # ── Also render panel 2 from 4 views ──
    fig2 = plt.figure(figsize=(24, 6))
    views = [('Front (Y-Z)', 0, 0), ('Side (X-Z)', 0, -90),
             ('Top (X-Y)', 90, 0), ('Palm', 0, 180)]
    for vi, (vname, elev, azim) in enumerate(views):
        ax = fig2.add_subplot(1, 4, vi + 1, projection='3d')
        draw_mesh(ax, v_mm, korean['faces'], alpha=0.35)
        draw_skeleton_16(ax, fk_mm, color='red', lw=2.5, ms=30)
        setup_ax(ax, np.vstack([v_mm, fk_mm]))
        ax.set_title(vname, fontsize=10, fontweight='bold')
        ax.view_init(elev=elev, azim=azim)

    fig2.suptitle(f'Panel 2 Detail: GT Mesh + FK Joints — #{sample_idx} (wrist={wrist_mode})',
                  fontsize=13, fontweight='bold')
    plt.tight_layout()
    path2 = os.path.join(OUT_DIR, f'mesh_fk_4views_{tag}.png')
    fig2.savefig(path2, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path2}')

    # ── Panel 4 from 4 views ──
    fig3 = plt.figure(figsize=(24, 6))
    for vi, (vname, elev, azim) in enumerate(views):
        ax = fig3.add_subplot(1, 4, vi + 1, projection='3d')
        draw_mesh(ax, v_aligned, korean['faces'], alpha=0.3)
        draw_skeleton_16(ax, fk_aligned, color='red', lw=2, ms=20, label='FK aligned')
        draw_skeleton_21(ax, mp21, color='blue', lw=2, ms=15, label='MP21 GT')
        all_pts = np.vstack([v_aligned, fk_aligned, mp21])
        setup_ax(ax, all_pts)
        ax.set_title(vname, fontsize=10, fontweight='bold')
        ax.legend(fontsize=7)
        ax.view_init(elev=elev, azim=azim)

    fig3.suptitle(f'Panel 4 Detail: Aligned Mesh+FK → MP21 — #{sample_idx} (wrist={wrist_mode})',
                  fontsize=13, fontweight='bold')
    plt.tight_layout()
    path3 = os.path.join(OUT_DIR, f'alignment_4views_{tag}.png')
    fig3.savefig(path3, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path3}')

    return per_joint_err.mean(), s


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════
korean = load_korean_mano_template()

gt_pose = np.load(os.path.join(PROJECT_ROOT, 'data', 'pose_params.npy')).astype(np.float32)
gt_rot = axis_angle_to_matrix(torch.from_numpy(gt_pose.reshape(-1, 16, 3))).numpy()

with open(os.path.join(PROJECT_ROOT, 'data', 'training_xyz.json')) as f:
    xyz = json.load(f)
j3d = np.array(xyz, dtype=np.float32) * 1000.0  # meters -> mm
j3d -= j3d[:, 0:1]  # wrist-relative

# Find diverse samples
chains = [[5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20]]
curls = np.zeros(len(j3d))
for chain in chains:
    for k in range(len(chain)-1):
        a, b = chain[k], chain[k+1]
        v1 = j3d[:, chain[0]] - j3d[:, 0]
        v2 = j3d[:, b] - j3d[:, a]
        v1n = v1 / (np.linalg.norm(v1, axis=-1, keepdims=True) + 1e-8)
        v2n = v2 / (np.linalg.norm(v2, axis=-1, keepdims=True) + 1e-8)
        curls += np.arccos(np.clip((v1n * v2n).sum(-1), -1, 1))
sc = np.argsort(curls)

samples = [
    ('open', sc[0]),
    ('relaxed', sc[len(sc)//2]),
    ('fist', sc[-1]),
]

print('Samples:')
for name, idx in samples:
    print(f'  {name}: #{idx}')

# Run audit for each sample, both wrist modes
for name, idx in samples:
    for wrist_mode in ['gt', 'identity']:
        run_audit(idx, gt_rot, j3d, korean, wrist_mode=wrist_mode)

print('\n\nDONE. Check images in', OUT_DIR)
