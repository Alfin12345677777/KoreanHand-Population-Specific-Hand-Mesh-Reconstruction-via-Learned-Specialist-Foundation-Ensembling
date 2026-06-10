#!/usr/bin/env python3
"""
Comprehensive mesh orientation & articulation audit.

A. Rest-pose canonical orientation (MANO vs Korean-shaped MANO)
B. Render transform sweep (identity, flip, 180° rotations)
C. Controlled joint-axis audit (single joint ±30°)
D. Separate mesh issue from prediction issue (GT vs Pred)
E. Identify correction transform if needed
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
                                        lbs_skinning, pose_mesh)

MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
OUT_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'orientation_audit')
os.makedirs(OUT_DIR, exist_ok=True)

PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]
JOINT_NAMES = [
    'wrist', 'I_MCP', 'I_PIP', 'I_DIP',
    'M_MCP', 'M_PIP', 'M_DIP',
    'P_MCP', 'P_PIP', 'P_DIP',
    'R_MCP', 'R_PIP', 'R_DIP',
    'T_CMC', 'T_MCP', 'T_IP',
]

# MANO finger chains (joint indices)
FINGER_CHAINS = {
    'index':  [1, 2, 3],
    'middle': [4, 5, 6],
    'pinky':  [7, 8, 9],
    'ring':   [10, 11, 12],
    'thumb':  [13, 14, 15],
}


def load_original_mano():
    """Load original MANO template for comparison."""
    import pickle
    mano_path = os.path.join(MODELS_DIR, 'MANO_RIGHT.pkl')
    with open(mano_path, 'rb') as f:
        mano = pickle.load(f, encoding='latin1')
    v = np.array(mano['v_template'], dtype=np.float64)
    J_regressor = np.array(mano['J_regressor'].todense(), dtype=np.float64)
    J = J_regressor @ v
    faces = np.array(mano['f'], dtype=np.int32)
    weights = np.array(mano['weights'], dtype=np.float64)
    return {'v_template': v, 'J': J, 'faces': faces, 'weights': weights}


def rot_x(angle_deg):
    a = np.radians(angle_deg)
    return np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])

def rot_y(angle_deg):
    a = np.radians(angle_deg)
    return np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])

def rot_z(angle_deg):
    a = np.radians(angle_deg)
    return np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])


def compute_orientation_vectors(joints):
    """Compute anatomical direction vectors from rest joints."""
    wrist = joints[0]

    # Mean finger direction: average of wrist→MCP vectors
    mcp_indices = [1, 4, 7, 10]  # I, M, P, R MCPs
    finger_dirs = []
    for idx in mcp_indices:
        d = joints[idx] - wrist
        finger_dirs.append(d / (np.linalg.norm(d) + 1e-12))
    mean_finger_dir = np.mean(finger_dirs, axis=0)
    mean_finger_dir /= np.linalg.norm(mean_finger_dir) + 1e-12

    # Thumb direction: wrist → T_CMC
    thumb_dir = joints[13] - wrist
    thumb_dir /= np.linalg.norm(thumb_dir) + 1e-12

    # Palm normal: cross(finger_dir, thumb_dir)
    # For right hand: palm normal should point toward palm (ventral)
    palm_normal = np.cross(mean_finger_dir, thumb_dir)
    palm_normal /= np.linalg.norm(palm_normal) + 1e-12

    # Thumb side direction
    thumb_side = np.cross(palm_normal, mean_finger_dir)
    thumb_side /= np.linalg.norm(thumb_side) + 1e-12

    return {
        'mean_finger_dir': mean_finger_dir,
        'thumb_dir': thumb_dir,
        'palm_normal': palm_normal,
        'thumb_side': thumb_side,
    }


def render_mesh_3views(verts, faces, joints, title, out_path, annotate_dirs=None):
    """Render mesh from 3 viewpoints with optional direction annotations."""
    fig = plt.figure(figsize=(18, 6))

    views = [
        ('Front (XY)', 0, 0),
        ('Side (YZ)', 0, -90),
        ('Top (XZ)', 90, 0),
    ]

    for vi, (view_name, elev, azim) in enumerate(views):
        ax = fig.add_subplot(1, 3, vi + 1, projection='3d')

        # Draw mesh
        poly = [[verts[t] for t in face] for face in faces[::2]]
        coll = Poly3DCollection(poly, alpha=0.4, facecolor='#FFD4B8',
                                edgecolor='gray', linewidth=0.05)
        ax.add_collection3d(coll)

        # Draw joints
        ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2],
                   c='red', s=30, zorder=5)
        ax.scatter(joints[0:1, 0], joints[0:1, 1], joints[0:1, 2],
                   c='black', s=60, zorder=6, marker='s')

        # Draw skeleton
        for j in range(1, 16):
            p = PARENTS[j]
            ax.plot([joints[p, 0], joints[j, 0]],
                    [joints[p, 1], joints[j, 1]],
                    [joints[p, 2], joints[j, 2]],
                    'r-', linewidth=1.5, alpha=0.7)

        # Annotate direction vectors
        if annotate_dirs is not None:
            origin = joints[0]
            scale = np.linalg.norm(joints.max(0) - joints.min(0)) * 0.3
            colors = {'mean_finger_dir': 'blue', 'thumb_dir': 'green',
                      'palm_normal': 'purple', 'thumb_side': 'orange'}
            for name, vec in annotate_dirs.items():
                end = origin + vec * scale
                ax.quiver(origin[0], origin[1], origin[2],
                          vec[0]*scale, vec[1]*scale, vec[2]*scale,
                          color=colors.get(name, 'black'), linewidth=2.5,
                          arrow_length_ratio=0.15)
                ax.text(end[0], end[1], end[2], name.replace('_', '\n'),
                        fontsize=6, color=colors.get(name, 'black'))

        # Axis labels
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')

        mid = verts.mean(axis=0)
        r = (verts.max(0) - verts.min(0)).max() / 2 * 1.3
        ax.set_xlim(mid[0]-r, mid[0]+r)
        ax.set_ylim(mid[1]-r, mid[1]+r)
        ax.set_zlim(mid[2]-r, mid[2]+r)
        ax.set_title(view_name, fontsize=11)
        ax.view_init(elev=elev, azim=azim)

    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out_path}')


# ═══════════════════════════════════════════════════════════════════
# A. REST-POSE CANONICAL ORIENTATION
# ═══════════════════════════════════════════════════════════════════
print('='*70)
print('A. REST-POSE CANONICAL ORIENTATION')
print('='*70)

mano_orig = load_original_mano()
korean = load_korean_mano_template()

print('\n--- Original MANO ---')
dirs_mano = compute_orientation_vectors(mano_orig['J'])
for k, v in dirs_mano.items():
    print(f'  {k}: [{v[0]:+.4f}, {v[1]:+.4f}, {v[2]:+.4f}]')

print('\n--- Korean-shaped MANO ---')
dirs_korean = compute_orientation_vectors(korean['J'])
for k, v in dirs_korean.items():
    print(f'  {k}: [{v[0]:+.4f}, {v[1]:+.4f}, {v[2]:+.4f}]')

# Compare
print('\n--- Comparison ---')
for k in dirs_mano:
    dot = np.dot(dirs_mano[k], dirs_korean[k])
    angle = np.degrees(np.arccos(np.clip(dot, -1, 1)))
    print(f'  {k}: dot={dot:+.4f}, angle={angle:.1f}°')

# Render both rest poses with direction arrows
render_mesh_3views(mano_orig['v_template']*1000, mano_orig['faces'],
                   mano_orig['J']*1000,
                   'A. Original MANO Rest Pose (mm)',
                   os.path.join(OUT_DIR, 'A_mano_rest_pose.png'),
                   annotate_dirs=dirs_mano)

render_mesh_3views(korean['v_template']*1000, korean['faces'],
                   korean['J']*1000,
                   'A. Korean-shaped MANO Rest Pose (mm)',
                   os.path.join(OUT_DIR, 'A_korean_rest_pose.png'),
                   annotate_dirs=dirs_korean)


# ═══════════════════════════════════════════════════════════════════
# B. RENDER TRANSFORM SWEEP
# ═══════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('B. RENDER TRANSFORM SWEEP')
print('='*70)

transforms = {
    'identity': np.eye(3),
    'flip_X': np.diag([-1, 1, 1]),
    'flip_Y': np.diag([1, -1, 1]),
    'flip_Z': np.diag([1, 1, -1]),
    'rot_X_180': rot_x(180),
    'rot_Y_180': rot_y(180),
    'rot_Z_180': rot_z(180),
}

fig_sweep = plt.figure(figsize=(28, 8))
for ti, (tname, T) in enumerate(transforms.items()):
    v_t = (T @ korean['v_template'].T).T * 1000
    j_t = (T @ korean['J'].T).T * 1000

    ax = fig_sweep.add_subplot(2, 4, ti + 1, projection='3d')
    poly = [[v_t[t] for t in face] for face in korean['faces'][::3]]
    coll = Poly3DCollection(poly, alpha=0.4, facecolor='#FFD4B8',
                            edgecolor='gray', linewidth=0.05)
    ax.add_collection3d(coll)
    ax.scatter(j_t[:, 0], j_t[:, 1], j_t[:, 2], c='red', s=20, zorder=5)
    for j in range(1, 16):
        p = PARENTS[j]
        ax.plot([j_t[p, 0], j_t[j, 0]], [j_t[p, 1], j_t[j, 1]],
                [j_t[p, 2], j_t[j, 2]], 'r-', linewidth=1, alpha=0.6)

    mid = v_t.mean(axis=0)
    r = (v_t.max(0) - v_t.min(0)).max() / 2 * 1.3
    ax.set_xlim(mid[0]-r, mid[0]+r)
    ax.set_ylim(mid[1]-r, mid[1]+r)
    ax.set_zlim(mid[2]-r, mid[2]+r)
    ax.set_title(tname, fontsize=10, fontweight='bold')
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.view_init(elev=15, azim=-60)

fig_sweep.suptitle('B. Korean-shaped MANO: Transform Sweep (rest pose)',
                   fontsize=14, fontweight='bold')
plt.tight_layout()
sweep_path = os.path.join(OUT_DIR, 'B_transform_sweep.png')
fig_sweep.savefig(sweep_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Saved: {sweep_path}')


# ═══════════════════════════════════════════════════════════════════
# C. CONTROLLED JOINT-AXIS AUDIT
# ═══════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('C. CONTROLLED JOINT-AXIS AUDIT')
print('='*70)

test_cases = [
    ('I_PIP +30° X', 2, rot_x(30)),
    ('I_PIP -30° X', 2, rot_x(-30)),
    ('I_PIP +30° Y', 2, rot_y(30)),
    ('I_PIP -30° Y', 2, rot_y(-30)),
    ('I_PIP +30° Z', 2, rot_z(30)),
    ('I_PIP -30° Z', 2, rot_z(-30)),
    ('I_DIP +30° X', 3, rot_x(30)),
    ('I_DIP -30° X', 3, rot_x(-30)),
    ('T_MCP +30° X', 14, rot_x(30)),
    ('T_MCP -30° X', 14, rot_x(-30)),
    ('T_MCP +30° Y', 14, rot_y(30)),
    ('T_MCP -30° Y', 14, rot_y(-30)),
    ('T_MCP +30° Z', 14, rot_z(30)),
    ('T_MCP -30° Z', 14, rot_z(-30)),
]

# Render 4 per row
n_cases = len(test_cases)
n_cols = 4
n_rows = (n_cases + n_cols - 1) // n_cols

fig_joints = plt.figure(figsize=(6 * n_cols, 5 * n_rows))
for ci, (case_name, joint_idx, joint_rot) in enumerate(test_cases):
    rots = np.array([np.eye(3)] * 16)
    rots[joint_idx] = joint_rot
    v_posed, j_posed = pose_mesh(korean, rots)
    v_mm = v_posed * 1000
    j_mm = j_posed * 1000

    ax = fig_joints.add_subplot(n_rows, n_cols, ci + 1, projection='3d')
    poly = [[v_mm[t] for t in face] for face in korean['faces'][::3]]
    coll = Poly3DCollection(poly, alpha=0.35, facecolor='#FFD4B8',
                            edgecolor='gray', linewidth=0.05)
    ax.add_collection3d(coll)

    # Highlight the active joint
    for j in range(16):
        color = 'blue' if j == joint_idx else 'red'
        size = 50 if j == joint_idx else 15
        ax.scatter(j_mm[j:j+1, 0], j_mm[j:j+1, 1], j_mm[j:j+1, 2],
                   c=color, s=size, zorder=5)
    for j in range(1, 16):
        p = PARENTS[j]
        ax.plot([j_mm[p, 0], j_mm[j, 0]], [j_mm[p, 1], j_mm[j, 1]],
                [j_mm[p, 2], j_mm[j, 2]], 'r-', linewidth=1, alpha=0.6)

    mid = v_mm.mean(axis=0)
    r = (v_mm.max(0) - v_mm.min(0)).max() / 2 * 1.3
    ax.set_xlim(mid[0]-r, mid[0]+r)
    ax.set_ylim(mid[1]-r, mid[1]+r)
    ax.set_zlim(mid[2]-r, mid[2]+r)
    ax.set_title(case_name, fontsize=10, fontweight='bold')
    ax.view_init(elev=15, azim=-60)

fig_joints.suptitle('C. Joint-Axis Audit: Single Joint ±30° (blue = active joint)',
                    fontsize=14, fontweight='bold')
plt.tight_layout()
joints_path = os.path.join(OUT_DIR, 'C_joint_axis_audit.png')
fig_joints.savefig(joints_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Saved: {joints_path}')

# Also test all PIPs at +30°
print('\n  All PIPs +30° around each axis:')
for axis_name, axis_fn in [('X', rot_x), ('Y', rot_y), ('Z', rot_z)]:
    rots = np.array([np.eye(3)] * 16)
    pip_joints = [2, 5, 8, 11]  # I, M, P, R PIPs
    for j in pip_joints:
        rots[j] = axis_fn(30)
    v_posed, j_posed = pose_mesh(korean, rots)
    # Check: did fingertips move toward palm or away?
    # Compare DIP positions (tips of each finger except thumb)
    rest_tips = korean['J'][[3, 6, 9, 12]]
    posed_tips = j_posed[[3, 6, 9, 12]]
    delta = posed_tips - rest_tips
    palm_n = dirs_korean['palm_normal']
    tip_toward_palm = np.dot(delta, palm_n).mean()
    print(f'    {axis_name}: tips moved {tip_toward_palm*1000:+.2f}mm toward palm normal '
          f'({"FLEXION" if tip_toward_palm > 0 else "EXTENSION"})')


# ═══════════════════════════════════════════════════════════════════
# D. SEPARATE MESH ISSUE FROM PREDICTION ISSUE
# ═══════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('D. GT MESH vs PREDICTED MESH')
print('='*70)

# Load GT rotations
gt_pose = np.load(os.path.join(PROJECT_ROOT, 'data', 'pose_params.npy')).astype(np.float32)
gt_rot = axis_angle_to_matrix(torch.from_numpy(gt_pose.reshape(-1, 16, 3))).numpy()

# Select a clear fist and open hand
with open(os.path.join(PROJECT_ROOT, 'data', 'training_xyz.json')) as f:
    xyz = json.load(f)
j3d = np.array(xyz, dtype=np.float32) * 1000.0
j3d -= j3d[:, 0:1]

# Curl score to find fist
chains = [[1,2,3],[4,5,6],[7,8,9],[10,11,12]]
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
fist_idx = sc[-1]
open_idx = sc[0]
mid_idx = sc[len(sc)//2]

test_samples = [
    ('Open', open_idx),
    ('Relaxed', mid_idx),
    ('Fist', fist_idx),
]

# Compute rotation statistics for GT
print('\n  GT rotation statistics:')
for name, idx in test_samples:
    gt_r = gt_rot[idx]
    angles = []
    for j in range(1, 16):
        trace = gt_r[j][0,0] + gt_r[j][1,1] + gt_r[j][2,2]
        angle = np.degrees(np.arccos(np.clip((trace-1)/2, -1, 1)))
        angles.append(angle)
    print(f'  {name} (#{idx}): mean={np.mean(angles):.1f}° max={np.max(angles):.1f}° '
          f'per-joint: {[f"{a:.0f}" for a in angles]}')

# Render GT meshes from Korean-shaped MANO
fig_gt = plt.figure(figsize=(18, 6))
for si, (name, idx) in enumerate(test_samples):
    gt_r = gt_rot[idx]
    v_posed, j_posed = pose_mesh(korean, gt_r)
    v_mm = v_posed * 1000
    j_mm = j_posed * 1000

    ax = fig_gt.add_subplot(1, 3, si + 1, projection='3d')
    poly = [[v_mm[t] for t in face] for face in korean['faces'][::2]]
    coll = Poly3DCollection(poly, alpha=0.45, facecolor='#FFD4B8',
                            edgecolor='gray', linewidth=0.05)
    ax.add_collection3d(coll)
    ax.scatter(j_mm[:, 0], j_mm[:, 1], j_mm[:, 2], c='red', s=20, zorder=5)
    for j in range(1, 16):
        p = PARENTS[j]
        ax.plot([j_mm[p, 0], j_mm[j, 0]], [j_mm[p, 1], j_mm[j, 1]],
                [j_mm[p, 2], j_mm[j, 2]], 'r-', linewidth=1.5, alpha=0.7)

    mid = v_mm.mean(axis=0)
    r = (v_mm.max(0) - v_mm.min(0)).max() / 2 * 1.3
    ax.set_xlim(mid[0]-r, mid[0]+r)
    ax.set_ylim(mid[1]-r, mid[1]+r)
    ax.set_zlim(mid[2]-r, mid[2]+r)
    ax.set_title(f'GT {name} (#{idx})', fontsize=12, fontweight='bold')
    ax.view_init(elev=15, azim=-60)

fig_gt.suptitle('D. GT Rotations on Korean-shaped MANO — Is the mesh correct?',
                fontsize=14, fontweight='bold')
plt.tight_layout()
gt_path = os.path.join(OUT_DIR, 'D_gt_mesh_quality.png')
fig_gt.savefig(gt_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Saved: {gt_path}')

# Also render from multiple angles for the fist
fig_fist = plt.figure(figsize=(24, 6))
gt_r = gt_rot[fist_idx]
v_posed, j_posed = pose_mesh(korean, gt_r)
v_mm = v_posed * 1000
j_mm = j_posed * 1000

views = [
    ('Front', 0, 0), ('Side', 0, -90), ('Top', 90, 0),
    ('Palm view', 0, 180),
]
for vi, (vname, elev, azim) in enumerate(views):
    ax = fig_fist.add_subplot(1, 4, vi + 1, projection='3d')
    poly = [[v_mm[t] for t in face] for face in korean['faces'][::2]]
    coll = Poly3DCollection(poly, alpha=0.45, facecolor='#FFD4B8',
                            edgecolor='gray', linewidth=0.05)
    ax.add_collection3d(coll)
    ax.scatter(j_mm[:, 0], j_mm[:, 1], j_mm[:, 2], c='red', s=20, zorder=5)
    for j in range(1, 16):
        p = PARENTS[j]
        ax.plot([j_mm[p, 0], j_mm[j, 0]], [j_mm[p, 1], j_mm[j, 1]],
                [j_mm[p, 2], j_mm[j, 2]], 'r-', linewidth=1.5, alpha=0.7)
    mid = v_mm.mean(axis=0)
    r = (v_mm.max(0) - v_mm.min(0)).max() / 2 * 1.3
    ax.set_xlim(mid[0]-r, mid[0]+r)
    ax.set_ylim(mid[1]-r, mid[1]+r)
    ax.set_zlim(mid[2]-r, mid[2]+r)
    ax.set_title(f'{vname}', fontsize=11, fontweight='bold')
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.view_init(elev=elev, azim=azim)

fig_fist.suptitle(f'D. GT Fist (#{fist_idx}) — 4 Views',
                  fontsize=14, fontweight='bold')
plt.tight_layout()
fist_path = os.path.join(OUT_DIR, 'D_gt_fist_4views.png')
fig_fist.savefig(fist_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Saved: {fist_path}')

# Now compare with pure MANO mesh
v_mano, j_mano = pose_mesh(
    {'v_template': mano_orig['v_template'], 'weights': mano_orig['weights'],
     'J': mano_orig['J'], 'faces': mano_orig['faces']},
    gt_rot[fist_idx])

fig_compare = plt.figure(figsize=(12, 6))
for mi, (mesh_v, mesh_j, mesh_f, mesh_name) in enumerate([
    (v_mm, j_mm, korean['faces'], 'Korean-shaped MANO'),
    (v_mano*1000, j_mano*1000, mano_orig['faces'], 'Original MANO'),
]):
    ax = fig_compare.add_subplot(1, 2, mi + 1, projection='3d')
    poly = [[mesh_v[t] for t in face] for face in mesh_f[::2]]
    color = '#FFD4B8' if mi == 0 else '#B8D4FF'
    coll = Poly3DCollection(poly, alpha=0.45, facecolor=color,
                            edgecolor='gray', linewidth=0.05)
    ax.add_collection3d(coll)
    ax.scatter(mesh_j[:, 0], mesh_j[:, 1], mesh_j[:, 2], c='red', s=20, zorder=5)
    for j in range(1, 16):
        p = PARENTS[j]
        ax.plot([mesh_j[p, 0], mesh_j[j, 0]], [mesh_j[p, 1], mesh_j[j, 1]],
                [mesh_j[p, 2], mesh_j[j, 2]], 'r-', linewidth=1.5, alpha=0.7)
    mid = mesh_v.mean(axis=0)
    r = (mesh_v.max(0) - mesh_v.min(0)).max() / 2 * 1.3
    ax.set_xlim(mid[0]-r, mid[0]+r)
    ax.set_ylim(mid[1]-r, mid[1]+r)
    ax.set_zlim(mid[2]-r, mid[2]+r)
    ax.set_title(mesh_name, fontsize=12, fontweight='bold')
    ax.view_init(elev=15, azim=-60)

fig_compare.suptitle(f'D. GT Fist (#{fist_idx}) — Korean-shaped vs Original MANO',
                     fontsize=14, fontweight='bold')
plt.tight_layout()
compare_path = os.path.join(OUT_DIR, 'D_korean_vs_mano_fist.png')
fig_compare.savefig(compare_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Saved: {compare_path}')


# ═══════════════════════════════════════════════════════════════════
# E. FACE NORMALS CHECK
# ═══════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('E. FACE NORMALS / WINDING CHECK')
print('='*70)

import trimesh

# Check face normals on rest pose
rest_mesh = trimesh.Trimesh(vertices=korean['v_template'], faces=korean['faces'],
                            process=False)
normals = rest_mesh.face_normals
centroid = rest_mesh.centroid

# For each face, check if normal points outward (away from centroid)
face_centers = rest_mesh.triangles_center
to_center = face_centers - centroid
dots = (normals * to_center).sum(axis=1)
outward = (dots > 0).mean()
print(f'  Face normals pointing outward: {outward*100:.1f}%')
print(f'  (Should be ~100% for correct winding, ~0% for flipped)')

if outward < 0.5:
    print('  -> NORMALS ARE FLIPPED! Need to reverse face winding.')
    print('     Fix: faces[:, [0,2,1]] to flip winding order')
else:
    print('  -> Normals look correct (outward-facing)')

# Check original MANO too
mano_mesh = trimesh.Trimesh(vertices=mano_orig['v_template'], faces=mano_orig['faces'],
                            process=False)
mano_normals = mano_mesh.face_normals
mano_centroid = mano_mesh.centroid
mano_face_centers = mano_mesh.triangles_center
mano_to_center = mano_face_centers - mano_centroid
mano_dots = (mano_normals * mano_to_center).sum(axis=1)
mano_outward = (mano_dots > 0).mean()
print(f'\n  Original MANO normals outward: {mano_outward*100:.1f}%')


# ═══════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('SUMMARY')
print('='*70)
print(f'\n  Rest-pose direction vectors (Korean-shaped MANO):')
for k, v in dirs_korean.items():
    print(f'    {k}: [{v[0]:+.4f}, {v[1]:+.4f}, {v[2]:+.4f}]')
print(f'\n  Face normals outward: Korean={outward*100:.0f}%  MANO={mano_outward*100:.0f}%')
print(f'\n  Audit images saved to: {OUT_DIR}/')
print(f'  Check the images to determine if a correction transform is needed.')
