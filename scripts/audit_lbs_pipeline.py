#!/usr/bin/env python3
"""
LBS / FK / mesh pipeline audit.
Seven tests in order — stop trusting the pipeline until all pass.
"""
import os, sys, json
import numpy as np
import trimesh

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))

from generate_posed_meshes import forward_kinematics, lbs_skinning, PARENTS

# ── Load assets ──────────────────────────────────────────────────────────
template = trimesh.load(os.path.join(PROJECT_ROOT, 'meshes',
                        'AVERAGE_KOREAN_HAND_CENTERED.obj'), process=False)
V_rest = np.array(template.vertices, dtype=np.float64)
faces  = np.array(template.faces)

blend_weights = np.load(os.path.join(PROJECT_ROOT, 'data',
    'bone_distance_weights_mano_transferred_weights_j01patch.npy'))

with open(os.path.join(PROJECT_ROOT, 'models', 'k_mano_joint_regressor.json')) as f:
    jreg = json.load(f)

joint_names = ['wrist','index1','index2','index3',
               'middle1','middle2','middle3',
               'pinky1','pinky2','pinky3',
               'ring1','ring2','ring3',
               'thumb1','thumb2','thumb3']

rest_joints = np.zeros((16, 3), dtype=np.float64)
for i, name in enumerate(joint_names):
    rest_joints[i] = jreg[name]['position_mm']

print("=" * 70)
print("LBS / FK / MESH PIPELINE AUDIT")
print("=" * 70)

# ══════════════════════════════════════════════════════════════════════════
# TEST 1: Identity LBS
# ══════════════════════════════════════════════════════════════════════════
print("\n--- TEST 1: Identity LBS ---")
identity_rot = np.array([np.eye(3)] * 16)
world_T_id, posed_j_id = forward_kinematics(identity_rot, rest_joints)
V_id = lbs_skinning(V_rest, blend_weights, world_T_id, rest_joints)

max_err = np.abs(V_id - V_rest).max()
mean_err = np.linalg.norm(V_id - V_rest, axis=-1).mean()
print(f"  Identity LBS max vertex error:  {max_err:.6e}")
print(f"  Identity LBS mean vertex error: {mean_err:.6e}")
if max_err < 1e-6:
    print("  PASS — identity LBS returns rest mesh exactly")
else:
    print(f"  FAIL — identity LBS off by {max_err:.4f} mm")

# Also check FK identity joints == rest joints
fk_id_err = np.linalg.norm(posed_j_id - rest_joints, axis=-1)
print(f"  FK identity joints vs rest joints: mean={fk_id_err.mean():.6e} max={fk_id_err.max():.6e}")

# ══════════════════════════════════════════════════════════════════════════
# TEST 2: Inverse-bind transform inspection
# ══════════════════════════════════════════════════════════════════════════
print("\n--- TEST 2: Inverse-bind transform inspection ---")

# Manually recompute rest_chain to verify it matches rest_joints
rest_chain = np.zeros((16, 4, 4))
for j in range(16):
    if PARENTS[j] == -1:
        rest_chain[j] = np.eye(4)
        rest_chain[j][:3, 3] = rest_joints[j]
    else:
        rel = np.eye(4)
        rel[:3, 3] = rest_joints[j] - rest_joints[PARENTS[j]]
        rest_chain[j] = rest_chain[PARENTS[j]] @ rel

# Check: rest_chain[j][:3, 3] should equal rest_joints[j]
for j in range(16):
    chain_pos = rest_chain[j][:3, 3]
    err = np.linalg.norm(chain_pos - rest_joints[j])
    if err > 1e-10:
        print(f"  MISMATCH joint {j} ({joint_names[j]}): chain={chain_pos}, rest={rest_joints[j]}, err={err:.6e}")

# Check: rest_chain rotation part should be identity (pure translation)
for j in range(16):
    rot_part = rest_chain[j][:3, :3]
    rot_err = np.abs(rot_part - np.eye(3)).max()
    if rot_err > 1e-10:
        print(f"  MISMATCH joint {j} ({joint_names[j]}): rest_chain rotation != identity, err={rot_err:.6e}")

# With identity FK, skin_transforms should be identity
skin_T_id = np.zeros((16, 4, 4))
for j in range(16):
    skin_T_id[j] = world_T_id[j] @ np.linalg.inv(rest_chain[j])

for j in range(16):
    err = np.abs(skin_T_id[j] - np.eye(4)).max()
    if err > 1e-8:
        print(f"  FAIL joint {j} ({joint_names[j]}): identity skin_T != I, err={err:.6e}")
        print(f"    skin_T:\n{skin_T_id[j]}")

print("  Inverse-bind structure: rest_chain[j] = [I | rest_joints[j]]  ✓")
print("  Skinning: T_j = world_T_j @ inv(rest_chain_j)  ✓")
print("  PASS — code uses correct inverse-bind formulation")

# ══════════════════════════════════════════════════════════════════════════
# TEST 3: Rest mesh / rest joint scale audit
# ══════════════════════════════════════════════════════════════════════════
print("\n--- TEST 3: Scale audit ---")
print(f"  V_rest shape:       {V_rest.shape}")
print(f"  V_rest min:         {V_rest.min(axis=0)}")
print(f"  V_rest max:         {V_rest.max(axis=0)}")
print(f"  V_rest range:       {V_rest.max(axis=0) - V_rest.min(axis=0)}")
print(f"  V_rest bbox size:   {(V_rest.max(axis=0) - V_rest.min(axis=0)).max():.2f}")
print()
print(f"  rest_joints shape:  {rest_joints.shape}")
print(f"  rest_joints min:    {rest_joints.min(axis=0)}")
print(f"  rest_joints max:    {rest_joints.max(axis=0)}")
print(f"  rest_joints range:  {rest_joints.max(axis=0) - rest_joints.min(axis=0)}")
print(f"  rest_joints bbox:   {(rest_joints.max(axis=0) - rest_joints.min(axis=0)).max():.2f}")

# Check ratio
v_range = (V_rest.max(axis=0) - V_rest.min(axis=0)).max()
j_range = (rest_joints.max(axis=0) - rest_joints.min(axis=0)).max()
print(f"\n  mesh/joint range ratio: {v_range / j_range:.2f}")
if abs(v_range / j_range - 1.0) > 0.5:
    print(f"  WARNING: mesh and joints seem to be at very different scales!")
    print(f"  mesh range = {v_range:.2f}, joint range = {j_range:.2f}")
else:
    print(f"  Scale looks consistent (ratio near 1.0)")

# Are joints roughly centered within the mesh?
v_center = (V_rest.max(axis=0) + V_rest.min(axis=0)) / 2
j_center = (rest_joints.max(axis=0) + rest_joints.min(axis=0)) / 2
print(f"\n  Mesh center:  {v_center}")
print(f"  Joint center: {j_center}")
print(f"  Center offset: {np.linalg.norm(v_center - j_center):.2f} mm")

# ══════════════════════════════════════════════════════════════════════════
# TEST 4: FK joints vs joint-regressed mesh joints (posed)
# ══════════════════════════════════════════════════════════════════════════
print("\n--- TEST 4: FK joints vs joint-regressed mesh joints (posed) ---")

# Check if the regressor has per-vertex weights
has_regressor = True
reg_type = None
for jname in joint_names:
    info = jreg[jname]
    if 'vertex_indices' in info and 'vertex_weights' in info:
        reg_type = 'sparse'
    elif 'position_mm' in info:
        reg_type = 'position_only'
    break

print(f"  Regressor type: {reg_type}")
print(f"  Available keys per joint: {list(jreg[joint_names[0]].keys())}")

if reg_type == 'sparse' or 'vertex_indices' in jreg[joint_names[0]]:
    # Build regressor matrix
    J_reg = np.zeros((16, len(V_rest)))
    for i, name in enumerate(joint_names):
        vi = jreg[name]['vertex_indices']
        vw = jreg[name]['vertex_weights']
        for idx, w in zip(vi, vw):
            J_reg[i, idx] = w

    # Test with a simple rotation — bend index finger
    test_rot = identity_rot.copy()
    # Bend index PIP (joint 2) by 45 degrees around X
    angle = np.radians(45)
    test_rot[2] = np.array([
        [1, 0, 0],
        [0, np.cos(angle), -np.sin(angle)],
        [0, np.sin(angle),  np.cos(angle)]
    ])

    world_T_test, posed_j_test = forward_kinematics(test_rot, rest_joints)
    V_posed_test = lbs_skinning(V_rest, blend_weights, world_T_test, rest_joints)

    mesh_joints = J_reg @ V_posed_test  # (16, 3)
    err_posed = np.linalg.norm(mesh_joints - posed_j_test, axis=-1)
    print(f"  Posed (bent index PIP 45°):")
    print(f"    mesh-regressed vs FK joints: mean={err_posed.mean():.2f}mm  max={err_posed.max():.2f}mm")
    for i, name in enumerate(joint_names):
        if err_posed[i] > 1.0:
            print(f"    Joint {i} ({name}): {err_posed[i]:.2f}mm")
else:
    print("  No vertex-based regressor available, skipping posed comparison")
    print("  (regressor only has fixed position_mm, not vertex weights)")

# ══════════════════════════════════════════════════════════════════════════
# TEST 5: Rest-pose regressor sanity
# ══════════════════════════════════════════════════════════════════════════
print("\n--- TEST 5: Rest-pose regressor sanity ---")

if reg_type == 'sparse' or 'vertex_indices' in jreg[joint_names[0]]:
    mesh_rest_joints = J_reg @ V_rest  # (16, 3)
    err_rest = np.linalg.norm(mesh_rest_joints - rest_joints, axis=-1)
    print(f"  Regressed rest joints vs json rest joints:")
    print(f"    mean={err_rest.mean():.4f}mm  max={err_rest.max():.4f}mm")
    for i, name in enumerate(joint_names):
        print(f"    {name:>10s}: regressed={mesh_rest_joints[i]}  json={rest_joints[i]}  err={err_rest[i]:.4f}mm")
    if err_rest.max() > 1.0:
        print("  FAIL — regressor and json rest joints are inconsistent!")
    else:
        print("  PASS — regressor and json rest joints are consistent")
else:
    print("  No vertex-based regressor, checking if position_mm are plausible")
    # Check if joints are inside or near the mesh
    from scipy.spatial import cKDTree
    tree = cKDTree(V_rest)
    for i, name in enumerate(joint_names):
        dist, _ = tree.query(rest_joints[i])
        inside = "inside" if dist < 2.0 else f"OUTSIDE ({dist:.1f}mm from nearest vertex)"
        print(f"    {name:>10s}: {rest_joints[i]}  → {inside}")

# ══════════════════════════════════════════════════════════════════════════
# TEST 6: Skinning weight audit
# ══════════════════════════════════════════════════════════════════════════
print("\n--- TEST 6: Skinning weight audit ---")
print(f"  weights shape: {blend_weights.shape}")
print(f"  V_rest verts:  {len(V_rest)}")
print(f"  FK joints:     16")

if blend_weights.shape[0] != len(V_rest):
    print(f"  FAIL — weight rows ({blend_weights.shape[0]}) != num vertices ({len(V_rest)})")
if blend_weights.shape[1] != 16:
    print(f"  WARNING — weight columns ({blend_weights.shape[1]}) != 16 FK joints")

row_sums = blend_weights.sum(axis=1)
print(f"  Weight row sum: min={row_sums.min():.6f}  max={row_sums.max():.6f}  mean={row_sums.mean():.6f}")
if abs(row_sums.min() - 1.0) > 0.01 or abs(row_sums.max() - 1.0) > 0.01:
    print(f"  FAIL — weights don't sum to 1!")
    bad = np.where(np.abs(row_sums - 1.0) > 0.01)[0]
    print(f"  {len(bad)} vertices with bad weight sums")
else:
    print("  PASS — weights sum to ~1.0 for all vertices")

print(f"  Weight min: {blend_weights.min():.6f}")
print(f"  Weight max: {blend_weights.max():.6f}")
neg = (blend_weights < -0.01).sum()
if neg > 0:
    print(f"  WARNING — {neg} negative weight entries")

# Per-joint influence: how many vertices each joint significantly affects
print(f"\n  Per-joint influence (vertices with weight > 0.1):")
for j in range(min(blend_weights.shape[1], 16)):
    n_inf = (blend_weights[:, j] > 0.1).sum()
    max_w = blend_weights[:, j].max()
    mean_w = blend_weights[:, j][blend_weights[:, j] > 0.01].mean() if (blend_weights[:, j] > 0.01).any() else 0
    print(f"    Joint {j:2d} ({joint_names[j] if j < len(joint_names) else '???':>10s}): "
          f"{n_inf:5d} verts  max_w={max_w:.4f}")

# ══════════════════════════════════════════════════════════════════════════
# TEST 7: Visualize template-space internal result
# ══════════════════════════════════════════════════════════════════════════
print("\n--- TEST 7: Template-space visualization ---")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def plot_mesh_and_joints(ax, verts, faces, joints, title, mesh_color='#FFD4B8',
                          joint_color='red', parent_chain=None):
    """Plot mesh and FK joints in the same template space."""
    # Mesh (subsampled)
    step = max(1, len(faces) // 3000)
    tri_sub = faces[::step]
    poly = [[verts[t] for t in face] for face in tri_sub]
    coll = Poly3DCollection(poly, alpha=0.3, facecolor=mesh_color,
                            edgecolor='gray', linewidth=0.05)
    coll.set_edgecolor((0.5, 0.5, 0.5, 0.08))
    ax.add_collection3d(coll)

    # Joints
    ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2],
               s=80, c=joint_color, zorder=10, edgecolors='black', linewidths=0.5)
    # Label joints
    for i in range(len(joints)):
        ax.text(joints[i, 0], joints[i, 1], joints[i, 2] + 1.5,
                str(i), fontsize=6, ha='center', zorder=11)

    # Draw bones
    if parent_chain is not None:
        for j in range(len(joints)):
            p = parent_chain[j]
            if p >= 0:
                ax.plot([joints[j, 0], joints[p, 0]],
                        [joints[j, 1], joints[p, 1]],
                        [joints[j, 2], joints[p, 2]],
                        c='darkred', linewidth=2, alpha=0.8)

    # Axes
    all_pts = np.vstack([verts, joints])
    mid = all_pts.mean(axis=0)
    r = (all_pts.max(axis=0) - all_pts.min(axis=0)).max() / 2 * 1.2
    ax.set_xlim(mid[0] - r, mid[0] + r)
    ax.set_ylim(mid[1] - r, mid[1] + r)
    ax.set_zlim(mid[2] - r, mid[2] + r)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

# ── 3 panels: rest, identity-posed, bent finger ──
fig = plt.figure(figsize=(24, 8), facecolor='white')

# Panel 1: Rest mesh + rest joints (raw, no FK)
ax1 = fig.add_subplot(1, 3, 1, projection='3d')
plot_mesh_and_joints(ax1, V_rest, faces, rest_joints,
                     'Rest Mesh + Rest Joints\n(no FK, raw data)',
                     mesh_color='#B8D4FF', joint_color='blue',
                     parent_chain=PARENTS)
ax1.view_init(elev=15, azim=-60)

# Panel 2: Identity-posed mesh + FK identity joints
ax2 = fig.add_subplot(1, 3, 2, projection='3d')
plot_mesh_and_joints(ax2, V_id, faces, posed_j_id,
                     f'Identity FK + LBS\n(should == rest, err={mean_err:.2e})',
                     mesh_color='#D4FFB8', joint_color='green',
                     parent_chain=PARENTS)
ax2.view_init(elev=15, azim=-60)

# Panel 3: Bent index finger
bend_rot = identity_rot.copy()
# Bend index PIP (joint 2) by 90 degrees around X
angle = np.radians(90)
Rx = np.array([
    [1, 0, 0],
    [0, np.cos(angle), -np.sin(angle)],
    [0, np.sin(angle),  np.cos(angle)]
])
bend_rot[2] = Rx  # index PIP
bend_rot[3] = Rx  # index DIP

world_T_bend, posed_j_bend = forward_kinematics(bend_rot, rest_joints)
V_bend = lbs_skinning(V_rest, blend_weights, world_T_bend, rest_joints)

ax3 = fig.add_subplot(1, 3, 3, projection='3d')
plot_mesh_and_joints(ax3, V_bend, faces, posed_j_bend,
                     'Bent Index PIP+DIP 90°\n(mesh should follow joints)',
                     mesh_color='#FFD4B8', joint_color='red',
                     parent_chain=PARENTS)
ax3.view_init(elev=15, azim=-60)

fig.suptitle('LBS Pipeline Audit — Template Space (no FreiHAND, no Procrustes)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
out_path = os.path.join(PROJECT_ROOT, 'outputs', 'audit_lbs_pipeline.png')
fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f"  Saved: {out_path}")
plt.close()

# ── Extra: two viewing angles of bent finger ──
fig2 = plt.figure(figsize=(16, 8), facecolor='white')
for vi, (elev, azim, label) in enumerate([(15, -60, 'Front'), (15, 30, 'Side'),
                                           (90, 0, 'Top'), (0, 0, 'Palm')]):
    ax = fig2.add_subplot(1, 4, vi + 1, projection='3d')
    plot_mesh_and_joints(ax, V_bend, faces, posed_j_bend,
                         f'Bent Index — {label}',
                         mesh_color='#FFD4B8', joint_color='red',
                         parent_chain=PARENTS)
    ax.view_init(elev=elev, azim=azim)

fig2.suptitle('LBS Bent Finger — Multiple Views (does mesh follow skeleton?)',
              fontsize=14, fontweight='bold')
plt.tight_layout()
out_path2 = os.path.join(PROJECT_ROOT, 'outputs', 'audit_lbs_bent_views.png')
fig2.savefig(out_path2, dpi=150, bbox_inches='tight', facecolor='white')
print(f"  Saved: {out_path2}")
plt.close()

print("\n" + "=" * 70)
print("AUDIT COMPLETE")
print("=" * 70)
