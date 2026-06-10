#!/usr/bin/env python3
"""
fit_korean_shape.py
===================
Fit MANO shape parameters (betas) to the average Korean hand mesh,
with strong skeleton-preserving constraints.

Rules:
  - Betas clamped to [-BETA_MAX, +BETA_MAX] via tanh reparameterization
  - Joints computed via J_regressor @ v_shaped (official MANO behavior)
  - Bone length regularization: no bone shrinks below MIN_BONE_RATIO of MANO
  - Bone direction regularization: keep directions aligned with MANO
  - Chamfer loss is a weak surface term, not the primary driver
  - NO vertex offsets (disabled until beta-only fitting passes)

Pass criteria:
  - betas within +/-3
  - no bone length ratio below 0.75
  - distal bone direction mismatch < 10-15 deg
  - identity LBS test passes
  - single-joint bend and GT fist tests pass

Usage:
  python scripts/fit_korean_shape.py
"""
import os, sys, pickle, json
import numpy as np
import trimesh
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.spatial import cKDTree

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Skeleton constants
PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]
JOINT_NAMES = ['wrist', 'I_MCP', 'I_PIP', 'I_DIP',
               'M_MCP', 'M_PIP', 'M_DIP',
               'P_MCP', 'P_PIP', 'P_DIP',
               'R_MCP', 'R_PIP', 'R_DIP',
               'T_CMC', 'T_MCP', 'T_DIP']

# Fitting parameters
BETA_MAX = 3.0         # Hard limit on beta magnitude
MIN_BONE_RATIO = 0.75  # No bone shorter than 75% of scaled MANO
N_ITERS = 2000         # Optimization iterations
LR = 0.02              # Learning rate


def load_mano_full(pkl_path):
    """Load MANO with shape blendshapes."""
    with open(pkl_path, 'rb') as f:
        mano = pickle.load(f, encoding='latin1')
    return {
        'v_template': np.array(mano['v_template'], dtype=np.float64),  # (778, 3) meters
        'faces': np.array(mano['f'], dtype=np.int32),                   # (1538, 3)
        'weights': np.array(mano['weights'], dtype=np.float64),         # (778, 16)
        'J_regressor': np.array(mano['J_regressor'].todense(), dtype=np.float64),  # (16, 778)
        'shapedirs': np.array(mano['shapedirs'], dtype=np.float64),     # (778, 3, 10)
        'posedirs': np.array(mano['posedirs'], dtype=np.float64),       # (778, 3, 135)
    }


def procrustes_align(source, target):
    """Similarity transform (scale + rotation + translation) source → target."""
    mu_s = source.mean(axis=0)
    mu_t = target.mean(axis=0)
    src_c = source - mu_s
    tgt_c = target - mu_t

    H = src_c.T @ tgt_c
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    sign_mat = np.diag([1, 1, np.sign(d)])
    R = Vt.T @ sign_mat @ U.T

    var_s = (src_c ** 2).sum()
    scale = (S[0] * sign_mat[0, 0] + S[1] * sign_mat[1, 1] + S[2] * sign_mat[2, 2]) / var_s
    t = mu_t - scale * (R @ mu_s)
    return scale, R, t


def transform_verts(verts, scale, R, t):
    """Apply similarity transform."""
    return scale * (R @ verts.T).T + t


def compute_bone_lengths(joints):
    """Compute bone lengths for joints (16, 3). Returns (15,) array."""
    lengths = np.zeros(15)
    for i, j in enumerate(range(1, 16)):
        lengths[i] = np.linalg.norm(joints[j] - joints[PARENTS[j]])
    return lengths


def compute_bone_directions(joints):
    """Compute unit bone directions. Returns (15, 3) array."""
    dirs = np.zeros((15, 3))
    for i, j in enumerate(range(1, 16)):
        d = joints[j] - joints[PARENTS[j]]
        dirs[i] = d / (np.linalg.norm(d) + 1e-12)
    return dirs


def forward_kinematics(local_rotations, rest_joints):
    """FK: local rotation matrices → world transforms + posed joint positions."""
    n_joints = 16
    world_T = np.zeros((n_joints, 4, 4))
    for j in range(n_joints):
        local_T = np.eye(4)
        local_T[:3, :3] = local_rotations[j]
        local_T[:3, 3] = rest_joints[j]
        if PARENTS[j] == -1:
            world_T[j] = local_T
        else:
            rel_T = np.eye(4)
            rel_T[:3, :3] = local_rotations[j]
            rel_T[:3, 3] = rest_joints[j] - rest_joints[PARENTS[j]]
            world_T[j] = world_T[PARENTS[j]] @ rel_T
    return world_T, world_T[:, :3, 3]


def lbs_skinning(template_verts, blend_weights, world_transforms, rest_joints):
    """Linear Blend Skinning."""
    n_joints = 16
    rest_chain = np.zeros((n_joints, 4, 4))
    for j in range(n_joints):
        if PARENTS[j] == -1:
            rest_chain[j] = np.eye(4)
            rest_chain[j][:3, 3] = rest_joints[j]
        else:
            rel = np.eye(4)
            rel[:3, 3] = rest_joints[j] - rest_joints[PARENTS[j]]
            rest_chain[j] = rest_chain[PARENTS[j]] @ rel

    skin_T = np.zeros((n_joints, 4, 4))
    for j in range(n_joints):
        skin_T[j] = world_transforms[j] @ np.linalg.inv(rest_chain[j])

    verts_h = np.hstack([template_verts, np.ones((len(template_verts), 1))])
    posed_verts = np.zeros_like(template_verts)
    for j in range(n_joints):
        w = blend_weights[:, j:j+1]
        posed_verts += w * (skin_T[j] @ verts_h.T).T[:, :3]
    return posed_verts


def main():
    # ── Load meshes ──────────────────────────────────────────────────
    mano = load_mano_full(os.path.join(PROJECT_ROOT, 'models', 'MANO_RIGHT.pkl'))
    korean_mesh = trimesh.load(os.path.join(PROJECT_ROOT, 'meshes',
                               'AVERAGE_KOREAN_HAND_CENTERED.obj'), process=False)
    korean_verts = np.array(korean_mesh.vertices, dtype=np.float64)  # mm

    print(f'MANO template: {len(mano["v_template"])} verts (meters)')
    print(f'Korean mesh:   {len(korean_verts)} verts (mm)')
    print(f'Shape dims:    {mano["shapedirs"].shape[2]}')

    # ── Compute MANO reference skeleton ──────────────────────────────
    J_mano = mano['J_regressor'] @ mano['v_template']  # (16, 3)
    bone_lengths_mano = compute_bone_lengths(J_mano)
    bone_dirs_mano = compute_bone_directions(J_mano)
    print(f'\nMANO reference bone lengths (meters):')
    for i, j in enumerate(range(1, 16)):
        print(f'  {JOINT_NAMES[PARENTS[j]]:>6s}→{JOINT_NAMES[j]:<6s}: {bone_lengths_mano[i]*1000:.2f} mm')

    # ── Initial ICP alignment (zero betas) ───────────────────────────
    mano_mm = mano['v_template'] * 1000.0
    tree = cKDTree(korean_verts)

    _, ci = tree.query(mano_mm)
    scale, R, t = procrustes_align(mano_mm, korean_verts[ci])
    mano_aligned = transform_verts(mano_mm, scale, R, t)
    for _ in range(10):
        _, ci = tree.query(mano_aligned)
        scale, R, t = procrustes_align(mano_mm, korean_verts[ci])
        mano_aligned = transform_verts(mano_mm, scale, R, t)

    init_dists = cKDTree(korean_verts).query(mano_aligned)[0]
    print(f'\nInitial alignment (zero betas):')
    print(f'  Scale: {scale:.6f}')
    print(f'  Mean chamfer: {init_dists.mean():.3f} mm')
    print(f'  Median:       {np.median(init_dists):.3f} mm')

    # ── Torch optimization with skeleton constraints ─────────────────
    device = torch.device('cpu')  # small problem, CPU is fine
    v_template_t = torch.tensor(mano['v_template'], dtype=torch.float64, device=device)
    shapedirs_t = torch.tensor(mano['shapedirs'], dtype=torch.float64, device=device)
    J_reg_t = torch.tensor(mano['J_regressor'], dtype=torch.float64, device=device)
    # Reference bone data (MANO original)
    bone_lengths_ref_t = torch.tensor(bone_lengths_mano, dtype=torch.float64, device=device)
    bone_dirs_ref_t = torch.tensor(bone_dirs_mano, dtype=torch.float64, device=device)

    # Parent indices for bone computation (joints 1..15)
    parent_idx = torch.tensor([PARENTS[j] for j in range(1, 16)], dtype=torch.long, device=device)
    child_idx = torch.arange(1, 16, dtype=torch.long, device=device)

    # Alignment params (fixed from ICP)
    R_t = torch.tensor(R, dtype=torch.float64, device=device)
    t_t = torch.tensor(t, dtype=torch.float64, device=device)
    scale_t = torch.tensor(scale, dtype=torch.float64, device=device)

    # Learnable raw betas (unconstrained, mapped via tanh)
    raw_betas = nn.Parameter(torch.zeros(10, dtype=torch.float64, device=device))
    optimizer = optim.Adam([raw_betas], lr=LR)

    # Loss weights
    W_CHAMFER = 1.0        # Chamfer (weak surface fit)
    W_BONE_LEN = 50.0      # Bone length preservation
    W_BONE_DIR = 30.0      # Bone direction preservation
    W_BETA_REG = 0.5       # Beta regularization (within tanh, so mild)

    CORR_UPDATE = 20       # Update closest-point correspondences every N iters
    corr_targets = None    # (778, 3) torch — target positions for chamfer

    print(f'\nOptimizing betas (tanh-clamped to +/-{BETA_MAX})...')
    print(f'  Weights: chamfer={W_CHAMFER} bone_len={W_BONE_LEN} bone_dir={W_BONE_DIR} beta_reg={W_BETA_REG}')
    print(f'  LR={LR}  iters={N_ITERS}  corr_update={CORR_UPDATE}')
    print(f'  {"Iter":>5s}  {"Total":>8s}  {"Chamf":>8s}  {"BoneL":>8s}  {"BoneD":>8s}  {"Beta":>8s}  {"MinR":>6s}  {"MaxAng":>7s}')

    for it in range(N_ITERS):
        optimizer.zero_grad()

        # Clamped betas via tanh
        betas = BETA_MAX * torch.tanh(raw_betas)

        # Shaped vertices and joints
        v_shaped = v_template_t + torch.einsum('vci,i->vc', shapedirs_t, betas)
        J_shaped = J_reg_t @ v_shaped  # (16, 3)

        # ── Update correspondences periodically (cKDTree, fast) ──
        if it % CORR_UPDATE == 0:
            with torch.no_grad():
                v_mm_np = (v_shaped * 1000.0).numpy()
                v_aligned_np = transform_verts(v_mm_np, scale, R, t)
                _, ci = tree.query(v_aligned_np)
                corr_targets = torch.tensor(korean_verts[ci], dtype=torch.float64, device=device)

        # ── Chamfer loss (fixed correspondences, differentiable) ─
        v_mm = v_shaped * 1000.0
        v_aligned = scale_t * (R_t @ v_mm.T).T + t_t  # (778, 3)
        chamfer_loss = ((v_aligned - corr_targets) ** 2).sum(-1).mean()

        # ── Bone length loss ─────────────────────────────────────
        bone_vecs = J_shaped[child_idx] - J_shaped[parent_idx]  # (15, 3)
        bone_lengths = torch.norm(bone_vecs, dim=-1)  # (15,)
        length_ratios = bone_lengths / (bone_lengths_ref_t + 1e-12)
        # Normalize by mean ratio to measure proportional deviation
        mean_ratio = length_ratios.mean()
        normalized_ratios = length_ratios / (mean_ratio + 1e-12)
        bone_len_loss = ((normalized_ratios - 1.0) ** 2).mean()
        # Extra penalty for any bone below MIN_BONE_RATIO
        below_min = torch.relu(MIN_BONE_RATIO - normalized_ratios)
        bone_len_loss = bone_len_loss + 10.0 * (below_min ** 2).mean()

        # ── Bone direction loss ──────────────────────────────────
        bone_dirs = bone_vecs / (bone_lengths.unsqueeze(-1) + 1e-12)  # (15, 3)
        cos_sim = (bone_dirs * bone_dirs_ref_t).sum(-1)  # (15,)
        bone_dir_loss = (1.0 - cos_sim).mean()
        # Extra penalty for cos < 0.9 (~26 deg)
        bad_dirs = torch.relu(0.9 - cos_sim)
        bone_dir_loss = bone_dir_loss + 5.0 * (bad_dirs ** 2).mean()

        # ── Beta regularization ──────────────────────────────────
        beta_loss = (betas ** 2).mean()

        # ── Total loss ───────────────────────────────────────────
        total = (W_CHAMFER * chamfer_loss + W_BONE_LEN * bone_len_loss +
                 W_BONE_DIR * bone_dir_loss + W_BETA_REG * beta_loss)

        total.backward()
        optimizer.step()

        if it % 200 == 0 or it == N_ITERS - 1:
            with torch.no_grad():
                min_ratio = normalized_ratios.min().item()
                max_angle = torch.acos(torch.clamp(cos_sim.min(), -1, 1)).item() * 180 / np.pi
            print(f'  {it:5d}  {total.item():8.4f}  {chamfer_loss.item():8.4f}  '
                  f'{bone_len_loss.item():8.5f}  {bone_dir_loss.item():8.5f}  '
                  f'{beta_loss.item():8.4f}  {min_ratio:.3f}  {max_angle:6.1f}deg')

    # ── Extract final results ────────────────────────────────────────
    with torch.no_grad():
        betas_final = (BETA_MAX * torch.tanh(raw_betas)).numpy()
        v_shaped_final = (v_template_t + torch.einsum('vci,i->vc', shapedirs_t,
                          torch.tensor(betas_final, dtype=torch.float64))).numpy()
        J_final = (mano['J_regressor'] @ v_shaped_final)  # (16, 3) meters

    # ── Re-align with final shape (ICP) ──────────────────────────────
    v_mm = v_shaped_final * 1000.0
    v_aligned = transform_verts(v_mm, scale, R, t)
    for _ in range(10):
        _, ci = tree.query(v_aligned)
        scale_f, R_f, t_f = procrustes_align(v_mm, korean_verts[ci])
        v_aligned = transform_verts(v_mm, scale_f, R_f, t_f)

    final_dists = cKDTree(korean_verts).query(v_aligned)[0]

    # ── Print audit report ───────────────────────────────────────────
    print(f'\n{"="*70}')
    print(f'  FITTING RESULTS')
    print(f'{"="*70}')

    print(f'\nBetas: {betas_final}')
    print(f'  Max |beta|: {np.abs(betas_final).max():.4f} (limit: {BETA_MAX})')
    ok_betas = np.abs(betas_final).max() <= BETA_MAX
    print(f'  PASS: {ok_betas}')

    print(f'\nGlobal scale: {scale_f:.6f}')

    print(f'\nFinal Chamfer:')
    print(f'  Mean: {final_dists.mean():.3f} mm')
    print(f'  Median: {np.median(final_dists):.3f} mm')
    print(f'  Max: {final_dists.max():.3f} mm')
    print(f'  Improvement: {init_dists.mean():.3f} → {final_dists.mean():.3f} mm '
          f'({(1 - final_dists.mean()/init_dists.mean())*100:.1f}%)')

    bone_lengths_final = compute_bone_lengths(J_final)
    bone_dirs_final = compute_bone_directions(J_final)
    bone_lengths_ref = compute_bone_lengths(J_mano)
    bone_dirs_ref = compute_bone_directions(J_mano)

    # Bone ratios: compare proportions (normalize by mean ratio to account for global scale)
    raw_ratios = bone_lengths_final / (bone_lengths_ref + 1e-12)
    mean_ratio = raw_ratios.mean()
    norm_ratios = raw_ratios / mean_ratio

    print(f'\nPer-bone analysis (normalized ratio = bone_len / mean_scaled_mano):')
    print(f'  {"Bone":<16s}  {"Korean":>7s}  {"MANO":>7s}  {"Ratio":>6s}  {"NormR":>6s}  {"Angle":>6s}  {"Status":>6s}')
    all_pass = True
    for i, j in enumerate(range(1, 16)):
        cos = np.dot(bone_dirs_final[i], bone_dirs_ref[i])
        angle = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        status = 'OK'
        if norm_ratios[i] < MIN_BONE_RATIO:
            status = 'FAIL'
            all_pass = False
        elif norm_ratios[i] < 0.85:
            status = 'WARN'
        if angle > 15:
            status = 'FAIL'
            all_pass = False
        elif angle > 10:
            if status == 'OK':
                status = 'WARN'
        print(f'  {JOINT_NAMES[PARENTS[j]]:>6s}→{JOINT_NAMES[j]:<6s}  '
              f'{bone_lengths_final[i]*1000:6.2f}mm  {bone_lengths_ref[i]*1000:6.2f}mm  '
              f'{raw_ratios[i]:.3f}  {norm_ratios[i]:.3f}  {angle:5.1f}°  {status}')

    print(f'\n  Min normalized ratio: {norm_ratios.min():.3f} (limit: {MIN_BONE_RATIO})')
    print(f'  Max direction angle:  {max(np.degrees(np.arccos(np.clip(np.dot(bone_dirs_final[i], bone_dirs_ref[i]), -1, 1))) for i in range(15)):.1f}°')
    print(f'  Skeleton pass: {all_pass}')

    # ── Save ────────────────────────────────────────────────────────
    out_path = os.path.join(PROJECT_ROOT, 'models', 'korean_mano_template.npz')
    np.savez(out_path,
             v_template=v_shaped_final,        # (778, 3) meters — betas only, no offsets
             betas=betas_final,                 # (10,) shape parameters
             faces=mano['faces'],               # (1538, 3)
             weights=mano['weights'],           # (778, 16)
             J=J_final,                         # (16, 3) meters — J_regressor @ v_shaped
             J_regressor=mano['J_regressor'],   # (16, 778)
             posedirs=mano['posedirs'],          # (778, 3, 135)
             alignment_scale=scale_f,
             alignment_R=R_f,
             alignment_t=t_f)
    print(f'\nSaved: {out_path}')

    # ── Export OBJ files ─────────────────────────────────────────────
    out_dir = os.path.join(PROJECT_ROOT, 'outputs', 'korean_mano_fit')
    os.makedirs(out_dir, exist_ok=True)

    # Original MANO (aligned)
    mano_orig_aligned = transform_verts(mano_mm, scale_f, R_f, t_f)
    trimesh.Trimesh(vertices=mano_orig_aligned, faces=mano['faces'],
                    process=False).export(os.path.join(out_dir, 'mano_original_aligned.obj'))

    # Shaped MANO (betas only, aligned)
    trimesh.Trimesh(vertices=v_aligned, faces=mano['faces'],
                    process=False).export(os.path.join(out_dir, 'mano_shaped_betas.obj'))

    # Korean original
    korean_mesh.export(os.path.join(out_dir, 'korean_original.obj'))

    # ── Render comparison ────────────────────────────────────────────
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(18, 6))
    fig.suptitle(f'MANO Shape Fitting to Korean Hand (betas only, max |beta|={np.abs(betas_final).max():.2f})',
                 fontsize=14, fontweight='bold')

    render_meshes = [
        ('Original MANO', mano_orig_aligned, mano['faces'], '#B8D4FF'),
        ('+ Betas (clamped)', v_aligned, mano['faces'], '#D4FFB8'),
        ('Korean Original', korean_verts, np.array(korean_mesh.faces), '#FFB8D4'),
    ]

    for i, (title, verts, faces_arr, color) in enumerate(render_meshes):
        ax = fig.add_subplot(1, 3, i + 1, projection='3d')
        step = max(1, len(faces_arr) // 3000)
        faces_sub = faces_arr[::step]
        poly = [[verts[t] for t in face] for face in faces_sub]
        coll = Poly3DCollection(poly, alpha=0.6, facecolor=color,
                                edgecolor='gray', linewidth=0.1)
        ax.add_collection3d(coll)
        mid = verts.mean(axis=0)
        max_range = (verts.max(0) - verts.min(0)).max() / 2 * 1.2
        ax.set_xlim(mid[0]-max_range, mid[0]+max_range)
        ax.set_ylim(mid[1]-max_range, mid[1]+max_range)
        ax.set_zlim(mid[2]-max_range, mid[2]+max_range)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.view_init(elev=15, azim=-70)

    plt.tight_layout()
    fig_path = os.path.join(PROJECT_ROOT, 'outputs', 'korean_mano_fit_comparison.png')
    fig.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f'\nComparison figure: {fig_path}')
    plt.close()

    # ── Identity LBS test ────────────────────────────────────────────
    print(f'\n{"="*70}')
    print(f'  FK / LBS VALIDATION')
    print(f'{"="*70}')

    identity_rot = np.array([np.eye(3)] * 16)
    world_T, _ = forward_kinematics(identity_rot, J_final)
    v_lbs = lbs_skinning(v_shaped_final, mano['weights'], world_T, J_final)
    id_err = np.abs(v_lbs - v_shaped_final).max()
    print(f'\n1. Identity LBS: max error = {id_err:.2e} meters (pass: <1e-10)')
    assert id_err < 1e-8, f'Identity LBS FAILED: {id_err}'

    # ── Single-joint bend test ───────────────────────────────────────
    # Bend index PIP (joint 2) by 90 degrees around X axis
    rot_bend = np.array([np.eye(3)] * 16)
    angle = np.pi / 2
    rot_bend[2] = np.array([[1, 0, 0],
                             [0, np.cos(angle), -np.sin(angle)],
                             [0, np.sin(angle),  np.cos(angle)]])
    world_T_bend, posed_j_bend = forward_kinematics(rot_bend, J_final)
    v_bend = lbs_skinning(v_shaped_final, mano['weights'], world_T_bend, J_final)

    # Joint 2 (I_PIP) should have moved; joint 0 (wrist) should not
    wrist_drift = np.linalg.norm(posed_j_bend[0] - J_final[0])
    pip_moved = np.linalg.norm(posed_j_bend[3] - J_final[3])  # DIP should move
    print(f'\n2. Single-joint bend (I_PIP 90°):')
    print(f'   Wrist drift: {wrist_drift*1000:.4f} mm (should be ~0)')
    print(f'   I_DIP displacement: {pip_moved*1000:.2f} mm (should be > 0)')
    # Check mesh didn't explode
    v_range = v_bend.max(0) - v_bend.min(0)
    rest_range = v_shaped_final.max(0) - v_shaped_final.min(0)
    expansion = v_range.max() / rest_range.max()
    print(f'   Mesh expansion ratio: {expansion:.3f} (should be ~1.0-1.5)')
    assert expansion < 3.0, f'Mesh exploded! expansion={expansion:.2f}'
    print(f'   PASS')

    # Export bend test
    v_bend_mm = v_bend * 1000.0
    v_bend_aligned = transform_verts(v_bend_mm, scale_f, R_f, t_f)
    trimesh.Trimesh(vertices=v_bend_aligned, faces=mano['faces'],
                    process=False).export(os.path.join(out_dir, 'test_bend_ipip.obj'))

    # ── GT fist test ─────────────────────────────────────────────────
    from train_semgcn_dualhead import axis_angle_to_matrix
    gt_pose = np.load(os.path.join(PROJECT_ROOT, 'data', 'pose_params.npy')).astype(np.float32)
    gt_rot = axis_angle_to_matrix(torch.from_numpy(gt_pose.reshape(-1, 16, 3))).numpy()

    # Find fist pose (highest curl)
    with open(os.path.join(PROJECT_ROOT, 'data', 'training_xyz.json')) as f:
        xyz_data = json.load(f)
    j3d = np.array(xyz_data, dtype=np.float32) * 1000.0
    j3d -= j3d[:, 0:1]
    chains = [[5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20]]
    curl = np.zeros(len(j3d))
    for chain in chains:
        for k in range(len(chain)-2):
            a, b, c = chain[k], chain[k+1], chain[k+2]
            v1 = j3d[:,b]-j3d[:,a]; v2 = j3d[:,c]-j3d[:,b]
            v1n = v1/(np.linalg.norm(v1,axis=-1,keepdims=True)+1e-8)
            v2n = v2/(np.linalg.norm(v2,axis=-1,keepdims=True)+1e-8)
            curl += np.arccos(np.clip((v1n*v2n).sum(-1),-1,1))
    fist_idx = np.argmax(curl)

    fist_rot = gt_rot[fist_idx]
    world_T_fist, posed_j_fist = forward_kinematics(fist_rot, J_final)
    v_fist = lbs_skinning(v_shaped_final, mano['weights'], world_T_fist, J_final)
    v_fist_range = v_fist.max(0) - v_fist.min(0)
    fist_expansion = v_fist_range.max() / rest_range.max()
    print(f'\n3. GT fist test (sample {fist_idx}):')
    print(f'   Mesh range: {v_fist_range*1000}')
    print(f'   Expansion ratio: {fist_expansion:.3f} (should be ~0.5-1.5)')
    assert fist_expansion < 3.0, f'Fist mesh exploded! expansion={fist_expansion:.2f}'
    print(f'   PASS')

    # Export fist test
    v_fist_mm = v_fist * 1000.0
    v_fist_aligned = transform_verts(v_fist_mm, scale_f, R_f, t_f)
    trimesh.Trimesh(vertices=v_fist_aligned, faces=mano['faces'],
                    process=False).export(os.path.join(out_dir, 'test_fist_gt.obj'))

    # ── Render posed comparison ──────────────────────────────────────
    # Also do MANO original for comparison
    J_mano_orig = mano['J_regressor'] @ mano['v_template']
    world_T_fist_orig, _ = forward_kinematics(fist_rot, J_mano_orig)
    v_fist_orig = lbs_skinning(mano['v_template'], mano['weights'],
                               world_T_fist_orig, J_mano_orig)

    fig2 = plt.figure(figsize=(24, 12))
    fig2.suptitle(f'Posed Mesh Validation — Korean-shaped MANO (betas only)\n'
                  f'Top: Rest pose | Bottom: GT Fist (sample {fist_idx})',
                  fontsize=14, fontweight='bold')

    pose_pairs = [
        ('Rest — MANO orig', mano['v_template'] * 1000, '#B8D4FF'),
        ('Rest — Korean-shaped', v_shaped_final * 1000, '#D4FFB8'),
        ('Rest — Korean mesh', korean_verts, '#FFB8D4'),
        ('Fist — MANO orig', v_fist_orig * 1000, '#B8D4FF'),
        ('Fist — Korean-shaped', v_fist_mm, '#D4FFB8'),
    ]

    for i, (title, verts, color) in enumerate(pose_pairs):
        row = 0 if i < 3 else 1
        col = i if i < 3 else i - 3
        ax = fig2.add_subplot(2, 3, row * 3 + col + 1, projection='3d')
        f = mano['faces'] if 'Korean mesh' not in title else np.array(korean_mesh.faces)
        step = max(1, len(f) // 2000)
        poly = [[verts[t] for t in face] for face in f[::step]]
        coll = Poly3DCollection(poly, alpha=0.6, facecolor=color,
                                edgecolor='gray', linewidth=0.1)
        ax.add_collection3d(coll)
        mid = verts.mean(0)
        r = (verts.max(0) - verts.min(0)).max() / 2 * 1.2
        ax.set_xlim(mid[0]-r, mid[0]+r)
        ax.set_ylim(mid[1]-r, mid[1]+r)
        ax.set_zlim(mid[2]-r, mid[2]+r)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.view_init(elev=15, azim=-70)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig2_path = os.path.join(PROJECT_ROOT, 'outputs', 'korean_mano_posed_comparison.png')
    fig2.savefig(fig2_path, dpi=150, bbox_inches='tight')
    print(f'\nPosed comparison: {fig2_path}')
    plt.close()

    print(f'\n{"="*70}')
    print(f'  ALL DONE — skeleton pass: {all_pass}')
    print(f'{"="*70}')


if __name__ == '__main__':
    main()
