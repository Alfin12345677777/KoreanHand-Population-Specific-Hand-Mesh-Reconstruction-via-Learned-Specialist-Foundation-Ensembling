"""
demo_pipeline.py
================
Zero-shot test: Pose Lifter → IK Solver → DiffLBS → Korean mesh.

This is the FULL PIPELINE test — no hardcoded poses, no PoseEncoder.
  2D landmarks (FreiHAND) → Lifter (3D joints) → IK (axis-angle) → DiffLBS (mesh)

Supports both Martinez and SemGCN lifters.

Usage:
  my_venv/bin/python scripts/demo_pipeline.py --lifter semgcn --checkpoint models/semgcn_gcn_v3.pth
  my_venv/bin/python scripts/demo_pipeline.py --lifter martinez --checkpoint models/martinez_experiment.pth
  my_venv/bin/python scripts/demo_pipeline.py --samples 0 100 500 1000 5000
"""

import os, sys, argparse, pickle
import numpy as np
import torch
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

sys.path.insert(0, os.path.dirname(__file__))

# --- Import lifters ---
from train_martinez_experiment import MartinezLifter
from train_semgcn_lifter import SemGCNLifter

# --- Import IK solver ---
from ik_solver import solve_ik_torch, solve_ik_numpy, MANO16_TO_MP21

# --- Import learned IK residual ---
from train_learned_ik import LearnedIKResidual

# --- Import unified model ---
from train_unified_model import (
    UnifiedHandModel, setup_lbs_data,
    NUM_VERTS, SHAPE_DIM, SCALE,
    KOREAN_SKELETON_JSON, _JOINT_NAMES_16,
    apply_bone_limits,
)

PROJECT_ROOT = '/home/user/Documents/Handpose_project'
MARTINEZ_CKPT = os.path.join(PROJECT_ROOT, 'models', 'martinez_lifter.pth')
SEMGCN_CKPT   = os.path.join(PROJECT_ROOT, 'models', 'semgcn_gcn_v3.pth')
UNIFIED_CKPT  = os.path.join(PROJECT_ROOT, 'models', 'unified_hand_model_merged.pth')
LEARNED_IK_CKPT = os.path.join(PROJECT_ROOT, 'models', 'learned_ik.pth')
MANO_PKL      = os.path.join(PROJECT_ROOT, 'models', 'MANO_RIGHT.pkl')
LANDMARKS     = os.path.join(PROJECT_ROOT, 'data', 'landmarks_2d.npy')
JOINTS_3D_JSON = os.path.join(PROJECT_ROOT, 'data', 'training_xyz.json')
TEMPLATE_OBJ  = os.path.join(PROJECT_ROOT, 'meshes', 'AVERAGE_KOREAN_HAND_CENTERED.obj')
OUTPUTS_DIR   = os.path.join(PROJECT_ROOT, 'outputs', 'pipeline')


def load_lifter(lifter_type, checkpoint, device):
    """Load trained lifter (Martinez or SemGCN)."""
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    epoch = ckpt.get('epoch', '?')
    mpjpe = ckpt.get('mpjpe', float('nan'))

    if lifter_type == 'semgcn':
        gcn_hidden = ckpt.get('gcn_hidden', 256)
        model = SemGCNLifter(gcn_hidden=gcn_hidden)
        print(f'[pipeline] SemGCN: epoch={epoch}, MPJPE={mpjpe:.2f}mm, hidden={gcn_hidden}')
    else:
        hidden = ckpt.get('hidden', 1024)
        n_blocks = ckpt.get('n_blocks', 2)
        model = MartinezLifter(hidden=hidden, n_blocks=n_blocks)
        print(f'[pipeline] Martinez: epoch={epoch}, MPJPE={mpjpe:.2f}mm')

    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()
    return model


def load_unified(device):
    """Load unified hand model (DiffLBS + corrections)."""
    import json
    J_np, weights_np, parents, R_align_np = setup_lbs_data()

    tmesh = trimesh.load(TEMPLATE_OBJ, process=False)
    template_verts = np.array(tmesh.vertices, dtype=np.float32)

    with open(KOREAN_SKELETON_JSON) as f:
        skel = json.load(f)
    joint_vert_indices_16 = np.array(
        [skel[n]['vertex_index'] for n in _JOINT_NAMES_16], dtype=np.int64
    )
    distal_joints = {
        'thumb':  np.array(skel['thumb3']['position_mm'],  dtype=np.float32),
        'index':  np.array(skel['index3']['position_mm'],  dtype=np.float32),
        'middle': np.array(skel['middle3']['position_mm'], dtype=np.float32),
        'ring':   np.array(skel['ring3']['position_mm'],   dtype=np.float32),
        'pinky':  np.array(skel['pinky3']['position_mm'],  dtype=np.float32),
    }
    tip_indices, used = [], set()
    for finger in ['thumb', 'index', 'middle', 'ring', 'pinky']:
        j3 = distal_joints[finger]
        dists = np.linalg.norm(template_verts - j3, axis=1)
        cands = [v for v in np.argsort(dists)[:50] if v not in used]
        tip_v = int(cands[np.argmax(template_verts[cands, 1])])
        used.add(tip_v)
        tip_indices.append(tip_v)
    joint_vert_indices = np.concatenate(
        [joint_vert_indices_16, np.array(tip_indices, dtype=np.int64)]
    )

    finger_masks_path = os.path.join(PROJECT_ROOT, 'data', 'finger_masks.npz')
    finger_masks = None
    if os.path.exists(finger_masks_path):
        npz = np.load(finger_masks_path)
        finger_masks = {k: npz[k] for k in npz.files}

    model = UnifiedHandModel(
        template_verts=template_verts,
        weights_kmano=weights_np,
        J=J_np,
        parents=parents,
        latent_dim=SHAPE_DIM,
        scale=SCALE,
        joint_vert_indices=joint_vert_indices,
        finger_masks=finger_masks,
        mesh_faces=np.array(tmesh.faces, dtype=np.int64),
    ).to(device)

    ckpt = torch.load(UNIFIED_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'], strict=False)
    model.eval()
    epoch = ckpt.get('epoch', '?')
    print(f'[pipeline] Unified: epoch={epoch}')
    return model, np.array(tmesh.faces, dtype=np.int64)


def load_mano_rest_joints():
    """
    Load MANO rest-pose joint positions (16 joints, MANO kintree order).
    Returns wrist-relative positions. Scale doesn't matter (IK uses directions only).
    """
    with open(MANO_PKL, 'rb') as f:
        mano = pickle.load(f, encoding='latin1')
    Jr = np.array(mano['J_regressor'].todense(), dtype=np.float64)
    vt = np.array(mano['v_template'], dtype=np.float64)
    J = (Jr @ vt).astype(np.float32)  # (16, 3) in MANO units
    J = J - J[0:1]  # wrist-relative
    return J


# ── MANO kintree ──
MANO_PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]


def _normalize(v, eps=1e-8):
    return v / np.linalg.norm(v).clip(min=eps)


def _R_from_vecs(v_from, v_to):
    """Rotation matrix aligning v_from → v_to (numpy, single vectors)."""
    a = _normalize(v_from)
    b = _normalize(v_to)
    cos_a = np.clip(np.dot(a, b), -1, 1)
    angle = np.arccos(cos_a)
    if abs(angle) < 1e-6:
        return np.eye(3, dtype=np.float32)
    if abs(angle - np.pi) < 1e-4:
        perp = np.array([1, 0, 0], dtype=np.float32)
        if abs(np.dot(a, perp)) > 0.9:
            perp = np.array([0, 1, 0], dtype=np.float32)
        axis = np.cross(a, perp)
    else:
        axis = np.cross(a, b)
    axis = _normalize(axis)
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]], dtype=np.float32)
    return np.eye(3, dtype=np.float32) + np.sin(angle)*K + (1-np.cos(angle))*(K@K)


def _R_to_aa(R):
    """Rotation matrix → axis-angle (numpy)."""
    trace = R[0,0] + R[1,1] + R[2,2]
    cos_a = np.clip((trace - 1) / 2, -1, 1)
    angle = np.arccos(cos_a)
    if abs(angle) < 1e-6:
        return np.zeros(3, dtype=np.float32)
    skew = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])
    axis = skew / (2 * np.sin(angle))
    return (_normalize(axis) * angle).astype(np.float32)


def _build_palm_frame(wrist, idx_mcp, mid_mcp, pnk_mcp):
    """
    Build orthonormal frame from palm landmarks.
    x: across palm (pinky→index direction)
    y: up the fingers (wrist→middle direction)
    z: palm normal
    """
    x = _normalize(pnk_mcp - idx_mcp)
    y_raw = _normalize(mid_mcp - wrist)
    z = _normalize(np.cross(x, y_raw))
    y = _normalize(np.cross(z, x))
    return np.stack([x, y, z], axis=-1).astype(np.float32)  # (3, 3) columns = axes


def _procrustes_rotation(src, tgt):
    """
    Optimal rotation (Kabsch/Procrustes) mapping src directions → tgt directions.
    src, tgt: (N, 3) — sets of unit direction vectors.
    Returns R: (3, 3) such that R @ src[i] ≈ tgt[i] for all i.
    """
    H = src.T @ tgt  # (3, 3)
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, 1.0, d])  # correct reflection
    R = (Vt.T @ S @ U.T).astype(np.float32)
    return R


def solve_ik_mano(j3d_mp, mano_rest):
    """
    FK-consistent IK: compute global_R[j] from bones j→children (not parent→j).

    In MANO FK, the bone direction from j to child c is:
        bone_dir = global_R[j] @ offset[c]
    So global_R[j] must be computed from bones OUTGOING from j.

    For root (5 MCP children): use Procrustes (SVD) on all 5 bone directions.
    For non-leaf joints (1 child): Rodrigues rotation rest→pred.
    For leaf joints (DIP, no children): inherit parent rotation (identity local).

    Args:
        j3d_mp    : (21, 3) predicted joints, MediaPipe order, mm, wrist-relative
        mano_rest : (16, 3) MANO rest joints, MANO kintree order, wrist-relative

    Returns:
        axis_angle: (48,) MANO-convention axis-angle
    """
    # Select 16 MANO joints from 21 MediaPipe
    j_mano = j3d_mp[MANO16_TO_MP21]  # (16, 3) predicted, MANO order

    # Build children map
    children = {j: [] for j in range(16)}
    for j in range(1, 16):
        children[MANO_PARENTS[j]].append(j)

    global_R = [np.eye(3, dtype=np.float32)] * 16
    local_aa = np.zeros((16, 3), dtype=np.float32)

    # --- Root (joint 0): Procrustes on 5 MCP bone directions ---
    root_children = children[0]  # [1, 4, 7, 10, 13]
    src_dirs = []  # rest bone directions
    tgt_dirs = []  # predicted bone directions
    for c in root_children:
        src_dirs.append(_normalize(mano_rest[c] - mano_rest[0]))
        tgt_dirs.append(_normalize(j_mano[c] - j_mano[0]))
    src_dirs = np.stack(src_dirs)  # (5, 3)
    tgt_dirs = np.stack(tgt_dirs)  # (5, 3)
    R_root = _procrustes_rotation(src_dirs, tgt_dirs)
    global_R[0] = R_root
    local_aa[0] = _R_to_aa(R_root)

    # --- Non-root joints ---
    # Process in kinematic tree order (parents before children)
    for j in range(1, 16):
        p = MANO_PARENTS[j]
        kids = children[j]

        if len(kids) == 0:
            # Leaf joint (DIP): no outgoing bones → identity local rotation
            global_R[j] = global_R[p].copy()
            local_aa[j] = np.zeros(3, dtype=np.float32)
        else:
            # Non-leaf: compute global_R[j] from bone j→child
            # For single child: Rodrigues rotation
            # global_R[j] @ rest_dir(j→c) = pred_dir(j→c)
            if len(kids) == 1:
                c = kids[0]
                rest_dir = _normalize(mano_rest[c] - mano_rest[j])
                pred_dir = _normalize(j_mano[c] - j_mano[j])
                # global_R[j] maps rest_dir → pred_dir
                global_R[j] = _R_from_vecs(rest_dir, pred_dir)
            else:
                # Multiple children: Procrustes
                s = np.stack([_normalize(mano_rest[c] - mano_rest[j]) for c in kids])
                t = np.stack([_normalize(j_mano[c] - j_mano[j]) for c in kids])
                global_R[j] = _procrustes_rotation(s, t)

            # Local rotation = parent_global.T @ child_global
            R_local = global_R[p].T @ global_R[j]
            local_aa[j] = _R_to_aa(R_local)

    return local_aa.reshape(48).astype(np.float32)


def load_learned_ik(device):
    """Load trained learned IK residual network."""
    ckpt = torch.load(LEARNED_IK_CKPT, map_location=device, weights_only=False)
    hidden = ckpt.get('hidden', 512)
    n_blocks = ckpt.get('n_blocks', 2)
    # Detect input dim from checkpoint weights
    in_dim = ckpt['model_state_dict']['input_proj.0.weight'].shape[1]
    model = LearnedIKResidual(in_dim=in_dim, hidden=hidden, n_blocks=n_blocks)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()
    angle_err = ckpt.get('angle_err_deg', float('nan'))
    epoch = ckpt.get('epoch', '?')
    print(f'[pipeline] Learned IK: epoch={epoch}, angle_err={angle_err:.1f}°, in_dim={in_dim}')
    return model, in_dim


def run_pipeline(lifter, unified, landmarks_2d, device,
                 mano_rest_joints=None, learned_ik=None, learned_ik_in_dim=63,
                 wrist_rel=True):
    """
    Full pipeline: 2D → Lifter → geometric IK → learned residual → DiffLBS → mesh.

    Returns:
        verts: (V, 3) mesh vertices in mm
        joints: (16, 3) joint positions in mm
        j3d_pred: (21, 3) predicted 3D joints in mm
        axis_angle: (48,) hybrid IK output
    """
    with torch.no_grad():
        # Preprocess landmarks (match training normalization)
        lm_in = landmarks_2d.copy().reshape(21, 2)
        if wrist_rel:
            lm_in = lm_in - lm_in[0:1]
        lm = torch.tensor(lm_in.reshape(42), dtype=torch.float32, device=device).unsqueeze(0)
        j3d_pred = lifter(lm)                             # (1, 63)
        j3d_pred = j3d_pred.reshape(1, 21, 3)            # (1, 21, 3)

        # Step 2a: Geometric IK → coarse axis-angle
        j3d_np = j3d_pred.squeeze(0).cpu().numpy()
        aa_geom = solve_ik_mano(j3d_np, mano_rest_joints)
        aa_geom_t = torch.tensor(aa_geom, dtype=torch.float32, device=device).unsqueeze(0)

        # Step 2b: Learned residual → correction
        j3d_flat = j3d_pred.reshape(1, 63)
        if learned_ik_in_dim == 105:
            # Model expects joints(63) + geometric_ik(42) concatenated
            ik_input = torch.cat([j3d_flat, aa_geom_t[:, :42]], dim=1)  # (1, 105)
        else:
            ik_input = j3d_flat
        residual = learned_ik(ik_input)                   # (1, 48)
        axis_angle = aa_geom_t + residual                 # hybrid IK output

        # Step 3: axis-angle → mesh (DiffLBS)
        pred_pose = apply_bone_limits(axis_angle)

        z = torch.zeros(1, SHAPE_DIM, device=device)
        rest_mm = unified.decode_shape(z)                 # (1, V, 3)

        # Apply corrections
        pose_corr, shape_corr = unified.correction_net(pred_pose, z)
        finger_corr = (unified.finger_corrective(pred_pose)
                       if unified.finger_corrective is not None
                       else torch.zeros_like(pose_corr))
        pbs_corr = (unified.pose_blend_shapes(pred_pose)
                    if hasattr(unified, 'pose_blend_shapes')
                    else torch.zeros_like(pose_corr))
        total_corr = torch.clamp(pose_corr + shape_corr + finger_corr + pbs_corr,
                                 -0.05, 0.05) * SCALE
        rest_corr = rest_mm + total_corr

        # Pose the mesh
        posed_mm, joints_mm = unified.pose_mesh(rest_corr, pred_pose, smooth=False)

    return (posed_mm.squeeze(0).cpu().numpy(),
            joints_mm.squeeze(0).cpu().numpy(),
            j3d_pred.squeeze(0).cpu().numpy(),
            axis_angle.squeeze(0).cpu().numpy())


def render_mesh(ax, verts, faces, title, color='#4499cc', elev=20, azim=-70):
    """Render mesh on a 3D axis."""
    ax.set_facecolor('#111111')
    ax.set_title(title, color='white', fontsize=9, pad=4)

    # Korean hand: fingers +Y, palm -Z, thumb +X → swap Y↔Z for matplotlib
    def swap(v):
        return np.stack([v[:, 0], v[:, 2], v[:, 1]], axis=-1)

    dv = swap(verts)
    df = dv[faces]
    poly = Poly3DCollection(df, alpha=0.85, linewidth=0)
    poly.set_facecolor(color)
    poly.set_edgecolor('none')
    ax.add_collection3d(poly)

    c = dv.mean(0)
    r = dv.ptp(0).max() * 0.62
    ax.set_xlim(c[0]-r, c[0]+r)
    ax.set_ylim(c[1]-r, c[1]+r)
    ax.set_zlim(c[2]-r, c[2]+r)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, nargs='+', default=[0, 100, 500, 1000, 5000],
                        help='FreiHAND sample indices')
    parser.add_argument('--lifter', type=str, default='semgcn', choices=['martinez', 'semgcn'],
                        help='Lifter architecture')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Lifter checkpoint path (auto-selects if omitted)')
    parser.add_argument('--keep-orient', action='store_true', default=False,
                        help='Keep global orientation from IK')
    args = parser.parse_args()

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[pipeline] device={device}')

    # Auto-select checkpoint if not provided
    if args.checkpoint is None:
        args.checkpoint = SEMGCN_CKPT if args.lifter == 'semgcn' else MARTINEZ_CKPT

    # Load models
    lifter_model = load_lifter(args.lifter, args.checkpoint, device)
    unified, faces = load_unified(device)
    learned_ik, learned_ik_in_dim = load_learned_ik(device)
    wrist_rel = True  # both lifters trained with wrist_rel=True

    # Load MANO rest-pose joints for geometric IK
    mano_rest = load_mano_rest_joints()
    print(f'[pipeline] MANO rest joints loaded: {mano_rest.shape}')

    # Load FreiHAND data
    landmarks_all = np.load(LANDMARKS)
    print(f'[pipeline] Landmarks: {landmarks_all.shape}')

    # Load GT 3D joints for comparison
    import json
    with open(JOINTS_3D_JSON) as f:
        xyz_all = np.array(json.load(f), dtype=np.float32) * 1000.0  # m → mm

    indices = args.samples
    n = len(indices)

    # Set up figure: 3 rows × n columns
    # Row 1: front view, Row 2: side view, Row 3: skeleton overlay
    fig = plt.figure(figsize=(4 * n, 12))
    fig.patch.set_facecolor('#111111')

    colors = ['#4499cc', '#55cc55', '#ee5555', '#ffaa44', '#9467bd',
              '#e377c2', '#7f7f7f', '#bcbd22']

    print(f'\n{"="*60}')
    print(f'  ZERO-SHOT PIPELINE TEST')
    print(f'  Martinez ({os.path.basename(args.checkpoint)}) → IK → DiffLBS')
    print(f'{"="*60}\n')

    for col, idx in enumerate(indices):
        lm = landmarks_all[idx]

        # Run full pipeline
        verts, joints, j3d_pred, aa = run_pipeline(lifter_model, unified, lm, device,
                                                    mano_rest_joints=mano_rest,
                                                    learned_ik=learned_ik,
                                                    learned_ik_in_dim=learned_ik_in_dim,
                                                    wrist_rel=wrist_rel)

        # Zero global orient for canonical view (unless --keep-orient)
        if not args.keep_orient:
            aa[:3] = 0.0  # zero out root orientation
            aa_zeroed = aa
            with torch.no_grad():
                pred_pose = apply_bone_limits(
                    torch.tensor(aa_zeroed, dtype=torch.float32, device=device).unsqueeze(0))
                z = torch.zeros(1, SHAPE_DIM, device=device)
                rest_mm = unified.decode_shape(z)
                pose_corr, shape_corr = unified.correction_net(pred_pose, z)
                finger_corr = (unified.finger_corrective(pred_pose)
                               if unified.finger_corrective is not None
                               else torch.zeros_like(pose_corr))
                pbs_corr = (unified.pose_blend_shapes(pred_pose)
                            if hasattr(unified, 'pose_blend_shapes')
                            else torch.zeros_like(pose_corr))
                total_corr = torch.clamp(
                    pose_corr + shape_corr + finger_corr + pbs_corr,
                    -0.05, 0.05) * SCALE
                rest_corr = rest_mm + total_corr
                posed_mm, joints_mm = unified.pose_mesh(rest_corr, pred_pose, smooth=False)
            verts = posed_mm.squeeze(0).cpu().numpy()
            joints = joints_mm.squeeze(0).cpu().numpy()

        # Mesh metrics
        hand_h = verts[:, 1].ptp()
        palm_w = verts[:, 0].ptp()

        # GT comparison
        gt_j3d = xyz_all[idx] - xyz_all[idx, 0:1]  # wrist-relative
        mpjpe = np.linalg.norm(j3d_pred - gt_j3d, axis=-1).mean()

        # Axis-angle stats
        aa_angles = np.linalg.norm(aa.reshape(16, 3), axis=-1) * 180 / np.pi
        max_angle_joint = ['Wrist','IdxMCP','IdxPIP','IdxDIP',
                           'MidMCP','MidPIP','MidDIP',
                           'PnkMCP','PnkPIP','PnkDIP',
                           'RngMCP','RngPIP','RngDIP',
                           'ThCMC','ThMCP','ThIP'][aa_angles.argmax()]

        print(f'  Sample {idx}:')
        print(f'    MPJPE = {mpjpe:.1f}mm')
        print(f'    hand_h = {hand_h:.1f}mm, palm_w = {palm_w:.1f}mm')
        print(f'    max rotation = {aa_angles.max():.1f}° ({max_angle_joint})')
        print(f'    axis-angle range = [{aa.min():.3f}, {aa.max():.3f}]')
        print()

        # Export OBJ
        obj_path = os.path.join(OUTPUTS_DIR, f'pipeline_{idx}.obj')
        trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(obj_path)

        # Render front view
        ax_front = fig.add_subplot(3, n, col + 1, projection='3d')
        render_mesh(ax_front, verts, faces,
                    f'Sample {idx}\nFront (h={hand_h:.0f}mm)',
                    color=colors[col % len(colors)], elev=20, azim=-70)

        # Render side view
        ax_side = fig.add_subplot(3, n, n + col + 1, projection='3d')
        render_mesh(ax_side, verts, faces,
                    f'Side\nMPJPE={mpjpe:.1f}mm',
                    color=colors[col % len(colors)], elev=10, azim=0)

        # Skeleton overlay (pred vs GT)
        ax_skel = fig.add_subplot(3, n, 2*n + col + 1)
        ax_skel.set_facecolor('#111111')
        ax_skel.set_title(f'Skeleton\n(pred vs GT)', color='white', fontsize=8)

        # Plot GT skeleton (faded)
        finger_colors = ['#e74c3c', '#e67e22', '#2ecc71', '#3498db', '#9b59b6']
        finger_bones = [
            [(0,1),(1,2),(2,3),(3,4)],       # thumb
            [(0,5),(5,6),(6,7),(7,8)],        # index
            [(0,9),(9,10),(10,11),(11,12)],   # middle
            [(0,13),(13,14),(14,15),(15,16)], # ring
            [(0,17),(17,18),(18,19),(19,20)], # pinky
        ]
        for fi, bones in enumerate(finger_bones):
            c = finger_colors[fi]
            for (a, b) in bones:
                ax_skel.plot([gt_j3d[a,0], gt_j3d[b,0]],
                           [gt_j3d[a,1], gt_j3d[b,1]],
                           color=c, alpha=0.3, linewidth=2)
                ax_skel.plot([j3d_pred[a,0], j3d_pred[b,0]],
                           [j3d_pred[a,1], j3d_pred[b,1]],
                           color=c, alpha=1.0, linewidth=1.5)
        ax_skel.scatter(gt_j3d[:,0], gt_j3d[:,1], c='white', s=15, alpha=0.3, zorder=5)
        ax_skel.scatter(j3d_pred[:,0], j3d_pred[:,1], c='white', s=10, alpha=1.0,
                       marker='s', zorder=5)
        ax_skel.set_aspect('equal')
        ax_skel.tick_params(colors='gray', labelsize=6)
        ax_skel.set_xlabel('X (mm)', color='gray', fontsize=7)
        ax_skel.set_ylabel('Y (mm)', color='gray', fontsize=7)

    fig.suptitle(f'Zero-Shot Pipeline: {args.lifter.upper()} → IK → DiffLBS → Korean Mesh\n'
                 f'Checkpoint: {os.path.basename(args.checkpoint)}',
                 color='white', fontsize=13, y=1.01)
    plt.tight_layout()
    out_png = os.path.join(OUTPUTS_DIR, 'pipeline_zero_shot.png')
    plt.savefig(out_png, dpi=150, bbox_inches='tight', facecolor='#111111')
    plt.close()
    print(f'[pipeline] Saved figure → {out_png}')
    print(f'[pipeline] Saved OBJs  → {OUTPUTS_DIR}/pipeline_*.obj')


if __name__ == '__main__':
    main()
