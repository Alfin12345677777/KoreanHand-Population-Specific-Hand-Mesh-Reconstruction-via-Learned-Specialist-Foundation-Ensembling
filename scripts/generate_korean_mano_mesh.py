#!/usr/bin/env python3
"""
generate_korean_mano_mesh.py
============================
Primary mesh generation script for paper/demo outputs.

Uses the constrained Korean-shaped MANO template (korean_mano_template.npz)
with deterministic MANO FK/LBS. The model predicts 16 MANO rotations;
mesh is generated post-hoc, not trained directly.

Pipeline:
  2D landmarks + RGB -> HybridRGBGCN -> 16 rotation matrices (3x3)
  -> FK (korean_mano_template rest joints) -> LBS (korean_mano_template weights)
  -> optional Loop subdivision -> optional Procrustes alignment -> OBJ

Modes:
  canonical: mesh in MANO canonical space (meters). Pure FK quality check.
  aligned:   Procrustes-align to GT/predicted skeleton. For paper overlays.
  export:    millimeters, wrist-centered. For Blender/external tools.

Usage:
  python scripts/generate_korean_mano_mesh.py --checkpoint best_rot --mode aligned
  python scripts/generate_korean_mano_mesh.py --samples 0,100,500,1000 --subdivide-iters 1
  python scripts/generate_korean_mano_mesh.py --n-random 20 --mode export
"""
import os, sys, json, argparse
import numpy as np
import torch
import trimesh

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))

from train_hybrid_rgb_gcn import HybridRGBGCN, MANO16_FROM_MP21
from train_semgcn_dualhead import axis_angle_to_matrix

MODELS_DIR  = os.path.join(PROJECT_ROOT, 'models')
DATA_DIR    = os.path.join(PROJECT_ROOT, 'data')
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, 'outputs')

# MANO kinematic tree (16 joints)
PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]

JOINT_NAMES = [
    'wrist', 'I_MCP', 'I_PIP', 'I_DIP',
    'M_MCP', 'M_PIP', 'M_DIP',
    'P_MCP', 'P_PIP', 'P_DIP',
    'R_MCP', 'R_PIP', 'R_DIP',
    'T_CMC', 'T_MCP', 'T_IP',
]


# ---------------------------------------------------------------------------
# Korean-shaped MANO template
# ---------------------------------------------------------------------------

def load_korean_mano_template(npz_path=None):
    """Load the constrained Korean-shaped MANO template."""
    if npz_path is None:
        npz_path = os.path.join(MODELS_DIR, 'korean_mano_template.npz')
    d = np.load(npz_path, allow_pickle=True)
    return {
        'v_template': np.array(d['v_template'], dtype=np.float64),   # (778, 3) meters
        'faces':      np.array(d['faces'], dtype=np.int32),           # (1538, 3)
        'weights':    np.array(d['weights'], dtype=np.float64),       # (778, 16)
        'J':          np.array(d['J'], dtype=np.float64),             # (16, 3) meters
        'betas':      np.array(d['betas'], dtype=np.float64),         # (10,)
    }


# ---------------------------------------------------------------------------
# FK / LBS (same proven implementation as generate_mano_mesh.py)
# ---------------------------------------------------------------------------

def forward_kinematics(local_rotations, rest_joints):
    """
    FK: local rotation matrices -> world transforms + posed joints.
    Args:
        local_rotations: (16, 3, 3)
        rest_joints: (16, 3)
    Returns:
        world_transforms: (16, 4, 4)
        posed_joints: (16, 3)
    """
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
    """
    Linear Blend Skinning.
    Args:
        template_verts: (V, 3)
        blend_weights: (V, 16)
        world_transforms: (16, 4, 4)
        rest_joints: (16, 3)
    Returns:
        posed_verts: (V, 3)
    """
    n_joints = 16

    # Build rest-pose chain (identity rotations)
    rest_chain = np.zeros((n_joints, 4, 4))
    for j in range(n_joints):
        if PARENTS[j] == -1:
            rest_chain[j] = np.eye(4)
            rest_chain[j][:3, 3] = rest_joints[j]
        else:
            rel = np.eye(4)
            rel[:3, 3] = rest_joints[j] - rest_joints[PARENTS[j]]
            rest_chain[j] = rest_chain[PARENTS[j]] @ rel

    # Skinning transforms: T_skin = T_world @ T_rest^-1
    skin_T = np.zeros((n_joints, 4, 4))
    for j in range(n_joints):
        skin_T[j] = world_transforms[j] @ np.linalg.inv(rest_chain[j])

    # Apply blended transform
    verts_h = np.hstack([template_verts, np.ones((len(template_verts), 1))])
    posed_verts = np.zeros_like(template_verts)
    for j in range(n_joints):
        w = blend_weights[:, j:j+1]
        posed_verts += w * (skin_T[j] @ verts_h.T).T[:, :3]

    return posed_verts


def pose_mesh(template, rotations_3x3):
    """
    Apply rotations to Korean-shaped MANO template.
    Returns posed verts and joints in meters.
    """
    world_T, posed_j = forward_kinematics(rotations_3x3, template['J'])
    posed_v = lbs_skinning(template['v_template'], template['weights'],
                           world_T, template['J'])
    return posed_v, posed_j


def procrustes_align(source, target):
    """Similarity transform (scale + rotation + translation) from source -> target."""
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
    s = (S[0]*sign_mat[0,0] + S[1]*sign_mat[1,1] + S[2]*sign_mat[2,2]) / var_s
    t = mu_t - s * (R @ mu_s)
    return s, R, t


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------

def run_validation_tests(template):
    """Run FK/LBS validation. Returns True if all pass."""
    all_pass = True

    # 1. Identity pose
    identity_rot = np.array([np.eye(3)] * 16)
    v_posed, _ = pose_mesh(template, identity_rot)
    id_err = np.abs(v_posed - template['v_template']).max()
    status = 'PASS' if id_err < 1e-10 else 'FAIL'
    if status == 'FAIL': all_pass = False
    print(f'  [1] Identity LBS: max error = {id_err:.2e} m ({status})')

    # 2. Blend weight sanity
    w_sums = template['weights'].sum(axis=1)
    w_err = np.abs(w_sums - 1.0).max()
    status = 'PASS' if w_err < 1e-6 else 'FAIL'
    if status == 'FAIL': all_pass = False
    print(f'  [2] Blend weights sum: max deviation = {w_err:.2e} ({status})')

    # 3. Single-joint bend (I_PIP = joint 2, 90 deg around X)
    bend_rot = np.array([np.eye(3)] * 16)
    angle = np.pi / 2
    bend_rot[2] = np.array([[1, 0, 0],
                             [0, np.cos(angle), -np.sin(angle)],
                             [0, np.sin(angle),  np.cos(angle)]])
    v_bent, j_bent = pose_mesh(template, bend_rot)
    wrist_drift = np.linalg.norm(j_bent[0] - template['J'][0]) * 1000
    dip_disp = np.linalg.norm(j_bent[3] - template['J'][3]) * 1000
    v_range = (v_bent.max(0) - v_bent.min(0)) / (template['v_template'].max(0) - template['v_template'].min(0) + 1e-12)
    expansion = v_range.mean()
    bend_pass = wrist_drift < 0.01 and dip_disp > 0.5 and 0.5 < expansion < 2.0
    status = 'PASS' if bend_pass else 'FAIL'
    if not bend_pass: all_pass = False
    print(f'  [3] Single-joint bend: wrist_drift={wrist_drift:.4f}mm, '
          f'dip_move={dip_disp:.2f}mm, expansion={expansion:.3f} ({status})')

    # 4. GT fist test (use a known pose if available)
    try:
        gt_pose = np.load(os.path.join(DATA_DIR, 'pose_params.npy')).astype(np.float32)
        fist_idx = 20425
        if fist_idx < len(gt_pose):
            fist_aa = torch.from_numpy(gt_pose[fist_idx].reshape(16, 3))
            fist_rot = axis_angle_to_matrix(fist_aa).numpy()
            v_fist, _ = pose_mesh(template, fist_rot)
            fist_range = (v_fist.max(0) - v_fist.min(0)) * 1000
            rest_range = (template['v_template'].max(0) - template['v_template'].min(0)) * 1000
            fist_expansion = (fist_range / (rest_range + 1e-6)).mean()
            fist_pass = 0.3 < fist_expansion < 2.0
            status = 'PASS' if fist_pass else 'FAIL'
            if not fist_pass: all_pass = False
            print(f'  [4] GT fist (#{fist_idx}): range={fist_range}, '
                  f'expansion={fist_expansion:.3f} ({status})')
        else:
            print(f'  [4] GT fist: skipped (sample {fist_idx} not available)')
    except FileNotFoundError:
        print(f'  [4] GT fist: skipped (pose_params.npy not found)')

    return all_pass


# ---------------------------------------------------------------------------
# Mesh output
# ---------------------------------------------------------------------------

def create_mesh(template, rotations_3x3, mode='canonical',
                skeleton_21=None, subdivide_iters=0):
    """
    Full pipeline: rotations -> posed mesh -> mode transform -> optional subdivision.

    Args:
        template: dict from load_korean_mano_template()
        rotations_3x3: (16, 3, 3)
        mode: 'canonical' | 'aligned' | 'export'
        skeleton_21: (21, 3) GT/predicted joints in mm (required for 'aligned')
        subdivide_iters: Loop subdivision iterations (0/1/2)
    Returns:
        trimesh.Trimesh, posed_joints (16, 3) in output space
    """
    posed_v, posed_j = pose_mesh(template, rotations_3x3)

    if mode == 'canonical':
        # Meters, MANO canonical space
        out_v = posed_v
        out_j = posed_j
    elif mode == 'export':
        # Millimeters, wrist-centered
        out_v = (posed_v - posed_j[0:1]) * 1000.0
        out_j = (posed_j - posed_j[0:1]) * 1000.0
    elif mode == 'aligned':
        # Procrustes align to GT/predicted skeleton
        if skeleton_21 is None:
            raise ValueError("mode='aligned' requires skeleton_21")
        posed_j_mm = posed_j * 1000.0
        posed_v_mm = posed_v * 1000.0
        target_16 = skeleton_21[MANO16_FROM_MP21]
        s, R, t = procrustes_align(posed_j_mm, target_16)
        out_v = s * (R @ posed_v_mm.T).T + t
        out_j = s * (R @ posed_j_mm.T).T + t
    else:
        raise ValueError(f"Unknown mode: {mode}")

    mesh = trimesh.Trimesh(vertices=out_v, faces=template['faces'], process=False)

    # Post-pose subdivision
    if subdivide_iters > 0:
        mesh = mesh.subdivide_loop(iterations=subdivide_iters)

    return mesh, out_j


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_comparison(gt_meshes, pred_meshes, pose_names, out_path, model_tag=''):
    """Render GT vs Pred mesh comparison grid."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    n_poses = len(pose_names)
    fig = plt.figure(figsize=(6 * n_poses, 12))
    fig.suptitle(f'Korean-Shaped MANO Mesh: GT (top) vs Predicted (bottom)\n{model_tag}',
                 fontsize=14, fontweight='bold')

    for i, name in enumerate(pose_names):
        for row, (mesh, label) in enumerate([(gt_meshes[i], 'GT'),
                                              (pred_meshes[i], 'Pred')]):
            ax = fig.add_subplot(2, n_poses, row * n_poses + i + 1, projection='3d')
            verts = np.array(mesh.vertices)
            faces = np.array(mesh.faces)

            poly = [[verts[t] for t in face] for face in faces[::2]]  # subsample for speed
            color = '#FFD4B8' if label == 'GT' else '#B8D4FF'
            coll = Poly3DCollection(poly, alpha=0.6, facecolor=color,
                                    edgecolor='gray', linewidth=0.05)
            ax.add_collection3d(coll)

            mid = verts.mean(axis=0)
            max_range = (verts.max(0) - verts.min(0)).max() / 2 * 1.2
            ax.set_xlim(mid[0]-max_range, mid[0]+max_range)
            ax.set_ylim(mid[1]-max_range, mid[1]+max_range)
            ax.set_zlim(mid[2]-max_range, mid[2]+max_range)
            ax.set_title(f'{label} - {name}', fontsize=11, fontweight='bold')
            ax.view_init(elev=15, azim=-70)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Comparison: {out_path}')


# ---------------------------------------------------------------------------
# Pose selection helpers
# ---------------------------------------------------------------------------

def select_diverse_poses(j3d, n=8):
    """Select diverse poses: fist, open, pinch, mid-curl, plus random."""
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

    selected = {
        'fist':   sc[-1],
        'open':   sc[0],
        'pinch':  np.argsort(thumb_idx_dist)[0],
        'curl':   sc[3 * len(curls) // 4],
    }

    # Add random samples to fill up to n
    rng = np.random.RandomState(42)
    used = set(selected.values())
    while len(selected) < n:
        idx = rng.randint(0, len(j3d))
        if idx not in used:
            selected[f'sample_{idx}'] = idx
            used.add(idx)

    return selected


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Generate Korean-shaped MANO meshes')
    parser.add_argument('--checkpoint', type=str, default='',
                        help='Model checkpoint path (default: auto-detect best)')
    parser.add_argument('--mode', type=str, default='export',
                        choices=['canonical', 'aligned', 'export'],
                        help='Output mode')
    parser.add_argument('--subdivide-iters', type=int, default=0,
                        help='Loop subdivision iterations after posing (0/1/2)')
    parser.add_argument('--samples', type=str, default='',
                        help='Comma-separated sample indices (e.g. 0,100,500)')
    parser.add_argument('--n-random', type=int, default=0,
                        help='Number of random diverse samples (default: 8 selected)')
    parser.add_argument('--out-dir', type=str, default='',
                        help='Output directory (default: outputs/korean_mano_meshes)')
    parser.add_argument('--skip-validation', action='store_true',
                        help='Skip FK/LBS validation tests')
    parser.add_argument('--no-render', action='store_true',
                        help='Skip comparison figure rendering')
    parser.add_argument('--gt-only', action='store_true',
                        help='Only generate GT meshes (no model prediction)')
    parser.add_argument('--strip-wrist', action='store_true',
                        help='Set wrist (joint 0) rotation to identity. '
                             'FreiHAND wrist rotation is global camera orientation, '
                             'not intrinsic hand pose — stripping it shows finger '
                             'articulation only.')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── Load Korean-shaped MANO template ─────────────────────────────
    template = load_korean_mano_template()
    print(f'Korean-shaped MANO: {len(template["v_template"])} verts, '
          f'betas max={np.abs(template["betas"]).max():.2f}')

    # ── Validation tests ─────────────────────────────────────────────
    if not args.skip_validation:
        print('\nValidation tests:')
        all_pass = run_validation_tests(template)
        if not all_pass:
            print('\nWARNING: Some validation tests FAILED. Meshes may be incorrect.')
        else:
            print('  All validation tests passed.\n')

    # ── Load FreiHAND data ───────────────────────────────────────────
    lm = np.load(os.path.join(DATA_DIR, 'landmarks_2d.npy')).astype(np.float32)
    with open(os.path.join(DATA_DIR, 'training_xyz.json')) as f:
        xyz = json.load(f)
    j3d = np.array(xyz, dtype=np.float32) * 1000.0
    j3d -= j3d[:, 0:1]

    gt_pose = np.load(os.path.join(DATA_DIR, 'pose_params.npy')).astype(np.float32)

    # FreiHAND pose_params are RELATIVE to MANO hands_mean.
    # Must add hands_mean to finger joints (1-15) before axis-angle → rotation.
    # Without this, fingers appear hyperextended ("going up") because the natural
    # resting curl encoded in hands_mean is missing.
    import pickle
    with open(os.path.join(MODELS_DIR, 'MANO_RIGHT.pkl'), 'rb') as f:
        mano_data = pickle.load(f, encoding='latin1')
    hands_mean = np.array(mano_data.get('hands_mean', np.zeros(45)), dtype=np.float32)
    gt_pose_full = gt_pose.copy()
    gt_pose_full[:, 3:] += hands_mean  # add mean to finger joints, not wrist
    gt_rot = axis_angle_to_matrix(torch.from_numpy(gt_pose_full.reshape(-1, 16, 3))).numpy()

    # ── Select samples ───────────────────────────────────────────────
    if args.samples:
        sample_dict = {}
        for s in args.samples.split(','):
            idx = int(s.strip())
            sample_dict[f'sample_{idx}'] = idx
    elif args.n_random > 0:
        sample_dict = select_diverse_poses(j3d, n=args.n_random)
    else:
        sample_dict = select_diverse_poses(j3d, n=8)

    print(f'Generating {len(sample_dict)} meshes (mode={args.mode}, '
          f'subdivide={args.subdivide_iters}):')
    for name, idx in sample_dict.items():
        print(f'  {name}: sample {idx}')

    # ── Load model (unless gt-only) ──────────────────────────────────
    model = None
    model_tag = ''
    ief_iters = 1
    residual_rot = False
    if not args.gt_only:
        ckpt = args.checkpoint
        if not ckpt:
            # Auto-detect best available checkpoint
            candidates = [
                'semgcn_hybrid_v18_dino_frozen.pth',
                'semgcn_hybrid_v17b_gtclean_leak_best_rot.pth',
                'semgcn_hybrid_v15b_rot_only_gcn_best_rot.pth',
            ]
            for c in candidates:
                p = os.path.join(MODELS_DIR, c)
                if os.path.exists(p):
                    ckpt = p
                    break
            if not ckpt:
                print('ERROR: No checkpoint found. Use --checkpoint or --gt-only')
                return

        ck = torch.load(ckpt, map_location=device, weights_only=False)
        ck_rot = ck.get('rot_err_deg', '?')
        ck_mpjpe = ck.get('mpjpe', '?')
        ck_epoch = ck.get('epoch', '?')
        ck_backbone = ck.get('cnn_backbone', 'resnet50')
        # Detect backbone from checkpoint keys
        has_dino = any('cnn.backbone' in k for k in ck['model_state_dict'].keys())
        backbone = 'dinov2_s' if has_dino else 'resnet50'
        model_tag = f'{os.path.basename(ckpt)} (ep={ck_epoch}, rot={ck_rot}°, mpjpe={ck_mpjpe}mm)'
        print(f'\nModel: {model_tag}')

        # Detect img_proj_dim from checkpoint
        for k, v in ck['model_state_dict'].items():
            if 'rot_head.q_proj.weight' in k:
                img_proj_dim = v.shape[0]
                break
        else:
            img_proj_dim = 128

        # Detect IEF/residual mode from checkpoint
        ief_iters = ck.get('ief_iters', 1)
        residual_rot = ck.get('residual_rot', False)
        # Auto-detect from state_dict: if mean_rot is non-identity, IEF was used
        mean_rot_key = 'rot_head.mean_rot'
        if mean_rot_key in ck['model_state_dict']:
            mr = ck['model_state_dict'][mean_rot_key]
            if not torch.allclose(mr.cpu(), torch.eye(3).unsqueeze(0).expand_as(mr)):
                # Non-identity mean_rot → model used IEF/residual
                if ief_iters == 1 and not residual_rot:
                    # Metadata missing, but mean_rot is loaded → enable residual
                    residual_rot = True
                    ief_iters = max(ief_iters, 3)  # v19 default
                    print(f'  Auto-detected IEF mode: ief_iters={ief_iters}, residual_rot={residual_rot}')

        sd = ck['model_state_dict']
        gate_fusion = any('rot_head.gate_proj' in k for k in sd.keys())
        aux_2d_head = any('rot_head.aux_2d_proj' in k for k in sd.keys())

        model = HybridRGBGCN(
            gcn_hidden=ck.get('gcn_hidden', 450),
            img_proj_dim=img_proj_dim,
            cnn_backbone=backbone,
            ief_iters=ief_iters,
            residual_rot=residual_rot,
            gate_fusion=gate_fusion,
            aux_2d_head=aux_2d_head,
        ).to(device)

        sd = ck['model_state_dict']
        new_sd = model.state_dict()
        for key in sd:
            if key in new_sd and sd[key].shape == new_sd[key].shape:
                new_sd[key] = sd[key]
        model.load_state_dict(new_sd)
        model.eval()

    # ── Setup output ─────────────────────────────────────────────────
    out_dir = args.out_dir or os.path.join(OUTPUTS_DIR, 'korean_mano_meshes')
    os.makedirs(out_dir, exist_ok=True)

    from torchvision import transforms as T
    from PIL import Image
    img_dir = os.path.join(DATA_DIR, 'training', 'rgb')

    gt_meshes_list = []
    pred_meshes_list = []
    pose_names_list = []

    # ── Generate meshes ──────────────────────────────────────────────
    for name, idx in sample_dict.items():
        print(f'\n--- {name} (sample {idx}) ---')
        gt_r = gt_rot[idx].copy()  # (16, 3, 3)
        if args.strip_wrist:
            gt_r[0] = np.eye(3)
        skeleton = j3d[idx] if args.mode == 'aligned' else None

        # GT mesh
        gt_mesh, gt_joints = create_mesh(
            template, gt_r, mode=args.mode,
            skeleton_21=skeleton, subdivide_iters=args.subdivide_iters)
        gt_path = os.path.join(out_dir, f'{name}_gt.obj')
        gt_mesh.export(gt_path)
        print(f'  GT: {gt_path} ({len(gt_mesh.vertices)} verts)')
        gt_meshes_list.append(gt_mesh)

        # Predicted mesh
        if model is not None:
            with torch.no_grad():
                lm_t = torch.from_numpy(lm[idx:idx+1]).float().to(device)
                img_path = os.path.join(img_dir, f'{idx:08d}.jpg')
                if os.path.exists(img_path):
                    img = T.ToTensor()(Image.open(img_path).convert('RGB')).unsqueeze(0).to(device)
                    has_img = torch.tensor([True]).to(device)
                else:
                    img = torch.zeros(1, 3, 224, 224).to(device)
                    has_img = torch.tensor([False]).to(device)
                model_out = model(lm_t, images=img, has_image=has_img,
                                  return_rotations=True)
                rot_pred = model_out[1]
                pred_r = rot_pred.cpu().numpy()[0]

                # Model is trained to match GT rotations (without hands_mean),
                # regardless of IEF/residual mode. Add hands_mean for correct
                # mesh visualization (same as GT path).
                from scipy.spatial.transform import Rotation as ScipyRot
                for jj in range(1, 16):
                    aa = ScipyRot.from_matrix(pred_r[jj]).as_rotvec()
                    aa += hands_mean[(jj-1)*3 : jj*3]
                    pred_r[jj] = ScipyRot.from_rotvec(aa).as_matrix()

                if args.strip_wrist:
                    pred_r[0] = np.eye(3)

            # Per-joint rotation error
            rot_errs = []
            for jj in range(1, 16):
                R_diff = pred_r[jj].T @ gt_r[jj]
                trace = R_diff[0,0] + R_diff[1,1] + R_diff[2,2]
                rot_errs.append(np.degrees(np.arccos(np.clip((trace-1)/2, -1, 1))))
            mean_err = np.mean(rot_errs)
            worst_j = np.argmax(rot_errs)
            print(f'  Rot error: {mean_err:.1f}° (worst: {JOINT_NAMES[worst_j+1]} = '
                  f'{rot_errs[worst_j]:.1f}°)')

            # Bounding box sanity
            pred_mesh, pred_joints = create_mesh(
                template, pred_r, mode=args.mode,
                skeleton_21=skeleton, subdivide_iters=args.subdivide_iters)

            v_pred = np.array(pred_mesh.vertices)
            if args.mode == 'export':
                max_dist = np.linalg.norm(v_pred, axis=-1).max()
                if max_dist > 200:
                    print(f'  WARNING: vertex {max_dist:.1f}mm from wrist (>200mm)')

            pred_path = os.path.join(out_dir, f'{name}_pred.obj')
            pred_mesh.export(pred_path)
            print(f'  Pred: {pred_path} ({len(pred_mesh.vertices)} verts)')
            pred_meshes_list.append(pred_mesh)
        else:
            pred_meshes_list.append(None)

        pose_names_list.append(name)

    # ── Rest pose ────────────────────────────────────────────────────
    rest_mesh, _ = create_mesh(template, np.array([np.eye(3)] * 16),
                               mode=args.mode, subdivide_iters=args.subdivide_iters)
    rest_path = os.path.join(out_dir, 'rest_pose.obj')
    rest_mesh.export(rest_path)
    print(f'\nRest pose: {rest_path} ({len(rest_mesh.vertices)} verts)')

    # ── Render comparison ────────────────────────────────────────────
    if not args.no_render and model is not None and len(pred_meshes_list) > 0:
        # Take first 4 for rendering (avoid huge figure)
        n_render = min(4, len(pose_names_list))
        render_path = os.path.join(OUTPUTS_DIR, 'korean_mano_meshes_comparison.png')
        render_comparison(
            gt_meshes_list[:n_render],
            pred_meshes_list[:n_render],
            pose_names_list[:n_render],
            render_path,
            model_tag=model_tag,
        )

    # ── Summary ──────────────────────────────────────────────────────
    print(f'\n{"="*60}')
    print(f'  Output: {out_dir}/')
    print(f'  Mode: {args.mode}')
    print(f'  Subdivision: {args.subdivide_iters} iterations')
    print(f'  Template: Korean-shaped MANO (betas max={np.abs(template["betas"]).max():.2f})')
    if model is not None:
        print(f'  Model: {model_tag}')
    print(f'  Files: {len(sample_dict)} poses x {"2 (GT+Pred)" if model else "1 (GT only)"} + rest')
    print(f'{"="*60}')


if __name__ == '__main__':
    main()
