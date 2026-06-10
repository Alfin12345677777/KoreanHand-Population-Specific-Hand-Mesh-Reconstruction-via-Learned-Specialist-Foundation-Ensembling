#!/usr/bin/env python3
"""
generate_mano_mesh.py
=====================
Generate posed MANO meshes from model predictions.
Uses MANO's own mesh, joints, and blend weights — guaranteed correct
since the rotations are defined in MANO's joint frame.

Pipeline: 2D landmarks → Hybrid model → MANO rotations → FK → LBS → MANO mesh OBJ

Usage:
  CUDA_VISIBLE_DEVICES=0 python scripts/generate_mano_mesh.py
"""
import os, sys, json, pickle
import numpy as np
import torch
import trimesh

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))

from train_hybrid_rgb_gcn import HybridRGBGCN, MANO16_FROM_MP21
from train_semgcn_dualhead import axis_angle_to_matrix

# ---------------------------------------------------------------------------
# MANO assets
# ---------------------------------------------------------------------------
PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]


def load_mano(pkl_path):
    """Load MANO model data from pickle."""
    with open(pkl_path, 'rb') as f:
        mano = pickle.load(f, encoding='latin1')
    return {
        'v_template': np.array(mano['v_template'], dtype=np.float64),   # (778, 3) meters
        'faces': np.array(mano['f'], dtype=np.int32),                    # (1538, 3)
        'weights': np.array(mano['weights'], dtype=np.float64),          # (778, 16)
        'J': np.array(mano['J'], dtype=np.float64),                     # (16, 3) meters
    }


def forward_kinematics(local_rotations, rest_joints):
    """
    FK: local rotation matrices → world transforms + posed joint positions.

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
    Linear Blend Skinning: T_j = world_T_j @ inv(rest_chain_j).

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

    # Skinning transforms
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


def procrustes_align(source, target):
    """Similarity transform (scale + rotation + translation) from source → target."""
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
    s = (S[0] * sign_mat[0, 0] + S[1] * sign_mat[1, 1] + S[2] * sign_mat[2, 2]) / var_s
    t = mu_t - s * (R @ mu_s)
    return s, R, t


def pose_mano(mano_data, rotations_3x3):
    """
    Apply rotations to MANO mesh, return posed vertices and joints in mm.

    Args:
        mano_data: dict from load_mano()
        rotations_3x3: (16, 3, 3) rotation matrices
    Returns:
        posed_verts_mm: (778, 3) in mm
        posed_joints_mm: (16, 3) in mm
    """
    world_T, posed_j = forward_kinematics(rotations_3x3, mano_data['J'])
    posed_v = lbs_skinning(mano_data['v_template'], mano_data['weights'],
                           world_T, mano_data['J'])
    return posed_v * 1000.0, posed_j * 1000.0


def align_mano_to_skeleton(posed_verts_mm, posed_joints_mm, skeleton_21):
    """
    Procrustes-align MANO mesh into FreiHAND skeleton space.

    Args:
        posed_verts_mm: (778, 3)
        posed_joints_mm: (16, 3) FK-posed MANO joints
        skeleton_21: (21, 3) FreiHAND GT/predicted joints
    Returns:
        aligned_verts: (778, 3)
    """
    target_16 = skeleton_21[MANO16_FROM_MP21]
    s, R, t = procrustes_align(posed_joints_mm, target_16)
    return s * (R @ posed_verts_mm.T).T + t


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── Load MANO model ──────────────────────────────────────────────
    mano_data = load_mano(os.path.join(PROJECT_ROOT, 'models', 'MANO_RIGHT.pkl'))
    print(f'MANO mesh: {len(mano_data["v_template"])} verts, {len(mano_data["faces"])} faces')

    # ── Sanity: identity test ────────────────────────────────────────
    identity_rot = np.array([np.eye(3)] * 16)
    v_id, _ = pose_mano(mano_data, identity_rot)
    v_rest_mm = mano_data['v_template'] * 1000.0
    id_err = np.abs(v_id - v_rest_mm).max()
    print(f'Identity LBS test: max error = {id_err:.2e} mm (should be ~0)')

    # ── Load FreiHAND data ───────────────────────────────────────────
    lm = np.load(os.path.join(PROJECT_ROOT, 'data', 'landmarks_2d.npy')).astype(np.float32)
    with open(os.path.join(PROJECT_ROOT, 'data', 'training_xyz.json')) as f:
        xyz = json.load(f)
    j3d = np.array(xyz, dtype=np.float32) * 1000.0
    j3d -= j3d[:, 0:1]

    gt_pose = np.load(os.path.join(PROJECT_ROOT, 'data', 'pose_params.npy')).astype(np.float32)
    gt_rot = axis_angle_to_matrix(torch.from_numpy(gt_pose.reshape(-1, 16, 3))).numpy()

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

    pose_configs = [
        ('fist',    sc[-1]),
        ('mid',     sc[len(curls)//2]),
        ('curl',    sc[3 * len(curls) // 4]),
        ('pinch',   np.argsort(thumb_idx_dist)[0]),
    ]

    # ── Load model ───────────────────────────────────────────────────
    ckpt_path = os.path.join(PROJECT_ROOT, 'models', 'semgcn_hybrid_v13_clean_best_rot.pth')
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    print(f'Model: MPJPE={ck.get("mpjpe", "?"):.2f}mm  Rot={ck.get("rot_err_deg", "?"):.1f}deg')

    model = HybridRGBGCN(gcn_hidden=ck.get('gcn_hidden', 450),
                         img_proj_dim=512, cnn_backbone='resnet50').to(device)
    sd = ck['model_state_dict']
    new_sd = model.state_dict()
    for key in sd:
        if key in new_sd and sd[key].shape == new_sd[key].shape:
            new_sd[key] = sd[key]
    model.load_state_dict(new_sd)
    model.eval()

    from torchvision import transforms as T
    from PIL import Image
    img_dir = os.path.join(PROJECT_ROOT, 'data', 'training', 'rgb')

    # ── Generate meshes ──────────────────────────────────────────────
    out_dir = os.path.join(PROJECT_ROOT, 'outputs', 'mano_meshes')
    os.makedirs(out_dir, exist_ok=True)

    for pose_name, idx in pose_configs:
        print(f'\n--- {pose_name} (sample {idx}) ---')

        gt_r = gt_rot[idx]  # (16, 3, 3)

        # Model prediction
        with torch.no_grad():
            lm_t = torch.from_numpy(lm[idx:idx+1]).float().to(device)
            img_path = os.path.join(img_dir, f'{idx:08d}.jpg')
            if os.path.exists(img_path):
                img = T.ToTensor()(Image.open(img_path).convert('RGB')).unsqueeze(0).to(device)
                has_img = torch.tensor([True]).to(device)
            else:
                img = torch.zeros(1, 3, 224, 224).to(device)
                has_img = torch.tensor([False]).to(device)
            _, rot_pred = model(lm_t, images=img, has_image=has_img, return_rotations=True)
            pred_r = rot_pred.cpu().numpy()[0]

        # Rotation error
        rot_errs = []
        for jj in range(1, 16):
            R_diff = pred_r[jj].T @ gt_r[jj]
            trace = R_diff[0,0] + R_diff[1,1] + R_diff[2,2]
            rot_errs.append(np.degrees(np.arccos(np.clip((trace-1)/2, -1, 1))))
        print(f'  Rotation error: {np.mean(rot_errs):.1f}deg')

        # GT mesh
        gt_verts, gt_joints = pose_mano(mano_data, gt_r)
        mesh_gt = trimesh.Trimesh(vertices=gt_verts, faces=mano_data['faces'], process=False)
        gt_path = os.path.join(out_dir, f'{pose_name}_gt.obj')
        mesh_gt.export(gt_path)
        print(f'  GT mesh: {gt_path}')

        # Predicted mesh
        pred_verts, pred_joints = pose_mano(mano_data, pred_r)
        mesh_pred = trimesh.Trimesh(vertices=pred_verts, faces=mano_data['faces'], process=False)
        pred_path = os.path.join(out_dir, f'{pose_name}_pred.obj')
        mesh_pred.export(pred_path)
        print(f'  Pred mesh: {pred_path}')

        # Rest pose (once)
        if pose_name == 'fist':
            rest_mesh = trimesh.Trimesh(vertices=v_rest_mm, faces=mano_data['faces'], process=False)
            rest_mesh.export(os.path.join(out_dir, 'rest_pose.obj'))
            print(f'  Rest mesh saved')

    # ── Render comparison ────────────────────────────────────────────
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(24, 12))
    fig.suptitle('MANO Mesh — GT (top) vs Predicted (bottom)\n'
                 f'Model v13_clean (Rot={ck.get("rot_err_deg","?"):.1f}deg)',
                 fontsize=16, fontweight='bold')

    for i, (pose_name, idx) in enumerate(pose_configs):
        gt_mesh = trimesh.load(os.path.join(out_dir, f'{pose_name}_gt.obj'), process=False)
        pred_mesh = trimesh.load(os.path.join(out_dir, f'{pose_name}_pred.obj'), process=False)

        for row, (mesh, label) in enumerate([(gt_mesh, 'GT'), (pred_mesh, 'Pred')]):
            ax = fig.add_subplot(2, 4, row*4 + i + 1, projection='3d')
            verts = np.array(mesh.vertices)
            tri = np.array(mesh.faces)

            poly = [[verts[t] for t in face] for face in tri]
            coll = Poly3DCollection(poly, alpha=0.6,
                                    facecolor='#FFD4B8' if label == 'GT' else '#B8D4FF',
                                    edgecolor='gray', linewidth=0.1)
            ax.add_collection3d(coll)

            mid = verts.mean(axis=0)
            max_range = (verts.max(0) - verts.min(0)).max() / 2 * 1.2
            ax.set_xlim(mid[0]-max_range, mid[0]+max_range)
            ax.set_ylim(mid[1]-max_range, mid[1]+max_range)
            ax.set_zlim(mid[2]-max_range, mid[2]+max_range)

            ax.set_title(f'{label} — {pose_name.capitalize()}', fontsize=12, fontweight='bold')
            ax.view_init(elev=15, azim=-70)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    render_path = os.path.join(PROJECT_ROOT, 'outputs', 'mano_meshes_comparison.png')
    fig.savefig(render_path, dpi=150, bbox_inches='tight')
    print(f'\nComparison: {render_path}')
    plt.close()

    print('\nDone!')


if __name__ == '__main__':
    main()
