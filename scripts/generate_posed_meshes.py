"""
generate_posed_meshes.py
========================

DEPRECATED (2026-05-13): This script is BROKEN and should NOT be used.
Use generate_korean_mano_mesh.py instead — it uses the constrained Korean-shaped
MANO template (korean_mano_template.npz) with correct FK/LBS in a single
coordinate frame.

KNOWN BUG: This script loads rest joints from k_mano_joint_regressor.json (MANO space),
but blend weights were computed using korean_hand_skeleton.json (Korean mesh space).
The two coordinate systems have bone directions 120-178 deg apart, so MANO rotations
applied through Korean FK produce incorrect mesh deformations.

Usage:
  DO NOT USE. Run generate_korean_mano_mesh.py instead.
"""

import os, sys, json, pickle
import numpy as np
import torch
import trimesh

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))

from train_hybrid_rgb_gcn import HybridRGBGCN
from train_semgcn_dualhead import axis_angle_to_matrix


# ---------------------------------------------------------------------------
# Forward Kinematics
# ---------------------------------------------------------------------------

# MANO parent chain: joint_i's parent is PARENTS[i]
# wrist(0) has no parent (-1)
PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]


def forward_kinematics(local_rotations, rest_joints):
    """
    Compute world transforms from local rotation matrices.

    Args:
        local_rotations: (16, 3, 3) per-joint local rotation matrices
        rest_joints: (16, 3) rest-pose joint positions

    Returns:
        world_transforms: (16, 4, 4) world-space transforms
        posed_joints: (16, 3) posed joint positions
    """
    n_joints = 16
    world_transforms = np.zeros((n_joints, 4, 4))

    for j in range(n_joints):
        # Local transform: rotate around rest-pose joint position
        local_T = np.eye(4)
        local_T[:3, :3] = local_rotations[j]
        local_T[:3, 3] = rest_joints[j]

        if PARENTS[j] == -1:
            # Root joint
            world_transforms[j] = local_T
        else:
            parent = PARENTS[j]
            # Child's rest offset from parent
            parent_T = world_transforms[parent]

            # Relative transform
            rel_T = np.eye(4)
            rel_T[:3, :3] = local_rotations[j]
            rel_T[:3, 3] = rest_joints[j] - rest_joints[PARENTS[j]]

            world_transforms[j] = parent_T @ rel_T

    posed_joints = world_transforms[:, :3, 3]
    return world_transforms, posed_joints


def lbs_skinning(template_verts, blend_weights, world_transforms, rest_joints):
    """
    Linear Blend Skinning.

    Args:
        template_verts: (V, 3) rest-pose vertices
        blend_weights: (V, 16) per-vertex blend weights
        world_transforms: (16, 4, 4) world transforms from FK
        rest_joints: (16, 3) rest-pose joint positions

    Returns:
        posed_verts: (V, 3) posed vertices
    """
    n_verts = len(template_verts)
    n_joints = 16

    # Compute inverse rest transforms
    rest_transforms = np.zeros((n_joints, 4, 4))
    for j in range(n_joints):
        rest_transforms[j] = np.eye(4)
        rest_transforms[j][:3, 3] = rest_joints[j]

    # Build rest-pose chain transforms (same FK but with identity rotations)
    rest_chain = np.zeros((n_joints, 4, 4))
    for j in range(n_joints):
        if PARENTS[j] == -1:
            rest_chain[j] = rest_transforms[j]
        else:
            rel = np.eye(4)
            rel[:3, 3] = rest_joints[j] - rest_joints[PARENTS[j]]
            rest_chain[j] = rest_chain[PARENTS[j]] @ rel

    # Skinning matrix: T_j = world_T_j @ inv(rest_chain_j)
    skin_transforms = np.zeros((n_joints, 4, 4))
    for j in range(n_joints):
        skin_transforms[j] = world_transforms[j] @ np.linalg.inv(rest_chain[j])

    # Apply blended transform to each vertex
    verts_h = np.hstack([template_verts, np.ones((n_verts, 1))])  # (V, 4)
    posed_verts = np.zeros((n_verts, 3))

    for j in range(n_joints):
        w = blend_weights[:, j:j+1]  # (V, 1)
        transformed = (skin_transforms[j] @ verts_h.T).T[:, :3]  # (V, 3)
        posed_verts += w * transformed

    return posed_verts


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── Load template mesh ────────────────────────────────────────
    template = trimesh.load(os.path.join(PROJECT_ROOT, 'meshes', 'AVERAGE_KOREAN_HAND_CENTERED.obj'),
                           process=False)
    template_verts = np.array(template.vertices, dtype=np.float64)
    faces = np.array(template.faces)
    print(f'Template mesh: {len(template_verts)} verts, {len(faces)} faces')

    # ── Load blend weights ────────────────────────────────────────
    blend_weights = np.load(os.path.join(PROJECT_ROOT,
        'data', 'bone_distance_weights_mano_transferred_weights_j01patch.npy'))
    print(f'Blend weights: {blend_weights.shape}')

    # ── Load joint regressor (rest-pose joint positions) ──────────
    with open(os.path.join(PROJECT_ROOT, 'models', 'k_mano_joint_regressor.json')) as f:
        jreg = json.load(f)

    # Map joint names to MANO 16-joint order
    # MANO order: wrist(0), index(1-3), middle(4-6), pinky(7-9), ring(10-12), thumb(13-15)
    joint_name_order = [
        'wrist',
        'index1', 'index2', 'index3',
        'middle1', 'middle2', 'middle3',
        'pinky1', 'pinky2', 'pinky3',
        'ring1', 'ring2', 'ring3',
        'thumb1', 'thumb2', 'thumb3',
    ]

    rest_joints = np.zeros((16, 3), dtype=np.float64)
    for i, name in enumerate(joint_name_order):
        rest_joints[i] = jreg[name]['position_mm']
    print(f'Rest joints loaded (16 MANO joints)')

    # ── Load FreiHAND data ────────────────────────────────────────
    lm = np.load(os.path.join(PROJECT_ROOT, 'data', 'landmarks_2d.npy')).astype(np.float32)
    with open(os.path.join(PROJECT_ROOT, 'data', 'training_xyz.json')) as f:
        xyz = json.load(f)
    j3d = np.array(xyz, dtype=np.float32) * 1000.0
    j3d -= j3d[:, 0:1]

    gt_pose = np.load(os.path.join(PROJECT_ROOT, 'data', 'pose_params.npy')).astype(np.float32)
    gt_rot = axis_angle_to_matrix(torch.from_numpy(gt_pose.reshape(-1, 16, 3))).numpy()

    # ── Find poses ────────────────────────────────────────────────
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

    thumb_idx_dist = np.linalg.norm(j3d[:, 4] - j3d[:, 8], axis=-1)

    pose_configs = [
        ('fist',    sorted_curl[-1]),
        ('mid',     sorted_curl[len(curls)//2]),
        ('curl',    sorted_curl[3 * len(curls) // 4]),
        ('pinch',   np.argsort(thumb_idx_dist)[0]),
    ]

    # ── Load model ────────────────────────────────────────────────
    ckpt_path = os.path.join(PROJECT_ROOT, 'models', 'semgcn_hybrid_v13_clean_best_rot.pth')
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    print(f'Model: MPJPE={ck.get("mpjpe", "?"):.2f}mm  Rot={ck.get("rot_err_deg", "?"):.1f}°')

    model = HybridRGBGCN(gcn_hidden=ck.get('gcn_hidden', 450),
                         img_proj_dim=512, cnn_backbone='resnet50').to(device)
    pretrained_sd = ck['model_state_dict']
    new_sd = model.state_dict()
    for key in pretrained_sd:
        if key in new_sd and pretrained_sd[key].shape == new_sd[key].shape:
            new_sd[key] = pretrained_sd[key]
    model.load_state_dict(new_sd)
    model.eval()

    # ── Image loading ─────────────────────────────────────────────
    from torchvision import transforms as T
    from PIL import Image
    img_dir = os.path.join(PROJECT_ROOT, 'data', 'training', 'rgb')
    img_transform = T.Compose([T.ToTensor()])

    # ── Generate meshes ───────────────────────────────────────────
    out_dir = os.path.join(PROJECT_ROOT, 'outputs', 'posed_meshes')
    os.makedirs(out_dir, exist_ok=True)

    for pose_name, idx in pose_configs:
        print(f'\n--- {pose_name} (sample {idx}, curl={curls[idx]:.2f}) ---')

        # Get GT rotation
        gt_r = gt_rot[idx]  # (16, 3, 3)

        # Get model prediction
        with torch.no_grad():
            lm_t = torch.from_numpy(lm[idx:idx+1]).float().to(device)
            img_path = os.path.join(img_dir, f'{idx:08d}.jpg')
            if os.path.exists(img_path):
                img = img_transform(Image.open(img_path).convert('RGB')).unsqueeze(0).to(device)
                has_img = torch.tensor([True]).to(device)
            else:
                img = torch.zeros(1, 3, 224, 224).to(device)
                has_img = torch.tensor([False]).to(device)

            _, rot_pred = model(lm_t, images=img, has_image=has_img, return_rotations=True)
            pred_r = rot_pred.cpu().numpy()[0]  # (16, 3, 3)

        # Compute rotation error
        rot_errs = []
        for jj in range(1, 16):
            R_diff = pred_r[jj].T @ gt_r[jj]
            trace = R_diff[0,0] + R_diff[1,1] + R_diff[2,2]
            rot_errs.append(np.degrees(np.arccos(np.clip((trace-1)/2, -1, 1))))
        print(f'  Rotation error: {np.mean(rot_errs):.1f}°')

        # Generate GT mesh
        world_T_gt, posed_j_gt = forward_kinematics(gt_r, rest_joints)
        posed_verts_gt = lbs_skinning(template_verts, blend_weights, world_T_gt, rest_joints)
        mesh_gt = trimesh.Trimesh(vertices=posed_verts_gt, faces=faces, process=False)
        gt_path = os.path.join(out_dir, f'{pose_name}_gt.obj')
        mesh_gt.export(gt_path)
        print(f'  GT mesh saved: {gt_path}')

        # Generate predicted mesh
        world_T_pred, posed_j_pred = forward_kinematics(pred_r, rest_joints)
        posed_verts_pred = lbs_skinning(template_verts, blend_weights, world_T_pred, rest_joints)
        mesh_pred = trimesh.Trimesh(vertices=posed_verts_pred, faces=faces, process=False)
        pred_path = os.path.join(out_dir, f'{pose_name}_pred.obj')
        mesh_pred.export(pred_path)
        print(f'  Pred mesh saved: {pred_path}')

        # Also save rest pose (once)
        if pose_name == 'fist':
            rest_mesh = trimesh.Trimesh(vertices=template_verts, faces=faces, process=False)
            rest_path = os.path.join(out_dir, 'rest_pose.obj')
            rest_mesh.export(rest_path)
            print(f'  Rest mesh saved: {rest_path}')

    # ── Render side-by-side comparison image ──────────────────────
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(24, 12))
    fig.suptitle('Korean Hand Mesh — GT (top) vs Predicted (bottom)\n'
                 f'Model: v13_clean (Rot={ck.get("rot_err_deg","?"):.1f}°)', fontsize=16, fontweight='bold')

    for i, (pose_name, idx) in enumerate(pose_configs):
        gt_mesh = trimesh.load(os.path.join(out_dir, f'{pose_name}_gt.obj'), process=False)
        pred_mesh = trimesh.load(os.path.join(out_dir, f'{pose_name}_pred.obj'), process=False)

        for row, (mesh, label) in enumerate([(gt_mesh, 'GT'), (pred_mesh, 'Pred')]):
            ax = fig.add_subplot(2, 4, row*4 + i + 1, projection='3d')

            verts = np.array(mesh.vertices)
            tri = np.array(mesh.faces)

            # Subsample faces for faster rendering
            step = max(1, len(tri) // 3000)
            tri_sub = tri[::step]

            poly = [[verts[t] for t in face] for face in tri_sub]
            collection = Poly3DCollection(poly, alpha=0.6,
                                         facecolor='#FFD4B8' if label == 'GT' else '#B8D4FF',
                                         edgecolor='gray', linewidth=0.1)
            ax.add_collection3d(collection)

            # Set axis limits
            mid = verts.mean(axis=0)
            max_range = (verts.max(axis=0) - verts.min(axis=0)).max() / 2 * 1.2
            ax.set_xlim(mid[0]-max_range, mid[0]+max_range)
            ax.set_ylim(mid[1]-max_range, mid[1]+max_range)
            ax.set_zlim(mid[2]-max_range, mid[2]+max_range)

            ax.set_title(f'{label} — {pose_name.capitalize()}', fontsize=12, fontweight='bold')
            ax.view_init(elev=15, azim=-70)
            ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    render_path = os.path.join(PROJECT_ROOT, 'outputs', 'posed_meshes_comparison.png')
    fig.savefig(render_path, dpi=150, bbox_inches='tight')
    print(f'\nComparison render saved: {render_path}')
    plt.close()

    print('\nDone!')


if __name__ == '__main__':
    main()
