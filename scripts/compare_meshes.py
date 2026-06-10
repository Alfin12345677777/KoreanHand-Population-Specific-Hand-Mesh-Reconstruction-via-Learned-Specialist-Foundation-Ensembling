"""
compare_meshes.py
=================
Generate Korean mesh from SemGCN for 4 pose categories:
  fist, mid-curl, mild-curl, rest (open hand)

Usage:
  my_venv/bin/python scripts/compare_meshes.py
"""

import os, sys, json, pickle
import numpy as np
import torch
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

sys.path.insert(0, os.path.dirname(__file__))
from train_semgcn_lifter import SemGCNLifter
from train_learned_ik import LearnedIKResidual
from ik_solver import solve_ik_numpy, MANO16_TO_MP21
from train_unified_model import (
    UnifiedHandModel, setup_lbs_data,
    NUM_VERTS, SHAPE_DIM, SCALE,
    KOREAN_SKELETON_JSON, _JOINT_NAMES_16,
    apply_bone_limits,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
OUT_DIR    = os.path.join(PROJECT_ROOT, 'outputs', 'compare')

FREIHAND_LM   = os.path.join(DATA_DIR, 'landmarks_2d.npy')
FREIHAND_XYZ  = os.path.join(DATA_DIR, 'training_xyz.json')
HO3D_LM       = os.path.join(DATA_DIR, 'ho3d_landmarks.npy')
HO3D_J3D      = os.path.join(DATA_DIR, 'ho3d_joints_3d.npy')
SEMGCN_CKPT   = os.path.join(MODELS_DIR, 'semgcn_gcn_v3.pth')
UNIFIED_CKPT  = os.path.join(MODELS_DIR, 'unified_hand_model_merged.pth')
LEARNED_IK_CKPT = os.path.join(MODELS_DIR, 'learned_ik.pth')
MANO_PKL      = os.path.join(MODELS_DIR, 'MANO_RIGHT.pkl')
TEMPLATE_OBJ  = os.path.join(PROJECT_ROOT, 'meshes', 'AVERAGE_KOREAN_HAND_CENTERED.obj')

FINGER_BONES = [
    [(0,1),(1,2),(2,3),(3,4)],
    [(0,5),(5,6),(6,7),(7,8)],
    [(0,9),(9,10),(10,11),(11,12)],
    [(0,13),(13,14),(14,15),(15,16)],
    [(0,17),(17,18),(18,19),(19,20)],
]
FINGER_COLORS = ['#e74c3c', '#e67e22', '#2ecc71', '#3498db', '#9b59b6']
RANDOM_SEED = 42


def compute_curl(j3d):
    finger_chains = [[5,6,7,8], [9,10,11,12], [13,14,15,16], [17,18,19,20]]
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


def load_mano_rest():
    with open(MANO_PKL, 'rb') as f:
        mano = pickle.load(f, encoding='latin1')
    Jr = np.array(mano['J_regressor'].todense(), dtype=np.float64)
    vt = np.array(mano['v_template'], dtype=np.float64)
    J = (Jr @ vt).astype(np.float32)
    return J - J[0:1]


def _normalize(v, eps=1e-8):
    return v / np.linalg.norm(v).clip(min=eps)


def _R_from_vecs(v_from, v_to):
    a, b = _normalize(v_from), _normalize(v_to)
    cos_a = np.clip(np.dot(a, b), -1, 1)
    angle = np.arccos(cos_a)
    if abs(angle) < 1e-6: return np.eye(3, dtype=np.float32)
    if abs(angle - np.pi) < 1e-4:
        perp = np.array([1,0,0], dtype=np.float32)
        if abs(np.dot(a, perp)) > 0.9: perp = np.array([0,1,0], dtype=np.float32)
        axis = np.cross(a, perp)
    else:
        axis = np.cross(a, b)
    axis = _normalize(axis)
    K = np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]], dtype=np.float32)
    return np.eye(3, dtype=np.float32) + np.sin(angle)*K + (1-np.cos(angle))*(K@K)


def _R_to_aa(R):
    trace = R[0,0]+R[1,1]+R[2,2]
    cos_a = np.clip((trace-1)/2, -1, 1)
    angle = np.arccos(cos_a)
    if abs(angle) < 1e-6: return np.zeros(3, dtype=np.float32)
    skew = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])
    axis = skew / (2*np.sin(angle))
    return (_normalize(axis)*angle).astype(np.float32)


def _procrustes_rotation(src, tgt):
    H = src.T @ tgt
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    return (Vt.T @ np.diag([1,1,d]) @ U.T).astype(np.float32)


MANO_PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]

def solve_ik_mano(j3d_mp, mano_rest):
    j_mano = j3d_mp[MANO16_TO_MP21]
    children = {j: [] for j in range(16)}
    for j in range(1, 16):
        children[MANO_PARENTS[j]].append(j)

    global_R = [np.eye(3, dtype=np.float32)] * 16
    local_aa = np.zeros((16, 3), dtype=np.float32)

    # Root
    rc = children[0]
    src = np.stack([_normalize(mano_rest[c]-mano_rest[0]) for c in rc])
    tgt = np.stack([_normalize(j_mano[c]-j_mano[0]) for c in rc])
    R_root = _procrustes_rotation(src, tgt)
    global_R[0] = R_root
    local_aa[0] = _R_to_aa(R_root)

    for j in range(1, 16):
        p = MANO_PARENTS[j]
        kids = children[j]
        if not kids:
            global_R[j] = global_R[p].copy()
        elif len(kids) == 1:
            c = kids[0]
            global_R[j] = _R_from_vecs(
                _normalize(mano_rest[c]-mano_rest[j]),
                _normalize(j_mano[c]-j_mano[j]))
        else:
            s = np.stack([_normalize(mano_rest[c]-mano_rest[j]) for c in kids])
            t = np.stack([_normalize(j_mano[c]-j_mano[j]) for c in kids])
            global_R[j] = _procrustes_rotation(s, t)
        R_local = global_R[p].T @ global_R[j]
        local_aa[j] = _R_to_aa(R_local)

    return local_aa.reshape(48).astype(np.float32)


def render_mesh(ax, verts, faces, title, color='#4499cc', elev=20, azim=-70):
    ax.set_facecolor('#1a1a1a')
    ax.set_title(title, color='white', fontsize=10, pad=4)
    # Swap Y↔Z for matplotlib
    dv = np.stack([verts[:,0], verts[:,2], verts[:,1]], axis=-1)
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


def plot_skeleton_3d(ax, j3d, alpha=1.0, marker='s', ms=15):
    for fi, bones in enumerate(FINGER_BONES):
        c = FINGER_COLORS[fi]
        for a, b in bones:
            ax.plot([j3d[a,0], j3d[b,0]], [j3d[a,1], j3d[b,1]], [j3d[a,2], j3d[b,2]],
                    color=c, alpha=alpha, linewidth=2 if alpha > 0.5 else 1.2)
    ax.scatter(j3d[:,0], j3d[:,1], j3d[:,2], c='white', s=ms, alpha=alpha,
               marker=marker, zorder=5, edgecolors='gray', linewidth=0.3)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(OUT_DIR, exist_ok=True)

    # ── Load SemGCN ──
    ckpt = torch.load(SEMGCN_CKPT, map_location=device, weights_only=False)
    gcn_hidden = ckpt.get('gcn_hidden', 256)
    lifter = SemGCNLifter(gcn_hidden=gcn_hidden)
    lifter.load_state_dict(ckpt['model_state_dict'])
    lifter.to(device).eval()
    print(f'SemGCN: MPJPE={ckpt.get("mpjpe",0):.2f}mm, hidden={gcn_hidden}')

    # ── Load Unified (DiffLBS) ──
    J_np, weights_np, parents, R_align_np = setup_lbs_data()
    tmesh = trimesh.load(TEMPLATE_OBJ, process=False)
    template_verts = np.array(tmesh.vertices, dtype=np.float32)

    with open(KOREAN_SKELETON_JSON) as f:
        skel = json.load(f)
    joint_vert_indices_16 = np.array(
        [skel[n]['vertex_index'] for n in _JOINT_NAMES_16], dtype=np.int64)
    distal_joints = {
        'thumb': np.array(skel['thumb3']['position_mm'], dtype=np.float32),
        'index': np.array(skel['index3']['position_mm'], dtype=np.float32),
        'middle': np.array(skel['middle3']['position_mm'], dtype=np.float32),
        'ring': np.array(skel['ring3']['position_mm'], dtype=np.float32),
        'pinky': np.array(skel['pinky3']['position_mm'], dtype=np.float32),
    }
    tip_indices, used = [], set()
    for finger in ['thumb','index','middle','ring','pinky']:
        j3 = distal_joints[finger]
        dists = np.linalg.norm(template_verts - j3, axis=1)
        cands = [v for v in np.argsort(dists)[:50] if v not in used]
        tip_v = int(cands[np.argmax(template_verts[cands, 1])])
        used.add(tip_v); tip_indices.append(tip_v)
    joint_vert_indices = np.concatenate(
        [joint_vert_indices_16, np.array(tip_indices, dtype=np.int64)])

    finger_masks_path = os.path.join(DATA_DIR, 'finger_masks.npz')
    finger_masks = None
    if os.path.exists(finger_masks_path):
        npz = np.load(finger_masks_path)
        finger_masks = {k: npz[k] for k in npz.files}

    unified = UnifiedHandModel(
        template_verts=template_verts, weights_kmano=weights_np,
        J=J_np, parents=parents, latent_dim=SHAPE_DIM, scale=SCALE,
        joint_vert_indices=joint_vert_indices, finger_masks=finger_masks,
        mesh_faces=np.array(tmesh.faces, dtype=np.int64),
    ).to(device)
    uckpt = torch.load(UNIFIED_CKPT, map_location=device, weights_only=False)
    unified.load_state_dict(uckpt['model_state_dict'], strict=False)
    unified.eval()
    faces = np.array(tmesh.faces, dtype=np.int64)

    # ── Load Learned IK ──
    ik_ckpt = torch.load(LEARNED_IK_CKPT, map_location=device, weights_only=False)
    ik_in_dim = ik_ckpt['model_state_dict']['input_proj.0.weight'].shape[1]
    learned_ik = LearnedIKResidual(in_dim=ik_in_dim,
                                    hidden=ik_ckpt.get('hidden', 512),
                                    n_blocks=ik_ckpt.get('n_blocks', 2))
    learned_ik.load_state_dict(ik_ckpt['model_state_dict'])
    learned_ik.to(device).eval()
    print(f'Learned IK: in_dim={ik_in_dim}')

    mano_rest = load_mano_rest()

    # ── Load data ──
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

    curls = compute_curl(j3d_val)
    sorted_i = np.argsort(curls)
    n = len(sorted_i)

    categories = {
        'Rest (Open)':   sorted_i[int(n * 0.05)],
        'Mild Curl':     sorted_i[int(n * 0.35)],
        'Mid Curl':      sorted_i[int(n * 0.65)],
        'Fist (Closed)': sorted_i[int(n * 0.95)],
    }

    # Wrist-relative
    lm_wr = lm_val.reshape(-1, 21, 2).copy()
    lm_wr -= lm_wr[:, 0:1]
    lm_wr = lm_wr.reshape(-1, 42)

    # ── Generate meshes ──
    cat_names = list(categories.keys())
    sample_indices = list(categories.values())
    mesh_colors = ['#4499cc', '#55cc55', '#ee5555', '#ffaa44']

    # Run lifter
    lm_batch = torch.from_numpy(lm_wr[sample_indices]).to(device)
    with torch.no_grad():
        pred_j3d = lifter(lm_batch).cpu().numpy().reshape(-1, 21, 3)
    gt_j3d = j3d_val[sample_indices].reshape(-1, 21, 3)
    mpjpes = np.linalg.norm(pred_j3d - gt_j3d, axis=-1).mean(axis=-1)

    # ── Figure: 3 rows × 4 cols ──
    # Row 1: Front mesh view
    # Row 2: Side mesh view
    # Row 3: Skeleton (pred vs GT)
    fig = plt.figure(figsize=(20, 15), facecolor='#111111')
    fig.suptitle('SemGCN v3 → IK → Korean Mesh\n'
                 'Full Pipeline: 2D Landmarks → 3D Joints → Axis-Angle → Mesh',
                 color='white', fontsize=14, y=0.98)

    all_verts = []
    for col, name in enumerate(cat_names):
        j3d = pred_j3d[col]
        gt = gt_j3d[col]
        err = mpjpes[col]
        curl = curls[sample_indices[col]]

        # IK
        aa_geom = solve_ik_mano(j3d, mano_rest)
        aa_geom[:3] = 0.0  # zero global orient for canonical view

        aa_t = torch.tensor(aa_geom, dtype=torch.float32, device=device).unsqueeze(0)
        j3d_flat = torch.tensor(j3d.reshape(1, 63), dtype=torch.float32, device=device)

        with torch.no_grad():
            if ik_in_dim == 105:
                ik_input = torch.cat([j3d_flat, aa_t[:, :42]], dim=1)
            else:
                ik_input = j3d_flat
            residual = learned_ik(ik_input)
            aa_refined = aa_t + residual
            aa_refined[:, :3] = 0.0  # keep orient zeroed

            pred_pose = apply_bone_limits(aa_refined)
            z = torch.zeros(1, SHAPE_DIM, device=device)
            rest_mm = unified.decode_shape(z)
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
            posed_mm, joints_mm = unified.pose_mesh(rest_corr, pred_pose, smooth=False)

        verts = posed_mm.squeeze(0).cpu().numpy()
        all_verts.append(verts)

        # Export OBJ
        obj_path = os.path.join(OUT_DIR, f'mesh_{name.lower().replace(" ", "_").replace("(","").replace(")","")}.obj')
        trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(obj_path)

        # Row 1: Front view
        ax1 = fig.add_subplot(3, 4, col + 1, projection='3d')
        render_mesh(ax1, verts, faces,
                    f'{name}\nMPJPE: {err:.1f}mm | curl: {curl:.1f}',
                    color=mesh_colors[col], elev=20, azim=-70)

        # Row 2: Side view
        ax2 = fig.add_subplot(3, 4, 4 + col + 1, projection='3d')
        render_mesh(ax2, verts, faces, 'Side View',
                    color=mesh_colors[col], elev=10, azim=0)

        # Row 3: Skeleton overlay
        ax3 = fig.add_subplot(3, 4, 8 + col + 1, projection='3d')
        ax3.set_facecolor('#1a1a1a')
        # Swap YZ for consistency with mesh view
        gt_swap = np.stack([gt[:,0], gt[:,2], gt[:,1]], axis=-1)
        pred_swap = np.stack([j3d[:,0], j3d[:,2], j3d[:,1]], axis=-1)
        plot_skeleton_3d(ax3, gt_swap, alpha=0.3, marker='o', ms=12)
        plot_skeleton_3d(ax3, pred_swap, alpha=1.0, marker='s', ms=15)
        ax3.set_title('Skeleton (solid=pred, faded=GT)', color='gray', fontsize=8)
        all_pts = np.vstack([gt_swap, pred_swap])
        c = all_pts.mean(0)
        r = max(all_pts.ptp(0)) * 0.6
        ax3.set_xlim(c[0]-r, c[0]+r)
        ax3.set_ylim(c[1]-r, c[1]+r)
        ax3.set_zlim(c[2]-r, c[2]+r)
        ax3.view_init(elev=20, azim=-70)
        ax3.set_axis_off()

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = os.path.join(OUT_DIR, 'semgcn_v3_mesh_comparison.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='#111111')
    plt.close()

    print(f'\nSaved → {out_path}')
    print(f'OBJs  → {OUT_DIR}/mesh_*.obj')
    for col, name in enumerate(cat_names):
        print(f'  {name:18s}  MPJPE: {mpjpes[col]:.1f}mm')


if __name__ == '__main__':
    main()
