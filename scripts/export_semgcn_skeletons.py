"""
export_semgcn_skeletons.py
==========================
Export SemGCN predicted + GT skeleton OBJs (same format as Martinez exports).
Outputs: outputs/compare/semgcn_pred_{pose}.obj / semgcn_gt_{pose}.obj

Usage:
  my_venv/bin/python scripts/export_semgcn_skeletons.py
"""

import os, sys, json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from train_semgcn_lifter import SemGCNLifter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
OUT_DIR    = os.path.join(PROJECT_ROOT, 'outputs', 'compare')

FREIHAND_LM   = os.path.join(DATA_DIR, 'landmarks_2d.npy')
FREIHAND_XYZ  = os.path.join(DATA_DIR, 'training_xyz.json')
HO3D_LM       = os.path.join(DATA_DIR, 'ho3d_landmarks.npy')
HO3D_J3D      = os.path.join(DATA_DIR, 'ho3d_joints_3d.npy')
CHECKPOINT     = os.path.join(MODELS_DIR, 'semgcn_gcn_v3.pth')

BONES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
]

RANDOM_SEED = 42


def write_skeleton_obj(path, joints):
    """Write joints as octahedron spheres + cylinder bones to OBJ (same as Martinez)."""
    if isinstance(joints, torch.Tensor):
        joints = joints.numpy()
    verts, faces = [], []
    vi = 1
    # Octahedron at each joint
    for j in range(21):
        cx, cy, cz = float(joints[j, 0]), float(joints[j, 1]), float(joints[j, 2])
        r = 1.5
        for dx, dy, dz in [(r,0,0),(-r,0,0),(0,r,0),(0,-r,0),(0,0,r),(0,0,-r)]:
            verts.append(f'v {cx+dx:.4f} {cy+dy:.4f} {cz+dz:.4f}')
        b = vi
        for tri in [(0,4,2),(0,2,5),(0,5,3),(0,3,4),(1,2,4),(1,5,2),(1,3,5),(1,4,3)]:
            faces.append(f'f {b+tri[0]} {b+tri[1]} {b+tri[2]}')
        vi += 6
    # Cylinder for each bone
    for p, c in BONES:
        p0 = joints[p].astype(np.float64)
        p1 = joints[c].astype(np.float64)
        d = p1 - p0
        length = np.linalg.norm(d)
        if length < 0.1:
            continue
        d = d / length
        if abs(d[0]) < 0.9:
            perp1 = np.cross(d, [1,0,0])
        else:
            perp1 = np.cross(d, [0,1,0])
        perp1 = perp1 / np.linalg.norm(perp1)
        perp2 = np.cross(d, perp1)
        r = 0.6
        for sign1, sign2 in [(1,0),(0,1),(-1,0),(0,-1)]:
            off = r * (sign1 * perp1 + sign2 * perp2)
            verts.append(f'v {p0[0]+off[0]:.4f} {p0[1]+off[1]:.4f} {p0[2]+off[2]:.4f}')
            verts.append(f'v {p1[0]+off[0]:.4f} {p1[1]+off[1]:.4f} {p1[2]+off[2]:.4f}')
        b = vi
        for i in range(4):
            n = (i + 1) % 4
            faces.append(f'f {b+i*2} {b+i*2+1} {b+n*2+1} {b+n*2}')
        vi += 8
    with open(path, 'w') as f:
        f.write('\n'.join(verts + faces) + '\n')


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load SemGCN
    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    gcn_hidden = ckpt.get('gcn_hidden', 256)
    model = SemGCNLifter(gcn_hidden=gcn_hidden)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()
    print(f'SemGCN: epoch={ckpt.get("epoch","?")}, MPJPE={ckpt.get("mpjpe",0):.2f}mm')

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

    # Same val split
    idx = np.random.RandomState(RANDOM_SEED).permutation(N)
    n_val = max(1, int(0.1 * N))
    val_idx = idx[N - n_val:]
    lm_val = lm_all[val_idx]
    j3d_val = j3d_all[val_idx]

    # Wrist-relative landmarks
    lm_wr = lm_val.reshape(-1, 21, 2).copy()
    lm_wr -= lm_wr[:, 0:1]
    lm_wr = lm_wr.reshape(-1, 42)

    # Run inference on all val
    print('Running SemGCN on val set ...')
    all_pred = []
    with torch.no_grad():
        for start in range(0, len(lm_wr), 512):
            end = min(start + 512, len(lm_wr))
            batch = torch.from_numpy(lm_wr[start:end]).to(device)
            pred = model(batch).cpu()
            all_pred.append(pred)
    preds = torch.cat(all_pred).view(-1, 21, 3)
    gts = torch.from_numpy(j3d_val).view(-1, 21, 3)

    # ── Select test poses (same logic as Martinez) ──
    tip_joints = [4, 8, 12, 16, 20]

    # Compute curl
    finger_chains = [[5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20]]
    curls = torch.zeros(len(gts))
    for chain in finger_chains:
        for i in range(len(chain)-2):
            a, b, c = chain[i], chain[i+1], chain[i+2]
            v1 = gts[:, b] - gts[:, a]
            v2 = gts[:, c] - gts[:, b]
            v1n = v1 / (v1.norm(dim=-1, keepdim=True) + 1e-8)
            v2n = v2 / (v2.norm(dim=-1, keepdim=True) + 1e-8)
            cos = (v1n * v2n).sum(-1).clamp(-1, 1)
            curls += torch.acos(cos)

    top_idx = curls.argsort(descending=True)
    test_poses = {}

    # FIST — tightest curl
    test_poses['fist'] = top_idx[0]

    # GRASP — moderate curl, tips ~40mm from wrist
    mid_curl_candidates = top_idx[50:200]
    tip_dist = torch.stack([gts[mid_curl_candidates, t].norm(dim=-1)
                            for t in tip_joints], dim=-1).mean(dim=-1)
    grasp_score = (tip_dist - 40.0).abs()
    test_poses['grasp'] = mid_curl_candidates[grasp_score.argmin()]

    # PINCH — thumb tip closest to index tip
    thumb_idx_dist = (gts[:, 4] - gts[:, 8]).norm(dim=-1)
    test_poses['pinch'] = thumb_idx_dist.argmin()

    # SPREAD — max tip-to-tip spread
    spread_score = torch.zeros(len(gts))
    for i, t1 in enumerate(tip_joints):
        for t2 in tip_joints[i+1:]:
            spread_score += (gts[:, t1] - gts[:, t2]).norm(dim=-1)
    test_poses['spread'] = spread_score.argmax()

    # ── Export ──
    print(f'\n--- SemGCN v3 skeleton OBJs ---')
    for pose_name, idx in test_poses.items():
        p_pred = preds[idx]
        p_gt = gts[idx]
        mpjpe_i = (p_pred - p_gt).norm(dim=-1).mean().item()

        write_skeleton_obj(os.path.join(OUT_DIR, f'semgcn_pred_{pose_name}.obj'), p_pred.numpy())
        write_skeleton_obj(os.path.join(OUT_DIR, f'semgcn_gt_{pose_name}.obj'), p_gt.numpy())

        print(f'  {pose_name:8s}  MPJPE={mpjpe_i:.1f}mm  '
              f'→ semgcn_pred_{pose_name}.obj / semgcn_gt_{pose_name}.obj')

    print(f'\nAll files in: {OUT_DIR}')


if __name__ == '__main__':
    main()
