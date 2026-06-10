"""
export_gt_vs_pred_obj.py
========================
Export GT and predicted 3D skeleton meshes as OBJ files for 4 different poses.
Outputs 8 OBJ files: outputs/skel_{pose}_gt.obj + outputs/skel_{pose}_pred.obj

Usage:
  my_venv/bin/python scripts/export_gt_vs_pred_obj.py
"""

import os, sys, json
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))

from train_hybrid_rgb_gcn import HybridRGBGCN
from train_semgcn_dualhead import axis_angle_to_matrix
from export_semgcn_skeletons import write_skeleton_obj

BONES = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
]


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


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load data
    lm = np.load(os.path.join(PROJECT_ROOT, 'data', 'landmarks_2d.npy')).astype(np.float32)
    with open(os.path.join(PROJECT_ROOT, 'data', 'training_xyz.json')) as f:
        xyz = json.load(f)
    j3d = np.array(xyz, dtype=np.float32) * 1000.0
    j3d -= j3d[:, 0:1]

    # Find 4 different poses
    curls = curl_score(j3d)
    sorted_curl = np.argsort(curls)
    thumb_idx_dist = np.linalg.norm(j3d[:, 4] - j3d[:, 8], axis=-1)

    pose_configs = [
        ('fist',     sorted_curl[-1]),
        ('midcurl',  sorted_curl[len(curls)//2]),
        ('curl',     sorted_curl[3 * len(curls) // 4]),
        ('pinch',    np.argsort(thumb_idx_dist)[0]),
    ]

    # Load model
    ckpt_path = os.path.join(PROJECT_ROOT, 'models', 'semgcn_hybrid_v6_best_rot.pth')
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    print(f'Model: {ckpt_path}')
    print(f'  MPJPE: {ck.get("mpjpe", 0):.2f}mm  Rot: {ck.get("rot_err_deg", 0):.1f}')

    model = HybridRGBGCN(gcn_hidden=ck.get('gcn_hidden', 450)).to(device)
    model.load_state_dict(ck['model_state_dict'], strict=False)
    model.eval()

    # Load images
    from torchvision import transforms as T
    from PIL import Image
    img_dir = os.path.join(PROJECT_ROOT, 'data', 'training', 'rgb')
    img_transform = T.Compose([T.ToTensor()])

    out_dir = os.path.join(PROJECT_ROOT, 'outputs')
    os.makedirs(out_dir, exist_ok=True)

    with torch.no_grad():
        for name, idx in pose_configs:
            lm_t = torch.from_numpy(lm[idx:idx+1]).float().to(device)

            # Load image
            img_path = os.path.join(img_dir, f'{idx:08d}.jpg')
            if os.path.exists(img_path):
                img = img_transform(Image.open(img_path).convert('RGB')).unsqueeze(0).to(device)
                has_img = torch.tensor([True]).to(device)
            else:
                img = torch.zeros(1, 3, 224, 224).to(device)
                has_img = torch.tensor([False]).to(device)

            pos_pred, rot_pred = model(lm_t, images=img, has_image=has_img,
                                       return_rotations=True)

            pred_j3d = pos_pred.cpu().numpy().reshape(21, 3)
            gt_j = j3d[idx]

            # Per-joint errors
            mpjpe = np.linalg.norm(pred_j3d - gt_j, axis=-1).mean()

            # Export OBJs
            gt_path = os.path.join(out_dir, f'skel_{name}_gt.obj')
            pred_path = os.path.join(out_dir, f'skel_{name}_pred.obj')

            write_skeleton_obj(gt_path, gt_j)
            write_skeleton_obj(pred_path, pred_j3d)

            print(f'  {name}: MPJPE={mpjpe:.1f}mm  ->  {gt_path}  /  {pred_path}')

    print(f'\nDone! 8 OBJ files in {out_dir}/')


if __name__ == '__main__':
    main()
