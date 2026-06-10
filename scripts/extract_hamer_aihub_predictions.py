"""
extract_hamer_aihub_predictions.py
====================================
Extract HaMeR (Korean-FT) predictions on all 92K AIHub training samples.
Output: 21-joint 3D positions + 16 rotation matrices, ready to use as
distillation targets for our student model (M10b).

Usage:
  CUDA_VISIBLE_DEVICES=1 hamer_venv/bin/python scripts/extract_hamer_aihub_predictions.py \\
      --ckpt models/hamer_head_finetuned_korean_ep8.ckpt \\
      --out-joints data/hamer_ft_korean_aihub_joints.npy \\
      --out-rot data/hamer_ft_korean_aihub_rotations.npy
"""
import os, sys, argparse, time
import numpy as np
import torch
import cv2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAMER_ROOT = os.path.join(PROJECT_ROOT, 'hamer_repo')
sys.path.insert(0, HAMER_ROOT)
os.chdir(HAMER_ROOT)

from hamer.models import load_hamer

KOREAN_DIR = os.path.join(PROJECT_ROOT, 'data', 'aihub_korean_train_150k')
IMG_DIR = os.path.join(KOREAN_DIR, 'rgb')


def preprocess(img_bgr, target_size):
    img_resized = cv2.resize(img_bgr, (target_size, target_size), cv2.INTER_LINEAR)
    img_rgb = img_resized[:, :, ::-1].copy()
    t = torch.from_numpy(img_rgb).float().permute(2, 0, 1)
    return (t / 255.0 - 0.5) * 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True, help='HaMeR FT ckpt')
    ap.add_argument('--out-joints', required=True)
    ap.add_argument('--out-rot', required=True)
    ap.add_argument('--batch-size', type=int, default=32)
    args = ap.parse_args()

    device = torch.device('cuda')
    print('Loading HaMeR...')
    model, model_cfg = load_hamer('_DATA/hamer_ckpts/checkpoints/hamer.ckpt')
    model.to(device).eval()

    ckpt_path = args.ckpt
    if not os.path.isabs(ckpt_path):
        ckpt_path = os.path.join(PROJECT_ROOT, ckpt_path)
    print(f'Loading FT weights from {ckpt_path}')
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
    model.load_state_dict(sd, strict=False)

    # Determine N from AIHub joints file
    j3d_all = np.load(os.path.join(KOREAN_DIR, 'joints3d_mm.npy'))
    N = len(j3d_all)
    print(f'Extracting on {N} AIHub training samples...')

    joints_out = np.zeros((N, 21, 3), dtype=np.float32)   # mm, wrist-centered
    rot_out = np.zeros((N, 16, 3, 3), dtype=np.float32)   # rotation matrices

    t0 = time.time()
    with torch.no_grad():
        for start in range(0, N, args.batch_size):
            end = min(start + args.batch_size, N)
            batch_imgs = []
            valid_indices = []
            for i in range(start, end):
                img = cv2.imread(os.path.join(IMG_DIR, f'{i:06d}.jpg'))
                if img is None:
                    continue
                batch_imgs.append(preprocess(img, model_cfg.MODEL.IMAGE_SIZE))
                valid_indices.append(i)
            if not batch_imgs:
                continue
            batch = {'img': torch.stack(batch_imgs).to(device)}
            out = model(batch)
            j_pred = out['pred_keypoints_3d'].cpu().numpy() * 1000.0
            j_pred = j_pred - j_pred[:, 0:1]
            go = out['pred_mano_params']['global_orient'].cpu().numpy()
            hp = out['pred_mano_params']['hand_pose'].cpu().numpy()
            R_pred = np.concatenate([go, hp], axis=1)
            for k, idx in enumerate(valid_indices):
                joints_out[idx] = j_pred[k]
                rot_out[idx] = R_pred[k]
            if (start // args.batch_size) % 50 == 0:
                elapsed = time.time() - t0
                eta_min = (elapsed / (end + 1)) * (N - end) / 60
                print(f'  {end}/{N}  ({elapsed/60:.1f} min elapsed, ETA {eta_min:.1f} min)')

    j_out_path = args.out_joints if os.path.isabs(args.out_joints) else os.path.join(PROJECT_ROOT, args.out_joints)
    r_out_path = args.out_rot if os.path.isabs(args.out_rot) else os.path.join(PROJECT_ROOT, args.out_rot)
    np.save(j_out_path, joints_out)
    np.save(r_out_path, rot_out)
    print(f'\nSaved joints to: {j_out_path}')
    print(f'Saved rotations to: {r_out_path}')
    print(f'Total time: {(time.time()-t0)/60:.1f} min')


if __name__ == '__main__':
    main()
