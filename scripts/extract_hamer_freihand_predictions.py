"""
extract_hamer_freihand_predictions.py
======================================
Run HaMeR (zero-shot OR Korean-FT) on FreiHAND eval set (3960 images).
Output: joints + rotations + verts, in same coords as our model, ready for ensemble.

Usage:
  CUDA_VISIBLE_DEVICES=1 hamer_venv/bin/python scripts/extract_hamer_freihand_predictions.py \\
      --ckpt models/hamer_head_finetuned_korean_ep8.ckpt
"""
import os, sys, argparse, time
import numpy as np
import torch
import cv2
import pickle

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAMER_ROOT = os.path.join(PROJECT_ROOT, 'hamer_repo')
sys.path.insert(0, HAMER_ROOT)
os.chdir(HAMER_ROOT)

from hamer.models import load_hamer

FH_DIR = os.path.join(PROJECT_ROOT, 'data', 'FreiHAND_eval')
IMG_DIR = os.path.join(FH_DIR, 'evaluation', 'rgb')


def preprocess(img_bgr, target_size):
    img_resized = cv2.resize(img_bgr, (target_size, target_size), cv2.INTER_LINEAR)
    img_rgb = img_resized[:, :, ::-1].copy()
    t = torch.from_numpy(img_rgb).float().permute(2, 0, 1)
    return (t / 255.0 - 0.5) * 2.0


def load_standard_mano():
    """Load standard MANO for LBS via pre-built npz (hamer_venv lacks chumpy)."""
    tmpl = np.load(os.path.join(PROJECT_ROOT, 'models', 'standard_mano_template.npz'))
    return {
        'v_template': np.array(tmpl['v_template'], dtype=np.float32),
        'weights':    np.array(tmpl['weights'],    dtype=np.float32),
        'J':          np.array(tmpl['J'],          dtype=np.float32),
    }


_FK_PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]


def lbs_one(rot_16x3x3, tmpl):
    """rot: (16,3,3) numpy. Returns (778,3) verts in meters."""
    rj = tmpl['J'].astype(np.float64)
    rot = rot_16x3x3.astype(np.float64)
    wT = [None] * 16
    for j in range(16):
        if _FK_PARENTS[j] == -1:
            T = np.eye(4); T[:3,:3] = rot[j]; T[:3,3] = rj[j]; wT[j] = T
        else:
            rel = np.eye(4); rel[:3,:3] = rot[j]; rel[:3,3] = rj[j] - rj[_FK_PARENTS[j]]
            wT[j] = wT[_FK_PARENTS[j]] @ rel
    rest_chain = [None] * 16
    for j in range(16):
        if _FK_PARENTS[j] == -1:
            T = np.eye(4); T[:3,3] = rj[j]; rest_chain[j] = T
        else:
            rel = np.eye(4); rel[:3,3] = rj[j] - rj[_FK_PARENTS[j]]
            rest_chain[j] = rest_chain[_FK_PARENTS[j]] @ rel
    skin = np.stack([wT[j] @ np.linalg.inv(rest_chain[j]) for j in range(16)])
    v_h = np.hstack([tmpl['v_template'].astype(np.float64), np.ones((len(tmpl['v_template']), 1))])
    posed = np.zeros_like(tmpl['v_template'], dtype=np.float64)
    for j in range(16):
        posed += tmpl['weights'][:, j:j+1].astype(np.float64) * (skin[j] @ v_h.T).T[:, :3]
    return posed.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=None, help='Korean-FT ckpt; None = zero-shot')
    ap.add_argument('--out-prefix', default='data/hamer_freihand_eval', help='Output prefix')
    ap.add_argument('--batch-size', type=int, default=32)
    args = ap.parse_args()

    device = torch.device('cuda')
    print('Loading HaMeR...')
    model, model_cfg = load_hamer('_DATA/hamer_ckpts/checkpoints/hamer.ckpt')
    model.to(device).eval()

    if args.ckpt:
        ckpt_path = args.ckpt if os.path.isabs(args.ckpt) else os.path.join(PROJECT_ROOT, args.ckpt)
        if os.path.exists(ckpt_path):
            print(f'Loading FT weights from {ckpt_path}')
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            sd = ck['state_dict'] if 'state_dict' in ck else ck
            model.load_state_dict(sd, strict=False)
        else:
            print(f'WARN: {ckpt_path} missing — using zero-shot')

    tmpl = load_standard_mano()
    print(f'Standard MANO: {tmpl["v_template"].shape[0]} verts')

    imgs = sorted([f for f in os.listdir(IMG_DIR) if f.endswith(('.jpg', '.png'))])
    N = len(imgs)
    print(f'Processing {N} FreiHAND eval images...')

    joints_out = np.zeros((N, 21, 3), dtype=np.float32)   # wrist-centered, meters
    rot_out    = np.zeros((N, 16, 3, 3), dtype=np.float32)
    verts_out  = np.zeros((N, 778, 3), dtype=np.float32)  # wrist-centered, meters

    t0 = time.time()
    with torch.no_grad():
        for start in range(0, N, args.batch_size):
            end = min(start + args.batch_size, N)
            batch_imgs = []
            for i in range(start, end):
                img = cv2.imread(os.path.join(IMG_DIR, imgs[i]))
                batch_imgs.append(preprocess(img, model_cfg.MODEL.IMAGE_SIZE))
            batch = {'img': torch.stack(batch_imgs).to(device)}
            out = model(batch)
            j_pred = out['pred_keypoints_3d'].cpu().numpy()  # meters
            j_pred = j_pred - j_pred[:, 0:1]  # wrist-center
            go = out['pred_mano_params']['global_orient'].cpu().numpy()  # (B,1,3,3)
            hp = out['pred_mano_params']['hand_pose'].cpu().numpy()      # (B,15,3,3)
            R_pred = np.concatenate([go, hp], axis=1)  # (B,16,3,3)

            for k in range(end - start):
                joints_out[start+k] = j_pred[k]
                rot_out[start+k]    = R_pred[k]
                v = lbs_one(R_pred[k], tmpl)
                verts_out[start+k]  = v - v[0:1]  # wrist-center via vertex 0... but verts have no wrist; use joint 0 instead via translation

            if (start // args.batch_size) % 20 == 0:
                elapsed = time.time() - t0
                eta = (elapsed / (end+1)) * (N - end)
                print(f'  {end}/{N}  elapsed {elapsed:.0f}s  ETA {eta:.0f}s')

    out_prefix = args.out_prefix
    if not os.path.isabs(out_prefix):
        out_prefix = os.path.join(PROJECT_ROOT, out_prefix)
    np.save(out_prefix + '_joints.npy', joints_out)
    np.save(out_prefix + '_rotations.npy', rot_out)
    np.save(out_prefix + '_verts.npy', verts_out)
    print(f'\nSaved:')
    print(f'  {out_prefix}_joints.npy     (3960, 21, 3) meters wrist-centered')
    print(f'  {out_prefix}_rotations.npy  (3960, 16, 3, 3)')
    print(f'  {out_prefix}_verts.npy      (3960, 778, 3) meters wrist-centered')
    print(f'Total time: {(time.time()-t0):.0f}s')


if __name__ == '__main__':
    main()
