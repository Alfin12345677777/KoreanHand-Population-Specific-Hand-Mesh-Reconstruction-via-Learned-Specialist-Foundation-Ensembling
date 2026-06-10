"""
eval_hamer_on_korean.py
=======================
Zero-shot HaMeR baseline on the AIHub 71647 Korean test bundle.
HaMeR was trained on FreiHAND/etc (Western) and never saw AIHub -> fair zero-shot.

Run with the HaMeR venv:
  CUDA_VISIBLE_DEVICES=0 hamer_venv/bin/python scripts/eval_hamer_on_korean.py \
      --bundle data/aihub_korean_test
"""
import os, sys, json, argparse
import numpy as np
import torch
import cv2
from tqdm import tqdm

PROJECT_ROOT = '/home/user/Documents/Handpose_project'
HAMER_ROOT = os.path.join(PROJECT_ROOT, 'hamer_repo')
os.chdir(HAMER_ROOT)
from hamer.models import load_hamer

BATCH = 32


def preprocess(img_bgr, target_size=256):
    img = cv2.resize(img_bgr, (target_size, target_size), cv2.INTER_LINEAR)
    rgb = img[:, :, ::-1].copy()
    t = torch.from_numpy(rgb).float().permute(2, 0, 1)
    return (t / 255.0 - 0.5) * 2.0


def pa_mpjpe(pred, gt):
    errs = []
    for i in range(len(pred)):
        p = pred[i] - pred[i].mean(0); g = gt[i] - gt[i].mean(0)
        sp, sg = np.linalg.norm(p), np.linalg.norm(g)
        if sp < 1e-8 or sg < 1e-8:
            continue
        H = (p / sp).T @ (g / sg)
        U, S, Vt = np.linalg.svd(H)
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        s = S.sum() * sg / sp
        errs.append(np.linalg.norm(s * (p @ R.T) - g, axis=-1).mean())
    return float(np.mean(errs)), errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', default=os.path.join(PROJECT_ROOT, 'data/aihub_korean_test'))
    args = ap.parse_args()
    bundle = args.bundle if os.path.isabs(args.bundle) else os.path.join(PROJECT_ROOT, args.bundle)

    device = torch.device('cuda')
    print('Loading HaMeR...')
    model, cfg = load_hamer('_DATA/hamer_ckpts/checkpoints/hamer.ckpt')
    model.eval().to(device)
    sz = cfg.MODEL.IMAGE_SIZE

    gt = np.load(os.path.join(bundle, 'joints3d_mm.npy')).astype(np.float32)  # (N,21,3) wrist-centered mm
    gt = gt - gt[:, 0:1]
    rgb_dir = os.path.join(bundle, 'rgb')
    N = len(gt)
    print(f'Korean test: {N} frames')

    preds = []
    with torch.no_grad():
        for start in tqdm(range(0, N, BATCH)):
            end = min(start + BATCH, N)
            imgs = []
            for i in range(start, end):
                im = cv2.imread(os.path.join(rgb_dir, f'{i:06d}.jpg'))
                imgs.append(preprocess(im, sz))
            out = model({'img': torch.stack(imgs).to(device)})
            j = out['pred_keypoints_3d'].cpu().numpy() * 1000.0  # m->mm
            j = j - j[:, 0:1]
            preds.append(j)
    preds = np.concatenate(preds, 0)

    pa, errs = pa_mpjpe(preds, gt)
    raw = float(np.linalg.norm(preds - gt, axis=-1).mean())
    errs = np.array(errs)
    print(f'\n=== HaMeR zero-shot on Korean test (N={N}) ===')
    print(f'  PA-MPJPE : {pa:6.2f} mm  (median {np.median(errs):.2f}, p90 {np.percentile(errs,90):.2f})')
    print(f'  Raw MPJPE: {raw:6.2f} mm')
    out_json = os.path.join(bundle, 'metrics_hamer_zeroshot.json')
    json.dump(dict(method='HaMeR_zeroshot', n=N, pa_mpjpe_mm=pa, raw_mpjpe_mm=raw,
                   pa_median=float(np.median(errs))), open(out_json, 'w'), indent=1)
    print(f'  saved {out_json}')


if __name__ == '__main__':
    main()
