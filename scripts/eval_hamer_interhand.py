"""
eval_hamer_interhand.py
========================
Evaluate HaMeR (original or fine-tuned variant) on InterHand2.6M val set
(same 3,000-frame random subset our specialist was evaluated on).
"""
import os, sys, argparse
import numpy as np
import torch
import cv2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAMER_ROOT = os.path.join(PROJECT_ROOT, 'hamer_repo')
sys.path.insert(0, HAMER_ROOT)
os.chdir(HAMER_ROOT)

from hamer.models import load_hamer
from scipy.linalg import orthogonal_procrustes


def preprocess(img_bgr, target_size):
    img_resized = cv2.resize(img_bgr, (target_size, target_size), cv2.INTER_LINEAR)
    img_rgb = img_resized[:, :, ::-1].copy()
    t = torch.from_numpy(img_rgb).float().permute(2, 0, 1)
    return (t / 255.0 - 0.5) * 2.0


def pa(p, g):
    p = p.astype(np.float64); g = g.astype(np.float64)
    t1 = g.mean(0); t2 = p.mean(0)
    m1 = g - t1; m2 = p - t2
    s1 = np.linalg.norm(m1) + 1e-8
    s2 = np.linalg.norm(m2) + 1e-8
    R, s = orthogonal_procrustes(m1 / s1, m2 / s2)
    return np.linalg.norm(g - ((m2 / s2) @ R.T * s * s1 + t1), axis=-1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=None, help='None = zero-shot HaMeR')
    ap.add_argument('--out', default='outputs/cross_dataset_hamer_interhand.json')
    ap.add_argument('--label', default='HaMeR-zero-shot')
    args = ap.parse_args()

    device = torch.device('cuda')
    print('Loading HaMeR...')
    model, model_cfg = load_hamer('_DATA/hamer_ckpts/checkpoints/hamer.ckpt')
    model.to(device).eval()
    if args.ckpt:
        ckpt_path = os.path.join(PROJECT_ROOT, args.ckpt) if not os.path.isabs(args.ckpt) else args.ckpt
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ck['state_dict'] if 'state_dict' in ck else ck
        model.load_state_dict(sd, strict=False)
        print(f'Loaded FT weights from {ckpt_path}')

    # Load InterHand val
    img_dir = os.path.join(PROJECT_ROOT, 'data/interhand_crops')
    j_gt_all = np.load(os.path.join(PROJECT_ROOT, 'data/interhand_joints_3d.npy'))
    val_idx = np.load(os.path.join(PROJECT_ROOT, 'data/interhand_val_indices_3k.npy'))
    j_gt = j_gt_all[val_idx]
    N = len(val_idx)
    print(f'InterHand val: {N} frames, label={args.label}')

    errs = []
    BATCH = 16
    with torch.no_grad():
        for s in range(0, N, BATCH):
            e = min(s + BATCH, N)
            batch_imgs = []
            for i in range(s, e):
                img_path = os.path.join(img_dir, f'{val_idx[i]:06d}.jpg')
                img = cv2.imread(img_path)
                if img is None:
                    # missing image, use black
                    img = np.zeros((224, 224, 3), dtype=np.uint8)
                batch_imgs.append(preprocess(img, model_cfg.MODEL.IMAGE_SIZE))
            batch = {'img': torch.stack(batch_imgs).to(device)}
            out = model(batch)
            j_pred = out['pred_keypoints_3d'].cpu().numpy() * 1000.0  # mm
            j_pred = j_pred - j_pred[:, 0:1]
            j_g = j_gt[s:e] - j_gt[s:e][:, 0:1]
            for k in range(e - s):
                errs.append(pa(j_pred[k], j_g[k]))
            if (s // BATCH) % 30 == 0 and s > 0:
                print(f'  {e}/{N}  running mean={np.mean(errs):.2f}')

    errs = np.array(errs)
    print(f'\n=== {args.label} on InterHand2.6M val (N={N}) ===')
    print(f'  PA-MPJPE  mean={errs.mean():.2f}  median={np.median(errs):.2f}  p90={np.percentile(errs,90):.2f}')
    print(f'  F@5  {(errs<5).mean()*100:.1f}%')
    print(f'  F@15 {(errs<15).mean()*100:.1f}%')

    import json
    out_path = os.path.join(PROJECT_ROOT, args.out)
    rec = {
        'label': args.label,
        'ckpt': args.ckpt or 'pretrained',
        'pa_mpjpe_mean': float(errs.mean()),
        'pa_mpjpe_median': float(np.median(errs)),
        'pa_mpjpe_p90': float(np.percentile(errs, 90)),
        'f5_pct': float((errs < 5).mean() * 100),
        'f15_pct': float((errs < 15).mean() * 100),
        'n_samples': N,
    }
    existing = []
    if os.path.exists(out_path):
        existing = json.load(open(out_path))
    existing.append(rec)
    with open(out_path, 'w') as f:
        json.dump(existing, f, indent=2)
    print(f'\nSaved -> {out_path}')


if __name__ == '__main__':
    main()
