"""
eval_hamer_korean_ft.py
========================
Evaluate fine-tuned HaMeR (Korean head-FT) on the 3000-sample Korean test bundle.
Produces the fair-comparison number for the paper:

  HaMeR (head-FT Korean)  vs  Our M3 ensemble

Both have seen Korean training data; both evaluated on held-out 15-subject test.

Usage:
  CUDA_VISIBLE_DEVICES=0 hamer_venv/bin/python scripts/eval_hamer_korean_ft.py \\
      --ckpt models/hamer_head_finetuned_korean_ep3.ckpt
"""
import os, sys, json, argparse
import numpy as np
import torch
import cv2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAMER_ROOT = os.path.join(PROJECT_ROOT, 'hamer_repo')
sys.path.insert(0, HAMER_ROOT)
os.chdir(HAMER_ROOT)

from hamer.models import load_hamer

DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'aihub_korean_test')


def preprocess(img_bgr, target_size):
    img_resized = cv2.resize(img_bgr, (target_size, target_size), cv2.INTER_LINEAR)
    img_rgb = img_resized[:, :, ::-1].copy()
    img_tensor = torch.from_numpy(img_rgb).float().permute(2, 0, 1)
    img_tensor = (img_tensor / 255.0 - 0.5) * 2.0
    return img_tensor


def pa_mpjpe(p, g):
    p = p - p.mean(0); g = g - g.mean(0)
    sp, sg = np.linalg.norm(p), np.linalg.norm(g)
    if sp < 1e-8 or sg < 1e-8: return 0.0
    H = (p/sp).T @ (g/sg)
    U, S, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    s = S.sum() * sg / sp
    return float(np.linalg.norm(s * (p @ R.T) - g, axis=-1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=False, default=None,
                    help='Fine-tuned HaMeR ckpt; if None, use pretrained zero-shot')
    ap.add_argument('--batch-size', type=int, default=16)
    args = ap.parse_args()

    device = torch.device('cuda')
    print('Loading HaMeR...')
    model, model_cfg = load_hamer('_DATA/hamer_ckpts/checkpoints/hamer.ckpt')
    model.to(device).eval()

    label = 'HaMeR-zero-shot'
    # FIX: os.chdir(HAMER_ROOT) at import changes CWD; resolve --ckpt against PROJECT_ROOT.
    ckpt_path = args.ckpt
    if ckpt_path and not os.path.isabs(ckpt_path):
        ckpt_path = os.path.join(PROJECT_ROOT, ckpt_path)
    if ckpt_path and os.path.exists(ckpt_path):
        print(f'Loading fine-tuned weights from {ckpt_path}')
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
        result = model.load_state_dict(sd, strict=False)
        print(f'  Missing keys (first 3): {result.missing_keys[:3]}')
        print(f'  Unexpected keys (first 3): {result.unexpected_keys[:3]}')
        n_mano_loaded = sum(1 for k in sd if k.startswith('mano_head.'))
        print(f'  mano_head keys in loaded ckpt: {n_mano_loaded}')
        label = f'HaMeR-head-FT-Korean ({os.path.basename(ckpt_path)})'
    elif ckpt_path:
        print(f'WARNING: --ckpt {ckpt_path} does NOT exist — using zero-shot instead!')

    j3d_gt = np.load(os.path.join(DATA_DIR, 'joints3d_mm.npy')).astype(np.float32)
    j3d_wr = j3d_gt - j3d_gt[:, 0:1]
    N = len(j3d_gt)
    img_dir = os.path.join(DATA_DIR, 'rgb')

    print(f'Evaluating on {N} Korean test samples...')
    errs = []
    with torch.no_grad():
        for start in range(0, N, args.batch_size):
            end = min(start + args.batch_size, N)
            batch_imgs = []
            for i in range(start, end):
                img = cv2.imread(os.path.join(img_dir, f'{i:06d}.jpg'))
                batch_imgs.append(preprocess(img, model_cfg.MODEL.IMAGE_SIZE))
            batch = {'img': torch.stack(batch_imgs).to(device)}
            out = model(batch)
            j_pred = out['pred_keypoints_3d'].cpu().numpy() * 1000.0  # m -> mm
            j_pred = j_pred - j_pred[:, 0:1]
            for k in range(len(j_pred)):
                errs.append(pa_mpjpe(j_pred[k], j3d_wr[start+k]))
            if start % 320 == 0:
                print(f'  {start+len(j_pred)}/{N}: running PA-MPJPE = {np.mean(errs):.2f} mm')

    print(f'\n=== {label} on Korean test (N={N}) ===')
    print(f'  PA-MPJPE: {np.mean(errs):.2f} mm  (median {np.median(errs):.2f}, p90 {np.percentile(errs, 90):.2f})')

    # Append to ablation table
    out_json = os.path.join(PROJECT_ROOT, 'outputs', 'hamer_korean_ablation.json')
    entries = []
    if os.path.exists(out_json):
        entries = json.load(open(out_json))
    entries.append({
        'label': label,
        'ckpt': args.ckpt or 'pretrained',
        'mean_mm': float(np.mean(errs)),
        'median_mm': float(np.median(errs)),
        'p90_mm': float(np.percentile(errs, 90)),
        'n_samples': N,
    })
    with open(out_json, 'w') as f:
        json.dump(entries, f, indent=2)
    print(f'  Saved -> {out_json}')


if __name__ == '__main__':
    main()
