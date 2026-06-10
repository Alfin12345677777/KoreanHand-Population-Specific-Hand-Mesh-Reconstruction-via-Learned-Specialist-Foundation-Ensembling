"""
eval_on_korean_test.py
======================
Evaluate a HybridRGBGCN checkpoint on the AIHub 71647 Korean test bundle
(built by preprocess_aihub_71647.py). Reports PA-MPJPE / raw MPJPE on Korean
hands. This is the Track A main-paper metric.

Usage:
  my_venv/bin/python scripts/eval_on_korean_test.py \
      --checkpoint models/semgcn_hybrid_v40_dual_distill_best_rot.pth \
      --bundle data/aihub_korean_test
"""
import os, sys, json, argparse, time
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_official_metrics import load_model_from_checkpoint, procrustes_align


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--bundle', default='data/aihub_korean_test')
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--no-images', action='store_true')
    ap.add_argument('--zero-landmarks', action='store_true',
                    help='Replace 2D landmark input with zeros. Tests whether the 2D input '
                         'is load-bearing (i.e., the SemGCN branch is doing real work).')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, ck, ck_name = load_model_from_checkpoint(args.checkpoint, device)

    lm = np.load(os.path.join(args.bundle, 'landmarks2d.npy')).astype(np.float32)  # (N,42)
    gt = np.load(os.path.join(args.bundle, 'joints3d_mm.npy')).astype(np.float32)  # (N,21,3)
    rgb_dir = os.path.join(args.bundle, 'rgb')
    N = len(lm)
    has_rgb = os.path.isdir(rgb_dir) and not args.no_images
    print(f'Korean test bundle: {N} frames | images={"on" if has_rgb else "off"}')

    pa, raw = [], []
    n_batches = (N + args.batch_size - 1) // args.batch_size
    t0 = time.time()
    for bi in range(n_batches):
        sl = slice(bi * args.batch_size, (bi + 1) * args.batch_size)
        lm_b = torch.from_numpy(lm[sl]).to(device)
        if args.zero_landmarks:
            lm_b = torch.zeros_like(lm_b)
        idxs = range(bi * args.batch_size, min((bi + 1) * args.batch_size, N))
        if has_rgb:
            imgs, flags = [], []
            for i in idxs:
                p = os.path.join(rgb_dir, f'{i:06d}.jpg')
                if os.path.exists(p):
                    imgs.append(T.ToTensor()(Image.open(p).convert('RGB')))
                    flags.append(True)
                else:
                    imgs.append(torch.zeros(3, 224, 224)); flags.append(False)
            img_b = torch.stack(imgs).to(device)
            hi_b = torch.tensor(flags).to(device)
        else:
            img_b = torch.zeros(len(list(idxs)), 3, 224, 224).to(device)
            hi_b = torch.zeros(len(list(idxs)), dtype=torch.bool).to(device)

        with torch.no_grad():
            out = model(lm_b, images=img_b, has_image=hi_b, return_rotations=True)
            pos = out[0].cpu().numpy().reshape(-1, 21, 3)

        for k, i in enumerate(idxs):
            pj, gj = pos[k], gt[i]
            raw.append(np.linalg.norm(pj - gj, axis=1).mean())
            pa.append(np.linalg.norm(procrustes_align(pj, gj) - gj, axis=1).mean())

    pa, raw = np.array(pa), np.array(raw)
    print(f'\n=== {ck_name} on Korean test (N={N}, {time.time()-t0:.1f}s) ===')
    print(f'  PA-MPJPE : {pa.mean():6.2f} mm   (median {np.median(pa):.2f}, p90 {np.percentile(pa,90):.2f})')
    print(f'  Raw MPJPE: {raw.mean():6.2f} mm')
    out_json = os.path.join(args.bundle, f'metrics_{ck_name}.json')
    json.dump(dict(checkpoint=ck_name, n=N, pa_mpjpe_mm=float(pa.mean()),
                   raw_mpjpe_mm=float(raw.mean()), pa_median=float(np.median(pa))),
              open(out_json, 'w'), indent=1)
    print(f'  saved {out_json}')


if __name__ == '__main__':
    main()
