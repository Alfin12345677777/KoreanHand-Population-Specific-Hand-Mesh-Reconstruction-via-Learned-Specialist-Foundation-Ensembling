"""
eval_korean_mediapipe2d.py
==========================
DEPLOYMENT-REALISTIC ablation: replace GT 2D with MediaPipe-detected 2D on the
Korean test set. Answers the reviewer attack: "you used GT 2D as input — what
about real-world detected 2D?"

For each test image:
  1. Run MediaPipe Hands to detect 21 2D landmarks
  2. Normalize using our convention (wrist-center, /||wrist->mid_tip||, clip +-5)
  3. Run model with detected 2D + RGB
  4. PA-MPJPE vs GT 3D

Drops the comparison rows: GT 2D (baseline) / MP 2D (deployment) / no-detection rate.

Usage:
  my_venv/bin/python scripts/eval_korean_mediapipe2d.py \
      --checkpoint models/semgcn_hybrid_v42b_unfrozen_fixed_best_rot.pth
"""
import os, sys, json, time, argparse
import numpy as np
import torch
import cv2
from PIL import Image
from torchvision import transforms as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_official_metrics import load_model_from_checkpoint, procrustes_align

MP_MID_TIP = 12


def normalize_2d(px):
    """(21,2) px -> (42,) wrist-centered, scaled by wrist->middle_tip, clipped."""
    lm = px.astype(np.float64).copy()
    lm -= lm[0:1]
    s = np.linalg.norm(lm[MP_MID_TIP])
    if s < 1e-6:
        s = 1.0
    return np.clip((lm / s).reshape(-1), -5.0, 5.0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--bundle', default='data/aihub_korean_test')
    ap.add_argument('--batch-size', type=int, default=128)
    args = ap.parse_args()

    import mediapipe as mp
    from mediapipe.tasks import python as mp_py
    from mediapipe.tasks.python import vision as mp_vis
    base_options = mp_py.BaseOptions(model_asset_path='hand_landmarker.task')
    hands_opts = mp_vis.HandLandmarkerOptions(
        base_options=base_options, num_hands=1, min_hand_detection_confidence=0.3)
    hands_det = mp_vis.HandLandmarker.create_from_options(hands_opts)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, ck, ck_name = load_model_from_checkpoint(args.checkpoint, device)

    gt = np.load(os.path.join(args.bundle, 'joints3d_mm.npy')).astype(np.float32)
    rgb_dir = os.path.join(args.bundle, 'rgb')
    N = len(gt)
    print(f'Korean test: {N} frames')

    # Pass 1 — detect MediaPipe 2D on every crop. The crops are 224x224 with the
    # hand reasonably centered, which is MediaPipe's sweet spot.
    print('Running MediaPipe Hands on all crops...')
    detected_lm = np.zeros((N, 42), dtype=np.float32)
    detected_mask = np.zeros(N, dtype=bool)
    t0 = time.time()
    for i in range(N):
        img_bgr = cv2.imread(os.path.join(rgb_dir, f'{i:06d}.jpg'))
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = hands_det.detect(mp_img)
        if res.hand_landmarks:
            lm21 = res.hand_landmarks[0]
            px = np.array([(p.x * 224, p.y * 224) for p in lm21], dtype=np.float32)
            detected_lm[i] = normalize_2d(px)
            detected_mask[i] = True
        if i % 500 == 0 and i > 0:
            print(f'  {i}/{N}  detected so far: {detected_mask[:i+1].sum()} ({100*detected_mask[:i+1].mean():.1f}%)')
    print(f'MediaPipe detection: {detected_mask.sum()}/{N} ({100*detected_mask.mean():.1f}%) in {time.time()-t0:.0f}s')

    # Pass 2 — run model with detected 2D + RGB
    gt_lm = np.load(os.path.join(args.bundle, 'landmarks2d.npy')).astype(np.float32)

    def run(lm_in, label, only_detected=False):
        pa, raw = [], []
        for bi in range(0, N, args.batch_size):
            sl = slice(bi, min(bi + args.batch_size, N))
            lm_b = torch.from_numpy(lm_in[sl]).to(device)
            imgs = []
            for i in range(sl.start, sl.stop):
                p = os.path.join(rgb_dir, f'{i:06d}.jpg')
                imgs.append(T.ToTensor()(Image.open(p).convert('RGB')))
            img_b = torch.stack(imgs).to(device)
            hi_b = torch.ones(len(imgs), dtype=torch.bool).to(device)
            with torch.no_grad():
                out = model(lm_b, images=img_b, has_image=hi_b, return_rotations=True)
                pos = out[0].cpu().numpy().reshape(-1, 21, 3)
            for k, i in enumerate(range(sl.start, sl.stop)):
                if only_detected and not detected_mask[i]:
                    continue
                pj, gj = pos[k], gt[i]
                raw.append(np.linalg.norm(pj - gj, axis=1).mean())
                pa.append(np.linalg.norm(procrustes_align(pj, gj) - gj, axis=1).mean())
        pa, raw = np.array(pa), np.array(raw)
        print(f'  {label:30s}  N={len(pa):4d}  PA-MPJPE={pa.mean():6.2f} (med {np.median(pa):.2f}, p90 {np.percentile(pa,90):.2f}) | Raw={raw.mean():.2f}')
        return pa.mean(), raw.mean(), len(pa)

    print(f'\n=== {ck_name} ===')
    a_pa, a_raw, _ = run(gt_lm, 'A. GT 2D + RGB (paper baseline)')
    b_pa, b_raw, b_n = run(detected_lm, 'B. MediaPipe 2D + RGB (all)')
    c_pa, c_raw, c_n = run(detected_lm, 'C. MediaPipe 2D + RGB (detected only)', only_detected=True)

    res = dict(checkpoint=ck_name, n=N,
               gt_2d=dict(pa=float(a_pa), raw=float(a_raw)),
               mediapipe_2d_all=dict(pa=float(b_pa), raw=float(b_raw)),
               mediapipe_2d_detected=dict(pa=float(c_pa), raw=float(c_raw), n=int(c_n)),
               detection_rate=float(detected_mask.mean()))
    out = os.path.join(args.bundle, f'metrics_mediapipe_{ck_name}.json')
    json.dump(res, open(out, 'w'), indent=1)
    print(f'\n  saved {out}')


if __name__ == '__main__':
    main()
