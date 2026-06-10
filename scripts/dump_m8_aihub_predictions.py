"""
dump_m8_aihub_predictions.py
=============================
Run M8 (our small specialist) on all 92K AIHub training images.
Save predicted joints + rotation matrices for M10f ensemble-distillation.
"""
import os, sys, argparse
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))
from evaluate_official_metrics import load_model_from_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='models/semgcn_hybrid_m8_fresh_rot_best_rot.pth')
    ap.add_argument('--bundle', default='data/aihub_korean_train_150k')
    ap.add_argument('--out-joints', default='data/m8_aihub_joints.npy')
    ap.add_argument('--out-rot', default='data/m8_aihub_rotations.npy')
    ap.add_argument('--batch-size', type=int, default=64)
    args = ap.parse_args()

    device = torch.device('cuda')
    print(f'Loading {args.checkpoint}...')
    model, ck, ck_name = load_model_from_checkpoint(args.checkpoint, device)
    model.eval()

    bundle = os.path.join(PROJECT_ROOT, args.bundle)
    lm_flat = np.load(os.path.join(bundle, 'landmarks2d.npy')).astype(np.float32)
    img_dir = os.path.join(bundle, 'rgb')
    N = len(lm_flat)
    print(f'AIHub training: {N} frames')

    transform = T.Compose([T.Resize((224, 224)), T.ToTensor()])
    j_pred_all = np.zeros((N, 21, 3), dtype=np.float32)
    rot_pred_all = np.zeros((N, 16, 3, 3), dtype=np.float32)

    import time
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, N, args.batch_size):
            e = min(s + args.batch_size, N)
            lm_b = torch.from_numpy(lm_flat[s:e]).to(device)
            imgs = []
            for i in range(s, e):
                img = Image.open(os.path.join(img_dir, f'{i:06d}.jpg')).convert('RGB')
                imgs.append(transform(img))
            img_b = torch.stack(imgs).to(device)
            has_img = torch.ones(e - s, dtype=torch.bool, device=device)
            pos, rot = model(lm_b, images=img_b, has_image=has_img, return_rotations=True)
            j_pred_all[s:e] = pos.cpu().numpy().reshape(-1, 21, 3)
            rot_pred_all[s:e] = rot.cpu().numpy()
            if (s // args.batch_size) % 30 == 0:
                elapsed = time.time() - t0
                eta_min = (elapsed / (e + 1)) * (N - e) / 60
                print(f'  {e}/{N}  elapsed {elapsed:.0f}s  ETA {eta_min:.1f} min')

    out_j = args.out_joints if os.path.isabs(args.out_joints) else os.path.join(PROJECT_ROOT, args.out_joints)
    out_r = args.out_rot if os.path.isabs(args.out_rot) else os.path.join(PROJECT_ROOT, args.out_rot)
    np.save(out_j, j_pred_all)
    np.save(out_r, rot_pred_all)
    print(f'\nSaved joints to: {out_j}  shape={j_pred_all.shape}')
    print(f'Saved rotations to: {out_r}  shape={rot_pred_all.shape}')
    print(f'Total time: {(time.time()-t0)/60:.1f} min')


if __name__ == '__main__':
    main()
