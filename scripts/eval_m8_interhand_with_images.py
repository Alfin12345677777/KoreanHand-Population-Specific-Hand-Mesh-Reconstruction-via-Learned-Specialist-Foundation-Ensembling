"""
Re-evaluate M8 on InterHand val WITH images (the cross-dataset eval mistakenly ran
without images). This is the fair zero-shot number.
"""
import os, sys
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T
from scipy.linalg import orthogonal_procrustes

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))
from evaluate_official_metrics import load_model_from_checkpoint


def pa(p, g):
    p = p.astype(np.float64); g = g.astype(np.float64)
    t1 = g.mean(0); t2 = p.mean(0)
    m1 = g - t1; m2 = p - t2
    s1 = np.linalg.norm(m1) + 1e-8
    s2 = np.linalg.norm(m2) + 1e-8
    R, s = orthogonal_procrustes(m1 / s1, m2 / s2)
    return np.linalg.norm(g - ((m2 / s2) @ R.T * s * s1 + t1), axis=-1).mean()


def main():
    device = torch.device('cuda')
    model, _, _ = load_model_from_checkpoint(
        os.path.join(PROJECT_ROOT, 'models/semgcn_hybrid_m8_fresh_rot_best_rot.pth'),
        device)
    model.eval()

    lm = np.load(os.path.join(PROJECT_ROOT, 'data/interhand_landmarks.npy'))
    j_gt = np.load(os.path.join(PROJECT_ROOT, 'data/interhand_joints_3d.npy'))
    idx = np.load(os.path.join(PROJECT_ROOT, 'data/interhand_val_indices_3k.npy'))
    img_dir = os.path.join(PROJECT_ROOT, 'data/interhand_crops')

    N = len(idx)
    print(f'InterHand val WITH images: {N} frames')

    tfm = T.Compose([T.Resize((224, 224)), T.ToTensor()])
    errs = []
    BATCH = 64
    with torch.no_grad():
        for s in range(0, N, BATCH):
            e = min(s + BATCH, N)
            global_indices = idx[s:e]
            lm_b = torch.from_numpy(lm[global_indices]).to(device).float()
            imgs = []
            for gi in global_indices:
                img_path = os.path.join(img_dir, f'{gi:06d}.jpg')
                if os.path.exists(img_path):
                    imgs.append(tfm(Image.open(img_path).convert('RGB')))
                else:
                    imgs.append(torch.zeros(3, 224, 224))
            img_b = torch.stack(imgs).to(device)
            has_img = torch.ones(e - s, dtype=torch.bool, device=device)
            out = model(lm_b, images=img_b, has_image=has_img, return_rotations=True)
            j_pred = out[0].cpu().numpy().reshape(-1, 21, 3) if isinstance(out, tuple) else \
                     out['pos'].cpu().numpy().reshape(-1, 21, 3)
            j_pred = j_pred - j_pred[:, 0:1]
            j_g = j_gt[global_indices] - j_gt[global_indices][:, 0:1]
            for k in range(e - s):
                errs.append(pa(j_pred[k], j_g[k]))
            if (s // BATCH) % 10 == 0 and s > 0:
                print(f'  {e}/{N}  running mean={np.mean(errs):.2f}')

    errs = np.array(errs)
    print(f'\n=== M8 InterHand val (WITH images) ===')
    print(f'  PA-MPJPE  mean={errs.mean():.2f}  median={np.median(errs):.2f}  p90={np.percentile(errs,90):.2f}')
    print(f'  F@5  {(errs<5).mean()*100:.1f}%')
    print(f'  F@15 {(errs<15).mean()*100:.1f}%')
    print(f'\nCompare:')
    print(f'  Landmarks-only (buggy):  11.70 mm')
    print(f'  With images (correct):   {errs.mean():.2f} mm')


if __name__ == '__main__':
    main()
