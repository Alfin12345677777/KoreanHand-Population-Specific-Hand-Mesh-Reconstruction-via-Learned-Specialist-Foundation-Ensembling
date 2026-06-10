"""
dump_korean_predictions.py
===========================
Run our HybridRGBGCN on Korean test set, save per-image verts + joints + errors
to .npz. Mirrors eval_mesh_korean.py but persists predictions so we can build
ensembles later.

Usage:
  CUDA_VISIBLE_DEVICES=1 my_venv/bin/python scripts/dump_korean_predictions.py \
      --checkpoint models/semgcn_hybrid_m8_fresh_rot_best_rot.pth \
      --out outputs/korean_pred_m8.npz
"""
import os, sys, json, argparse, pickle, time
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))
from evaluate_official_metrics import load_model_from_checkpoint
from train_hybrid_rgb_gcn import fk_batch_transforms, lbs_batch

_KO = np.load(os.path.join(PROJECT_ROOT, 'models', 'korean_mano_template.npz'))
KO_V = torch.from_numpy(np.asarray(_KO['v_template'], dtype=np.float32))
KO_W = torch.from_numpy(np.asarray(_KO['weights'],    dtype=np.float32))
KO_J = torch.from_numpy(np.asarray(_KO['J'],          dtype=np.float32))


def proc_dist(p, g):
    p = p.astype(np.float64); g = g.astype(np.float64)
    t1=g.mean(0); t2=p.mean(0); m1=g-t1; m2=p-t2
    s1=np.linalg.norm(m1)+1e-8; s2=np.linalg.norm(m2)+1e-8
    from scipy.linalg import orthogonal_procrustes
    R,s = orthogonal_procrustes(m1/s1, m2/s2)
    p_al = (m2/s2)@R.T*s*s1+t1
    return np.linalg.norm(g-p_al, axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--bundle', default='data/aihub_korean_test')
    ap.add_argument('--batch-size', type=int, default=64)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    model, ck, ck_name = load_model_from_checkpoint(args.checkpoint, device)
    model.eval()
    ko_v = KO_V.to(device); ko_w = KO_W.to(device); ko_j = KO_J.to(device)

    # Load Korean test bundle (landmarks2d is already pre-normalized 42-dim)
    bundle = os.path.join(PROJECT_ROOT, args.bundle)
    lm_flat = np.load(os.path.join(bundle, 'landmarks2d.npy')).astype(np.float32)   # (N, 42)
    j3d_gt = np.load(os.path.join(bundle, 'joints3d_mm.npy')).astype(np.float32)   # (N, 21, 3) mm
    rot_gt = np.load(os.path.join(bundle, 'rotations.npy')).astype(np.float32)     # (N, 16, 3, 3)
    img_dir = os.path.join(bundle, 'rgb')
    N = len(lm_flat)
    print(f'Korean test: {N} frames')

    # Build GT meshes via Korean LBS with GT rotations
    print('Building GT meshes from GT rotations via Korean LBS...')
    rot_gt_t = torch.from_numpy(rot_gt).to(device)
    world_T_gt, _ = fk_batch_transforms(rot_gt_t, ko_j)
    v_gt_all = lbs_batch(ko_v, ko_w, world_T_gt, ko_j).cpu().numpy() * 1000.0  # mm
    j_gt = j3d_gt - j3d_gt[:, 0:1]

    # Run model
    print('Predicting on Korean test...')
    transform = T.Compose([T.Resize((224, 224)), T.ToTensor()])
    j_pred_all = np.zeros((N, 21, 3), dtype=np.float32)
    v_pred_all = np.zeros((N, 778, 3), dtype=np.float32)
    rot_pred_all = np.zeros((N, 16, 3, 3), dtype=np.float32)

    with torch.no_grad():
        for s in range(0, N, args.batch_size):
            e = min(s + args.batch_size, N)
            lm_b = torch.from_numpy(lm_flat[s:e]).to(device)
            imgs = []
            for i in range(s, e):
                img = Image.open(os.path.join(img_dir, f'{i:06d}.jpg')).convert('RGB')
                imgs.append(transform(img))
            img_b = torch.stack(imgs).to(device)
            has_img = torch.ones(e-s, dtype=torch.bool, device=device)
            pos, rot = model(lm_b, images=img_b, has_image=has_img, return_rotations=True)
            world_T, _ = fk_batch_transforms(rot, ko_j)
            v_pred = lbs_batch(ko_v, ko_w, world_T, ko_j).cpu().numpy() * 1000.0
            j_pred_all[s:e] = pos.cpu().numpy().reshape(-1, 21, 3)
            v_pred_all[s:e] = v_pred
            rot_pred_all[s:e] = rot.cpu().numpy()

    # Per-image errors (PA-aligned)
    print('Computing per-image errors...')
    pa_mpjpe = np.array([proc_dist(j_pred_all[i], j_gt[i]).mean() for i in range(N)])
    pa_mpvpe = np.array([proc_dist(v_pred_all[i], v_gt_all[i]).mean() for i in range(N)])

    print(f'\n=== {os.path.basename(args.checkpoint)} ===')
    print(f'  PA-MPJPE  mean={pa_mpjpe.mean():.2f}  median={np.median(pa_mpjpe):.2f}  p90={np.percentile(pa_mpjpe,90):.2f}')
    print(f'  PA-MPVPE  mean={pa_mpvpe.mean():.2f}  median={np.median(pa_mpvpe):.2f}  p90={np.percentile(pa_mpvpe,90):.2f}')
    print(f'  F@5  joints={(pa_mpjpe<5).mean()*100:.1f}%   verts={(pa_mpvpe<5).mean()*100:.1f}%')
    print(f'  F@15 joints={(pa_mpjpe<15).mean()*100:.1f}%  verts={(pa_mpvpe<15).mean()*100:.1f}%')

    np.savez(args.out,
             joints_pred=j_pred_all,
             verts_pred=v_pred_all,
             rot_pred=rot_pred_all,
             joints_gt=j_gt,
             verts_gt=v_gt_all,
             pa_mpjpe_per_image=pa_mpjpe,
             pa_mpvpe_per_image=pa_mpvpe)
    print(f'Saved -> {args.out}')


if __name__ == '__main__':
    main()
