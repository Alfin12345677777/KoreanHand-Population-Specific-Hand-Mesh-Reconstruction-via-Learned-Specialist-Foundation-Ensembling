"""
dump_korean_predictions_hamer.py
=================================
Run HaMeR (zero-shot or Korean-FT) on Korean test, save per-image predictions
in the same format as dump_korean_predictions.py (our model). Enables ensemble.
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

_KO = np.load(os.path.join(PROJECT_ROOT, 'models', 'korean_mano_template.npz'), allow_pickle=True)
KO_V = np.array(_KO['v_template'], dtype=np.float32)
KO_W = np.array(_KO['weights'], dtype=np.float32)
KO_J = np.array(_KO['J'], dtype=np.float32)
_FK_PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]


def korean_lbs_one(rot_16x3x3):
    rot = rot_16x3x3.astype(np.float64)
    rj = KO_J.astype(np.float64)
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
    v_h = np.hstack([KO_V.astype(np.float64), np.ones((len(KO_V), 1))])
    posed = np.zeros_like(KO_V, dtype=np.float64)
    for j in range(16):
        posed += KO_W[:, j:j+1].astype(np.float64) * (skin[j] @ v_h.T).T[:, :3]
    return posed.astype(np.float32)


def proc_dist(p, g):
    from scipy.linalg import orthogonal_procrustes
    p = p.astype(np.float64); g = g.astype(np.float64)
    t1=g.mean(0); t2=p.mean(0); m1=g-t1; m2=p-t2
    s1=np.linalg.norm(m1)+1e-8; s2=np.linalg.norm(m2)+1e-8
    R,s = orthogonal_procrustes(m1/s1, m2/s2)
    p_al = (m2/s2)@R.T*s*s1+t1
    return np.linalg.norm(g-p_al, axis=-1)


def preprocess(img_bgr, target_size):
    img_resized = cv2.resize(img_bgr, (target_size, target_size), cv2.INTER_LINEAR)
    img_rgb = img_resized[:, :, ::-1].copy()
    t = torch.from_numpy(img_rgb).float().permute(2, 0, 1)
    return (t / 255.0 - 0.5) * 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=None, help='HaMeR-FT ckpt; None = zero-shot')
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-samples', type=int, default=3000)
    args = ap.parse_args()

    device = torch.device('cuda')
    print('Loading HaMeR...')
    model, model_cfg = load_hamer('_DATA/hamer_ckpts/checkpoints/hamer.ckpt')
    model.to(device).eval()
    label = 'HaMeR-zero-shot'
    if args.ckpt:
        ckpt_path = args.ckpt if os.path.isabs(args.ckpt) else os.path.join(PROJECT_ROOT, args.ckpt)
        if os.path.exists(ckpt_path):
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            sd = ck['state_dict'] if 'state_dict' in ck else ck
            model.load_state_dict(sd, strict=False)
            label = os.path.basename(ckpt_path)
            print(f'Loaded {label}')

    DATA = os.path.join(PROJECT_ROOT, 'data', 'aihub_korean_test')
    j3d_gt_all = np.load(os.path.join(DATA, 'joints3d_mm.npy')).astype(np.float32)  # (N, 21, 3) mm
    rot_gt_all = np.load(os.path.join(DATA, 'rotations.npy')).astype(np.float32)    # (N, 16, 3, 3)
    img_dir = os.path.join(DATA, 'rgb')
    N = min(args.n_samples, len(j3d_gt_all))
    print(f'Processing {N} Korean test samples (label: {label})...')

    # Build GT mesh in mm via Korean LBS with GT rotations
    print('Building GT meshes via Korean LBS...')
    v_gt_all = np.zeros((N, 778, 3), dtype=np.float32)
    for i in range(N):
        v_gt_all[i] = korean_lbs_one(rot_gt_all[i]) * 1000.0  # mm
    j_gt = j3d_gt_all[:N] - j3d_gt_all[:N, 0:1]

    j_pred_all = np.zeros((N, 21, 3), dtype=np.float32)
    v_pred_all = np.zeros((N, 778, 3), dtype=np.float32)
    rot_pred_all = np.zeros((N, 16, 3, 3), dtype=np.float32)

    BATCH = 16
    with torch.no_grad():
        for s in range(0, N, BATCH):
            e = min(s + BATCH, N)
            batch_imgs = [preprocess(cv2.imread(os.path.join(img_dir, f'{i:06d}.jpg')),
                                     model_cfg.MODEL.IMAGE_SIZE) for i in range(s, e)]
            batch = {'img': torch.stack(batch_imgs).to(device)}
            out = model(batch)
            j_pred = out['pred_keypoints_3d'].cpu().numpy() * 1000.0  # mm
            j_pred = j_pred - j_pred[:, 0:1]
            go = out['pred_mano_params']['global_orient'].cpu().numpy()
            hp = out['pred_mano_params']['hand_pose'].cpu().numpy()
            R_pred = np.concatenate([go, hp], axis=1)
            # Wrist sanitize (HaMeR camera-frame wrist)
            R_pred[:, 0] = np.eye(3, dtype=np.float32)

            for k in range(e - s):
                v = korean_lbs_one(R_pred[k]) * 1000.0  # mm
                # wrist-center (verts have no joint 0; use mean shift to match scale)
                v_pred_all[s+k] = v - v[0:1] if False else v  # already wrist-centered via LBS construction
            j_pred_all[s:e] = j_pred
            rot_pred_all[s:e] = R_pred
            if (s // BATCH) % 30 == 0 and s > 0:
                print(f'  {e}/{N}')

    print('Computing per-image errors...')
    pa_mpjpe = np.array([proc_dist(j_pred_all[i], j_gt[i]).mean() for i in range(N)])
    pa_mpvpe = np.array([proc_dist(v_pred_all[i], v_gt_all[i]).mean() for i in range(N)])

    print(f'\n=== {label} (N={N}) ===')
    print(f'  PA-MPJPE  mean={pa_mpjpe.mean():.2f}  median={np.median(pa_mpjpe):.2f}  p90={np.percentile(pa_mpjpe,90):.2f}')
    print(f'  PA-MPVPE  mean={pa_mpvpe.mean():.2f}  median={np.median(pa_mpvpe):.2f}  p90={np.percentile(pa_mpvpe,90):.2f}')
    print(f'  F@5  joints={(pa_mpjpe<5).mean()*100:.1f}%   verts={(pa_mpvpe<5).mean()*100:.1f}%')
    print(f'  F@15 joints={(pa_mpjpe<15).mean()*100:.1f}%  verts={(pa_mpvpe<15).mean()*100:.1f}%')

    out_path = args.out if os.path.isabs(args.out) else os.path.join(PROJECT_ROOT, args.out)
    np.savez(out_path,
             joints_pred=j_pred_all,
             verts_pred=v_pred_all,
             rot_pred=rot_pred_all,
             joints_gt=j_gt,
             verts_gt=v_gt_all,
             pa_mpjpe_per_image=pa_mpjpe,
             pa_mpvpe_per_image=pa_mpvpe)
    print(f'Saved -> {out_path}')


if __name__ == '__main__':
    main()
