"""
eval_hamer_mesh_korean.py
==========================
Compute HaMeR's MESH MPVPE on Korean test, using OUR Korean MANO template
(not standard MANO) for fair vertex-vs-vertex comparison with our models.

Process:
  1. HaMeR predicts 16 MANO rotation matrices per image
  2. We apply those rotations to KOREAN template via LBS (same pipeline as ours)
  3. Compare to GT mesh built from GT rotations via same Korean LBS
  4. Compute PA-aligned vertex MPVPE

This IS the fair mesh comparison HaMeR vs us.
"""
import os, sys, json, argparse
import numpy as np
import torch
import cv2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAMER_ROOT = os.path.join(PROJECT_ROOT, 'hamer_repo')
sys.path.insert(0, HAMER_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))
os.chdir(HAMER_ROOT)

from hamer.models import load_hamer

# Korean MANO LBS — inline (no dependency on our model code)
_KO = np.load(os.path.join(PROJECT_ROOT, 'models', 'korean_mano_template.npz'), allow_pickle=True)
KO_V_TEMPLATE = np.array(_KO['v_template'], dtype=np.float32)
KO_WEIGHTS = np.array(_KO['weights'], dtype=np.float32)
KO_REST_J = np.array(_KO['J'], dtype=np.float32)
KO_FACES = np.array(_KO['faces'], dtype=np.int32)
_FK_PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]


def korean_lbs_batch(rot_b16_torch):
    """rot_b16_torch: (B, 16, 3, 3) torch tensor. Returns (B, 778, 3) numpy in meters."""
    B = rot_b16_torch.shape[0]
    rot = rot_b16_torch.cpu().numpy().astype(np.float64)
    rj = KO_REST_J.astype(np.float64)
    out = np.zeros((B, len(KO_V_TEMPLATE), 3), dtype=np.float64)
    for b in range(B):
        # FK + LBS (functional, matches mesh_pipeline.py exactly)
        wT = [None] * 16
        for j in range(16):
            if _FK_PARENTS[j] == -1:
                T = np.eye(4); T[:3, :3] = rot[b, j]; T[:3, 3] = rj[j]
                wT[j] = T
            else:
                rel = np.eye(4); rel[:3, :3] = rot[b, j]; rel[:3, 3] = rj[j] - rj[_FK_PARENTS[j]]
                wT[j] = wT[_FK_PARENTS[j]] @ rel
        rest_chain = [None] * 16
        for j in range(16):
            if _FK_PARENTS[j] == -1:
                T = np.eye(4); T[:3, 3] = rj[j]
                rest_chain[j] = T
            else:
                rel = np.eye(4); rel[:3, 3] = rj[j] - rj[_FK_PARENTS[j]]
                rest_chain[j] = rest_chain[_FK_PARENTS[j]] @ rel
        skin = np.stack([wT[j] @ np.linalg.inv(rest_chain[j]) for j in range(16)])  # (16, 4, 4)
        v_h = np.hstack([KO_V_TEMPLATE.astype(np.float64), np.ones((len(KO_V_TEMPLATE), 1))])  # (V, 4)
        posed = np.zeros_like(KO_V_TEMPLATE, dtype=np.float64)
        for j in range(16):
            posed += KO_WEIGHTS[:, j:j+1].astype(np.float64) * (skin[j] @ v_h.T).T[:, :3]
        out[b] = posed
    return out  # meters


def preprocess(img_bgr, target_size):
    img_resized = cv2.resize(img_bgr, (target_size, target_size), cv2.INTER_LINEAR)
    img_rgb = img_resized[:, :, ::-1].copy()
    img_tensor = torch.from_numpy(img_rgb).float().permute(2, 0, 1)
    img_tensor = (img_tensor / 255.0 - 0.5) * 2.0
    return img_tensor


def proc_dist(p, g):
    p = p - p.mean(0); g = g - g.mean(0)
    sp, sg = np.linalg.norm(p), np.linalg.norm(g)
    if sp < 1e-8 or sg < 1e-8: return np.zeros(len(p))
    H = (p / sp).T @ (g / sg); U, S, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T; s = S.sum() * sg / sp
    return np.linalg.norm(s * (p @ R.T) - g, axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=None, help='Fine-tuned HaMeR ckpt (relative to project root). None = zero-shot.')
    ap.add_argument('--n-samples', type=int, default=3000)
    args = ap.parse_args()

    device = torch.device('cuda')
    print('Loading HaMeR...')
    model, model_cfg = load_hamer('_DATA/hamer_ckpts/checkpoints/hamer.ckpt')
    model.to(device).eval()

    label = 'HaMeR-zero-shot'
    ckpt_path = args.ckpt
    if ckpt_path and not os.path.isabs(ckpt_path):
        ckpt_path = os.path.join(PROJECT_ROOT, ckpt_path)
    if ckpt_path and os.path.exists(ckpt_path):
        print(f'Loading FT weights from {ckpt_path}')
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
        model.load_state_dict(sd, strict=False)
        label = f'HaMeR-FT ({os.path.basename(ckpt_path)})'

    DATA = os.path.join(PROJECT_ROOT, 'data/aihub_korean_test')
    rot_gt = np.load(os.path.join(DATA, 'rotations.npy')).astype(np.float32)
    img_dir = os.path.join(DATA, 'rgb')
    N = min(args.n_samples, len(rot_gt))

    print(f'Computing HaMeR mesh on {N} Korean test samples (Korean MANO LBS)...')
    mpvpe_all = []
    f5_all = []; f15_all = []
    BATCH = 16
    with torch.no_grad():
        for start in range(0, N, BATCH):
            end = min(start + BATCH, N)
            batch_imgs = []
            for i in range(start, end):
                img = cv2.imread(os.path.join(img_dir, f'{i:06d}.jpg'))
                batch_imgs.append(preprocess(img, model_cfg.MODEL.IMAGE_SIZE))
            batch = {'img': torch.stack(batch_imgs).to(device)}
            out = model(batch)
            go = out['pred_mano_params']['global_orient']  # (B, 1, 3, 3)
            hp = out['pred_mano_params']['hand_pose']      # (B, 15, 3, 3)
            R_pred = torch.cat([go, hp], dim=1).clone()    # (B, 16, 3, 3)
            # Wrist sanitation
            R_pred[:, 0] = torch.eye(3, device=device)
            # GT batch
            R_gt_batch = torch.tensor(rot_gt[start:end], dtype=torch.float32, device=device)

            # Korean LBS (CPU, slower but correct)
            v_pred_b = korean_lbs_batch(R_pred) * 1000   # mm
            v_gt_b   = korean_lbs_batch(R_gt_batch) * 1000

            for k in range(end - start):
                d = proc_dist(v_pred_b[k], v_gt_b[k])
                mpvpe_all.append(d.mean())
                f5_all.append((d < 5).mean())
                f15_all.append((d < 15).mean())
            if (start // BATCH) % 50 == 0 and start > 0:
                print(f'  {end}/{N}: running MPVPE = {np.mean(mpvpe_all):.2f} mm')

    mpvpe_mean = float(np.mean(mpvpe_all))
    mpvpe_median = float(np.median(mpvpe_all))
    p90 = float(np.percentile(mpvpe_all, 90))
    f5 = float(np.mean(f5_all)) * 100
    f15 = float(np.mean(f15_all)) * 100

    print(f'\n=== {label} MESH on Korean test (Korean MANO LBS, N={N}) ===')
    print(f'  MPVPE (PA):  {mpvpe_mean:.2f} mm  (median {mpvpe_median:.2f}, p90 {p90:.2f})')
    print(f'  F@5mm:       {f5:.1f}%')
    print(f'  F@15mm:      {f15:.1f}%')
    print()
    print(f'Our M8 mesh: MPVPE 6.09 mm (F@5 50.9%, F@15 95.5%)')
    diff = mpvpe_mean - 6.09
    print(f'  HaMeR vs M8 MPVPE delta: {diff:+.2f} mm  ({"HaMeR wins" if diff < 0 else "M8 wins"})')

    # Save
    out_path = os.path.join(PROJECT_ROOT, 'outputs', 'hamer_korean_mesh.json')
    entries = []
    if os.path.exists(out_path):
        entries = json.load(open(out_path))
    entries.append({
        'label': label,
        'ckpt': ckpt_path or 'pretrained',
        'mpvpe_mean_mm': mpvpe_mean,
        'mpvpe_median_mm': mpvpe_median,
        'mpvpe_p90_mm': p90,
        'f5_pct': f5,
        'f15_pct': f15,
        'n_samples': N,
    })
    with open(out_path, 'w') as f:
        json.dump(entries, f, indent=2)
    print(f'\nSaved -> {out_path}')


if __name__ == '__main__':
    main()
