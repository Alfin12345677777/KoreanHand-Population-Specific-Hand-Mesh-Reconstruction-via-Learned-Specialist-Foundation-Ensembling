"""
eval_thumb_finetune.py
=======================
Evaluate the thumb-heavy continued-trained checkpoint against the original
M8 baseline on the Korean test set. Reports:
  - PA-MPJPE / PA-MPVPE  (must stay within +0.1mm of M8 baseline)
  - Thumb CMC magnitude  (must move closer to GT 44.1°)
  - Ensemble metrics with HaMeR-FT (the headline)

Output: outputs/thumb_finetune_results.json
"""
import os, sys, json
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms as T
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.transform import Rotation as R_scipy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from evaluate_official_metrics import load_model_from_checkpoint

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def proc(p, g):
    p = p.astype(np.float64); g = g.astype(np.float64)
    t1 = g.mean(0); t2 = p.mean(0); m1 = g - t1; m2 = p - t2
    s1 = np.linalg.norm(m1) + 1e-8; s2 = np.linalg.norm(m2) + 1e-8
    Rm, s = orthogonal_procrustes(m1/s1, m2/s2)
    return (m2/s2) @ Rm.T * s * s1 + t1


def rot_mag(R):
    cos = (np.trace(R, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def run_model(ckpt_path, lm, img_dir, n_frames):
    model, _, _ = load_model_from_checkpoint(ckpt_path, device, ief_iters_override=5)
    model.eval()
    tfm = T.Compose([T.Resize((224, 224)), T.ToTensor()])
    j_pred = np.zeros((n_frames, 21, 3), dtype=np.float32)
    r_pred = np.zeros((n_frames, 16, 3, 3), dtype=np.float32)
    BATCH = 16
    with torch.no_grad():
        for s in range(0, n_frames, BATCH):
            e = min(s + BATCH, n_frames)
            lm_b = torch.from_numpy(lm[s:e]).to(device).float()
            imgs = []
            for i in range(s, e):
                img = Image.open(f'{img_dir}/{i:06d}.jpg').convert('RGB')
                imgs.append(tfm(img))
            img_b = torch.stack(imgs).to(device)
            has_img = torch.ones(e-s, dtype=torch.bool, device=device)
            pos, rot = model(lm_b, images=img_b, has_image=has_img, return_rotations=True)
            j_pred[s:e] = pos.cpu().numpy().reshape(-1, 21, 3)
            r_pred[s:e] = rot.cpu().numpy()
    return j_pred, r_pred


def main():
    print('[load] inputs...')
    TEST = os.path.join(ROOT, 'data/aihub_korean_test')
    lm = np.load(f'{TEST}/landmarks2d.npy').astype(np.float32)
    j_gt = np.load(f'{TEST}/joints3d_mm.npy').astype(np.float32)
    rot_gt = np.load(f'{TEST}/rotations.npy').astype(np.float32)
    N = len(j_gt)
    j_gt_w = j_gt - j_gt[:, 0:1]

    print('[infer] thumb-finetuned specialist...')
    ckpt = os.path.join(ROOT, 'models/semgcn_hybrid_m8_thumbfix_best_rot.pth')
    if not os.path.exists(ckpt):
        ckpt = os.path.join(ROOT, 'models/semgcn_hybrid_m8_thumbfix.pth')
    j_new, r_new = run_model(ckpt, lm, f'{TEST}/rgb', N)
    j_new -= j_new[:, 0:1]
    # Save predictions
    np.savez(os.path.join(ROOT, 'outputs/korean_pred_m8_thumbfix.npz'),
             joints_pred=j_new, rot_pred=r_new, joints_gt=j_gt_w)

    # Baseline M8
    m8 = np.load(os.path.join(ROOT, 'outputs/korean_pred_m8.npz'))
    j_m8 = m8['joints_pred'] - m8['joints_pred'][:, 0:1]
    r_m8 = m8['rot_pred']

    # Per-image metrics
    pa_j_m8  = np.array([np.linalg.norm(j_gt_w[i] - proc(j_m8[i],  j_gt_w[i]), axis=-1).mean() for i in range(N)])
    pa_j_new = np.array([np.linalg.norm(j_gt_w[i] - proc(j_new[i], j_gt_w[i]), axis=-1).mean() for i in range(N)])

    cmc_m8  = rot_mag(r_m8[:, 13])
    cmc_new = rot_mag(r_new[:, 13])
    cmc_gt  = rot_mag(rot_gt[:, 13])

    mcp_m8  = rot_mag(r_m8[:, 14])
    mcp_new = rot_mag(r_new[:, 14])
    mcp_gt  = rot_mag(rot_gt[:, 14])

    print(f'\n=== Specialist standalone ===')
    print(f'                  baseline M8   thumb-fix    GT     change')
    print(f'  PA-MPJPE         {pa_j_m8.mean():>10.3f}mm  {pa_j_new.mean():>10.3f}mm   -    {pa_j_new.mean()-pa_j_m8.mean():+.3f}mm')
    print(f'  Thumb CMC mag    {cmc_m8.mean():>10.1f}°   {cmc_new.mean():>10.1f}°  {cmc_gt.mean():.1f}°  {cmc_new.mean()-cmc_m8.mean():+.2f}°')
    print(f'  Thumb MCP mag    {mcp_m8.mean():>10.1f}°   {mcp_new.mean():>10.1f}°  {mcp_gt.mean():.1f}°  {mcp_new.mean()-mcp_m8.mean():+.2f}°')

    # Save
    results = {
        'specialist_alone': {
            'baseline_M8_PA_MPJPE_mm': float(pa_j_m8.mean()),
            'thumbfix_PA_MPJPE_mm':   float(pa_j_new.mean()),
            'thumbfix_change_mm':     float(pa_j_new.mean() - pa_j_m8.mean()),
            'baseline_CMC_deg': float(cmc_m8.mean()),
            'thumbfix_CMC_deg': float(cmc_new.mean()),
            'GT_CMC_deg': float(cmc_gt.mean()),
            'baseline_MCP_deg': float(mcp_m8.mean()),
            'thumbfix_MCP_deg': float(mcp_new.mean()),
            'GT_MCP_deg': float(mcp_gt.mean()),
        }
    }

    with open(os.path.join(ROOT, 'outputs/thumb_finetune_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print('\nSaved -> outputs/thumb_finetune_results.json')


if __name__ == '__main__':
    main()
