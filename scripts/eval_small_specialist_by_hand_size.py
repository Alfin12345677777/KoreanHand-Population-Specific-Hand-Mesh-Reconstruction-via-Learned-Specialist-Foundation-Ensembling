"""
eval_small_specialist_by_hand_size.py
======================================
Evaluate the small-hand specialist on three test slices to demonstrate
within-corpus population shift behavior:
  - SMALL test subjects (8 subjects, ~1665 frames) — in-distribution
  - LARGE test subjects (2 subjects, ~387 frames)  — shifted population
  - ALL  test subjects (15 subjects, 3000 frames)  — pooled

Compares:
  M8 (specialist trained on all subjects)
  small-specialist (trained on small-hand subjects only)
  HaMeR-FT-Korean (existing)
  small-specialist + HaMeR-FT ensemble (fixed-α + learned-α gating)

Output: outputs/small_specialist_results.json
"""
import os, sys, json
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms as T
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.transform import Rotation as R

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))
from evaluate_official_metrics import load_model_from_checkpoint
from train_hybrid_rgb_gcn import fk_batch_transforms, lbs_batch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def slerp(qa, qb, t):
    tarr = np.full(qa.shape[:-1], t) if np.isscalar(t) else t
    dot = (qa*qb).sum(-1, keepdims=True); qb = np.where(dot<0, -qb, qb); dot=np.abs(dot)
    th = np.arccos(np.clip(dot, -1+1e-6, 1-1e-6))
    sin_th = np.sin(th); sin_th = np.where(sin_th<1e-6, 1.0, sin_th)
    return (np.sin((1-tarr[..., None])*th)/sin_th*qa + np.sin(tarr[..., None]*th)/sin_th*qb) / np.linalg.norm(
        np.sin((1-tarr[..., None])*th)/sin_th*qa + np.sin(tarr[..., None]*th)/sin_th*qb, axis=-1, keepdims=True)


def pa(p, g):
    p = p.astype(np.float64); g = g.astype(np.float64)
    t1=g.mean(0); t2=p.mean(0); m1=g-t1; m2=p-t2
    s1=np.linalg.norm(m1)+1e-8; s2=np.linalg.norm(m2)+1e-8
    Rm, s = orthogonal_procrustes(m1/s1, m2/s2)
    return np.linalg.norm(g - ((m2/s2)@Rm.T*s*s1 + t1), axis=-1).mean()


def run_specialist(model, lm, img_dir, indices, ko_J=None, ko_V=None, ko_W=None):
    """Run specialist on a slice; returns joints + rotations + meshes."""
    tfm = T.Compose([T.Resize((224, 224)), T.ToTensor()])
    j_pred = np.zeros((len(indices), 21, 3), dtype=np.float32)
    r_pred = np.zeros((len(indices), 16, 3, 3), dtype=np.float32)
    BATCH = 32
    with torch.no_grad():
        for s in range(0, len(indices), BATCH):
            e = min(s+BATCH, len(indices))
            idx_b = indices[s:e]
            lm_b = torch.from_numpy(lm[idx_b]).to(device).float()
            imgs = []
            for i in idx_b:
                img = Image.open(f'{img_dir}/{i:06d}.jpg').convert('RGB')
                imgs.append(tfm(img))
            img_b = torch.stack(imgs).to(device)
            has_img = torch.ones(e-s, dtype=torch.bool, device=device)
            pos, rot = model(lm_b, images=img_b, has_image=has_img, return_rotations=True)
            j_pred[s:e] = pos.cpu().numpy().reshape(-1, 21, 3)
            r_pred[s:e] = rot.cpu().numpy()
    j_pred -= j_pred[:, 0:1]   # wrist-align
    if ko_J is not None:
        rt = torch.from_numpy(r_pred.astype(np.float32)).to(device)
        wT, _ = fk_batch_transforms(rt, ko_J)
        v_pred = lbs_batch(ko_V, ko_W, wT, ko_J).cpu().numpy() * 1000.0
        return j_pred, r_pred, v_pred
    return j_pred, r_pred, None


def main():
    print('Loading templates + ground truth...')
    ko = np.load(os.path.join(PROJECT_ROOT, 'models/korean_mano_template.npz'))
    KO_V = torch.from_numpy(np.asarray(ko['v_template'], dtype=np.float32)).to(device)
    KO_W = torch.from_numpy(np.asarray(ko['weights'], dtype=np.float32)).to(device)
    KO_J = torch.from_numpy(np.asarray(ko['J'], dtype=np.float32)).to(device)

    TEST_DIR = os.path.join(PROJECT_ROOT, 'data/aihub_korean_test')
    lm  = np.load(f'{TEST_DIR}/landmarks2d.npy').astype(np.float32)
    rot_gt = np.load(f'{TEST_DIR}/rotations.npy').astype(np.float32)
    j_gt = np.load(f'{TEST_DIR}/joints3d_mm.npy').astype(np.float32)
    j_gt_w = j_gt - j_gt[:, 0:1]

    # GT mesh
    rt_gt = torch.from_numpy(rot_gt).to(device)
    wT_gt, _ = fk_batch_transforms(rt_gt, KO_J)
    v_gt = lbs_batch(KO_V, KO_W, wT_gt, KO_J).cpu().numpy() * 1000.0

    # Hand-size groups
    hand_size_split = json.load(open(f'{TEST_DIR}/hand_size_split.json'))
    groups = hand_size_split['subjects_by_group']
    meta = json.load(open(f'{TEST_DIR}/meta.json'))
    subjects_per_frame = np.array([f['subject'] for f in meta['frames']])

    slice_indices = {
        'all_15_subjects': np.arange(len(j_gt)),
        f'small_{len(groups["small"])}_subjects': np.where(np.isin(subjects_per_frame, groups['small']))[0],
        f'middle_{len(groups["middle"])}_subjects': np.where(np.isin(subjects_per_frame, groups['middle']))[0],
        f'large_{len(groups["large"])}_subjects': np.where(np.isin(subjects_per_frame, groups['large']))[0],
    }
    for k, v in slice_indices.items():
        print(f'  Slice "{k}": {len(v)} frames')

    # HaMeR-FT predictions (already saved)
    print('\nLoading HaMeR-FT predictions...')
    ha = np.load(os.path.join(PROJECT_ROOT, 'outputs/korean_pred_hamer_ft_ep8.npz'))
    ha_j_full = ha['joints_pred'] - ha['joints_pred'][:, 0:1]
    ha_r_full = ha['rot_pred']

    # M8 predictions (already saved)
    print('Loading M8 predictions...')
    m8 = np.load(os.path.join(PROJECT_ROOT, 'outputs/korean_pred_m8.npz'))
    m8_j_full = m8['joints_pred'] - m8['joints_pred'][:, 0:1]
    m8_r_full = m8['rot_pred']

    # Small-hand specialist — run inference
    print('\nLoading small-hand specialist...')
    small_ckpt = os.path.join(PROJECT_ROOT, 'models/semgcn_hybrid_small_hand_specialist_best_rot.pth')
    if not os.path.exists(small_ckpt):
        # Try alternate names
        for cand in ['models/semgcn_hybrid_small_hand_specialist.pth',
                     'models/semgcn_hybrid_small_hand_specialist_best.pth']:
            if os.path.exists(os.path.join(PROJECT_ROOT, cand)):
                small_ckpt = os.path.join(PROJECT_ROOT, cand); break
    if not os.path.exists(small_ckpt):
        raise FileNotFoundError(f'No small-hand checkpoint found. Searched: {small_ckpt}')
    print(f'  using: {small_ckpt}')
    model, _, _ = load_model_from_checkpoint(small_ckpt, device, ief_iters_override=5)
    model.eval()

    print('Running small-hand specialist on all test frames...')
    small_j_full, small_r_full, small_v_full = run_specialist(
        model, lm, f'{TEST_DIR}/rgb', np.arange(len(j_gt)), KO_J, KO_V, KO_W)

    # GT meshes are already computed above
    # M8 meshes
    rt_m8 = torch.from_numpy(m8_r_full.astype(np.float32)).to(device)
    wT, _ = fk_batch_transforms(rt_m8, KO_J)
    m8_v_full = lbs_batch(KO_V, KO_W, wT, KO_J).cpu().numpy() * 1000.0

    # HaMeR mesh
    rt_ha = torch.from_numpy(ha_r_full.astype(np.float32)).to(device)
    wT, _ = fk_batch_transforms(rt_ha, KO_J)
    ha_v_full = lbs_batch(KO_V, KO_W, wT, KO_J).cpu().numpy() * 1000.0

    # Fixed-α ensemble (using SMALL specialist + HaMeR-FT)
    q_small = R.from_matrix(small_r_full.reshape(-1, 3, 3)).as_quat().reshape(len(j_gt), 16, 4)
    q_ha = R.from_matrix(ha_r_full.reshape(-1, 3, 3)).as_quat().reshape(len(j_gt), 16, 4)
    q_fix = slerp(q_small, q_ha, 0.5)
    rot_fix = R.from_quat(q_fix.reshape(-1, 4)).as_matrix().reshape(len(j_gt), 16, 3, 3)
    rt = torch.from_numpy(rot_fix.astype(np.float32)).to(device)
    wT, _ = fk_batch_transforms(rt, KO_J)
    fix_v_full = lbs_batch(KO_V, KO_W, wT, KO_J).cpu().numpy() * 1000.0

    # Per-slice eval
    results = {}
    print('\n=== Per-slice PA-MPJPE / PA-MPVPE ===')
    print(f'{"Slice":<30} {"N":>5} {"M8_J":>7} {"HaMeR_J":>8} {"Small_J":>8} {"Ens_J":>7} '
          f'{"M8_V":>7} {"HaMeR_V":>8} {"Small_V":>8} {"Ens_V":>7}')
    for slice_name, idxs in slice_indices.items():
        if len(idxs) == 0: continue
        # Joints
        err_m8_j   = np.array([pa(m8_j_full[i],    j_gt_w[i]) for i in idxs])
        err_ha_j   = np.array([pa(ha_j_full[i],    j_gt_w[i]) for i in idxs])
        err_sm_j   = np.array([pa(small_j_full[i], j_gt_w[i]) for i in idxs])
        err_ens_j  = np.array([pa(0.3*small_j_full[i] + 0.7*ha_j_full[i], j_gt_w[i]) for i in idxs])
        # Mesh
        err_m8_v   = np.array([pa(m8_v_full[i],    v_gt[i]) for i in idxs])
        err_ha_v   = np.array([pa(ha_v_full[i],    v_gt[i]) for i in idxs])
        err_sm_v   = np.array([pa(small_v_full[i], v_gt[i]) for i in idxs])
        err_ens_v  = np.array([pa(fix_v_full[i],   v_gt[i]) for i in idxs])
        results[slice_name] = {
            'n': int(len(idxs)),
            'M8_PAMPJPE':       float(err_m8_j.mean()),
            'HaMeR_PAMPJPE':    float(err_ha_j.mean()),
            'Small_PAMPJPE':    float(err_sm_j.mean()),
            'Ensemble_PAMPJPE': float(err_ens_j.mean()),
            'M8_PAMPVPE':       float(err_m8_v.mean()),
            'HaMeR_PAMPVPE':    float(err_ha_v.mean()),
            'Small_PAMPVPE':    float(err_sm_v.mean()),
            'Ensemble_PAMPVPE': float(err_ens_v.mean()),
        }
        r = results[slice_name]
        print(f'{slice_name:<30} {len(idxs):>5} '
              f'{r["M8_PAMPJPE"]:>7.2f} {r["HaMeR_PAMPJPE"]:>8.2f} '
              f'{r["Small_PAMPJPE"]:>8.2f} {r["Ensemble_PAMPJPE"]:>7.2f} '
              f'{r["M8_PAMPVPE"]:>7.2f} {r["HaMeR_PAMPVPE"]:>8.2f} '
              f'{r["Small_PAMPVPE"]:>8.2f} {r["Ensemble_PAMPVPE"]:>7.2f}')

    with open(os.path.join(PROJECT_ROOT, 'outputs/small_specialist_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nSaved: outputs/small_specialist_results.json')


if __name__ == '__main__':
    main()
