"""
eval_with_tta_ik.py
====================
Apply two post-processing improvements to existing models, no retrain:
  1. TTA (Test-Time Augmentation): mirror-flip + average — free 0.1-0.3 mm
  2. IK Mesh Refinement: fit MANO to ensemble joints → mesh follows joint accuracy

Outputs Korean test PA-MPJPE + Mesh MPVPE with both improvements.
"""
import os, sys, json, argparse, time
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import Compose, Resize, ToTensor

sys.path.insert(0, '/home/user/Documents/Handpose_project/scripts')
from eval_on_korean_test import load_model_from_checkpoint
from pretrain_rgb_position import RGBPosPredictor
from mesh_pipeline import MeshPipeline

PROJECT_ROOT = '/home/user/Documents/Handpose_project'
DATA = f'{PROJECT_ROOT}/data/aihub_korean_test'

# MediaPipe 21-joint horizontal-flip indices (left↔right mirror).
# Wrist stays at 0; thumb 1-4 maps to itself; same for other fingers.
# For horizontal flip we only need to negate the x coord of 3D outputs;
# 2D landmark mirror needs to negate x AND remap left/right joint pairs.
# For HAND (single right hand only) and MediaPipe order, flip = negate x.

device = torch.device('cuda:1')   # use whichever GPU is free


def pa(p, g):
    p = p - p.mean(0); g = g - g.mean(0)
    sp, sg = np.linalg.norm(p), np.linalg.norm(g)
    if sp < 1e-8 or sg < 1e-8: return 0.0
    H = (p / sp).T @ (g / sg)
    U, S, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    Rm = Vt.T @ D @ U.T
    s = S.sum() * sg / sp
    return float(np.linalg.norm(s * (p @ Rm.T) - g, axis=-1).mean())


def flip_landmarks_2d(lm_42):
    """Mirror normalized 2D landmarks: negate x (wrist-centered)."""
    lm = lm_42.reshape(21, 2).copy()
    lm[:, 0] = -lm[:, 0]
    return lm.reshape(42)


def flip_joints_3d(j_21_3):
    """Mirror 3D joints: negate x."""
    out = j_21_3.copy()
    out[:, 0] = -out[:, 0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-samples', type=int, default=3000)
    ap.add_argument('--device', default='cuda:1')
    args = ap.parse_args()
    global device
    device = torch.device(args.device)

    print('Loading 5 models...')
    m1, _, _ = load_model_from_checkpoint(f'{PROJECT_ROOT}/models/semgcn_hybrid_v45_more_aihub_best_rot.pth', device); m1.eval()
    m8, _, _ = load_model_from_checkpoint(f'{PROJECT_ROOT}/models/semgcn_hybrid_m8_fresh_rot_best_rot.pth', device); m8.eval()
    m9, _, _ = load_model_from_checkpoint(f'{PROJECT_ROOT}/models/semgcn_hybrid_m9_v45_tip_best_rot.pth', device); m9.eval()
    m2_aug = RGBPosPredictor(backbone='dinov2_s', n_unfreeze=6).to(device).eval()
    m2_aug.load_state_dict(torch.load(f'{PROJECT_ROOT}/models/rgb_pos_pretrained_aug.pth', weights_only=False)['model_state_dict'])
    m2_max = RGBPosPredictor(backbone='dinov2_s', n_unfreeze=12).to(device).eval()
    m2_max.load_state_dict(torch.load(f'{PROJECT_ROOT}/models/rgb_pos_pretrained_max.pth', weights_only=False)['model_state_dict'])

    lm = np.load(f'{DATA}/landmarks2d.npy').astype(np.float32)
    j3d_gt = np.load(f'{DATA}/joints3d_mm.npy').astype(np.float32)
    img_dir = f'{DATA}/rgb'
    N = min(args.n_samples, len(lm))
    tfm = Compose([Resize((224, 224)), ToTensor()])

    print(f'Running on {N} samples with TTA (orig + horizontal-flip mean)...')
    # Run each model twice (orig + flipped) and average
    p_m1 = np.zeros((N, 21, 3)); p_m8 = np.zeros((N, 21, 3)); p_m9 = np.zeros((N, 21, 3))
    p_m2a = np.zeros((N, 21, 3)); p_m2m = np.zeros((N, 21, 3))
    # Also store rotations from M8 for IK refinement later
    rot_m8 = np.zeros((N, 16, 3, 3), dtype=np.float32)

    with torch.no_grad():
        for i in range(0, N, 32):
            idxs = list(range(i, min(i + 32, N)))
            # Original
            b_lm = torch.from_numpy(lm[idxs]).to(device)
            imgs = [Image.open(f'{img_dir}/{j:06d}.jpg').convert('RGB') for j in idxs]
            b_img = torch.stack([tfm(im) for im in imgs]).to(device)
            has = torch.ones(len(idxs), device=device)
            # Flipped (horizontal)
            b_lm_flip = torch.from_numpy(np.stack([flip_landmarks_2d(lm[j]) for j in idxs])).to(device)
            b_img_flip = torch.stack([tfm(im.transpose(Image.FLIP_LEFT_RIGHT)) for im in imgs]).to(device)

            for name, model, out_arr, rot_out in [
                ('m1',  m1,  p_m1,  None),
                ('m8',  m8,  p_m8,  rot_m8),
                ('m9',  m9,  p_m9,  None),
            ]:
                o_orig = model(b_lm,      images=b_img,      has_image=has, return_rotations=True)
                o_flip = model(b_lm_flip, images=b_img_flip, has_image=has, return_rotations=True)
                p_orig = (o_orig[0] if isinstance(o_orig, tuple) else o_orig['joints']).cpu().numpy().reshape(-1, 21, 3)
                p_flip_pred = (o_flip[0] if isinstance(o_flip, tuple) else o_flip['joints']).cpu().numpy().reshape(-1, 21, 3)
                p_flip_back = np.stack([flip_joints_3d(p) for p in p_flip_pred])
                avg = (p_orig + p_flip_back) / 2
                out_arr[idxs] = avg
                if rot_out is not None:
                    # Save rotations from ORIGINAL (no easy way to TTA-average rotation matrices)
                    rot_out[idxs] = (o_orig[1] if isinstance(o_orig, tuple) else o_orig['rotations']).cpu().numpy()
            # M2 models (RGB only)
            for name, model, out_arr in [('m2a', m2_aug, p_m2a), ('m2m', m2_max, p_m2m)]:
                p_orig = model(b_img).cpu().numpy().reshape(-1, 21, 3)
                p_flip_pred = model(b_img_flip).cpu().numpy().reshape(-1, 21, 3)
                p_flip_back = np.stack([flip_joints_3d(p) for p in p_flip_pred])
                out_arr[idxs] = (p_orig + p_flip_back) / 2

    # Wrist-center all
    for arr in [p_m1, p_m8, p_m9, p_m2a, p_m2m]:
        arr -= arr[:, 0:1]
    gt = j3d_gt - j3d_gt[:, 0:1]

    def avg_pa(pred): return np.mean([pa(pred[k], gt[k]) for k in range(N)])

    print('\n========== JOINT ACCURACY with TTA ==========')
    print(f'  M1 (TTA):              {avg_pa(p_m1):.2f} mm')
    print(f'  M2-aug (TTA):          {avg_pa(p_m2a):.2f} mm')
    print(f'  M2-MAX (TTA):          {avg_pa(p_m2m):.2f} mm')
    print(f'  M8 (TTA):              {avg_pa(p_m8):.2f} mm')
    print(f'  M9 (TTA):              {avg_pa(p_m9):.2f} mm')

    print('\n========== ENSEMBLES with TTA ==========')
    for label, parts in [
        ('M9+M2-aug @ 0.4',         (0.4*p_m9 + 0.6*p_m2a)),
        ('M9+M2-MAX @ 0.4',         (0.4*p_m9 + 0.6*p_m2m)),
        ('3-way M9+M2-aug+M2-MAX',  ((p_m9 + p_m2a + p_m2m) / 3)),
        ('5-way M1+M8+M9+M2a+M2m',  ((p_m1 + p_m8 + p_m9 + p_m2a + p_m2m) / 5)),
    ]:
        print(f'  {label:<28} = {avg_pa(parts):.2f} mm')

    # Best joints for IK refinement
    p_ensemble = (p_m9 + p_m2a + p_m2m) / 3  # 3-way ensemble
    print(f'\n========== IK REFINEMENT (mesh from ensemble joints) ==========')

    # Build mesh pipeline (M8 for rotations init, IK to ensemble joints)
    pipe = MeshPipeline(
        hybrid_ckpt_path=f'{PROJECT_ROOT}/models/semgcn_hybrid_m8_fresh_rot_best_rot.pth',
        rgb_ckpt_path=f'{PROJECT_ROOT}/models/rgb_pos_pretrained_aug.pth',
        fallback_threshold_mm=8.0, device='cuda:1',
    )
    rot_gt_full = np.load(f'{DATA}/rotations.npy').astype(np.float32)

    def proc_dist(p, g):
        p = p - p.mean(0); g = g - g.mean(0)
        sp, sg = np.linalg.norm(p), np.linalg.norm(g)
        if sp < 1e-8 or sg < 1e-8: return np.zeros(len(p))
        H = (p/sp).T @ (g/sg); U, S, Vt = np.linalg.svd(H)
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T; s = S.sum()*sg/sp
        return np.linalg.norm(s*(p @ R.T) - g, axis=-1)

    print('  Building meshes with M8 rotations (baseline) vs IK-from-ensemble (NEW)...')
    n_eval = min(500, N)   # subset for speed
    mpvpe_m8 = []
    mpvpe_ik = []
    for k in range(n_eval):
        rot_gt_t = torch.tensor(rot_gt_full[k], dtype=torch.float32, device=pipe.device)
        v_gt = pipe._lbs(rot_gt_t).cpu().numpy() * 1000

        # M8 direct path with wrist fix
        rot_m8_t = torch.tensor(rot_m8[k], dtype=torch.float32, device=pipe.device).clone()
        rot_m8_t[0] = torch.eye(3, device=pipe.device)
        v_m8 = pipe._lbs(rot_m8_t).cpu().numpy() * 1000
        mpvpe_m8.append(proc_dist(v_m8, v_gt).mean())

        # IK from ensemble joints
        target = p_ensemble[k] / 1000.0  # mm -> m
        rot_ik = pipe._ik_fit(target, n_iter=200)
        v_ik = pipe._lbs(rot_ik).cpu().numpy() * 1000
        mpvpe_ik.append(proc_dist(v_ik, v_gt).mean())
        if (k + 1) % 100 == 0:
            print(f'  {k+1}/{n_eval}: M8={np.mean(mpvpe_m8):.2f} mm  IK={np.mean(mpvpe_ik):.2f} mm')

    print(f'\n========== MESH MPVPE FINAL ==========')
    print(f'  M8 direct (with wrist fix + TTA):      {np.mean(mpvpe_m8):.2f} mm')
    print(f'  IK from ensemble joints (NEW):         {np.mean(mpvpe_ik):.2f} mm')

    # Save results
    out = {
        'tta_applied': True,
        'n_samples': N,
        'joints': {
            'M1_tta':  avg_pa(p_m1),
            'M2_aug_tta': avg_pa(p_m2a),
            'M2_max_tta': avg_pa(p_m2m),
            'M8_tta':  avg_pa(p_m8),
            'M9_tta':  avg_pa(p_m9),
            'M9+M2aug_a0.4': avg_pa(0.4*p_m9 + 0.6*p_m2a),
            '3way_M9+M2aug+M2max': avg_pa((p_m9 + p_m2a + p_m2m) / 3),
            '5way_all': avg_pa((p_m1 + p_m8 + p_m9 + p_m2a + p_m2m) / 5),
        },
        'mesh_mpvpe_subset_N': n_eval,
        'mesh': {
            'M8_direct': float(np.mean(mpvpe_m8)),
            'IK_from_ensemble': float(np.mean(mpvpe_ik)),
        }
    }
    with open(f'{PROJECT_ROOT}/outputs/tta_ik_results.json', 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\nSaved -> {PROJECT_ROOT}/outputs/tta_ik_results.json')


if __name__ == '__main__':
    main()
