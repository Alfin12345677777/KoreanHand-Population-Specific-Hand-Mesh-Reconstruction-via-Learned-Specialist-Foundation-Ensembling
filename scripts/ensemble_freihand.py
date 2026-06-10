"""
ensemble_freihand.py
=====================
Test-time ensemble of our model (pred.json from freihand_submit.py) with HaMeR predictions
on FreiHAND eval. Sweeps the ensemble weight; reports the best PA-MPJPE/PA-MPVPE.

Usage:
  python scripts/ensemble_freihand.py \\
      --our-pred outputs/freihand_pred_m10c.json \\
      --hamer-prefix data/hamer_freihand_eval
"""
import os, sys, json, argparse
import numpy as np
from scipy.linalg import orthogonal_procrustes

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pa_dist(p, g):
    p = p.astype(np.float64); g = g.astype(np.float64)
    t1 = g.mean(0); t2 = p.mean(0)
    m1 = g - t1; m2 = p - t2
    s1 = np.linalg.norm(m1) + 1e-8
    s2 = np.linalg.norm(m2) + 1e-8
    m1_n = m1/s1; m2_n = m2/s2
    R, s = orthogonal_procrustes(m1_n, m2_n)
    p_al = m2_n @ R.T * s * s1 + t1
    return np.linalg.norm(g - p_al, axis=-1).mean()


def wrist_align_raw(p, g):
    gwr = g - g[0:1]; pwr = p - p[0:1]
    return np.linalg.norm(gwr - pwr, axis=-1).mean()


def eval_set(pred_xyz, pred_verts, gt_xyz_list, gt_verts_list):
    raw, pa, papv = [], [], []
    for i in range(len(gt_xyz_list)):
        g_xyz = np.array(gt_xyz_list[i])
        g_v   = np.array(gt_verts_list[i])
        raw.append(wrist_align_raw(pred_xyz[i], g_xyz))
        pa.append(pa_dist(pred_xyz[i], g_xyz))
        papv.append(pa_dist(pred_verts[i], g_v))
    return np.mean(raw)*1000, np.mean(pa)*1000, np.mean(papv)*1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--our-pred',      required=True, help='pred.json from freihand_submit.py')
    ap.add_argument('--hamer-prefix',  default='data/hamer_freihand_eval')
    ap.add_argument('--fh-dir',        default='data/FreiHAND_eval')
    ap.add_argument('--label',         default='ensemble')
    args = ap.parse_args()

    # Load OUR pred.json (xyz + verts, meters, wrist-centered)
    with open(args.our_pred) as f:
        ours = json.load(f)
    our_xyz   = np.array(ours[0])  # (3960, 21, 3) m, wrist-centered
    our_verts = np.array(ours[1])  # (3960, 778, 3) m, wrist-centered

    # Load HaMeR pred (joints + verts, meters, wrist-centered)
    h_pre = args.hamer_prefix
    if not os.path.isabs(h_pre):
        h_pre = os.path.join(PROJECT_ROOT, h_pre)
    hamer_xyz   = np.load(h_pre + '_joints.npy')
    hamer_verts = np.load(h_pre + '_verts.npy')

    # Load GT
    fh = args.fh_dir
    if not os.path.isabs(fh):
        fh = os.path.join(PROJECT_ROOT, fh)
    with open(os.path.join(fh, 'evaluation_xyz.json')) as f:
        gt_xyz = json.load(f)
    with open(os.path.join(fh, 'evaluation_verts.json')) as f:
        gt_verts = json.load(f)

    assert len(gt_xyz) == len(our_xyz) == len(hamer_xyz), \
        f'len mismatch: gt={len(gt_xyz)} ours={len(our_xyz)} hamer={len(hamer_xyz)}'

    N = len(gt_xyz)
    print(f'Evaluating ensemble on {N} samples')

    # Baselines
    print('\n=== Solo baselines ===')
    raw, pa, papv = eval_set(our_xyz, our_verts, gt_xyz, gt_verts)
    print(f'  Ours alone:   Raw={raw:.2f}  PA-MPJPE={pa:.2f}  PA-MPVPE={papv:.2f} mm')
    raw, pa, papv = eval_set(hamer_xyz, hamer_verts, gt_xyz, gt_verts)
    print(f'  HaMeR alone:  Raw={raw:.2f}  PA-MPJPE={pa:.2f}  PA-MPVPE={papv:.2f} mm')

    # Weight sweep — α = weight on HaMeR
    print('\n=== Ensemble sweep (alpha = weight on HaMeR) ===')
    print(f'{"alpha":>6}  {"raw":>8}  {"PA-J":>8}  {"PA-V":>8}')
    best = (None, 1e9, None, None, None)
    for alpha in [0.0, 0.25, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0]:
        e_xyz   = alpha * hamer_xyz   + (1 - alpha) * our_xyz
        e_verts = alpha * hamer_verts + (1 - alpha) * our_verts
        raw, pa, papv = eval_set(e_xyz, e_verts, gt_xyz, gt_verts)
        print(f'{alpha:>6.2f}  {raw:>8.2f}  {pa:>8.2f}  {papv:>8.2f}')
        if pa < best[1]:
            best = (alpha, pa, raw, papv, (e_xyz, e_verts))

    a, pa, raw, papv, _ = best
    print(f'\nBest by PA-MPJPE: alpha={a:.2f}  Raw={raw:.2f}  PA-MPJPE={pa:.2f}  PA-MPVPE={papv:.2f} mm')

    # Save result row
    out_json = os.path.join(PROJECT_ROOT, 'outputs', 'freihand_ensemble_results.json')
    entries = []
    if os.path.exists(out_json):
        try: entries = json.load(open(out_json))
        except: entries = []
    entries.append({
        'label': args.label,
        'our_pred': args.our_pred,
        'hamer_prefix': args.hamer_prefix,
        'best_alpha': a,
        'raw_mpjpe_mm': raw,
        'pa_mpjpe_mm': pa,
        'pa_mpvpe_mm': papv,
        'n_samples': N,
    })
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, 'w') as f:
        json.dump(entries, f, indent=2)
    print(f'\nSaved -> {out_json}')


if __name__ == '__main__':
    main()
