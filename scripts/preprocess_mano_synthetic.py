"""
preprocess_mano_synthetic.py
============================
Generate synthetic hand pose training data by rotation-augmenting the most
curled real samples from FreiHAND + HO3D.

WHY THIS APPROACH (not MANO FK):
  Full MANO FK requires the .pkl model file with shape blendshapes.
  Instead, we take real samples with verified bone lengths and apply random
  3D rotations → orthographic re-projection.  This:
    - Preserves bone lengths exactly (rotation is an isometry)
    - Creates new 2D-3D pairs from viewpoints not in the training set
    - Is fist-biased (we select top-curl samples as the rotation seeds)
    - Matches the normalization convention of FreiHAND/HO3D

Output format (identical to other datasets):
  data/mano_synth_landmarks.npy  : (N, 42) 2D normalized landmarks
  data/mano_synth_joints_3d.npy  : (N, 21, 3) mm, wrist-relative, MediaPipe order

Sampling strategy (configurable via CLI):
  --fist-frac : fraction of fist-biased samples (default 0.6)
  --n-samples : total synthetic samples (default 60000)

Usage:
  my_venv/bin/python scripts/preprocess_mano_synthetic.py
  my_venv/bin/python scripts/preprocess_mano_synthetic.py --n-samples 80000 --fist-frac 0.7
"""

import os
import argparse
import numpy as np
import json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(PROJECT_ROOT, 'data')

FREIHAND_XYZ_JSON = os.path.join(DATA_DIR, 'training_xyz.json')
HO3D_JOINTS_NPY   = os.path.join(DATA_DIR, 'ho3d_joints_3d.npy')
OUT_LM  = os.path.join(DATA_DIR, 'mano_synth_landmarks.npy')
OUT_J3D = os.path.join(DATA_DIR, 'mano_synth_joints_3d.npy')

# Curl score thresholds for "fist-biased" selection
FREI_FIST_CURL_THRESH  = 4.5   # FreiHAND top ~15% curl
HO3D_FIST_CURL_THRESH  = 2.8   # HO3D top ~20% curl

# Bone validation bounds (MediaPipe order)
FINGER_BONES = [
    (1,2),(2,3),(3,4),
    (5,6),(6,7),(7,8),
    (9,10),(10,11),(11,12),
    (13,14),(14,15),(15,16),
    (17,18),(18,19),(19,20),
]
BONE_MIN_MM = 5.0
BONE_MAX_MM = 70.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def random_rotation_matrix(rng, max_deg=180.0):
    """Uniform random 3D rotation via Rodrigues formula."""
    angle = rng.uniform(-1, 1) * np.radians(max_deg)
    axis  = rng.randn(3)
    axis  = axis / np.linalg.norm(axis)
    kx, ky, kz = axis
    K = np.array([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    return R.astype(np.float32)


def curl_score(j3d_all):
    """Sum of inter-bone angles for the 4 non-thumb fingers.  Higher = more closed fist."""
    chains = [(5,6,7,8), (9,10,11,12), (13,14,15,16), (17,18,19,20)]
    score  = np.zeros(len(j3d_all))
    for chain in chains:
        for i in range(len(chain) - 2):
            a, b, c = chain[i], chain[i+1], chain[i+2]
            v1 = j3d_all[:, b] - j3d_all[:, a]
            v2 = j3d_all[:, c] - j3d_all[:, b]
            n1 = np.linalg.norm(v1, axis=-1).clip(1e-8)
            n2 = np.linalg.norm(v2, axis=-1).clip(1e-8)
            cos_val = (v1 * v2).sum(-1) / (n1 * n2)
            score  += np.arccos(cos_val.clip(-1, 1))
    return score


def validate_bones(j3d):
    """Boolean mask: True = sample passes bone length check."""
    valid = np.ones(len(j3d), dtype=bool)
    for p, c in FINGER_BONES:
        bl = np.linalg.norm(j3d[:, c] - j3d[:, p], axis=-1)
        valid &= (bl >= BONE_MIN_MM) & (bl <= BONE_MAX_MM)
    return valid


def ortho_project_normalize(j3d_mp):
    """
    Orthographic project + normalize to match FreiHAND/HO3D landmark format.

    j3d_mp : (B, 21, 3) mm, wrist-relative, MediaPipe order
    Returns : (B, 42) float32 — same scale as landmarks_2d.npy
    """
    lm = j3d_mp[:, :, :2].copy()          # orthographic: drop Z  (B, 21, 2)
    lm = lm - lm[:, 0:1]                  # wrist-relative (wrist already 0)
    scale = np.linalg.norm(lm[:, 12], axis=-1).clip(1e-6)  # ||joint 12||
    lm   = lm / scale[:, None, None]      # normalize
    lm   = np.clip(lm, -5.0, 5.0)
    return lm.reshape(-1, 42).astype(np.float32)


def generate_rotated_batch(j3d_seeds, n_out, rng, max_deg=180.0):
    """
    For each seed sample, apply random rotations to fill n_out slots.

    j3d_seeds : (K, 21, 3)  base 3D poses (wrist-relative, mm)
    n_out     : total samples to produce
    Returns   : (n_out, 21, 3)
    """
    K = len(j3d_seeds)
    out = np.zeros((n_out, 21, 3), dtype=np.float32)
    for i in range(n_out):
        seed = j3d_seeds[i % K]          # cycle through seeds
        R = random_rotation_matrix(rng, max_deg)
        out[i] = (R @ seed.T).T
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-samples',  type=int,   default=60_000)
    parser.add_argument('--fist-frac',  type=float, default=0.6,
                        help='Fraction of total budget that is fist-biased')
    parser.add_argument('--seed',       type=int,   default=42)
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    N   = args.n_samples

    # ── Load real data ─────────────────────────────────────────────────
    print('Loading FreiHAND ...')
    with open(FREIHAND_XYZ_JSON) as f:
        xyz = json.load(f)
    j3d_frei = np.array(xyz, dtype=np.float32) * 1000.0   # m → mm (32560, 21, 3)
    j3d_frei = j3d_frei - j3d_frei[:, 0:1]                # wrist-relative
    curl_frei = curl_score(j3d_frei)
    fist_frei = j3d_frei[curl_frei >= FREI_FIST_CURL_THRESH]
    print(f'  Total: {len(j3d_frei)}  Fist seeds (curl≥{FREI_FIST_CURL_THRESH}): {len(fist_frei)}')

    j3d_ho3d = None
    fist_ho3d = np.zeros((0, 21, 3), dtype=np.float32)
    if os.path.exists(HO3D_JOINTS_NPY):
        print('Loading HO3D ...')
        j3d_ho3d = np.load(HO3D_JOINTS_NPY).astype(np.float32)
        curl_ho3d = curl_score(j3d_ho3d)
        fist_ho3d = j3d_ho3d[curl_ho3d >= HO3D_FIST_CURL_THRESH]
        print(f'  Total: {len(j3d_ho3d)}  Fist seeds (curl≥{HO3D_FIST_CURL_THRESH}): {len(fist_ho3d)}')
    else:
        print('  HO3D not found, skipping')

    # ── Build fist seed pool ───────────────────────────────────────────
    all_fist_seeds = np.concatenate([fist_frei, fist_ho3d], axis=0)
    print(f'\nFist seed pool: {len(all_fist_seeds)} samples')

    # ── Sample allocation ──────────────────────────────────────────────
    n_fist    = int(N * args.fist_frac)
    n_diverse = N - n_fist

    # Diverse: random samples from the full real pool
    all_real = np.concatenate(
        [j3d_frei] + ([j3d_ho3d] if j3d_ho3d is not None else []), axis=0)
    diverse_idx = rng.randint(len(all_real), size=n_diverse)
    diverse_seeds = all_real[diverse_idx]

    print(f'Allocating:  fist={n_fist}  diverse={n_diverse}')

    # ── Generate rotated samples ───────────────────────────────────────
    print('\nGenerating fist-biased rotations ...')
    j3d_fist_rot = generate_rotated_batch(all_fist_seeds, n_fist, rng, max_deg=180)

    print('Generating diverse rotations ...')
    j3d_div_rot = generate_rotated_batch(diverse_seeds, n_diverse, rng, max_deg=180)

    j3d_all = np.concatenate([j3d_fist_rot, j3d_div_rot], axis=0)
    print(f'Total generated: {len(j3d_all)}')

    # ── Bone validation ────────────────────────────────────────────────
    print('Validating bone lengths ...')
    valid = validate_bones(j3d_all)
    j3d_all = j3d_all[valid]
    print(f'  Valid: {valid.sum()}/{N}  ({valid.mean()*100:.1f}%)')

    # ── 2D projection + normalization ──────────────────────────────────
    print('Projecting 2D (orthographic + normalize) ...')
    lm_all = ortho_project_normalize(j3d_all)

    # NaN / inf safety
    fin = np.isfinite(lm_all).all(axis=1) & np.isfinite(
            j3d_all.reshape(len(j3d_all), -1)).all(axis=1)
    j3d_all = j3d_all[fin]
    lm_all  = lm_all[fin]
    print(f'  After NaN filter: {len(lm_all)} samples')

    # ── Print comparison stats ─────────────────────────────────────────
    print(f'\n{"="*60}')
    print(f'MANO Synthetic Results')
    print(f'  Samples : {len(lm_all)}')
    print(f'  J3D mm  : [{j3d_all.min():.1f}, {j3d_all.max():.1f}]')
    print(f'  LM range: [{lm_all.min():.2f}, {lm_all.max():.2f}]')

    synth_curl = curl_score(j3d_all)
    print(f'\nCurl score (4-finger inter-bone angle sum, rad):')
    print(f'  Synth:    median={np.median(synth_curl):.2f}  max={synth_curl.max():.2f}')
    print(f'  FreiHAND: median=2.72  max=10.13')
    print(f'  HO3D:     median=1.97  max=6.05')

    print(f'\nMiddle finger bone lengths (mm):')
    for p, c in [(9,10),(10,11),(11,12)]:
        bl = np.linalg.norm(j3d_all[:, c] - j3d_all[:, p], axis=-1)
        bl_frei = np.linalg.norm(j3d_frei[:, c] - j3d_frei[:, p], axis=-1)
        print(f'  {p}->{c}:  synth={np.median(bl):.1f}mm  frei={np.median(bl_frei):.1f}mm')

    # ── Save ───────────────────────────────────────────────────────────
    np.save(OUT_LM,  lm_all)
    np.save(OUT_J3D, j3d_all)
    print(f'\nSaved: {OUT_LM}   {lm_all.shape}')
    print(f'Saved: {OUT_J3D}  {j3d_all.shape}')
    print(f'{"="*60}')


if __name__ == '__main__':
    main()
