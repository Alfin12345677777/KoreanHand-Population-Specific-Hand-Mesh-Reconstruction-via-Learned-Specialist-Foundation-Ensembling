"""
fix_hamer_hands_mean.py
=======================
Convert HaMeR pseudo-label rotation matrices from the OLD (no hands_mean) convention
to the FIXED (with hands_mean) convention used by:
  - FreiHAND GT rotations after the 2026-05-31 fix
  - AIHub `rotations.npy`
  - Standard MANO FK pipeline

Bug context: see [[freihand-rotation-bug-2026-05-31]]. HaMeR pseudo-labels were
extracted at a time when the wider pipeline assumed `pose_params.npy` was final
axis-angle (no hands_mean). They share that broken convention. Verified per-joint
mean magnitude: HaMeR pseudo = 26.1° (matches FH-original 27.9°, NOT FH-fixed 37.1°).

Fix: each rotation matrix R_old corresponds to axis-angle `aa`. The fixed version is
R_new = AA(aa + hands_mean[joint]).

Usage:
  my_venv/bin/python scripts/fix_hamer_hands_mean.py \\
      data/hamer_train_rotations_corrected.npy \\
      data/hamer_train_rotations_corrected_hmfix.npy
"""
import sys, pickle
import numpy as np
from scipy.spatial.transform import Rotation as R


def fix_matrices(R_arr, hands_mean):
    """R_arr: (N, 16, 3, 3). hands_mean: (15, 3) finger-joint axis-angle.

    Wrist (joint 0) is global orientation and unaffected. Each finger joint i (1..15):
      aa_old = R_to_axis_angle(R_arr[:, i])
      aa_new = aa_old + hands_mean[i-1]
      R_new = axis_angle_to_R(aa_new)
    """
    N = R_arr.shape[0]
    out = R_arr.copy().astype(np.float32)
    for i in range(1, 16):
        hm_i = hands_mean[i - 1]  # (3,)
        # Vectorized AA <-> matrix via scipy
        aa_old = R.from_matrix(R_arr[:, i]).as_rotvec()  # (N, 3)
        aa_new = aa_old + hm_i[None, :]                  # (N, 3)
        R_new = R.from_rotvec(aa_new).as_matrix().astype(np.float32)  # (N, 3, 3)
        out[:, i] = R_new
    return out


def main(in_path, out_path):
    with open('models/MANO_RIGHT.pkl', 'rb') as f:
        mano = pickle.load(f, encoding='latin1')
    hands_mean = np.array(mano['hands_mean']).reshape(15, 3).astype(np.float64)

    R_in = np.load(in_path)
    print(f'Loaded {in_path}: shape={R_in.shape}, dtype={R_in.dtype}')
    R_out = fix_matrices(R_in, hands_mean)
    print(f'Saving fixed rotations -> {out_path}  (shape {R_out.shape})')
    np.save(out_path, R_out)

    # Sanity: per-joint magnitude
    print(f'\nPer-joint mean axis-angle magnitude (degrees):')
    print(f'  {"joint":<6}  {"before":>8}  {"after":>8}')
    for j in range(1, 16):
        before = np.linalg.norm(R.from_matrix(R_in[:2000, j]).as_rotvec(), axis=1).mean() * 180 / np.pi
        after  = np.linalg.norm(R.from_matrix(R_out[:2000, j]).as_rotvec(), axis=1).mean() * 180 / np.pi
        print(f'  {j:<6}  {before:7.1f}°  {after:7.1f}°')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
