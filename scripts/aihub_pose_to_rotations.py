"""
aihub_pose_to_rotations.py
==========================
One-shot: convert AIHub bundle's mano_pose.npy (N, 45) axis-angle to
rotations.npy (N, 16, 3, 3) for training-time rotation supervision.

Convention verified 2026-05-31 via Procrustes-aligned FK check:
  raw AIHub mano_pose -> standard MANO axis-angle, 1.07mm error (essentially exact).
Wrist (joint 0) set to identity — global orientation is handled separately by
the wrist-centered training loss.

Usage:
  my_venv/bin/python scripts/aihub_pose_to_rotations.py data/aihub_korean_train_150k
  my_venv/bin/python scripts/aihub_pose_to_rotations.py data/aihub_korean_test
"""
import sys, os
import numpy as np


def aa_to_R(aa):
    a = np.linalg.norm(aa)
    if a < 1e-7:
        return np.eye(3, dtype=np.float32)
    ax = aa / a
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]], dtype=np.float64)
    R = np.eye(3, dtype=np.float64) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)
    return R.astype(np.float32)


def main(bundle_dir):
    pose_path = os.path.join(bundle_dir, 'mano_pose.npy')
    out_path = os.path.join(bundle_dir, 'rotations.npy')
    pose = np.load(pose_path).astype(np.float64).reshape(-1, 15, 3)
    N = len(pose)
    print(f'Converting {N} samples from {pose_path}')
    out = np.empty((N, 16, 3, 3), dtype=np.float32)
    out[:, 0] = np.eye(3, dtype=np.float32)  # wrist = identity
    for i in range(N):
        for j in range(15):
            out[i, j + 1] = aa_to_R(pose[i, j])
        if (i + 1) % 10000 == 0:
            print(f'  {i+1}/{N}')
    np.save(out_path, out)
    print(f'Saved {out.shape} to {out_path}')


if __name__ == '__main__':
    main(sys.argv[1])
