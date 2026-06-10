"""
build_ensemble_teachers_aihub.py
==================================
Build M10f teacher signals on 92K AIHub training images:
  • ensemble_aihub_joints.npy  = α=0.7 weighted avg of M8 + HaMeR-FT joints  (the winning joint formula)
  • ensemble_aihub_rotations.npy = SLERP α=0.5 between M8 + HaMeR-FT rotations  (the winning rotation formula)

Inputs:
  data/m8_aihub_joints.npy             (92443, 21, 3)  — from dump_m8_aihub_predictions.py
  data/m8_aihub_rotations.npy          (92443, 16, 3, 3)
  data/hamer_ft_korean_aihub_joints.npy   (92443, 21, 3)  — from extract_hamer_aihub_predictions.py
  data/hamer_ft_korean_aihub_rotations.npy (92443, 16, 3, 3)
"""
import os
import numpy as np
from scipy.spatial.transform import Rotation as R

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ALPHA_JOINT = 0.7  # weight on HaMeR — won the joint ensemble
ALPHA_ROT   = 0.5  # weight on HaMeR — won the SLERP rotation ensemble


def slerp_quat(q_a, q_b, t):
    dot = (q_a * q_b).sum(-1, keepdims=True)
    q_b = np.where(dot < 0, -q_b, q_b)
    dot = np.abs(dot)
    eps = 1e-6
    theta = np.arccos(np.clip(dot, -1+eps, 1-eps))
    sin_theta = np.sin(theta)
    sin_theta = np.where(sin_theta < eps, 1.0, sin_theta)
    a = np.sin((1 - t) * theta) / sin_theta
    b = np.sin(t * theta) / sin_theta
    out = a * q_a + b * q_b
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def main():
    print('Loading M8 + HaMeR-FT predictions on AIHub training set...')
    m8_j  = np.load(os.path.join(PROJECT_ROOT, 'data/m8_aihub_joints.npy'))
    m8_r  = np.load(os.path.join(PROJECT_ROOT, 'data/m8_aihub_rotations.npy'))
    ha_j  = np.load(os.path.join(PROJECT_ROOT, 'data/hamer_ft_korean_aihub_joints.npy'))
    ha_r  = np.load(os.path.join(PROJECT_ROOT, 'data/hamer_ft_korean_aihub_rotations.npy'))
    print(f'  M8 joints {m8_j.shape}, rotations {m8_r.shape}')
    print(f'  HaMeR joints {ha_j.shape}, rotations {ha_r.shape}')

    assert m8_j.shape == ha_j.shape, f'shape mismatch: {m8_j.shape} vs {ha_j.shape}'
    assert m8_r.shape == ha_r.shape

    # 1. Joint ensemble: linear average
    print(f'\nBuilding joint ensemble (alpha={ALPHA_JOINT} on HaMeR)...')
    ens_j = (1 - ALPHA_JOINT) * m8_j + ALPHA_JOINT * ha_j
    out_j = os.path.join(PROJECT_ROOT, 'data/ensemble_aihub_joints.npy')
    np.save(out_j, ens_j.astype(np.float32))
    print(f'  Saved -> {out_j}  shape={ens_j.shape}')

    # 2. Rotation ensemble: SLERP in quaternion space
    print(f'\nBuilding rotation ensemble (SLERP alpha={ALPHA_ROT} on HaMeR)...')
    B, J = m8_r.shape[:2]
    q_m8 = R.from_matrix(m8_r.reshape(-1, 3, 3)).as_quat().reshape(B, J, 4)
    q_ha = R.from_matrix(ha_r.reshape(-1, 3, 3)).as_quat().reshape(B, J, 4)
    q_ens = slerp_quat(q_m8, q_ha, ALPHA_ROT)
    rot_ens = R.from_quat(q_ens.reshape(-1, 4)).as_matrix().reshape(B, J, 3, 3).astype(np.float32)
    out_r = os.path.join(PROJECT_ROOT, 'data/ensemble_aihub_rotations.npy')
    np.save(out_r, rot_ens)
    print(f'  Saved -> {out_r}  shape={rot_ens.shape}')

    # Sanity check: ensure ensemble is between M8 and HaMeR
    print('\n=== Sanity ===')
    d_m8_ens = np.linalg.norm(m8_j - ens_j, axis=-1).mean()
    d_ha_ens = np.linalg.norm(ha_j - ens_j, axis=-1).mean()
    print(f'  Joint distance: M8↔ens={d_m8_ens*1000:.2f}mm, HaMeR↔ens={d_ha_ens*1000:.2f}mm  '
          f'(should be 0.7×|M8-HaMeR| and 0.3×|M8-HaMeR| respectively)')
    d_total = np.linalg.norm(m8_j - ha_j, axis=-1).mean() * 1000
    print(f'  M8↔HaMeR joint distance: {d_total:.2f}mm')


if __name__ == '__main__':
    main()
