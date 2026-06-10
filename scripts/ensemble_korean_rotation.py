"""Rotation-space SLERP ensemble for Korean mesh."""
import numpy as np
import os
from scipy.spatial.transform import Rotation as R
from scipy.linalg import orthogonal_procrustes

PROJECT_ROOT = '/home/user/Documents/Handpose_project'

m8 = np.load(os.path.join(PROJECT_ROOT, 'outputs/korean_pred_m8.npz'))
ha = np.load(os.path.join(PROJECT_ROOT, 'outputs/korean_pred_hamer_ft_ep8.npz'))
_KO = np.load(os.path.join(PROJECT_ROOT, 'models/korean_mano_template.npz'))
KO_V = np.asarray(_KO['v_template'], dtype=np.float64)
KO_W = np.asarray(_KO['weights'], dtype=np.float64)
KO_J = np.asarray(_KO['J'], dtype=np.float64)
PAR = np.array([-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14])


def lbs(rot_b16x3x3):
    B = rot_b16x3x3.shape[0]
    rj = KO_J
    rest_chain = np.zeros((16, 4, 4))
    for j in range(16):
        if PAR[j] == -1:
            rest_chain[j] = np.eye(4); rest_chain[j][:3, 3] = rj[j]
        else:
            rel = np.eye(4); rel[:3, 3] = rj[j] - rj[PAR[j]]
            rest_chain[j] = rest_chain[PAR[j]] @ rel
    rest_inv = np.array([np.linalg.inv(rest_chain[j]) for j in range(16)])
    wT = np.zeros((B, 16, 4, 4))
    for j in range(16):
        local = np.zeros((B, 4, 4))
        local[:, :3, :3] = rot_b16x3x3[:, j].astype(np.float64)
        local[:, 3, 3] = 1.0
        if PAR[j] == -1:
            local[:, :3, 3] = rj[j]
            wT[:, j] = local
        else:
            local[:, :3, 3] = rj[j] - rj[PAR[j]]
            wT[:, j] = np.einsum('bij,bjk->bik', wT[:, PAR[j]], local)
    skin = np.einsum('bjik,jkl->bjil', wT, rest_inv)
    v_h = np.hstack([KO_V, np.ones((778, 1))])
    posed = np.zeros((B, 778, 3))
    for j in range(16):
        tr = (skin[:, j] @ v_h.T).transpose(0, 2, 1)[:, :, :3]
        posed += KO_W[None, :, j:j+1] * tr
    return posed.astype(np.float32)


def proc(p, g):
    p = p.astype(np.float64); g = g.astype(np.float64)
    t1 = g.mean(0); t2 = p.mean(0); m1 = g - t1; m2 = p - t2
    s1 = np.linalg.norm(m1) + 1e-8
    s2 = np.linalg.norm(m2) + 1e-8
    Rmat, s = orthogonal_procrustes(m1 / s1, m2 / s2)
    return (m2 / s2) @ Rmat.T * s * s1 + t1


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


print('Loading and converting rotations to quaternions...')
B, J = m8['rot_pred'].shape[:2]
q_m8 = R.from_matrix(m8['rot_pred'].reshape(-1, 3, 3)).as_quat().reshape(B, J, 4)
q_ha = R.from_matrix(ha['rot_pred'].reshape(-1, 3, 3)).as_quat().reshape(B, J, 4)
v_gt = m8['verts_gt']
N = B
print(f'N={N}, J={J}')

print(f'\n{"alpha":>6}  {"PA-V mean":>10}  {"F@5":>7}  {"F@15":>7}  {"p90":>7}')
for alpha in [0.0, 0.25, 0.5, 0.7, 0.8, 0.9, 1.0]:
    q_ens = slerp_quat(q_m8, q_ha, alpha)
    rot_ens = R.from_quat(q_ens.reshape(-1, 4)).as_matrix().reshape(N, 16, 3, 3)
    v_pred_all = np.zeros((N, 778, 3), dtype=np.float32)
    for s in range(0, N, 128):
        e = min(s + 128, N)
        v_pred_all[s:e] = lbs(rot_ens[s:e]) * 1000.0
    pa_v = np.array([np.linalg.norm(v_gt[i] - proc(v_pred_all[i], v_gt[i]), axis=-1).mean() for i in range(N)])
    print(f'{alpha:>6.2f}  {pa_v.mean():>10.2f}  {(pa_v < 5).mean() * 100:>6.1f}%  {(pa_v < 15).mean() * 100:>6.1f}%  {np.percentile(pa_v, 90):>7.2f}')

print('\nReference: HaMeR-FT-ep8 alone PA-MPVPE = 5.70 mm')
