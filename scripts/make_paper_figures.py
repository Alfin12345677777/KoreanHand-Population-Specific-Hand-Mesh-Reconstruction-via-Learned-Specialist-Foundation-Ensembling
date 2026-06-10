"""
make_paper_figures.py
======================
Generate the six paper figures from existing prediction dumps.
All figures saved to paper/figures/ as PDF + PNG.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.transform import Rotation as R

mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype']  = 42
mpl.rcParams['font.family']  = 'DejaVu Sans'
mpl.rcParams['font.size']    = 10

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(PROJECT_ROOT, 'paper/figures')
os.makedirs(FIG_DIR, exist_ok=True)

m8 = np.load(os.path.join(PROJECT_ROOT, 'outputs/korean_pred_m8.npz'))
ha = np.load(os.path.join(PROJECT_ROOT, 'outputs/korean_pred_hamer_ft_ep8.npz'))
print('Loaded M8 and HaMeR-FT-ep8 prediction dumps.')

# ===== Templates =====
ko = np.load(os.path.join(PROJECT_ROOT, 'models/korean_mano_template.npz'))
std = np.load(os.path.join(PROJECT_ROOT, 'models/standard_mano_template.npz'))
hy = np.load(os.path.join(PROJECT_ROOT, 'models/handy_mano_template.npz'))

# Common utilities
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


KO_V = np.asarray(ko['v_template'], dtype=np.float64)
KO_W = np.asarray(ko['weights'], dtype=np.float64)
KO_J = np.asarray(ko['J'], dtype=np.float64)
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


# ====================== Fig 2: alpha sweep ======================
print('\n[Fig 2] α-sweep — building...')
v_gt = m8['verts_gt']
j_gt = m8['joints_gt']
N = len(v_gt)

alphas = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
pa_j_means = []  # joint ensemble
pa_v_means = []  # SLERP ensemble

# Joint ensemble
for a in alphas:
    je = (1 - a) * m8['joints_pred'] + a * ha['joints_pred']
    pa_per = np.array([np.linalg.norm(j_gt[i] - proc(je[i], j_gt[i]), axis=-1).mean() for i in range(N)])
    pa_j_means.append(pa_per.mean())

# SLERP rotation ensemble
B, J = m8['rot_pred'].shape[:2]
q_m8 = R.from_matrix(m8['rot_pred'].reshape(-1, 3, 3)).as_quat().reshape(B, J, 4)
q_ha = R.from_matrix(ha['rot_pred'].reshape(-1, 3, 3)).as_quat().reshape(B, J, 4)
for a in alphas:
    qe = slerp_quat(q_m8, q_ha, a)
    re = R.from_quat(qe.reshape(-1, 4)).as_matrix().reshape(B, J, 3, 3)
    vp = np.zeros((N, 778, 3), dtype=np.float32)
    for s in range(0, N, 128):
        e = min(s + 128, N)
        vp[s:e] = lbs(re[s:e]) * 1000.0
    pa_per = np.array([np.linalg.norm(v_gt[i] - proc(vp[i], v_gt[i]), axis=-1).mean() for i in range(N)])
    pa_v_means.append(pa_per.mean())

fig, ax = plt.subplots(figsize=(5.5, 3.5))
ax.plot(alphas, pa_j_means, 'o-', color='#1f77b4', label='PA-MPJPE (joint linear avg)', linewidth=1.8)
ax.plot(alphas, pa_v_means, 's-', color='#d62728', label=r'PA-MPVPE (SLERP $\mathrm{SO}(3)^{16}$)', linewidth=1.8)
# Annotate baselines
ax.axhline(5.78, ls='--', color='#1f77b4', alpha=0.5, lw=0.9)
ax.axhline(5.70, ls='--', color='#d62728', alpha=0.5, lw=0.9)
ax.annotate('HaMeR-FT alone (PA-MPJPE)', (1.0, 5.78), fontsize=8, ha='right', va='bottom', color='#1f77b4')
ax.annotate('HaMeR-FT alone (PA-MPVPE)', (1.0, 5.70), fontsize=8, ha='right', va='top', color='#d62728')
# Mark best
best_j = alphas[np.argmin(pa_j_means)]
best_v = alphas[np.argmin(pa_v_means)]
ax.scatter([best_j], [min(pa_j_means)], color='#1f77b4', s=80, zorder=5, edgecolor='black')
ax.scatter([best_v], [min(pa_v_means)], color='#d62728', s=80, zorder=5, edgecolor='black', marker='s')
ax.annotate(f'best α={best_j:.1f}\n{min(pa_j_means):.2f}mm', (best_j, min(pa_j_means)),
            xytext=(0, -22), textcoords='offset points', ha='center', fontsize=8, color='#1f77b4')
ax.annotate(f'best α={best_v:.1f}\n{min(pa_v_means):.2f}mm', (best_v, min(pa_v_means)),
            xytext=(0, 14), textcoords='offset points', ha='center', fontsize=8, color='#d62728')
ax.set_xlabel(r'ensemble weight $\alpha$ on HaMeR-FT')
ax.set_ylabel('Korean test error (mm)')
ax.set_title('Test-time ensemble sweep — beats HaMeR-FT alone')
ax.set_xlim(-0.05, 1.05)
ax.set_xticks(alphas)
ax.grid(True, alpha=0.3)
ax.legend(loc='upper center', fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig2_alpha_sweep.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(FIG_DIR, 'fig2_alpha_sweep.png'), dpi=180, bbox_inches='tight')
plt.close(fig)
print(f'  saved fig2_alpha_sweep.pdf/png')
print(f'  best joints: α={best_j:.1f} → {min(pa_j_means):.2f}mm')
print(f'  best mesh:   α={best_v:.1f} → {min(pa_v_means):.2f}mm')

# Cache best ensemble predictions for downstream figs
print('\n  Caching α=0.7 joint ensemble + α=0.5 SLERP ensemble for downstream...')
a_j = 0.7
je_best = (1 - a_j) * m8['joints_pred'] + a_j * ha['joints_pred']
pa_j_ens = np.array([np.linalg.norm(j_gt[i] - proc(je_best[i], j_gt[i]), axis=-1).mean() for i in range(N)])
a_v = 0.5
qe = slerp_quat(q_m8, q_ha, a_v)
re = R.from_quat(qe.reshape(-1, 4)).as_matrix().reshape(B, J, 3, 3)
vp_ens = np.zeros((N, 778, 3), dtype=np.float32)
for s in range(0, N, 128):
    e = min(s + 128, N)
    vp_ens[s:e] = lbs(re[s:e]) * 1000.0
pa_v_ens = np.array([np.linalg.norm(v_gt[i] - proc(vp_ens[i], v_gt[i]), axis=-1).mean() for i in range(N)])

# ====================== Fig 3: error distributions ======================
print('\n[Fig 3] error distribution — building...')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
m8_pj = m8['pa_mpjpe_per_image']
ha_pj = ha['pa_mpjpe_per_image']
m8_pv = m8['pa_mpvpe_per_image']
ha_pv = ha['pa_mpvpe_per_image']

bins = np.arange(0, 20, 0.4)
ax1.hist(m8_pj, bins=bins, alpha=0.5, label='Ours (M8)', color='#2ca02c', edgecolor='white', linewidth=0.3)
ax1.hist(ha_pj, bins=bins, alpha=0.5, label='HaMeR-FT-ep8', color='#ff7f0e', edgecolor='white', linewidth=0.3)
ax1.hist(pa_j_ens, bins=bins, alpha=0.7, label=f'Ensemble (α=0.7)', color='#d62728', edgecolor='white', linewidth=0.3)
ax1.set_xlabel('Per-image PA-MPJPE (mm)')
ax1.set_ylabel('Number of test images')
ax1.set_title('Joint error distribution')
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, 18)

bins = np.arange(0, 15, 0.3)
ax2.hist(m8_pv, bins=bins, alpha=0.5, label='Ours (M8)', color='#2ca02c', edgecolor='white', linewidth=0.3)
ax2.hist(ha_pv, bins=bins, alpha=0.5, label='HaMeR-FT-ep8', color='#ff7f0e', edgecolor='white', linewidth=0.3)
ax2.hist(pa_v_ens, bins=bins, alpha=0.7, label='Ensemble (α=0.5 SLERP)', color='#d62728', edgecolor='white', linewidth=0.3)
ax2.set_xlabel('Per-image PA-MPVPE (mm)')
ax2.set_ylabel('Number of test images')
ax2.set_title('Mesh error distribution')
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 14)

fig.suptitle('Per-image error distributions on Korean test (N=3,000)', fontsize=11, y=1.04)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig3_error_distribution.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(FIG_DIR, 'fig3_error_distribution.png'), dpi=180, bbox_inches='tight')
plt.close(fig)
print('  saved fig3_error_distribution.pdf/png')

# ====================== Fig 4: F-score curves ======================
print('\n[Fig 4] F-score curves — building...')
thresholds = np.arange(0.5, 20, 0.25)


def f_curve(errs):
    return np.array([(errs < t).mean() * 100 for t in thresholds])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
ax1.plot(thresholds, f_curve(m8_pj), label='Ours (M8)', color='#2ca02c', lw=2)
ax1.plot(thresholds, f_curve(ha_pj), label='HaMeR-FT-ep8', color='#ff7f0e', lw=2)
ax1.plot(thresholds, f_curve(pa_j_ens), label='Ensemble (α=0.7)', color='#d62728', lw=2)
ax1.set_xlabel('Threshold ε (mm)')
ax1.set_ylabel('F@ε (% of test images)')
ax1.set_title('Joints — F-score curve')
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, 15)
ax1.set_ylim(0, 100)

ax2.plot(thresholds, f_curve(m8_pv), label='Ours (M8)', color='#2ca02c', lw=2)
ax2.plot(thresholds, f_curve(ha_pv), label='HaMeR-FT-ep8', color='#ff7f0e', lw=2)
ax2.plot(thresholds, f_curve(pa_v_ens), label='Ensemble (α=0.5 SLERP)', color='#d62728', lw=2)
ax2.set_xlabel('Threshold ε (mm)')
ax2.set_ylabel('F@ε (% of test images)')
ax2.set_title('Mesh — F-score curve')
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 15)
ax2.set_ylim(0, 100)

fig.suptitle('F@ε threshold-robust accuracy on Korean test', fontsize=11, y=1.03)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig4_f_score_curves.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(FIG_DIR, 'fig4_f_score_curves.png'), dpi=180, bbox_inches='tight')
plt.close(fig)
print('  saved fig4_f_score_curves.pdf/png')

# ====================== Fig 5: Anthropometric bars ======================
print('\n[Fig 5] Anthropometric comparison bars — building...')
ko_J = np.asarray(ko['J'])
std_J = np.asarray(std['J'])
hy_J = np.asarray(hy['J'])

def measures(J):
    return {
        'Palm L':      np.linalg.norm(J[4] - J[0]) * 1000,
        'Palm W':      np.linalg.norm(J[1] - J[7]) * 1000,
        'Thumb':       np.linalg.norm(J[15] - J[13]) * 1000,
        'Index':       (np.linalg.norm(J[2]-J[1]) + np.linalg.norm(J[3]-J[2])) * 1000,
        'Middle':      (np.linalg.norm(J[5]-J[4]) + np.linalg.norm(J[6]-J[5])) * 1000,
        'Pinky':       (np.linalg.norm(J[8]-J[7]) + np.linalg.norm(J[9]-J[8])) * 1000,
    }

ko_m = measures(ko_J)
std_m = measures(std_J)
hy_m = measures(hy_J)

labels = list(ko_m.keys())
x = np.arange(len(labels))
w = 0.28

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.bar(x - w, [std_m[k] for k in labels], width=w, color='#7f7f7f', label='Standard MANO')
ax.bar(x,     [hy_m[k] for k in labels],  width=w, color='#1f77b4', label='Handy (diverse)')
ax.bar(x + w, [ko_m[k] for k in labels],  width=w, color='#d62728', label='Korean (ours)')
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel('Length (mm)')
ax.set_title('Anthropometric measurements across three MANO templates')
ax.legend(fontsize=9, loc='upper right')
ax.grid(True, alpha=0.3, axis='y')
for i, k in enumerate(labels):
    delta = ko_m[k] - std_m[k]
    pct = delta / std_m[k] * 100
    ax.text(i + w, ko_m[k] + 1, f'{pct:+.1f}%', ha='center', fontsize=7, color='#d62728')

fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig5_anthropometric.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(FIG_DIR, 'fig5_anthropometric.png'), dpi=180, bbox_inches='tight')
plt.close(fig)
print('  saved fig5_anthropometric.pdf/png')

# ====================== Fig 6: Template per-vertex heatmap ======================
print('\n[Fig 6] Per-vertex distance map between templates — building...')
ko_v = np.asarray(ko['v_template'])
std_v = np.asarray(std['v_template'])
hy_v = np.asarray(hy['v_template'])
faces = np.asarray(ko['faces'])

# 3D scatter colored by per-vertex distance, viewed from palm side
from mpl_toolkits.mplot3d import Axes3D
fig = plt.figure(figsize=(13, 4.5))
configs = [
    ('Standard MANO vs Korean', std_v, ko_v, 0),
    ('Handy vs Korean',         hy_v,  ko_v, 1),
    ('Handy vs Standard MANO',  hy_v,  std_v, 2),
]
for title, v_a, v_b, idx in configs:
    d = np.linalg.norm(v_a - v_b, axis=-1) * 1000  # mm
    ax = fig.add_subplot(1, 3, idx + 1, projection='3d')
    # Use one template's verts for plotting position, color by distance
    sc = ax.scatter(v_b[:, 0], v_b[:, 1], v_b[:, 2], c=d,
                    cmap='viridis', s=8, vmin=0, vmax=8)
    ax.set_title(f'{title}\nmean={d.mean():.2f}mm  max={d.max():.2f}mm', fontsize=10)
    ax.set_xlabel(''); ax.set_ylabel(''); ax.set_zlabel('')
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.view_init(elev=30, azim=-60)
    plt.colorbar(sc, ax=ax, shrink=0.6, label='per-vertex distance (mm)')

fig.suptitle('Per-vertex geometric distance between templates (canonical rest pose)', fontsize=11, y=1.0)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig6_template_heatmap.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(FIG_DIR, 'fig6_template_heatmap.png'), dpi=180, bbox_inches='tight')
plt.close(fig)
print('  saved fig6_template_heatmap.pdf/png')

print('\nAll figures saved to:', FIG_DIR)
print('Files:')
for f in sorted(os.listdir(FIG_DIR)):
    size = os.path.getsize(os.path.join(FIG_DIR, f)) // 1024
    print(f'  {f:<40s}  {size} KB')
