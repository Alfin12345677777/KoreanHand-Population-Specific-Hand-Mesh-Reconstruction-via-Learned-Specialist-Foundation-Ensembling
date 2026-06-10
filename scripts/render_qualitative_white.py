"""
render_qualitative_white.py
============================
Re-render the qualitative samples figure with a clean WHITE mesh material
on a neutral background. Two rows × five columns for paper compactness,
with all four predicted meshes Procrustes-aligned to the GT in each row
so they share the same axis for visual comparison.

Output: paper/figures/fig17_qualitative_samples.{pdf,png}
"""
import os, json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image
from scipy.linalg import orthogonal_procrustes
import trimesh

mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype']  = 42
mpl.rcParams['font.family']  = 'DejaVu Sans'

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --------------------------------------------------------------------
# Data
# --------------------------------------------------------------------
print('[load] inputs...')
m8 = np.load(os.path.join(ROOT, 'outputs/korean_pred_m8.npz'))
ha = np.load(os.path.join(ROOT, 'outputs/korean_pred_hamer_ft_ep8.npz'))
ko = np.load(os.path.join(ROOT, 'models/korean_mano_template.npz'))
FACES = np.asarray(ko['f'] if 'f' in ko.files else ko['faces'], dtype=np.int32)

v_gt = m8['verts_gt']
# Use the thumb-fixed predictions (learned-α with α[13]=1.0 override on
# thumb CMC, deferring to HaMeR for the biomechanically-critical saddle joint)
v_learned = np.load(os.path.join(ROOT, 'outputs/korean_pred_thumbfix_verts.npy'))
v_fix     = np.load(os.path.join(ROOT, 'outputs/korean_pred_fixed_alpha_verts.npy'))
v_ha = ha['verts_pred']
N = len(v_gt)

# --------------------------------------------------------------------
# Per-image PA-MPVPE (already aligned)
# --------------------------------------------------------------------
def proc_align(p, g):
    """Procrustes-align prediction p onto target g (similarity). Returns aligned p."""
    p = p.astype(np.float64); g = g.astype(np.float64)
    t1 = g.mean(0); t2 = p.mean(0)
    m1 = g - t1; m2 = p - t2
    s1 = np.linalg.norm(m1) + 1e-8
    s2 = np.linalg.norm(m2) + 1e-8
    Rmat, s = orthogonal_procrustes(m1 / s1, m2 / s2)
    p_aligned = (m2 / s2) @ Rmat.T * s * s1 + t1
    return p_aligned

# Errors computed against the thumb-fixed learned-α prediction (the one we render)
pa_v_learned_raw = np.load(os.path.join(ROOT, 'outputs/korean_pred_learned_alpha_pavpe.npy'))
pa_v_learned     = np.load(os.path.join(ROOT, 'outputs/korean_pred_thumbfix_pavpe.npy'))
pa_v_fix     = np.array([np.linalg.norm(v_gt[i] - proc_align(v_fix[i], v_gt[i]), axis=-1).mean() for i in range(N)])
pa_v_ha      = np.array([np.linalg.norm(v_gt[i] - proc_align(v_ha[i],  v_gt[i]), axis=-1).mean() for i in range(N)])

# --------------------------------------------------------------------
# Sample selection — TWO grasps that show interesting articulation
# Constraint: prediction errors should be representative (not too small)
# and the grasp must have visible finger detail
# --------------------------------------------------------------------
meta = json.load(open(os.path.join(ROOT, 'data/aihub_korean_test/meta.json')))
frames = meta['frames']

# --------------------------------------------------------------------
# Pick TWO samples: one strong success, one honest failure case
#  - SUCCESS: large HaMeR -> learned gap, mid-range errors (the win story)
#  - FAILURE: high learned-α error, shows the residual limitation
# --------------------------------------------------------------------
gap = pa_v_ha - pa_v_learned   # positive = learned-α better

# 1) Strong success
success_preferred = ['Writing_Tripod', 'Tripod', 'Palmar_Pinch',
                     'Lateral', 'Power_Sphere', 'Light_Tool']
success_idx = None
for idx in sorted(range(N), key=lambda i: -gap[i]):
    g = frames[idx]['grasp']
    if g in success_preferred and pa_v_learned[idx] < 5.5 and gap[idx] > 2.0:
        success_idx = idx
        break

# 2) Honest failure: cases where the gating mechanism MAKES things WORSE
#    than HaMeR-FT alone. Picks from mid-error range (8-13mm) so the GT is
#    not just label-noise, and from visible grasps (not heavily occluded).
visible_grasps = {'Tripod', 'Power_Sphere', 'Ring', 'Light_Tool',
                   'Inferior_Pincer', 'Writing_Tripod', 'Adducted_Thumb'}
failure_idx = None
for idx in sorted(np.where((pa_v_learned >= 8.0) & (pa_v_learned <= 13.0)
                             & (gap < -0.3))[0],
                    key=lambda i: -pa_v_learned[i]):
    if frames[idx]['grasp'] in visible_grasps:
        failure_idx = idx
        break
if failure_idx is None:
    failure_idx = sorted(range(N), key=lambda i: -pa_v_learned[i])[10]

selected = [(success_idx, 'success'), (failure_idx, 'failure')]
print(f'[select] {len(selected)} samples (1 success + 1 failure):')
for idx, kind in selected:
    print(f'  [{kind:7s}] idx={idx:4d} grasp={frames[idx]["grasp"]:<22s} '
          f'obj={frames[idx]["object"]:<15s} '
          f'HaMeR={pa_v_ha[idx]:.2f}  Fix={pa_v_fix[idx]:.2f}  '
          f'Learned={pa_v_learned[idx]:.2f}mm')


# --------------------------------------------------------------------
# Renderer with Lambertian shading
# --------------------------------------------------------------------
def loop_subdivide(verts, faces, iterations=2):
    """Apply Loop subdivision iterations times. Produces a smooth high-res mesh.
    778 verts/1538 faces  ->  3093/6152 (iter=1)  ->  12337/24608 (iter=2)."""
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    if iterations > 0:
        mesh = mesh.subdivide_loop(iterations=iterations)
    return np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int32)


def render_mesh(ax, verts, faces, R_view=None):
    """Render mesh into a 3D axis. verts assumed centered & in mm.
    For best detail we expect Loop-subdivided geometry (12,337 verts)."""
    base_color = np.array([0.97, 0.95, 0.92])
    light_dir  = np.array([0.4, 0.7, 1.0]); light_dir  /= np.linalg.norm(light_dir)
    light_dir2 = np.array([-0.6, 0.3, 0.7]); light_dir2 /= np.linalg.norm(light_dir2)

    v = verts.astype(np.float64)
    if R_view is not None:
        v = v @ R_view.T

    tris = v[faces]
    edge1 = tris[:, 1] - tris[:, 0]
    edge2 = tris[:, 2] - tris[:, 0]
    normals = np.cross(edge1, edge2)
    n_len = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
    normals /= n_len

    shade1 = np.clip(normals @ light_dir, 0, 1)
    shade2 = np.clip(normals @ light_dir2, 0, 1)
    shade  = 0.62 + 0.30 * shade1 + 0.18 * shade2
    shade  = np.clip(shade, 0, 1.0)

    face_colors = np.tile(base_color, (len(faces), 1)) * shade[:, None]
    face_colors = np.clip(face_colors, 0, 1)

    # With 24k+ faces, drop the edge lines so they don't muddy the surface
    pc = Poly3DCollection(tris, facecolors=face_colors,
                          edgecolors=face_colors,
                          linewidths=0.0, antialiased=True)
    pc.set_zsort('max')
    ax.add_collection3d(pc)

    # Tight bounds — zoom in close to the hand
    span = v.max(0) - v.min(0)
    extent = max(span) * 0.50            # 50% margin = tight crop
    cx, cy, cz = v.mean(axis=0)
    ax.set_xlim(cx - extent, cx + extent)
    ax.set_ylim(cy - extent, cy + extent)
    ax.set_zlim(cz - extent, cz + extent)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.view_init(elev=0, azim=-90)


def build_view_R(yaw_deg, pitch_deg):
    """3D rotation: yaw around Y, pitch around X."""
    y, p = np.deg2rad(yaw_deg), np.deg2rad(pitch_deg)
    Ry = np.array([[np.cos(y), 0, np.sin(y)],
                   [0, 1, 0],
                   [-np.sin(y), 0, np.cos(y)]])
    Rp = np.array([[1, 0, 0],
                   [0, np.cos(p), -np.sin(p)],
                   [0, np.sin(p), np.cos(p)]])
    return Rp @ Ry


# --------------------------------------------------------------------
# Per-row canonicalization:
#   1. Center each mesh by its mean.
#   2. Procrustes-align every prediction to GT (so all 4 share the same axis).
#   3. Find a fixed viewing rotation R_view per row that shows the GT
#      hand from a 3/4 dorsal view (palm normal facing camera).
# --------------------------------------------------------------------
def canonicalize_row(verts_list):
    """Center each mesh and align all to GT (first entry)."""
    g = verts_list[0].astype(np.float64) - verts_list[0].mean(0)
    out = [g]
    for v in verts_list[1:]:
        p_aligned = proc_align(v.astype(np.float64), g + g.mean(0))  # uses g+t pattern
        # Re-center
        p_aligned = p_aligned - p_aligned.mean(0)
        # Re-center against same origin as g for stable framing
        out.append(p_aligned)
    return out


J_REGRESSOR = np.asarray(ko['J_regressor'], dtype=np.float64)  # (16, 778)

def best_view_for(gt_mesh):
    """Build a rotation so the hand is oriented:
       - fingertips pointing UP (+Y in screen)
       - dorsal (back) face toward camera (+Z)
       - then apply a small 3/4 tilt.

    Uses the joint regressor on the *un-subdivided* 778-vertex mesh to
    locate wrist and fingertip joints, then anchors the orientation."""
    # Joints from regressor (16, 3)
    joints = J_REGRESSOR @ gt_mesh   # (16, 3)
    wrist = joints[0]
    # Joints 3, 6, 9, 12 are index/middle/ring/pinky last-link tips
    # Joint 15 is thumb tip
    tip_joints = joints[[3, 6, 9, 12, 15]]
    fingertips_mean = tip_joints.mean(0)

    # "up" direction = wrist -> fingertips
    up = fingertips_mean - wrist
    up /= np.linalg.norm(up) + 1e-9

    # "side" direction = thumb tip relative to index tip (gives palm in/out plane)
    thumb_to_index = joints[3] - joints[15]   # index_tip - thumb_tip
    # Palm normal = up × thumb_to_index (right-hand rule)
    palm_normal = np.cross(up, thumb_to_index)
    palm_normal /= np.linalg.norm(palm_normal) + 1e-9

    # Re-orthogonalise the "side" axis so it is perpendicular to up + palm_normal
    side = np.cross(up, palm_normal)
    side /= np.linalg.norm(side) + 1e-9

    # matplotlib 3D with view_init(elev=0, azim=-90) has +Z as screen-up,
    # camera looking along -Y. So the desired mapping is:
    #   side        -> +X (horizontal)
    #   palm_normal -> -Y (toward the camera)
    #   up          -> +Z (vertical, fingertips point UP)
    R = np.stack([side, -palm_normal, up], axis=0)
    # 3/4 perspective tilt around the vertical axis (azim) for variety
    tilt = build_view_R(yaw_deg=-25, pitch_deg=10)
    return tilt @ R


# --------------------------------------------------------------------
# Build the figure
# --------------------------------------------------------------------
print('\n[render] composing figure...')
rgb_dir = os.path.join(ROOT, 'data/aihub_korean_test/rgb')

n_rows = len(selected)
fig = plt.figure(figsize=(15, 3.6 * n_rows))
col_titles = ['Input RGB', 'Ground truth', 'HaMeR-FT',
              r'Fixed-$\alpha$ ensemble', r'Learned-$\alpha$ (ours)']

gs = fig.add_gridspec(n_rows, 5, wspace=0.04, hspace=0.18,
                      left=0.04, right=0.99, top=0.95, bottom=0.04)

for row, (idx, kind) in enumerate(selected):
    # Canonicalize all four meshes in this row
    aligned = canonicalize_row([v_gt[idx], v_ha[idx], v_fix[idx], v_learned[idx]])
    R_view = best_view_for(aligned[0])

    # Apply Loop subdivision (×2 → 12,337 verts, our smooth Korean mesh)
    print(f'  row {row}: subdividing 4 meshes...', end='', flush=True)
    smooth = [loop_subdivide(v, FACES, iterations=2) for v in aligned]
    smooth_verts = [s[0] for s in smooth]
    smooth_faces = smooth[0][1]   # same topology for all
    print(f' → {smooth_verts[0].shape[0]} verts / {smooth_faces.shape[0]} faces')

    # Col 0: RGB
    ax0 = fig.add_subplot(gs[row, 0])
    img = Image.open(os.path.join(rgb_dir, f'{idx:06d}.jpg')).convert('RGB')
    ax0.imshow(img)
    ax0.axis('off')
    if row == 0:
        ax0.set_title(col_titles[0], fontsize=14, fontweight='bold', pad=8)
    row_label = ('SUCCESS\n' if kind == 'success' else 'FAILURE\n') + \
                 frames[idx]['grasp'].replace('_', ' ')
    row_color = '#1a7a1a' if kind == 'success' else '#b21f1f'
    ax0.text(-0.07, 0.5, row_label,
             transform=ax0.transAxes, rotation=90,
             va='center', ha='right', fontsize=11,
             color=row_color, fontweight='bold')

    # Cols 1-4: aligned + smoothly subdivided meshes
    for ci, (v, err, title) in enumerate([
        (smooth_verts[0], None,              col_titles[1]),
        (smooth_verts[1], pa_v_ha[idx],       col_titles[2]),
        (smooth_verts[2], pa_v_fix[idx],      col_titles[3]),
        (smooth_verts[3], pa_v_learned[idx],  col_titles[4]),
    ]):
        ax = fig.add_subplot(gs[row, ci + 1], projection='3d')
        render_mesh(ax, v, smooth_faces, R_view=R_view)
        if row == 0:
            color = '#b21f1f' if ci == 3 else 'black'
            ax.set_title(title, fontsize=14, fontweight='bold', pad=8, color=color)
        if err is not None:
            color = '#b21f1f' if ci == 3 else 'black'
            weight = 'bold' if ci == 3 else 'normal'
            ax.text2D(0.5, -0.02, f'PA-MPVPE: {err:.2f} mm',
                      transform=ax.transAxes, ha='center', va='top',
                      fontsize=11, color=color, fontweight=weight)

fig_dir = os.path.join(ROOT, 'paper/figures')
fig.savefig(os.path.join(fig_dir, 'fig17_qualitative_samples.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(fig_dir, 'fig17_qualitative_samples.png'),
            dpi=180, bbox_inches='tight')
plt.close(fig)
print('\nSaved -> fig17_qualitative_samples.pdf/png')
