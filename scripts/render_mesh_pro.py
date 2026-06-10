"""
render_mesh_pro.py — Professional mesh rendering with depth-correct compositing.
Uses pyrender (OpenGL via EGL) for proper z-buffered rendering.
"""
import os
os.environ['PYOPENGL_PLATFORM'] = 'egl'

import sys
import numpy as np
import pyrender
import trimesh
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))


def render_mesh(vertices_m, faces, camera_yaw=-30, camera_pitch=15,
                color=(0.95, 0.78, 0.68, 1.0),
                resolution=(512, 512), background=(1, 1, 1)):
    verts = vertices_m - vertices_m.mean(axis=0)
    extent = max(verts.max() - verts.min(), 1e-6)
    cam_distance = extent * 2.5
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    _ = mesh.vertex_normals
    material = pyrender.MetallicRoughnessMaterial(
        metallicFactor=0.05, roughnessFactor=0.55,
        baseColorFactor=color, alphaMode='OPAQUE')
    pmesh = pyrender.Mesh.from_trimesh(mesh, material=material, smooth=True)
    # Brighter ambient + scene
    scene = pyrender.Scene(bg_color=background, ambient_light=[0.55, 0.55, 0.55])
    scene.add(pmesh)
    yaw, pitch = np.deg2rad(camera_yaw), np.deg2rad(camera_pitch)
    R_yaw = np.array([[np.cos(yaw), 0, np.sin(yaw)],
                      [0, 1, 0],
                      [-np.sin(yaw), 0, np.cos(yaw)]])
    R_pitch = np.array([[1, 0, 0],
                        [0, np.cos(pitch), -np.sin(pitch)],
                        [0, np.sin(pitch), np.cos(pitch)]])
    R = R_yaw @ R_pitch
    cam_pose = np.eye(4); cam_pose[:3, :3] = R
    cam_pose[:3, 3] = R @ np.array([0, 0, cam_distance])
    camera = pyrender.PerspectiveCamera(yfov=np.pi/4, aspectRatio=1.0)
    scene.add(camera, pose=cam_pose)
    for ly_d, lp_d, intensity in [(60, 30, 5.0), (-120, 20, 3.5), (0, -45, 2.5), (180, 0, 1.5)]:
        ly, lp = np.deg2rad(ly_d), np.deg2rad(lp_d)
        L_yaw = np.array([[np.cos(ly), 0, np.sin(ly)],
                          [0, 1, 0],
                          [-np.sin(ly), 0, np.cos(ly)]])
        L_pitch = np.array([[1, 0, 0],
                            [0, np.cos(lp), -np.sin(lp)],
                            [0, np.sin(lp), np.cos(lp)]])
        L_R = L_yaw @ L_pitch
        light_pose = np.eye(4); light_pose[:3, :3] = L_R
        light_pose[:3, 3] = L_R @ np.array([0, 0, cam_distance])
        light = pyrender.DirectionalLight(color=[1, 1, 1], intensity=intensity)
        scene.add(light, pose=light_pose)
    r = pyrender.OffscreenRenderer(viewport_width=resolution[0],
                                   viewport_height=resolution[1])
    color_img, _ = r.render(scene)
    r.delete()
    return color_img


def render_gallery(checkpoint_path, sample_indices, out_path, n_views=2):
    """Compare 3 mesh paths side-by-side: GT, M8 direct, IK fallback."""
    from mesh_pipeline import MeshPipeline
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import torch

    print(f'Loading pipeline with {os.path.basename(checkpoint_path)}...')
    pipe = MeshPipeline(
        hybrid_ckpt_path=checkpoint_path,
        rgb_ckpt_path=os.path.join(PROJECT_ROOT, 'models/rgb_pos_pretrained_aug.pth'),
        fallback_threshold_mm=8.0,  # Procrustes-aligned distance; >8mm means rotations truly bad
    )

    DATA = os.path.join(PROJECT_ROOT, 'data/aihub_korean_test')
    lm_arr = np.load(f'{DATA}/landmarks2d.npy').astype(np.float32)
    rot_gt = np.load(f'{DATA}/rotations.npy').astype(np.float32)
    img_dir = f'{DATA}/rgb'

    n = len(sample_indices)
    # rows: image | GT mesh | M8-direct mesh | IK fallback mesh
    n_rows = 4
    fig, axes = plt.subplots(n_rows, n, figsize=(n * 2.5, n_rows * 2.5))
    if n == 1: axes = axes.reshape(-1, 1)
    fig.suptitle(f'{os.path.basename(checkpoint_path)} — GT vs Direct vs IK fallback',
                 fontsize=12, fontweight='bold')

    for col, idx in enumerate(sample_indices):
        # Row 0: image
        axes[0, col].imshow(Image.open(f'{img_dir}/{idx:06d}.jpg'))
        axes[0, col].set_title(f's{idx}', fontsize=9); axes[0, col].axis('off')

        # Row 1: GT mesh
        rot_gt_t = torch.tensor(rot_gt[idx], dtype=torch.float32, device=pipe.device)
        v_gt = pipe._lbs(rot_gt_t).cpu().numpy()
        img_gt = render_mesh(v_gt, pipe.faces, camera_yaw=-30, camera_pitch=10,
                             color=(0.55, 0.75, 0.95, 1.0))
        axes[1, col].imshow(img_gt)
        if col == 0: axes[1, col].set_ylabel('GT', fontsize=10)
        axes[1, col].set_xticks([]); axes[1, col].set_yticks([])

        # Row 2: M8 DIRECT mesh (force no fallback)
        result_direct = pipe.predict_mesh(f'{img_dir}/{idx:06d}.jpg', landmarks_2d=lm_arr[idx])
        v_direct = result_direct['vertices']
        img_d = render_mesh(v_direct, pipe.faces, camera_yaw=-30, camera_pitch=10,
                             color=(0.95, 0.78, 0.68, 1.0))
        axes[2, col].imshow(img_d)
        if col == 0: axes[2, col].set_ylabel('M8 direct\n(rot head)', fontsize=9)
        axes[2, col].set_xticks([]); axes[2, col].set_yticks([])

        # Row 3: IK-from-ensemble mesh (force fallback via separate IK call)
        joints_target = result_direct['joints'] / 1000.0  # mm -> m
        rot_ik = pipe._ik_fit(joints_target, n_iter=500)
        v_ik = pipe._lbs(rot_ik).cpu().numpy()
        img_ik = render_mesh(v_ik, pipe.faces, camera_yaw=-30, camera_pitch=10,
                              color=(0.7, 0.95, 0.5, 1.0))
        axes[3, col].imshow(img_ik)
        if col == 0: axes[3, col].set_ylabel('IK fallback\n(from joints)', fontsize=9)
        axes[3, col].set_xticks([]); axes[3, col].set_yticks([])

    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'Saved -> {out_path}')


if __name__ == '__main__':
    sample_ids = [0, 500, 1000, 1500, 2000, 2700]
    render_gallery(
        checkpoint_path=os.path.join(PROJECT_ROOT, 'models/semgcn_hybrid_m8_fresh_rot_best_rot.pth'),
        sample_indices=sample_ids,
        out_path=os.path.join(PROJECT_ROOT, 'outputs/mesh_pro_M8.png'),
        n_views=2,
    )
