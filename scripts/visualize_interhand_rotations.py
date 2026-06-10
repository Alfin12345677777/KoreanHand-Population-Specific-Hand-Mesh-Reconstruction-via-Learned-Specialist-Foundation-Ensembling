#!/usr/bin/env python3
"""
Visual validation of InterHand corrected rotation matrices.

For a set of random InterHand samples, renders a 2x2 grid per sample:
  Top-left:     Cropped image with 2D landmarks overlaid
  Top-right:    GT 3D joints (scatter + bones) in 3D view
  Bottom-left:  FK skeleton from rotation matrices in 3D view
  Bottom-right: Overlay of GT (blue) vs FK (red) for mismatch check

Also does the same for FreiHAND samples as a sanity reference.

Output: outputs/interhand_rotation_visual_check.png
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from PIL import Image

# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')

# MANO FK parent chain (16 joints)
FK_PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]

# MANO 16-joint names
MANO_JOINT_NAMES = [
    'Wrist',
    'Index_MCP', 'Index_PIP', 'Index_DIP',
    'Middle_MCP', 'Middle_PIP', 'Middle_DIP',
    'Pinky_MCP', 'Pinky_PIP', 'Pinky_DIP',
    'Ring_MCP', 'Ring_PIP', 'Ring_DIP',
    'Thumb_CMC', 'Thumb_MCP', 'Thumb_IP',
]

# Map MANO 16 joints to MediaPipe 21 joint indices
MANO16_TO_MP21 = [0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3]

# MediaPipe 21-joint bone connectivity
BONES_MP = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # index
    (0, 9), (9, 10), (10, 11), (11, 12),    # middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # pinky
]

# MANO 16-joint bone connectivity (from parent chain)
BONES_MANO16 = [(j, FK_PARENTS[j]) for j in range(1, 16)]


def load_rest_joints():
    """Load rest-pose joint positions from k_mano_joint_regressor.json.

    Returns (16, 3) array in mm, ordered:
        wrist, index1/2/3, middle1/2/3, pinky1/2/3, ring1/2/3, thumb1/2/3
    """
    path = os.path.join(PROJECT_ROOT, 'models', 'k_mano_joint_regressor.json')
    with open(path, 'r') as f:
        data = json.load(f)

    joint_order = [
        'wrist',
        'index1', 'index2', 'index3',
        'middle1', 'middle2', 'middle3',
        'pinky1', 'pinky2', 'pinky3',
        'ring1', 'ring2', 'ring3',
        'thumb1', 'thumb2', 'thumb3',
    ]
    positions = np.array([data[name]['position_mm'] for name in joint_order],
                         dtype=np.float64)
    return positions


def forward_kinematics(rotations, rest_joints):
    """Compute FK positions from local rotation matrices and rest joints.

    Args:
        rotations: (16, 3, 3) local rotation matrices
        rest_joints: (16, 3) rest-pose joint positions

    Returns:
        positions: (16, 3) global joint positions
    """
    n_joints = len(FK_PARENTS)
    global_rot = np.zeros((n_joints, 3, 3))
    global_pos = np.zeros((n_joints, 3))

    # Wrist (root)
    global_rot[0] = rotations[0]
    global_pos[0] = rest_joints[0]

    for j in range(1, n_joints):
        p = FK_PARENTS[j]
        global_rot[j] = global_rot[p] @ rotations[j]
        global_pos[j] = global_pos[p] + global_rot[p] @ (rest_joints[j] - rest_joints[p])

    return global_pos


def axis_angle_to_matrix(axis_angle):
    """Convert axis-angle (N, 3) to rotation matrix (N, 3, 3) via Rodrigues."""
    theta = np.linalg.norm(axis_angle, axis=-1, keepdims=True)
    small = (theta.squeeze(-1) < 1e-8)
    theta_safe = np.clip(theta, 1e-8, None)
    k = axis_angle / theta_safe

    K = np.zeros((*k.shape[:-1], 3, 3))
    K[..., 0, 1] = -k[..., 2]
    K[..., 0, 2] = k[..., 1]
    K[..., 1, 0] = k[..., 2]
    K[..., 1, 2] = -k[..., 0]
    K[..., 2, 0] = -k[..., 1]
    K[..., 2, 1] = k[..., 0]

    theta_exp = theta_safe[..., np.newaxis]
    I = np.eye(3)
    R = I + np.sin(theta_exp) * K + (1 - np.cos(theta_exp)) * (K @ K)
    R[small] = np.eye(3)
    return R


def plot_skeleton_3d(ax, joints, bones, color='blue', label=None, alpha=1.0):
    """Plot 3D skeleton on a given axis.

    Args:
        ax: matplotlib 3D axis
        joints: (N, 3)
        bones: list of (i, j) pairs
        color: scatter/line color
        label: optional label for legend
        alpha: transparency
    """
    ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2],
               c=color, s=15, alpha=alpha, label=label, zorder=5)
    for i, j in bones:
        if i < len(joints) and j < len(joints):
            ax.plot([joints[i, 0], joints[j, 0]],
                    [joints[i, 1], joints[j, 1]],
                    [joints[i, 2], joints[j, 2]],
                    c=color, alpha=alpha * 0.7, linewidth=1.2)


def set_equal_aspect_3d(ax, points):
    """Set equal aspect ratio for 3D plot centered on the point cloud."""
    center = points.mean(axis=0)
    max_range = (points.max(axis=0) - points.min(axis=0)).max() / 2.0
    max_range = max(max_range, 1.0)
    margin = max_range * 1.2
    ax.set_xlim(center[0] - margin, center[0] + margin)
    ax.set_ylim(center[1] - margin, center[1] + margin)
    ax.set_zlim(center[2] - margin, center[2] + margin)
    ax.set_box_aspect([1, 1, 1])


def visualize_interhand_samples(indices, rotations, joints_3d, landmarks,
                                rest_joints, crop_dir):
    """Create visualization rows for InterHand samples.

    Returns list of (image, gt_joints_mp21, fk_joints_mp21, lm_2d) tuples.
    """
    results = []
    for idx in indices:
        # Load crop image
        img_path = os.path.join(crop_dir, f'{idx:06d}.jpg')
        if os.path.exists(img_path):
            img = np.array(Image.open(img_path))
        else:
            img = np.zeros((224, 224, 3), dtype=np.uint8)

        # 2D landmarks (42,) -> (21, 2)
        lm = landmarks[idx].reshape(21, 2)

        # GT 3D joints in MediaPipe order (21, 3)
        gt_mp21 = joints_3d[idx]  # already in MP order

        # FK from rotation matrices
        R = rotations[idx]  # (16, 3, 3)
        fk_mano16 = forward_kinematics(R, rest_joints)  # (16, 3)

        # Map MANO16 FK to MediaPipe21 positions (only the 16 joints we have)
        # We'll place FK joints at the MANO16_TO_MP21 indices
        fk_mp21 = np.full((21, 3), np.nan)
        for m, mp in enumerate(MANO16_TO_MP21):
            fk_mp21[mp] = fk_mano16[m]

        results.append((img, gt_mp21, fk_mp21, lm, idx))
    return results


def visualize_freihand_samples(indices, pose_params, training_xyz, rest_joints):
    """Create visualization rows for FreiHAND samples.

    Returns list of (gt_joints_mp21, fk_joints_mp21) tuples.
    """
    results = []
    for idx in indices:
        # GT 3D joints (already MediaPipe order in FreiHAND)
        gt_mp21 = np.array(training_xyz[idx])  # (21, 3)

        # FK from axis-angle pose params
        aa = pose_params[idx].reshape(16, 3)
        R = axis_angle_to_matrix(aa)  # (16, 3, 3)
        fk_mano16 = forward_kinematics(R, rest_joints)  # (16, 3)

        fk_mp21 = np.full((21, 3), np.nan)
        for m, mp in enumerate(MANO16_TO_MP21):
            fk_mp21[mp] = fk_mano16[m]

        results.append((gt_mp21, fk_mp21, idx))
    return results


def main():
    np.random.seed(42)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading data...")
    # InterHand data
    ih_rot = np.load(os.path.join(DATA_DIR, 'interhand_rotations.npy'))
    ih_j3d = np.load(os.path.join(DATA_DIR, 'interhand_joints_3d.npy'))
    ih_lm = np.load(os.path.join(DATA_DIR, 'interhand_landmarks.npy'))
    crop_dir = os.path.join(DATA_DIR, 'interhand_crops')

    print(f"  InterHand: rotations {ih_rot.shape}, joints {ih_j3d.shape}, "
          f"landmarks {ih_lm.shape}")

    # FreiHAND data
    frei_pose = np.load(os.path.join(DATA_DIR, 'pose_params.npy'))
    with open(os.path.join(DATA_DIR, 'training_xyz.json'), 'r') as f:
        frei_xyz = json.load(f)
    print(f"  FreiHAND: pose_params {frei_pose.shape}, "
          f"training_xyz {len(frei_xyz)} samples")

    # Rest joints
    rest_joints = load_rest_joints()
    print(f"  Rest joints: {rest_joints.shape}")

    # Pick random samples
    n_ih = 6
    n_fh = 3
    ih_indices = np.random.choice(len(ih_rot), size=n_ih, replace=False)
    fh_indices = np.random.choice(min(32560, len(frei_pose)), size=n_fh, replace=False)

    print(f"\nInterHand sample indices: {ih_indices}")
    print(f"FreiHAND sample indices: {fh_indices}")

    # Generate visualizations
    ih_results = visualize_interhand_samples(
        ih_indices, ih_rot, ih_j3d, ih_lm, rest_joints, crop_dir)
    fh_results = visualize_freihand_samples(
        fh_indices, frei_pose, frei_xyz, rest_joints)

    # ──────────────────────────────────────────────────────────────
    # Plot: InterHand samples (6 rows x 4 cols) + FreiHAND (3 rows x 3 cols)
    # ──────────────────────────────────────────────────────────────
    total_rows = n_ih + n_fh
    fig = plt.figure(figsize=(22, 5 * total_rows))

    # InterHand rows
    for row_i, (img, gt_mp21, fk_mp21, lm_2d, sample_idx) in enumerate(ih_results):
        print(f"  Plotting InterHand sample {sample_idx}...")

        # --- Top-left: cropped image with 2D landmarks ---
        ax1 = fig.add_subplot(total_rows, 4, row_i * 4 + 1)
        ax1.imshow(img)
        # Landmarks are normalized [0,1], scale to image size
        h, w = img.shape[:2]
        lm_x = lm_2d[:, 0] * w
        lm_y = lm_2d[:, 1] * h
        ax1.scatter(lm_x, lm_y, c='lime', s=8, zorder=5, edgecolors='black',
                    linewidths=0.3)
        for bi, bj in BONES_MP:
            ax1.plot([lm_x[bi], lm_x[bj]], [lm_y[bi], lm_y[bj]],
                     'lime', linewidth=0.8, alpha=0.7)
        ax1.set_title(f'IH #{sample_idx}: Crop + 2D LM', fontsize=9)
        ax1.axis('off')

        # --- Top-right: GT 3D joints ---
        ax2 = fig.add_subplot(total_rows, 4, row_i * 4 + 2, projection='3d')
        plot_skeleton_3d(ax2, gt_mp21, BONES_MP, color='blue', label='GT')
        set_equal_aspect_3d(ax2, gt_mp21)
        ax2.set_title('GT 3D Joints (MP21)', fontsize=9)
        ax2.view_init(elev=-80, azim=-90)

        # --- Bottom-left: FK skeleton from rotations ---
        ax3 = fig.add_subplot(total_rows, 4, row_i * 4 + 3, projection='3d')
        # Only plot valid (non-NaN) FK joints
        fk_valid_mask = ~np.isnan(fk_mp21[:, 0])
        fk_valid = fk_mp21[fk_valid_mask]
        # Plot bones only between valid joints
        fk_bones = [(i, j) for i, j in BONES_MANO16
                    if i < 16 and j < 16]
        plot_skeleton_3d(ax3, fk_mp21[fk_valid_mask], [], color='red')
        # Draw MANO16 bones in MANO space
        fk_mano16 = forward_kinematics(ih_rot[sample_idx], rest_joints)
        for j_idx in range(1, 16):
            p = FK_PARENTS[j_idx]
            ax3.plot([fk_mano16[j_idx, 0], fk_mano16[p, 0]],
                     [fk_mano16[j_idx, 1], fk_mano16[p, 1]],
                     [fk_mano16[j_idx, 2], fk_mano16[p, 2]],
                     c='red', alpha=0.7, linewidth=1.2)
        ax3.scatter(fk_mano16[:, 0], fk_mano16[:, 1], fk_mano16[:, 2],
                    c='red', s=15, zorder=5, label='FK')
        set_equal_aspect_3d(ax3, fk_mano16)
        ax3.set_title('FK from Rot Matrices (MANO16)', fontsize=9)
        ax3.view_init(elev=-80, azim=-90)

        # --- Bottom-right: Overlay GT vs FK ---
        ax4 = fig.add_subplot(total_rows, 4, row_i * 4 + 4, projection='3d')

        # For overlay, align FK to GT coordinate system:
        # Center both at wrist, scale FK to match GT bone length
        gt_centered = gt_mp21 - gt_mp21[0:1]
        fk_centered = fk_mano16 - fk_mano16[0:1]

        # Scale FK to match GT scale (using overall extent)
        gt_scale = np.linalg.norm(gt_centered, axis=-1).max()
        fk_scale = np.linalg.norm(fk_centered, axis=-1).max()
        if fk_scale > 1e-6:
            scale_factor = gt_scale / fk_scale
            fk_scaled = fk_centered * scale_factor
        else:
            fk_scaled = fk_centered

        # Map FK MANO16 to MP21 for direct comparison
        fk_as_mp21 = np.full((21, 3), np.nan)
        for m, mp in enumerate(MANO16_TO_MP21):
            fk_as_mp21[mp] = fk_scaled[m]

        # Plot GT (blue)
        plot_skeleton_3d(ax4, gt_centered, BONES_MP, color='blue', label='GT', alpha=0.7)
        # Plot FK mapped to MP21 positions (red) -- draw bones via MANO parent chain
        ax4.scatter(fk_scaled[:, 0], fk_scaled[:, 1], fk_scaled[:, 2],
                    c='red', s=15, zorder=5, alpha=0.7, label='FK')
        for j_idx in range(1, 16):
            p = FK_PARENTS[j_idx]
            ax4.plot([fk_scaled[j_idx, 0], fk_scaled[p, 0]],
                     [fk_scaled[j_idx, 1], fk_scaled[p, 1]],
                     [fk_scaled[j_idx, 2], fk_scaled[p, 2]],
                     c='red', alpha=0.5, linewidth=1.0)

        all_pts = np.vstack([gt_centered, fk_scaled])
        set_equal_aspect_3d(ax4, all_pts)
        ax4.set_title('Overlay: GT(blue) vs FK(red)', fontsize=9)
        ax4.legend(fontsize=7, loc='upper left')
        ax4.view_init(elev=-80, azim=-90)

        # Compute per-joint error for the 16 matched joints
        errors = []
        for m, mp in enumerate(MANO16_TO_MP21):
            err = np.linalg.norm(gt_centered[mp] - fk_scaled[m])
            errors.append(err)
        mean_err = np.mean(errors)
        print(f"    IH #{sample_idx}: mean joint error (scaled) = {mean_err:.2f}")

    # ──────────────────────────────────────────────────────────────
    # FreiHAND rows (3 rows, 3 cols: GT 3D, FK 3D, Overlay)
    # ──────────────────────────────────────────────────────────────
    for row_i, (gt_mp21, fk_mp21, sample_idx) in enumerate(fh_results):
        base_row = n_ih + row_i
        print(f"  Plotting FreiHAND sample {sample_idx}...")

        # --- Col 1: placeholder (no image for FreiHAND in this script) ---
        ax1 = fig.add_subplot(total_rows, 4, base_row * 4 + 1)
        ax1.text(0.5, 0.5, f'FreiHAND #{sample_idx}\n(no crop)', fontsize=12,
                 ha='center', va='center', transform=ax1.transAxes,
                 bbox=dict(boxstyle='round', facecolor='lightyellow'))
        ax1.axis('off')
        ax1.set_title(f'FH #{sample_idx}', fontsize=9)

        # --- Col 2: GT 3D joints ---
        ax2 = fig.add_subplot(total_rows, 4, base_row * 4 + 2, projection='3d')
        plot_skeleton_3d(ax2, gt_mp21, BONES_MP, color='blue', label='GT')
        set_equal_aspect_3d(ax2, gt_mp21)
        ax2.set_title('GT 3D Joints (MP21)', fontsize=9)
        ax2.view_init(elev=-80, azim=-90)

        # --- Col 3: FK skeleton ---
        fk_mano16 = forward_kinematics(
            axis_angle_to_matrix(frei_pose[sample_idx].reshape(16, 3)),
            rest_joints)
        ax3 = fig.add_subplot(total_rows, 4, base_row * 4 + 3, projection='3d')
        ax3.scatter(fk_mano16[:, 0], fk_mano16[:, 1], fk_mano16[:, 2],
                    c='red', s=15, zorder=5)
        for j_idx in range(1, 16):
            p = FK_PARENTS[j_idx]
            ax3.plot([fk_mano16[j_idx, 0], fk_mano16[p, 0]],
                     [fk_mano16[j_idx, 1], fk_mano16[p, 1]],
                     [fk_mano16[j_idx, 2], fk_mano16[p, 2]],
                     c='red', alpha=0.7, linewidth=1.2)
        set_equal_aspect_3d(ax3, fk_mano16)
        ax3.set_title('FK from Pose Params (MANO16)', fontsize=9)
        ax3.view_init(elev=-80, azim=-90)

        # --- Col 4: Overlay ---
        ax4 = fig.add_subplot(total_rows, 4, base_row * 4 + 4, projection='3d')

        gt_centered = gt_mp21 - gt_mp21[0:1]
        fk_centered = fk_mano16 - fk_mano16[0:1]

        gt_scale = np.linalg.norm(gt_centered, axis=-1).max()
        fk_scale_val = np.linalg.norm(fk_centered, axis=-1).max()
        if fk_scale_val > 1e-6:
            scale_factor = gt_scale / fk_scale_val
            fk_scaled = fk_centered * scale_factor
        else:
            fk_scaled = fk_centered

        plot_skeleton_3d(ax4, gt_centered, BONES_MP, color='blue', label='GT', alpha=0.7)
        ax4.scatter(fk_scaled[:, 0], fk_scaled[:, 1], fk_scaled[:, 2],
                    c='red', s=15, zorder=5, alpha=0.7, label='FK')
        for j_idx in range(1, 16):
            p = FK_PARENTS[j_idx]
            ax4.plot([fk_scaled[j_idx, 0], fk_scaled[p, 0]],
                     [fk_scaled[j_idx, 1], fk_scaled[p, 1]],
                     [fk_scaled[j_idx, 2], fk_scaled[p, 2]],
                     c='red', alpha=0.5, linewidth=1.0)

        all_pts = np.vstack([gt_centered, fk_scaled])
        set_equal_aspect_3d(ax4, all_pts)
        ax4.set_title('Overlay: GT(blue) vs FK(red)', fontsize=9)
        ax4.legend(fontsize=7, loc='upper left')
        ax4.view_init(elev=-80, azim=-90)

        errors = []
        for m, mp in enumerate(MANO16_TO_MP21):
            err = np.linalg.norm(gt_centered[mp] - fk_scaled[m])
            errors.append(err)
        mean_err = np.mean(errors)
        print(f"    FH #{sample_idx}: mean joint error (scaled) = {mean_err:.2f}")

    plt.suptitle('InterHand Rotation Matrix Visual Validation\n'
                 '(Top 6 rows: InterHand, Bottom 3 rows: FreiHAND reference)',
                 fontsize=14, y=1.0)
    plt.tight_layout()

    out_path = os.path.join(OUTPUT_DIR, 'interhand_rotation_visual_check.png')
    fig.savefig(out_path, dpi=120, bbox_inches='tight', pad_inches=0.3)
    plt.close(fig)
    print(f"\nSaved to {out_path}")
    print(f"  Image size: {os.path.getsize(out_path) / 1024:.0f} KB")


if __name__ == '__main__':
    main()
