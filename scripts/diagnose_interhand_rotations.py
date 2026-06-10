#!/usr/bin/env python3
"""
Deep diagnostic comparison of InterHand vs FreiHAND rotation matrices.

Checks:
  3. Axis direction compatibility (cosine similarity of mean axes per joint)
  4. Flexion sign check (project onto FreiHAND dominant axis, compare sign dist)
  5. Local vs global rotation check (MCP/PIP/DIP magnitude comparison)
  6. Joint order check (per-joint stats in MANO order)
  7. Handedness/mirroring check (axis consistency for right-hand convention)
"""

import numpy as np
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')

# MANO 16-joint names (joint 0 = wrist, then finger joints)
MANO_JOINT_NAMES = [
    'Wrist',
    'Index_MCP', 'Index_PIP', 'Index_DIP',
    'Middle_MCP', 'Middle_PIP', 'Middle_DIP',
    'Pinky_MCP', 'Pinky_PIP', 'Pinky_DIP',
    'Ring_MCP', 'Ring_PIP', 'Ring_DIP',
    'Thumb_CMC', 'Thumb_MCP', 'Thumb_IP',
]

_FLIP_JOINTS = [1, 2, 4, 5, 7, 8, 10, 11, 14]


def rotation_matrix_to_axis_angle(R):
    """Convert rotation matrices (N, 3, 3) → axis-angle (N, 3)."""
    # Use Rodrigues inverse
    traces = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_angle = np.clip((traces - 1.0) / 2.0, -1.0, 1.0)
    angles = np.arccos(cos_angle)  # (N,)

    # For small angles, axis is ill-defined; use identity direction
    # Extract axis from skew-symmetric part: [R32-R23, R13-R31, R21-R12] / (2*sin(theta))
    ax = np.zeros((*R.shape[:-2], 3))
    ax[..., 0] = R[..., 2, 1] - R[..., 1, 2]
    ax[..., 1] = R[..., 0, 2] - R[..., 2, 0]
    ax[..., 2] = R[..., 1, 0] - R[..., 0, 1]

    sin_angle = np.sin(angles)
    valid = np.abs(sin_angle) > 1e-6
    # Normalize axis where valid
    denom = 2.0 * np.where(valid, sin_angle, 1.0)
    ax = ax / denom[..., np.newaxis]

    # Scale by angle
    axis_angle = ax * angles[..., np.newaxis]

    return axis_angle, angles


def load_freihand_rotations():
    """Load FreiHAND GT rotation matrices."""
    rot_path = os.path.join(DATA_DIR, 'pose_params.npy')
    pose = np.load(rot_path)  # (N, 48) axis-angle
    # First 3 = wrist, reshape to (N, 16, 3)
    aa = pose.reshape(-1, 16, 3)

    # Convert to rotation matrices
    N, J = aa.shape[:2]
    R = np.zeros((N, J, 3, 3))
    for j in range(J):
        theta = np.linalg.norm(aa[:, j], axis=-1, keepdims=True)
        k = aa[:, j] / np.clip(theta, 1e-8, None)
        K = np.zeros((N, 3, 3))
        K[:, 0, 1] = -k[:, 2]; K[:, 0, 2] = k[:, 1]
        K[:, 1, 0] = k[:, 2];  K[:, 1, 2] = -k[:, 0]
        K[:, 2, 0] = -k[:, 1]; K[:, 2, 1] = k[:, 0]
        t = theta[:, :, np.newaxis]
        I = np.eye(3)[np.newaxis]
        R[:, j] = I + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)
        small = theta.squeeze(-1) < 1e-8
        R[small, j] = np.eye(3)

    return R, aa  # (N, 16, 3, 3), (N, 16, 3)


def load_interhand_rotations():
    """Load InterHand preprocessed rotation matrices."""
    rot_path = os.path.join(DATA_DIR, 'interhand_rotations.npy')
    R = np.load(rot_path)  # (N, 16, 3, 3) - already processed with sign flip + hands_mean
    aa, angles = rotation_matrix_to_axis_angle(R.reshape(-1, 3, 3))
    aa = aa.reshape(R.shape[0], 16, 3)
    return R, aa


def load_dexycb_rotations():
    """Load DexYCB rotation matrices (if available)."""
    rot_path = os.path.join(DATA_DIR, 'dexycb_rotations.npy')
    if os.path.exists(rot_path):
        R = np.load(rot_path)
        aa, _ = rotation_matrix_to_axis_angle(R.reshape(-1, 3, 3))
        aa = aa.reshape(R.shape[0], 16, 3)
        return R, aa
    return None, None


def main():
    print("=" * 80)
    print("INTERHAND ROTATION DEEP DIAGNOSTICS")
    print("=" * 80)

    frei_R, frei_aa = load_freihand_rotations()
    ih_R, ih_aa = load_interhand_rotations()
    dex_R, dex_aa = load_dexycb_rotations()

    # Use base FreiHAND only (first 32560, before augmentation)
    N_base = 32560
    frei_R_base = frei_R[:N_base]
    frei_aa_base = frei_aa[:N_base]

    print(f"\nDataset sizes:")
    print(f"  FreiHAND (base): {N_base}")
    print(f"  FreiHAND (augmented): {len(frei_R)}")
    print(f"  InterHand: {len(ih_R)}")
    if dex_R is not None:
        print(f"  DexYCB: {len(dex_R)}")

    # ──────────────────────────────────────────────────────────────
    # CHECK 5: Local vs Global rotation — MCP/PIP/DIP magnitudes
    # ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("CHECK 5: Local vs Global Rotation (MCP/PIP/DIP magnitude comparison)")
    print("=" * 80)
    print("If InterHand uses accumulated global rotations, PIP/DIP should be MUCH")
    print("larger than FreiHAND's local rotations.")

    # Compute per-joint angle magnitudes
    frei_angles = np.linalg.norm(frei_aa_base, axis=-1)  # (N, 16)
    ih_angles = np.linalg.norm(ih_aa, axis=-1)

    print(f"\n{'Joint':<15} {'FreiHAND mean°':>14} {'InterHand mean°':>15} {'Ratio IH/FH':>12}")
    print("-" * 60)
    for j in range(16):
        f_mean = np.degrees(frei_angles[:, j].mean())
        i_mean = np.degrees(ih_angles[:, j].mean())
        ratio = i_mean / max(f_mean, 0.01)
        flag = " *** SUSPICIOUS" if ratio > 3.0 or ratio < 0.33 else ""
        print(f"{MANO_JOINT_NAMES[j]:<15} {f_mean:>14.1f} {i_mean:>15.1f} {ratio:>12.2f}{flag}")

    # MCP vs PIP vs DIP comparison
    print("\n  For LOCAL rotations, PIP/DIP should be SIMILAR magnitude as MCP.")
    print("  For GLOBAL (accumulated), PIP/DIP would be >> MCP.")
    for finger, mcp, pip, dip in [
        ("Index", 1, 2, 3), ("Middle", 4, 5, 6), ("Pinky", 7, 8, 9),
        ("Ring", 10, 11, 12), ("Thumb", 13, 14, 15)]:
        frei_mcp = np.degrees(frei_angles[:, mcp].mean())
        frei_pip = np.degrees(frei_angles[:, pip].mean())
        frei_dip = np.degrees(frei_angles[:, dip].mean())
        ih_mcp = np.degrees(ih_angles[:, mcp].mean())
        ih_pip = np.degrees(ih_angles[:, pip].mean())
        ih_dip = np.degrees(ih_angles[:, dip].mean())
        print(f"  {finger}: FH MCP={frei_mcp:.1f} PIP={frei_pip:.1f} DIP={frei_dip:.1f} | "
              f"IH MCP={ih_mcp:.1f} PIP={ih_pip:.1f} DIP={ih_dip:.1f}")

    # ──────────────────────────────────────────────────────────────
    # CHECK 6: Joint order — per-joint stats in MANO order
    # ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("CHECK 6: Per-joint rotation statistics in MANO order")
    print("=" * 80)
    print("Wrong joint order creates high error even if distributions look similar.")

    print(f"\n{'Joint':<15} {'FH mean°':>9} {'FH std°':>8} {'IH mean°':>9} {'IH std°':>8} {'FH med°':>8} {'IH med°':>8}")
    print("-" * 70)
    for j in range(16):
        f_deg = np.degrees(frei_angles[:, j])
        i_deg = np.degrees(ih_angles[:, j])
        print(f"{MANO_JOINT_NAMES[j]:<15} "
              f"{f_deg.mean():>9.1f} {f_deg.std():>8.1f} "
              f"{i_deg.mean():>9.1f} {i_deg.std():>8.1f} "
              f"{np.median(f_deg):>8.1f} {np.median(i_deg):>8.1f}")

    # Check for implausible rotation magnitudes
    print("\n  Implausible rotations (mean > 90 degrees):")
    found_implausible = False
    for j in range(16):
        ih_mean = np.degrees(ih_angles[:, j].mean())
        if ih_mean > 90:
            print(f"  *** {MANO_JOINT_NAMES[j]}: InterHand mean = {ih_mean:.1f}° — TOO HIGH for local rotation")
            found_implausible = True
    if not found_implausible:
        print("  None found — all means < 90°")

    # ──────────────────────────────────────────────────────────────
    # CHECK 3: Axis direction compatibility (cosine similarity)
    # ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("CHECK 3: Axis direction compatibility (cosine similarity of mean axes)")
    print("=" * 80)
    print("If compatible, cosine should be mostly positive and >0.5.")
    print("Low/negative cosine on finger joints = convention mismatch.")

    # Compute mean rotation axis per joint (from axis-angle, normalize)
    # Only include samples with significant rotation (> 5 degrees)
    min_angle = np.radians(5.0)

    print(f"\n{'Joint':<15} {'Cos(FH,IH)':>11} {'FH mean axis':>30} {'IH mean axis':>30}")
    print("-" * 90)
    for j in range(16):
        # Get axis-angle vectors and filter by magnitude
        f_aa_j = frei_aa_base[:, j]  # (N, 3)
        i_aa_j = ih_aa[:, j]

        f_norms = np.linalg.norm(f_aa_j, axis=-1)
        i_norms = np.linalg.norm(i_aa_j, axis=-1)

        # Normalize to unit axis (for samples with significant rotation)
        f_valid = f_norms > min_angle
        i_valid = i_norms > min_angle

        if f_valid.sum() < 100 or i_valid.sum() < 100:
            print(f"{MANO_JOINT_NAMES[j]:<15} {'N/A':>11} (too few significant rotations)")
            continue

        f_axes = f_aa_j[f_valid] / f_norms[f_valid, np.newaxis]
        i_axes = i_aa_j[i_valid] / i_norms[i_valid, np.newaxis]

        # Mean axis (and renormalize)
        f_mean_axis = f_axes.mean(axis=0)
        f_mean_axis /= max(np.linalg.norm(f_mean_axis), 1e-8)
        i_mean_axis = i_axes.mean(axis=0)
        i_mean_axis /= max(np.linalg.norm(i_mean_axis), 1e-8)

        cos_sim = np.dot(f_mean_axis, i_mean_axis)

        flag = ""
        if cos_sim < 0:
            flag = " *** FLIPPED"
        elif cos_sim < 0.5:
            flag = " ** LOW"

        f_str = f"[{f_mean_axis[0]:+.3f} {f_mean_axis[1]:+.3f} {f_mean_axis[2]:+.3f}]"
        i_str = f"[{i_mean_axis[0]:+.3f} {i_mean_axis[1]:+.3f} {i_mean_axis[2]:+.3f}]"
        print(f"{MANO_JOINT_NAMES[j]:<15} {cos_sim:>11.3f} {f_str:>30} {i_str:>30}{flag}")

    # ──────────────────────────────────────────────────────────────
    # CHECK 4: Flexion sign check
    # ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("CHECK 4: Flexion sign check")
    print("=" * 80)
    print("Project axis-angle onto FreiHAND dominant flexion axis.")
    print("If signs are mostly same → compatible. If flipped → need correction.")
    print(f"(Sign flip was applied to MANO joints {_FLIP_JOINTS} during preprocessing)")

    for j in range(1, 16):  # skip wrist
        f_aa_j = frei_aa_base[:, j]
        i_aa_j = ih_aa[:, j]

        f_norms = np.linalg.norm(f_aa_j, axis=-1)
        f_valid = f_norms > min_angle

        if f_valid.sum() < 100:
            continue

        # FreiHAND dominant axis (mean of unit axes)
        f_axes = f_aa_j[f_valid] / f_norms[f_valid, np.newaxis]
        dominant_axis = f_axes.mean(axis=0)
        dominant_axis /= max(np.linalg.norm(dominant_axis), 1e-8)

        # Project InterHand onto FreiHAND dominant axis
        i_norms_valid = np.linalg.norm(i_aa_j, axis=-1)
        i_valid = i_norms_valid > min_angle
        if i_valid.sum() < 100:
            continue

        i_proj = np.dot(i_aa_j[i_valid], dominant_axis)
        f_proj = np.dot(f_aa_j[f_valid], dominant_axis)

        # Sign distribution
        f_pos_pct = (f_proj > 0).mean() * 100
        i_pos_pct = (i_proj > 0).mean() * 100

        flip_note = " (flip applied)" if j in _FLIP_JOINTS else ""
        sign_match = abs(f_pos_pct - i_pos_pct) < 30
        flag = "" if sign_match else " *** SIGN MISMATCH"

        print(f"  {MANO_JOINT_NAMES[j]:<15} FH: {f_pos_pct:5.1f}% positive  "
              f"IH: {i_pos_pct:5.1f}% positive{flip_note}{flag}")

    # ──────────────────────────────────────────────────────────────
    # CHECK 7: Handedness / mirroring check
    # ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("CHECK 7: Handedness / mirroring check")
    print("=" * 80)
    print("Right-hand convention: flexion of index/middle/ring/pinky MCP should have")
    print("consistent dominant axis sign across datasets.")

    # For right hand, MCP flexion should primarily rotate around a consistent axis
    # Check determinant of rotation matrices (should be +1 for proper rotations)
    frei_dets = np.linalg.det(frei_R_base[:, 1:])  # (N, 15)
    ih_dets = np.linalg.det(ih_R[:, 1:])

    frei_det_mean = frei_dets.mean()
    ih_det_mean = ih_dets.mean()
    print(f"\n  Rotation matrix determinants (should be +1.0 for proper rotations):")
    print(f"    FreiHAND mean det: {frei_det_mean:.6f}")
    print(f"    InterHand mean det: {ih_det_mean:.6f}")

    # Check orthogonality: R @ R.T should be identity
    frei_ortho_err = np.mean([np.linalg.norm(
        frei_R_base[i, j] @ frei_R_base[i, j].T - np.eye(3))
        for i in range(min(1000, N_base)) for j in range(16)])
    ih_ortho_err = np.mean([np.linalg.norm(
        ih_R[i, j] @ ih_R[i, j].T - np.eye(3))
        for i in range(min(1000, len(ih_R))) for j in range(16)])
    print(f"  Orthogonality error (R*R^T - I, should be ~0):")
    print(f"    FreiHAND: {frei_ortho_err:.6f}")
    print(f"    InterHand: {ih_ortho_err:.6f}")

    # MCP x-component of dominant axis (should be same sign for right hand)
    print(f"\n  MCP dominant axis x-component (should be same sign for right hand):")
    for finger, mcp_idx in [("Index", 1), ("Middle", 4), ("Pinky", 7), ("Ring", 10)]:
        f_aa_j = frei_aa_base[:, mcp_idx]
        i_aa_j = ih_aa[:, mcp_idx]

        f_norms = np.linalg.norm(f_aa_j, axis=-1)
        i_norms = np.linalg.norm(i_aa_j, axis=-1)

        f_valid = f_norms > min_angle
        i_valid = i_norms > min_angle

        if f_valid.sum() < 100 or i_valid.sum() < 100:
            continue

        f_mean_ax = (f_aa_j[f_valid] / f_norms[f_valid, np.newaxis]).mean(axis=0)
        i_mean_ax = (i_aa_j[i_valid] / i_norms[i_valid, np.newaxis]).mean(axis=0)

        print(f"    {finger} MCP: FH axis=({f_mean_ax[0]:+.3f},{f_mean_ax[1]:+.3f},{f_mean_ax[2]:+.3f})  "
              f"IH axis=({i_mean_ax[0]:+.3f},{i_mean_ax[1]:+.3f},{i_mean_ax[2]:+.3f})")

    # ──────────────────────────────────────────────────────────────
    # BONUS: Cross-dataset geodesic distance (mean rotation mismatch)
    # ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("BONUS: Mean rotation per joint — geodesic from identity")
    print("=" * 80)

    print(f"\n{'Joint':<15} {'FreiHAND°':>10} {'InterHand°':>11}", end='')
    if dex_R is not None:
        print(f" {'DexYCB°':>9}", end='')
    print()
    print("-" * 50)

    for j in range(16):
        # Mean rotation angle = geodesic from identity
        f_traces = frei_R_base[:, j, 0, 0] + frei_R_base[:, j, 1, 1] + frei_R_base[:, j, 2, 2]
        f_cos = np.clip((f_traces - 1) / 2, -1, 1)
        f_angles = np.degrees(np.arccos(f_cos))

        i_traces = ih_R[:, j, 0, 0] + ih_R[:, j, 1, 1] + ih_R[:, j, 2, 2]
        i_cos = np.clip((i_traces - 1) / 2, -1, 1)
        i_angles = np.degrees(np.arccos(i_cos))

        line = f"{MANO_JOINT_NAMES[j]:<15} {f_angles.mean():>10.1f} {i_angles.mean():>11.1f}"

        if dex_R is not None:
            d_traces = dex_R[:, j, 0, 0] + dex_R[:, j, 1, 1] + dex_R[:, j, 2, 2]
            d_cos = np.clip((d_traces - 1) / 2, -1, 1)
            d_angles = np.degrees(np.arccos(d_cos))
            line += f" {d_angles.mean():>9.1f}"

        print(line)

    # ──────────────────────────────────────────────────────────────
    # SUMMARY
    # ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("SUMMARY & RECOMMENDATIONS")
    print("=" * 80)

    # Count issues
    issues = []
    for j in range(1, 16):
        f_aa_j = frei_aa_base[:, j]
        i_aa_j = ih_aa[:, j]
        f_norms = np.linalg.norm(f_aa_j, axis=-1)
        i_norms = np.linalg.norm(i_aa_j, axis=-1)
        f_valid = f_norms > min_angle
        i_valid = i_norms > min_angle
        if f_valid.sum() < 100 or i_valid.sum() < 100:
            continue
        f_axes = f_aa_j[f_valid] / f_norms[f_valid, np.newaxis]
        i_axes = i_aa_j[i_valid] / i_norms[i_valid, np.newaxis]
        f_mean = f_axes.mean(axis=0)
        f_mean /= max(np.linalg.norm(f_mean), 1e-8)
        i_mean = i_axes.mean(axis=0)
        i_mean /= max(np.linalg.norm(i_mean), 1e-8)
        cos_sim = np.dot(f_mean, i_mean)
        if cos_sim < 0:
            issues.append(f"  FLIPPED: {MANO_JOINT_NAMES[j]} (cos={cos_sim:.3f})")
        elif cos_sim < 0.5:
            issues.append(f"  LOW: {MANO_JOINT_NAMES[j]} (cos={cos_sim:.3f})")

    if issues:
        print("\nAxis alignment issues found:")
        for issue in issues:
            print(issue)
        print("\n→ DO NOT train rotation loss on InterHand until these are resolved.")
    else:
        print("\nNo major axis alignment issues found.")
        print("→ InterHand rotations appear compatible with FreiHAND convention.")
        print("→ Safe to proceed with controlled training test (check 8).")


if __name__ == '__main__':
    main()
