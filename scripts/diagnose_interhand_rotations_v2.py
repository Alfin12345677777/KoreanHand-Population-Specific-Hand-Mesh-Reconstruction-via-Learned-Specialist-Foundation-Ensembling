#!/usr/bin/env python3
"""
Quick test: re-process InterHand rotations WITHOUT hands_mean addition,
then compare axis compatibility with FreiHAND.

Also test: which sign flip combination gives best cosine similarity.
"""

import numpy as np
import os
import sys
import json
import pickle

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))

MANO_JOINT_NAMES = [
    'Wrist',
    'Index_MCP', 'Index_PIP', 'Index_DIP',
    'Middle_MCP', 'Middle_PIP', 'Middle_DIP',
    'Pinky_MCP', 'Pinky_PIP', 'Pinky_DIP',
    'Ring_MCP', 'Ring_PIP', 'Ring_DIP',
    'Thumb_CMC', 'Thumb_MCP', 'Thumb_IP',
]

# Current flip set (z-component only)
_FLIP_JOINTS_CURRENT = [1, 2, 4, 5, 7, 8, 10, 11, 14]


def axis_angle_to_matrix(axis_angle):
    """Convert axis-angle (N, 3) → rotation matrix (N, 3, 3)."""
    theta = np.linalg.norm(axis_angle, axis=-1, keepdims=True)
    small = (theta.squeeze(-1) < 1e-8)
    theta_safe = np.clip(theta, 1e-8, None)
    k = axis_angle / theta_safe
    K = np.zeros((*k.shape[:-1], 3, 3))
    K[..., 0, 1] = -k[..., 2]; K[..., 0, 2] = k[..., 1]
    K[..., 1, 0] = k[..., 2];  K[..., 1, 2] = -k[..., 0]
    K[..., 2, 0] = -k[..., 1]; K[..., 2, 1] = k[..., 0]
    theta_exp = theta_safe[..., np.newaxis]
    I = np.eye(3)
    R = I + np.sin(theta_exp) * K + (1 - np.cos(theta_exp)) * (K @ K)
    R[small] = np.eye(3)
    return R


def compute_cosine_sims(frei_aa, ih_aa, min_angle_deg=5.0):
    """Compute per-joint cosine similarity of mean axes between datasets."""
    min_angle = np.radians(min_angle_deg)
    cosines = []
    for j in range(16):
        f_aa_j = frei_aa[:, j]
        i_aa_j = ih_aa[:, j]
        f_norms = np.linalg.norm(f_aa_j, axis=-1)
        i_norms = np.linalg.norm(i_aa_j, axis=-1)
        f_valid = f_norms > min_angle
        i_valid = i_norms > min_angle
        if f_valid.sum() < 100 or i_valid.sum() < 100:
            cosines.append(0.0)
            continue
        f_axes = f_aa_j[f_valid] / f_norms[f_valid, np.newaxis]
        i_axes = i_aa_j[i_valid] / i_norms[i_valid, np.newaxis]
        f_mean = f_axes.mean(axis=0)
        f_mean /= max(np.linalg.norm(f_mean), 1e-8)
        i_mean = i_axes.mean(axis=0)
        i_mean /= max(np.linalg.norm(i_mean), 1e-8)
        cosines.append(np.dot(f_mean, i_mean))
    return cosines


def load_raw_interhand_poses(max_samples=50000):
    """Load raw InterHand MANO pose parameters (NOT preprocessed)."""
    annot_dir = os.path.join(DATA_DIR, 'interhand', 'annotations', 'train')
    mano_path = os.path.join(annot_dir, 'InterHand2.6M_train_MANO_NeuralAnnot.json')

    print(f"Loading raw InterHand MANO annotations...")
    with open(mano_path, 'r') as f:
        mano_data = json.load(f)

    poses = []
    count = 0
    for capture_id, captures in mano_data.items():
        for frame_id, frames in captures.items():
            if 'right' in frames and frames['right'] is not None:
                pose = frames['right'].get('pose')
                if pose is not None and len(pose) >= 48:
                    poses.append(pose[:48])
                    count += 1
                    if count >= max_samples:
                        break
        if count >= max_samples:
            break

    poses = np.array(poses, dtype=np.float32)  # (N, 48)
    print(f"  Loaded {len(poses)} raw poses")
    return poses


def main():
    print("=" * 80)
    print("INTERHAND ROTATION FIX DIAGNOSTIC")
    print("=" * 80)

    # Load FreiHAND
    frei_pose = np.load(os.path.join(DATA_DIR, 'pose_params.npy'))
    frei_aa = frei_pose[:32560].reshape(-1, 16, 3)  # base only

    # Load MANO hands_mean
    mano_path = os.path.join(PROJECT_ROOT, 'models', 'MANO_RIGHT_numpy.pkl')
    with open(mano_path, 'rb') as f:
        mano_model = pickle.load(f, encoding='latin1')
    hands_mean = mano_model['hands_mean']  # (45,)
    print(f"\nhands_mean norm: {np.linalg.norm(hands_mean):.2f}")
    print(f"hands_mean (per joint, degrees):")
    hm_reshaped = hands_mean.reshape(15, 3)
    for j in range(15):
        mag = np.degrees(np.linalg.norm(hm_reshaped[j]))
        print(f"  {MANO_JOINT_NAMES[j+1]:<15}: {mag:.1f}°  ({hm_reshaped[j]})")

    # Load raw InterHand poses
    ih_raw = load_raw_interhand_poses(max_samples=50000)
    ih_aa_raw = ih_raw.reshape(-1, 16, 3)

    # === Test 1: Raw (no hands_mean, no flip) ===
    print("\n" + "=" * 80)
    print("TEST 1: Raw InterHand (NO hands_mean, NO flip)")
    print("=" * 80)
    cos1 = compute_cosine_sims(frei_aa, ih_aa_raw)
    print(f"{'Joint':<15} {'Cosine':>8}")
    print("-" * 25)
    n_good1 = 0
    for j in range(16):
        flag = " ***" if cos1[j] < 0 else ""
        print(f"{MANO_JOINT_NAMES[j]:<15} {cos1[j]:>8.3f}{flag}")
        if j > 0 and cos1[j] > 0.5:
            n_good1 += 1
    print(f"\nJoints with cos > 0.5: {n_good1}/15")

    # === Test 2: With hands_mean, no flip (what v11 was before sign flip) ===
    print("\n" + "=" * 80)
    print("TEST 2: InterHand WITH hands_mean, NO flip")
    print("=" * 80)
    ih_with_mean = ih_raw.copy()
    ih_with_mean[:, 3:48] += hands_mean
    ih_aa_wm = ih_with_mean.reshape(-1, 16, 3)
    cos2 = compute_cosine_sims(frei_aa, ih_aa_wm)
    print(f"{'Joint':<15} {'Cosine':>8}")
    print("-" * 25)
    n_good2 = 0
    for j in range(16):
        flag = " ***" if cos2[j] < 0 else ""
        print(f"{MANO_JOINT_NAMES[j]:<15} {cos2[j]:>8.3f}{flag}")
        if j > 0 and cos2[j] > 0.5:
            n_good2 += 1
    print(f"\nJoints with cos > 0.5: {n_good2}/15")

    # === Test 3: With hands_mean + current z-flip (what v11 actually uses) ===
    print("\n" + "=" * 80)
    print("TEST 3: InterHand WITH hands_mean + z-flip (CURRENT preprocessing)")
    print("=" * 80)
    ih_wm_flip = ih_with_mean.reshape(-1, 16, 3).copy()
    for j in _FLIP_JOINTS_CURRENT:
        ih_wm_flip[:, j, 2] *= -1
    cos3 = compute_cosine_sims(frei_aa, ih_wm_flip)
    print(f"{'Joint':<15} {'Cosine':>8}")
    print("-" * 25)
    n_good3 = 0
    for j in range(16):
        flag = " ***" if cos3[j] < 0 else ""
        print(f"{MANO_JOINT_NAMES[j]:<15} {cos3[j]:>8.3f}{flag}")
        if j > 0 and cos3[j] > 0.5:
            n_good3 += 1
    print(f"\nJoints with cos > 0.5: {n_good3}/15")

    # === Test 4: Raw + full negate on flip joints ===
    print("\n" + "=" * 80)
    print("TEST 4: Raw InterHand + full negate (all 3 components) on flip joints")
    print("=" * 80)
    ih_raw_fullneg = ih_aa_raw.copy()
    for j in _FLIP_JOINTS_CURRENT:
        ih_raw_fullneg[:, j] *= -1
    cos4 = compute_cosine_sims(frei_aa, ih_raw_fullneg)
    print(f"{'Joint':<15} {'Cosine':>8}")
    print("-" * 25)
    n_good4 = 0
    for j in range(16):
        flag = " ***" if cos4[j] < 0 else ""
        print(f"{MANO_JOINT_NAMES[j]:<15} {cos4[j]:>8.3f}{flag}")
        if j > 0 and cos4[j] > 0.5:
            n_good4 += 1
    print(f"\nJoints with cos > 0.5: {n_good4}/15")

    # === Test 5: Raw + auto-detect which joints need full negate ===
    print("\n" + "=" * 80)
    print("TEST 5: Raw + AUTO-DETECT which joints need full negation")
    print("=" * 80)
    ih_raw_auto = ih_aa_raw.copy()
    cos_raw = compute_cosine_sims(frei_aa, ih_aa_raw)
    auto_flip = []
    for j in range(1, 16):
        if cos_raw[j] < 0:
            ih_raw_auto[:, j] *= -1
            auto_flip.append(j)

    print(f"Auto-detected flip joints: {auto_flip}")
    cos5 = compute_cosine_sims(frei_aa, ih_raw_auto)
    print(f"\n{'Joint':<15} {'Raw cos':>9} {'After fix':>10}")
    print("-" * 35)
    n_good5 = 0
    for j in range(16):
        flag = " ***" if cos5[j] < 0.5 and j > 0 else ""
        print(f"{MANO_JOINT_NAMES[j]:<15} {cos_raw[j]:>9.3f} {cos5[j]:>10.3f}{flag}")
        if j > 0 and cos5[j] > 0.5:
            n_good5 += 1
    print(f"\nJoints with cos > 0.5: {n_good5}/15")

    # === Test 6: Check flexion sign after raw (no mean) ===
    print("\n" + "=" * 80)
    print("TEST 6: Flexion sign check — Raw InterHand (auto-flipped)")
    print("=" * 80)
    min_angle = np.radians(5.0)
    for j in range(1, 16):
        f_aa_j = frei_aa[:, j]
        i_aa_j = ih_raw_auto[:, j]
        f_norms = np.linalg.norm(f_aa_j, axis=-1)
        f_valid = f_norms > min_angle
        if f_valid.sum() < 100:
            continue
        f_axes = f_aa_j[f_valid] / f_norms[f_valid, np.newaxis]
        dominant_axis = f_axes.mean(axis=0)
        dominant_axis /= max(np.linalg.norm(dominant_axis), 1e-8)

        i_norms_v = np.linalg.norm(i_aa_j, axis=-1)
        i_valid = i_norms_v > min_angle
        if i_valid.sum() < 100:
            continue

        f_proj = np.dot(f_aa_j[f_valid], dominant_axis)
        i_proj = np.dot(i_aa_j[i_valid], dominant_axis)
        f_pos_pct = (f_proj > 0).mean() * 100
        i_pos_pct = (i_proj > 0).mean() * 100

        match = abs(f_pos_pct - i_pos_pct) < 30
        flag = "" if match else " *** MISMATCH"
        flip_note = " (flipped)" if j in auto_flip else ""
        print(f"  {MANO_JOINT_NAMES[j]:<15} FH: {f_pos_pct:5.1f}%  IH: {i_pos_pct:5.1f}%{flip_note}{flag}")

    # === Test 7: Per-joint magnitude comparison (raw, no mean) ===
    print("\n" + "=" * 80)
    print("TEST 7: Per-joint magnitude — Raw InterHand vs FreiHAND")
    print("=" * 80)
    ih_angles_raw = np.degrees(np.linalg.norm(ih_aa_raw, axis=-1))
    frei_angles = np.degrees(np.linalg.norm(frei_aa, axis=-1))
    print(f"{'Joint':<15} {'FH mean°':>9} {'IH mean°':>9} {'FH 90th°':>9} {'IH 90th°':>9} {'Ratio':>7}")
    print("-" * 60)
    for j in range(16):
        f_m = frei_angles[:, j].mean()
        i_m = ih_angles_raw[:, j].mean()
        f_p90 = np.percentile(frei_angles[:, j], 90)
        i_p90 = np.percentile(ih_angles_raw[:, j], 90)
        ratio = i_m / max(f_m, 0.01)
        flag = " *** HIGH" if ratio > 2.0 else ""
        print(f"{MANO_JOINT_NAMES[j]:<15} {f_m:>9.1f} {i_m:>9.1f} {f_p90:>9.1f} {i_p90:>9.1f} {ratio:>7.2f}{flag}")

    # === Summary ===
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"\n  Test 1 (raw, no flip):         {n_good1}/15 joints cos > 0.5")
    print(f"  Test 2 (+mean, no flip):       {n_good2}/15 joints cos > 0.5")
    print(f"  Test 3 (+mean, z-flip CURRENT):{n_good3}/15 joints cos > 0.5")
    print(f"  Test 4 (raw, full negate):     {n_good4}/15 joints cos > 0.5")
    print(f"  Test 5 (raw, auto-flip):       {n_good5}/15 joints cos > 0.5")
    print(f"\n  Auto-detected flip joints: {auto_flip}")
    best = max(n_good1, n_good2, n_good3, n_good4, n_good5)
    best_name = ["raw", "+mean", "+mean+z-flip", "raw+full-neg", "raw+auto-flip"][
        [n_good1, n_good2, n_good3, n_good4, n_good5].index(best)]
    print(f"\n  Best approach: {best_name} ({best}/15)")

    if n_good5 >= 12:
        print(f"\n  RECOMMENDATION: Remove hands_mean addition, use auto-detected flips")
        print(f"  New _FLIP_JOINTS = {auto_flip}")
        print(f"  Then re-run full diagnostics to confirm")
    elif n_good1 >= 12:
        print(f"\n  RECOMMENDATION: Remove hands_mean addition, no flips needed")
    else:
        print(f"\n  WARNING: No simple fix gets >12/15 joints aligned")
        print(f"  Consider disabling rotation loss on InterHand entirely")


if __name__ == '__main__':
    main()
