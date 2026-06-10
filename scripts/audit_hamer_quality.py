#!/usr/bin/env python3
"""
HaMeR Pseudo-Label Quality Audit for FreiHAND Rotations
========================================================
Compares HaMeR predictions against FreiHAND GT rotations per sample and per joint.
Generates filtering masks at 10°/15°/20° thresholds.
Reports statistics on curl bias and under/over-bending.
"""

import numpy as np
import torch
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train_semgcn_dualhead import axis_angle_to_matrix

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs')

JOINT_NAMES_16 = [
    'Wrist',
    'Idx_MCP', 'Idx_PIP', 'Idx_DIP',
    'Mid_MCP', 'Mid_PIP', 'Mid_DIP',
    'Pnk_MCP', 'Pnk_PIP', 'Pnk_DIP',
    'Rng_MCP', 'Rng_PIP', 'Rng_DIP',
    'Tmb_CMC', 'Tmb_MCP', 'Tmb_IP',
]


def geodesic_angle(R1, R2):
    """Geodesic angle in degrees between two rotation matrices. Shape: (..., 3, 3)."""
    R_diff = np.einsum('...ji,...jk->...ik', R1, R2)  # R1^T @ R2
    trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
    cos_angle = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def angle_from_identity(R):
    """Rotation magnitude (angle from identity) in degrees. Shape: (..., 3, 3)."""
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_angle = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def main():
    # ── Load data ─────────────────────────────────────────────────────
    print("Loading data...")

    # FreiHAND GT (base 32560 samples)
    pose_params = np.load(os.path.join(DATA_DIR, 'pose_params.npy')).astype(np.float32)
    gt_aa = torch.from_numpy(pose_params.reshape(-1, 16, 3))
    gt_rot_base = axis_angle_to_matrix(gt_aa).numpy()  # (32560, 16, 3, 3)
    N_base = len(gt_rot_base)
    print(f"  FreiHAND GT base: {gt_rot_base.shape}")

    # Tile 4× for augmented
    gt_rot = np.tile(gt_rot_base, (4, 1, 1, 1))  # (130240, 16, 3, 3)
    N = len(gt_rot)
    print(f"  FreiHAND GT tiled 4×: {gt_rot.shape}")

    # HaMeR pseudo-rotations (already 130240 = 4× augmented)
    hamer_path = os.path.join(DATA_DIR, 'hamer_pseudo_rotations.npy')
    hamer_rot = np.load(hamer_path).astype(np.float32)
    print(f"  HaMeR pseudo-rotations: {hamer_rot.shape}")

    # Also load corrected version if exists
    hamer_corr_path = os.path.join(DATA_DIR, 'hamer_pseudo_rotations_corrected.npy')
    if os.path.exists(hamer_corr_path):
        hamer_corr = np.load(hamer_corr_path).astype(np.float32)
        print(f"  HaMeR corrected: {hamer_corr.shape}")
    else:
        hamer_corr = None

    # Blended targets (what training actually used)
    blended_path = os.path.join(DATA_DIR, 'rotation_targets_blended.npy')
    blended = np.load(blended_path).astype(np.float32)
    print(f"  Blended targets: {blended.shape}")

    # Confidence
    conf_path = os.path.join(DATA_DIR, 'rotation_confidence.npy')
    conf = np.load(conf_path).astype(np.float32)
    print(f"  Confidence: {conf.shape}, unique values: {np.unique(conf)}")

    # ── 1. Per-joint HaMeR vs GT rotation error ──────────────────────
    print("\n" + "="*80)
    print("1. PER-JOINT HAMER vs GT ROTATION ERROR (geodesic angle)")
    print("="*80)

    # Compute geodesic angle: HaMeR vs GT, per joint
    err_per_joint = geodesic_angle(hamer_rot, gt_rot)  # (N, 16)
    print(f"\n  Overall (all {N} augmented samples, all 16 joints):")
    print(f"    Mean: {err_per_joint.mean():.2f}°")
    print(f"    Median: {np.median(err_per_joint):.2f}°")
    print(f"    Std: {err_per_joint.std():.2f}°")
    print(f"    Max: {err_per_joint.max():.2f}°")

    # Per-joint breakdown (skip wrist=0, report fingers 1-15)
    print(f"\n  {'Joint':<10s} {'Mean':>7s} {'Median':>7s} {'Std':>7s} {'<10°':>7s} {'<15°':>7s} {'<20°':>7s} {'<30°':>7s}")
    print(f"  {'-'*10} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")
    for j in range(16):
        e = err_per_joint[:, j]
        pct10 = 100 * (e < 10).mean()
        pct15 = 100 * (e < 15).mean()
        pct20 = 100 * (e < 20).mean()
        pct30 = 100 * (e < 30).mean()
        print(f"  {JOINT_NAMES_16[j]:<10s} {e.mean():7.2f} {np.median(e):7.2f} "
              f"{e.std():7.2f} {pct10:6.1f}% {pct15:6.1f}% {pct20:6.1f}% {pct30:6.1f}%")

    # Finger-only (joints 1-15)
    err_fingers = err_per_joint[:, 1:]  # (N, 15)
    print(f"\n  Fingers only (joints 1-15):")
    print(f"    Mean: {err_fingers.mean():.2f}°, Median: {np.median(err_fingers):.2f}°")

    # ── 2. Per-sample mean error ──────────────────────────────────────
    print("\n" + "="*80)
    print("2. PER-SAMPLE MEAN HAMER vs GT ERROR (across finger joints)")
    print("="*80)

    err_per_sample = err_fingers.mean(axis=1)  # (N,) mean over 15 finger joints
    print(f"\n  Mean per-sample error: {err_per_sample.mean():.2f}°")
    print(f"  Median per-sample error: {np.median(err_per_sample):.2f}°")
    print(f"  Std: {err_per_sample.std():.2f}°")

    # Histogram
    bins = [0, 5, 10, 15, 20, 25, 30, 40, 50, 180]
    hist, _ = np.histogram(err_per_sample, bins=bins)
    print(f"\n  Per-sample error distribution:")
    for i in range(len(bins)-1):
        pct = 100 * hist[i] / N
        bar = '█' * int(pct / 2)
        print(f"    {bins[i]:3d}°-{bins[i+1]:3d}°: {hist[i]:6d} ({pct:5.1f}%) {bar}")

    # ── 3. GT angle from identity & HaMeR angle from identity ────────
    print("\n" + "="*80)
    print("3. ROTATION MAGNITUDE (angle from identity)")
    print("="*80)

    gt_mag = angle_from_identity(gt_rot[:, 1:])   # (N, 15)
    hamer_mag = angle_from_identity(hamer_rot[:, 1:])  # (N, 15)

    print(f"\n  {'Joint':<10s} {'GT_mean':>8s} {'HaMeR_mean':>10s} {'Bias':>8s} {'Bias_std':>8s}")
    print(f"  {'-'*10} {'-'*8} {'-'*10} {'-'*8} {'-'*8}")
    for j in range(15):
        gt_m = gt_mag[:, j].mean()
        hm_m = hamer_mag[:, j].mean()
        bias = hm_m - gt_m
        bias_std = (hamer_mag[:, j] - gt_mag[:, j]).std()
        print(f"  {JOINT_NAMES_16[j+1]:<10s} {gt_m:8.2f} {hm_m:10.2f} {bias:+8.2f} {bias_std:8.2f}")

    # Overall bias
    all_bias = hamer_mag - gt_mag  # (N, 15)
    print(f"\n  Overall bias (HaMeR - GT angle):")
    print(f"    Mean: {all_bias.mean():+.2f}° (positive = HaMeR over-bends)")
    print(f"    Std: {all_bias.std():.2f}°")
    print(f"    Median: {np.median(all_bias):+.2f}°")

    # ── 4. Curl under/over-bending statistics ─────────────────────────
    print("\n" + "="*80)
    print("4. CURL BIAS: UNDER vs OVER-BENDING")
    print("="*80)

    over_bend = (all_bias > 0).mean(axis=0)  # per joint: fraction of samples where HaMeR > GT
    print(f"\n  {'Joint':<10s} {'Over-bend%':>10s} {'Under-bend%':>11s} {'Mean|bias|':>10s}")
    print(f"  {'-'*10} {'-'*10} {'-'*11} {'-'*10}")
    for j in range(15):
        ob = 100 * over_bend[j]
        ub = 100 - ob
        abs_bias = np.abs(all_bias[:, j]).mean()
        print(f"  {JOINT_NAMES_16[j+1]:<10s} {ob:10.1f} {ub:11.1f} {abs_bias:10.2f}")

    # For "curled" vs "extended" poses
    gt_curl = gt_mag.mean(axis=1)  # mean curl per sample
    is_curled = gt_curl > 30  # curled poses
    is_extended = gt_curl < 15  # extended poses
    print(f"\n  Curled poses (GT mean angle > 30°): {is_curled.sum()} samples")
    if is_curled.any():
        print(f"    HaMeR error: {err_per_sample[is_curled].mean():.2f}°")
        print(f"    Bias: {all_bias[is_curled].mean():+.2f}°")
    print(f"  Extended poses (GT mean angle < 15°): {is_extended.sum()} samples")
    if is_extended.any():
        print(f"    HaMeR error: {err_per_sample[is_extended].mean():.2f}°")
        print(f"    Bias: {all_bias[is_extended].mean():+.2f}°")

    # ── 5. Filtering masks ────────────────────────────────────────────
    print("\n" + "="*80)
    print("5. FILTERING MASKS")
    print("="*80)

    # Sample-level masks (based on mean error across 15 finger joints)
    for thresh in [10, 15, 20]:
        mask = err_per_sample < thresh
        n = mask.sum()
        pct = 100 * n / N
        # Also report how many unique base samples (divide by 4 since tiled)
        base_mask = mask[:N_base] | mask[N_base:2*N_base] | mask[2*N_base:3*N_base] | mask[3*N_base:]
        n_base = base_mask.sum()
        print(f"\n  sample_good_{thresh}: {n:6d}/{N} ({pct:5.1f}%) "
              f"[{n_base:5d}/{N_base} unique base]")

    # Joint-level masks (per joint, per sample)
    print(f"\n  Joint-level masks (per joint across all samples):")
    print(f"  {'Joint':<10s} {'<10°':>10s} {'<15°':>10s} {'<20°':>10s}")
    print(f"  {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    for j in range(16):
        e = err_per_joint[:, j]
        p10 = f"{(e<10).sum():6d} ({100*(e<10).mean():4.1f}%)"
        p15 = f"{(e<15).sum():6d} ({100*(e<15).mean():4.1f}%)"
        p20 = f"{(e<20).sum():6d} ({100*(e<20).mean():4.1f}%)"
        print(f"  {JOINT_NAMES_16[j]:<10s} {p10:>10s} {p15:>10s} {p20:>10s}")

    # ── 6. Blended file analysis ──────────────────────────────────────
    print("\n" + "="*80)
    print("6. BLENDED FILE (what training actually used)")
    print("="*80)

    # Error of blended vs GT
    err_blended = geodesic_angle(blended, gt_rot)  # (N, 16)
    err_blended_fingers = err_blended[:, 1:]
    err_blended_sample = err_blended_fingers.mean(axis=1)

    print(f"\n  Blended vs GT (per-sample mean over fingers):")
    print(f"    Mean: {err_blended_sample.mean():.2f}°")
    print(f"    Median: {np.median(err_blended_sample):.2f}°")

    # Compare: for conf=1.0 samples, is blended == GT?
    gt_kept = conf == 1.0
    hamer_used = conf < 1.0
    print(f"\n  For conf=1.0 samples ({gt_kept.sum()}):")
    print(f"    Blended vs GT mean error: {err_blended_sample[gt_kept].mean():.2f}°")
    print(f"  For conf<1.0 samples ({hamer_used.sum()}):")
    print(f"    Blended vs GT mean error: {err_blended_sample[hamer_used].mean():.2f}°")
    print(f"    HaMeR vs GT mean error: {err_per_sample[hamer_used].mean():.2f}°")

    # ── 7. Corrected HaMeR if available ───────────────────────────────
    if hamer_corr is not None:
        print("\n" + "="*80)
        print("7. CORRECTED HAMER (hamer_pseudo_rotations_corrected.npy)")
        print("="*80)

        err_corr = geodesic_angle(hamer_corr, gt_rot)
        err_corr_fingers = err_corr[:, 1:]
        err_corr_sample = err_corr_fingers.mean(axis=1)
        print(f"\n  Corrected HaMeR vs GT (per-sample mean):")
        print(f"    Mean: {err_corr_sample.mean():.2f}°")
        print(f"    Median: {np.median(err_corr_sample):.2f}°")
        print(f"  Raw HaMeR vs GT (for comparison):")
        print(f"    Mean: {err_per_sample.mean():.2f}°")

    # ── 8. Verdict ────────────────────────────────────────────────────
    print("\n" + "="*80)
    print("8. VERDICT")
    print("="*80)

    pct_good_15 = 100 * (err_per_sample < 15).mean()
    pct_good_20 = 100 * (err_per_sample < 20).mean()
    print(f"\n  HaMeR samples with <15° mean error: {pct_good_15:.1f}%")
    print(f"  HaMeR samples with <20° mean error: {pct_good_20:.1f}%")

    if pct_good_15 < 30:
        print(f"\n  ⚠ CONCLUSION: HaMeR is NOT useful as a wholesale replacement.")
        print(f"  Only {pct_good_15:.1f}% of samples have acceptable quality (<15°).")
        print(f"  Recommendation: Use GT-only, or filtered HaMeR as distillation signal.")
    elif pct_good_15 < 60:
        print(f"\n  ⚡ CONCLUSION: HaMeR has MODERATE quality.")
        print(f"  {pct_good_15:.1f}% of samples are usable. Filter or use as distillation.")
    else:
        print(f"\n  ✓ CONCLUSION: HaMeR is GOOD quality.")
        print(f"  {pct_good_15:.1f}% of samples are usable.")

    # ── 9. Save masks for downstream use ──────────────────────────────
    print("\n" + "="*80)
    print("9. SAVING MASKS")
    print("="*80)

    masks = {
        'hamer_sample_good_10': err_per_sample < 10,
        'hamer_sample_good_15': err_per_sample < 15,
        'hamer_sample_good_20': err_per_sample < 20,
        'hamer_joint_err': err_per_joint,  # (N, 16) per-joint errors
        'hamer_sample_err': err_per_sample,  # (N,) per-sample mean error
        'hamer_bias': all_bias,  # (N, 15) per-joint bias
    }

    mask_path = os.path.join(DATA_DIR, 'hamer_quality_masks.npz')
    np.savez_compressed(mask_path, **masks)
    print(f"  Saved: {mask_path}")
    for k, v in masks.items():
        if v.dtype == bool:
            print(f"    {k}: {v.sum()}/{len(v)} ({100*v.mean():.1f}%)")
        else:
            print(f"    {k}: {v.shape}, mean={v.mean():.2f}")


if __name__ == '__main__':
    main()
