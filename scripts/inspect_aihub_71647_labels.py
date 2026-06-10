"""
inspect_aihub_71647_labels.py
=============================
Analyze the AIHub Dataset 71647 (Object Manipulation Hand Motion 3D Data)
LABELS ONLY (TL.zip + VL.zip extracted, no RGB needed). Determines whether
this dataset is usable for v42 training.

Run AFTER scripts/extract_aihub_71647.sh extracts TL/VL/Other.

What it reports (the Phase 1 go/no-go criteria):
  - Total frame count per split (train/val)
  - Number of unique subjects (need ≥10 for paper-quality subject split)
  - MANO parameter format and shape
  - Joint convention (21 joints? MP21 vs MANO order?)
  - Camera calibration completeness
  - Per-subject frame distribution
  - Sample MANO pose statistics (shape betas, pose params range)
  - Annotation completeness rate

Usage:
  my_venv/bin/python scripts/inspect_aihub_71647_labels.py \
      --tl-dir /media/ext/aihub_71647_extracted/TL \
      --vl-dir /media/ext/aihub_71647_extracted/VL \
      --other-dir /media/ext/aihub_71647_extracted/Other
"""
import os, json, argparse, glob, sys
from collections import Counter, defaultdict
import numpy as np


def walk_jsons(root):
    """Find all JSON annotation files recursively."""
    return glob.glob(os.path.join(root, '**', '*.json'), recursive=True)


def inspect_split(split_name, root):
    """Inspect one split (TL or VL)."""
    print(f"\n{'=' * 70}")
    print(f"INSPECTING {split_name}: {root}")
    print(f"{'=' * 70}")

    if not os.path.isdir(root):
        print(f"  ERROR: directory does not exist")
        return None

    jsons = walk_jsons(root)
    print(f"  Total JSON files: {len(jsons):,}")

    if len(jsons) == 0:
        # Look for other annotation formats
        all_files = glob.glob(os.path.join(root, '**', '*'), recursive=True)
        ext_counter = Counter(os.path.splitext(f)[1] for f in all_files if os.path.isfile(f))
        print(f"  No JSON found. File extensions present:")
        for ext, n in ext_counter.most_common(10):
            print(f"    {ext or '(no ext)'}: {n}")
        return None

    # Sample first JSON to understand structure
    print(f"\n  Sample JSON structure (first file):")
    with open(jsons[0], encoding='utf-8-sig') as f:
        sample = json.load(f)
    print(f"    file: {os.path.basename(jsons[0])}")
    def show_keys(d, prefix='    '):
        if isinstance(d, dict):
            for k, v in list(d.items())[:15]:
                if isinstance(v, dict):
                    print(f'{prefix}{k}: <dict {len(v)} keys>')
                    show_keys(v, prefix + '  ')
                elif isinstance(v, list):
                    print(f'{prefix}{k}: <list len={len(v)}, type={type(v[0]).__name__ if v else "?"}>')
                else:
                    val = str(v)[:60]
                    print(f'{prefix}{k}: {val}')
        else:
            print(f'{prefix}{type(d).__name__}: {str(d)[:60]}')
    show_keys(sample)

    # Statistics across all annotations
    subject_ids = set()
    frame_count = 0
    has_mano = 0
    has_3d_joints = 0
    has_2d_keypoints = 0
    has_bbox = 0
    has_camera = 0
    mano_shapes = []
    mano_poses = []
    joint_counts = Counter()

    sample_limit = min(len(jsons), 10000)  # sample 10K for stats (full scan too slow)
    print(f"\n  Scanning {sample_limit} annotations for statistics...")

    for jp in jsons[:sample_limit]:
        try:
            with open(jp, encoding='utf-8-sig') as f:
                d = json.load(f)
        except Exception:
            continue

        frame_count += 1

        # Search for common annotation fields (recursive scan)
        def find_fields(obj, path=''):
            nonlocal has_mano, has_3d_joints, has_2d_keypoints, has_bbox, has_camera
            if isinstance(obj, dict):
                for k, v in obj.items():
                    klow = k.lower()
                    if 'mano' in klow or 'pose_param' in klow or 'shape_param' in klow:
                        has_mano += 1
                        if isinstance(v, (list, np.ndarray)):
                            arr = np.array(v) if isinstance(v, list) else v
                            if arr.size == 10:
                                mano_shapes.append(arr.flatten())
                            elif arr.size in (45, 48, 51, 61):
                                mano_poses.append(arr.flatten())
                        return
                    if 'joint' in klow and '3d' in klow:
                        has_3d_joints += 1
                        if isinstance(v, (list, np.ndarray)):
                            arr = np.array(v).reshape(-1)
                            joint_counts[arr.size // 3] += 1
                    elif 'keypoint' in klow and ('2d' in klow or '3d' not in klow):
                        has_2d_keypoints += 1
                    elif 'bbox' in klow or 'bounding' in klow:
                        has_bbox += 1
                    elif 'camera' in klow or 'intrinsic' in klow or 'extrinsic' in klow:
                        has_camera += 1
                    elif 'subject' in klow or 'person' in klow or 'actor' in klow:
                        if isinstance(v, (str, int)):
                            subject_ids.add(str(v))
                    find_fields(v, path + '/' + k)
            elif isinstance(obj, list):
                for item in obj:
                    find_fields(item, path)
        find_fields(d)

    print(f"\n  STATISTICS (from {sample_limit} sampled files):")
    print(f"    has MANO params:    {has_mano:,} ({100*has_mano/sample_limit:.1f}%)")
    print(f"    has 3D joints:      {has_3d_joints:,} ({100*has_3d_joints/sample_limit:.1f}%)")
    print(f"    has 2D keypoints:   {has_2d_keypoints:,} ({100*has_2d_keypoints/sample_limit:.1f}%)")
    print(f"    has bounding boxes: {has_bbox:,} ({100*has_bbox/sample_limit:.1f}%)")
    print(f"    has camera info:    {has_camera:,} ({100*has_camera/sample_limit:.1f}%)")
    if joint_counts:
        print(f"    Joint count distribution: {dict(joint_counts.most_common(5))}")
    print(f"    Unique subject IDs found: {len(subject_ids)}")
    if subject_ids:
        print(f"      first 10: {sorted(subject_ids)[:10]}")

    if mano_shapes:
        ms = np.stack(mano_shapes)
        print(f"\n  MANO shape betas: shape={ms.shape}")
        print(f"    mean: {ms.mean(axis=0)[:5]}...")
        print(f"    std:  {ms.std(axis=0)[:5]}...")
        print(f"    range: [{ms.min():.2f}, {ms.max():.2f}]")
    if mano_poses:
        mp = np.stack(mano_poses)
        print(f"\n  MANO pose params: shape={mp.shape}  range [{mp.min():.2f}, {mp.max():.2f}]")

    # Estimate full dataset frame count (extrapolate from sample)
    estimated_full = len(jsons)
    print(f"\n  Estimated total frames in {split_name}: {estimated_full:,}")

    return dict(n_files=len(jsons), n_subjects=len(subject_ids),
                mano_rate=has_mano/max(sample_limit,1), j3d_rate=has_3d_joints/max(sample_limit,1))


def verdict(tl_stats, vl_stats):
    """Print go/no-go verdict based on collected stats."""
    print("\n" + "=" * 70)
    print("VERDICT — is this dataset usable for v42?")
    print("=" * 70)
    checks = []

    if tl_stats:
        checks.append(("Train frame count > 100K", tl_stats['n_files'] > 100_000))
        checks.append(("Train MANO coverage > 80%", tl_stats['mano_rate'] > 0.8))
        checks.append(("Train 3D joints coverage > 80%", tl_stats['j3d_rate'] > 0.8))
        checks.append(("≥10 unique subjects", tl_stats['n_subjects'] >= 10))
    if vl_stats:
        checks.append(("Val frame count > 10K", vl_stats['n_files'] > 10_000))
        checks.append(("Val MANO coverage > 80%", vl_stats['mano_rate'] > 0.8))

    for name, ok in checks:
        symbol = "✓" if ok else "✗"
        print(f"  [{symbol}] {name}")

    n_pass = sum(c[1] for c in checks)
    print(f"\n  {n_pass}/{len(checks)} checks pass.")
    if n_pass == len(checks):
        print("  → GREEN LIGHT: proceed to Phase 2 (download RGB)")
    elif n_pass >= len(checks) - 1:
        print("  → YELLOW: 1 issue, investigate but likely OK")
    else:
        print("  → RED: dataset doesn't match expectations, do NOT download Phase 2 RGB")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tl-dir', required=True, help='Extracted TL.zip directory (train labels)')
    ap.add_argument('--vl-dir', required=True, help='Extracted VL.zip directory (val labels)')
    ap.add_argument('--other-dir', required=False, help='Extracted Other.zip directory (docs/calib)')
    args = ap.parse_args()

    if args.other_dir and os.path.isdir(args.other_dir):
        print("=== Other (documentation/calibration) ===")
        files = sorted(os.listdir(args.other_dir))[:20]
        for f in files:
            p = os.path.join(args.other_dir, f)
            size = os.path.getsize(p) if os.path.isfile(p) else 'dir'
            print(f"  {f}  ({size})")

    tl_stats = inspect_split('TL (Train Labels)', args.tl_dir)
    vl_stats = inspect_split('VL (Val Labels)', args.vl_dir)

    verdict(tl_stats, vl_stats)
