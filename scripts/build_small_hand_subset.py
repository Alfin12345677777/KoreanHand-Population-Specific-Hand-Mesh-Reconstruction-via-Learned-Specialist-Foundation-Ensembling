"""
build_small_hand_subset.py
==========================
Define small/large hand population splits for the within-corpus ablation.

We split the 83 training subjects into 3 groups by hand size
(wrist-to-middle-MCP distance):
  - bottom 33% (28 subjects, ~31K frames) = "small hand" population
  - middle 33% (27 subjects, ~30K frames) = neutral
  - top 33%    (28 subjects, ~31K frames) = "large hand" population

Within-corpus hand-size gap is 12.66mm (14.9%) — substantially larger
than the Korean MANO vs Standard MANO gap of 4.31mm.

Writes:
  data/aihub_korean_train_150k/small_hand_indices.npy
  data/aihub_korean_train_150k/large_hand_indices.npy
  data/aihub_korean_train_150k/middle_hand_indices.npy
  data/aihub_korean_train_150k/hand_size_split_meta.json

Test split (also classifies test subjects):
  data/aihub_korean_test/hand_size_split.json
"""
import json
import os
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(PROJECT_ROOT, 'data/aihub_korean_train_150k')
TEST_DIR  = os.path.join(PROJECT_ROOT, 'data/aihub_korean_test')


def main():
    # Train side
    meta = json.load(open(os.path.join(TRAIN_DIR, 'meta.json')))
    j3d  = np.load(os.path.join(TRAIN_DIR, 'joints3d_mm.npy')).astype(np.float32)
    n_frames = len(j3d)

    subjects_per_frame = np.array([f['subject'] for f in meta['frames']])
    hand_size = np.linalg.norm(j3d[:, 9] - j3d[:, 0], axis=-1)  # wrist→middle MCP

    # Per-subject mean hand size
    unique_subjects = sorted(set(subjects_per_frame))
    subj_size = {s: hand_size[subjects_per_frame == s].mean() for s in unique_subjects}
    sorted_subjects = sorted(unique_subjects, key=lambda s: subj_size[s])

    n_subj = len(sorted_subjects)
    n_third = n_subj // 3
    small_subjects  = sorted_subjects[:n_third]              # bottom 33%
    middle_subjects = sorted_subjects[n_third:2 * n_third]   # middle 33%
    large_subjects  = sorted_subjects[-n_third:]             # top 33%

    # Frame-level masks
    small_mask  = np.isin(subjects_per_frame, small_subjects)
    middle_mask = np.isin(subjects_per_frame, middle_subjects)
    large_mask  = np.isin(subjects_per_frame, large_subjects)

    small_idx  = np.where(small_mask)[0]
    middle_idx = np.where(middle_mask)[0]
    large_idx  = np.where(large_mask)[0]

    print(f'Train split:')
    print(f'  Small ({len(small_subjects)} subj):  {len(small_idx)} frames, '
          f'mean size {hand_size[small_idx].mean():.2f}mm')
    print(f'  Middle ({len(middle_subjects)} subj): {len(middle_idx)} frames, '
          f'mean size {hand_size[middle_idx].mean():.2f}mm')
    print(f'  Large ({len(large_subjects)} subj):  {len(large_idx)} frames, '
          f'mean size {hand_size[large_idx].mean():.2f}mm')
    gap = hand_size[large_idx].mean() - hand_size[small_idx].mean()
    print(f'  → Small/Large gap: {gap:.2f}mm ({gap/hand_size[small_idx].mean()*100:.1f}%)')

    np.save(os.path.join(TRAIN_DIR, 'small_hand_indices.npy'),  small_idx)
    np.save(os.path.join(TRAIN_DIR, 'middle_hand_indices.npy'), middle_idx)
    np.save(os.path.join(TRAIN_DIR, 'large_hand_indices.npy'),  large_idx)

    split_meta = {
        'split_definition': 'subject-level bottom/middle/top 33% by mean wrist→middle MCP distance',
        'n_subjects_train': n_subj,
        'small_subjects':  small_subjects,
        'middle_subjects': middle_subjects,
        'large_subjects':  large_subjects,
        'subject_hand_sizes_mm': {s: float(subj_size[s]) for s in unique_subjects},
        'n_frames': {'small': int(len(small_idx)), 'middle': int(len(middle_idx)),
                     'large': int(len(large_idx))},
        'group_means_mm': {
            'small':  float(hand_size[small_idx].mean()),
            'middle': float(hand_size[middle_idx].mean()),
            'large':  float(hand_size[large_idx].mean()),
        },
        'gap_small_to_large_mm': float(gap),
        'comparison': {
            'korean_vs_standard_mano_gap_mm': 4.31,
            'within_corpus_gap_mm': float(gap),
            'ratio': float(gap / 4.31),
        },
    }
    with open(os.path.join(TRAIN_DIR, 'hand_size_split_meta.json'), 'w') as f:
        json.dump(split_meta, f, indent=2, default=str)
    print(f'  Saved: hand_size_split_meta.json')

    # Test side — classify each test subject into small/middle/large
    test_meta = json.load(open(os.path.join(TEST_DIR, 'meta.json')))
    test_j3d  = np.load(os.path.join(TEST_DIR, 'joints3d_mm.npy')).astype(np.float32)
    test_subj_per_frame = np.array([f['subject'] for f in test_meta['frames']])
    test_hand_size = np.linalg.norm(test_j3d[:, 9] - test_j3d[:, 0], axis=-1)

    test_classification = {}
    print(f'\nTest split:')
    # Use the SAME size thresholds as train split, so the split is consistent
    small_thresh = max(subj_size[s] for s in small_subjects)   # max of small = upper boundary
    large_thresh = min(subj_size[s] for s in large_subjects)   # min of large = lower boundary

    for s in sorted(set(test_subj_per_frame)):
        mask = test_subj_per_frame == s
        mean_size = float(test_hand_size[mask].mean())
        if mean_size <= small_thresh:
            group = 'small'
        elif mean_size >= large_thresh:
            group = 'large'
        else:
            group = 'middle'
        test_classification[s] = {'mean_size_mm': mean_size, 'group': group,
                                    'n_frames': int(mask.sum())}
        print(f'  {s}: {mean_size:.2f}mm → {group}')

    test_groups = {'small': [], 'middle': [], 'large': []}
    for s, info in test_classification.items():
        test_groups[info['group']].append(s)
    print(f'\n  Small test subjects: {test_groups["small"]}')
    print(f'  Middle test subjects: {test_groups["middle"]}')
    print(f'  Large test subjects: {test_groups["large"]}')

    with open(os.path.join(TEST_DIR, 'hand_size_split.json'), 'w') as f:
        json.dump({
            'small_thresh_mm': float(small_thresh),
            'large_thresh_mm': float(large_thresh),
            'per_subject': test_classification,
            'subjects_by_group': test_groups,
        }, f, indent=2)
    print('  Saved: hand_size_split.json')


if __name__ == '__main__':
    main()
