# MANO Reference — Which File Is The Real One

**TL;DR for presentations and re-runs: use `models/korean_mano_template.npz`. Nothing else.**

This document exists because we previously mixed coordinate frames (MANO space vs. Korean mesh space, ~120–178° bone direction mismatch) and got visually wrong meshes during demos. The cause was loading rest joints from one source and blend weights from another. **Everything you need is in one file now.** Don't mix.

---

## The Canonical File

**Path:** `models/korean_mano_template.npz`
**Size:** 2.76 MB
**Format:** NumPy `.npz` archive (single source of truth)

### What's inside

| Key | Shape | Meaning |
|---|---|---|
| `v_template` | (778, 3) float64 | Korean-shaped rest mesh vertices, **metres** |
| `faces` | (1538, 3) | MANO triangle topology (unchanged from standard MANO) |
| `weights` | (778, 16) | LBS skinning weights, per-vertex × per-joint |
| `J` | (16, 3) | Rest-pose joint positions in same frame as `v_template` |
| `J_regressor` | (16, 778) | Linear regressor: verts → joints (for re-deriving J from a posed mesh) |
| `posedirs` | (778, 3, 135) | Pose corrective blend shapes (135 = 15 joints × 9 rot-matrix entries) |
| `betas` | (10,) | Korean shape parameters (max ‖β‖ ≈ 3.00) |
| `alignment_scale` | scalar | Scale applied during Korean → MANO topology alignment |
| `alignment_R` | (3, 3) | Rotation applied during alignment |
| `alignment_t` | (3,) | Translation applied during alignment |

### Why it is "the real one"

1. **One coordinate frame.** `v_template`, `J`, `J_regressor`, and `weights` all live in the same space. FK on `J` and LBS on `v_template` agree without correction.
2. **Validation passes.** Identity LBS error < 1e-17 m, weight rows sum to 1.0, single-joint bends move the right vertices, fist pose expands the silhouette as expected. (`run_validation_tests` in `generate_korean_mano_mesh.py`.)
3. **MANO topology preserved.** Same 778 verts / 1538 faces as standard MANO → pose params, hands_mean, IEF residuals all transfer cleanly.
4. **Used by every live script.** See "Producers and Consumers" below.

---

## Coordinate System — Critical Details

- **Units: metres.** `v_template.max() - v_template.min()` ≈ 0.20.
- **Origin: wrist.** Joint 0 is the root.
- The script `generate_korean_mano_mesh.py` converts to **millimetres** before exporting `.obj` (mode=`export`, wrist-centred mm). Do not double-scale.
- **Right hand.** Mirror externally if you need a left hand.

---

## Producers and Consumers

**Producer (do not rerun unless you mean it):**
- `scripts/fit_korean_shape.py` — fits MANO betas to the Korean scan mean and saves `korean_mano_template.npz`.

**Consumers — these are the active scripts:**
- `scripts/train_hybrid_rgb_gcn.py` — vertex loss uses `v_template`, `weights`, `J`.
- `scripts/generate_korean_mano_mesh.py` — primary mesh exporter (paper figures, demo OBJs).
- `scripts/visualize_presentation.py` — `presentation_main.png`, `presentation_gt_vs_pred.png`, etc.
- `scripts/make_presentation_v2.py` — secondary presentation figures.
- `scripts/evaluate_official_metrics.py` — FreiHAND PA-MPJPE / PA-MPVPE.
- `scripts/freihand_submit.py` — challenge submission format.
- `scripts/compare_meshes.py`, `scripts/demo_pipeline.py`, `scripts/audit_mesh_*.py`, `scripts/diagnose_interhand_rotations_v2.py` — auxiliary tools.

---

## Files That Look Like MANO But Are NOT The Source of Truth

| File | Status | Notes |
|---|---|---|
| `models/MANO_RIGHT.pkl` | KEEP | Original MANO model — needed for `hands_mean` (45-dim finger pose mean). |
| `models/MANO_RIGHT_numpy.pkl` | KEEP | NumPy-friendly conversion of the above; used by `preprocess_interhand.py`. |
| `models/k_mano_joint_regressor.json` | KEEP | Per-joint rest positions only. Used by `train_hybrid_rgb_gcn.py` for FK consistency loss. **Do NOT pair with `korean_hand_skeleton.json` blend weights — that's the historical bug.** |
| `models/korean_hand_skeleton.json` | KEEP (legacy) | Korean-mesh-space skeleton. Only `generate_posed_meshes.py` (DEPRECATED) reads it. |
| `models/korean_hand_skeleton_original.json` | DELETE | Identical-size backup, no refs. |
| `models/K_MANO_Shape_Model.pkl` | DELETE | Intermediate Korean PCA shape model; superseded by the betas baked into `korean_mano_template.npz`. No refs. |
| `models/korean_to_mano_canonical.npz` | DELETE | Intermediate alignment file; alignment values are now baked into `korean_mano_template.npz` (`alignment_R/t/scale` keys). No refs. |
| `models/korean_to_mano_transform.npz` | DELETE | Same — intermediate alignment file, no refs. |
| `data/mano_transferred_weights.npy` | DELETE | KNN-transferred weights from the early Korean-mesh approach; replaced by `weights` inside `korean_mano_template.npz`. No refs. |
| `data/bone_distance_weights_mano_transferred_weights*.npy` | DELETE | Same generation, only referenced by deprecated `generate_posed_meshes.py`. |

---

## The Historical Bug (do not recreate)

The deprecated `scripts/generate_posed_meshes.py` loaded:
- rest joints from `k_mano_joint_regressor.json` (MANO space)
- blend weights from `data/bone_distance_weights_mano_transferred_weights_j01patch.npy` (Korean mesh space, KNN-transferred)

The two frames had bone directions **120°–178° apart**, so MANO pose params applied through Korean FK produced incorrect mesh deformations (fingers tilting sideways, bone limits violated). `korean_mano_template.npz` exists specifically to eliminate this class of bug — every quantity is regenerated in a single consistent frame.

If you ever see fingers tilting laterally, leaning right, or bones that don't follow the rotation you commanded — check first that the script is using `korean_mano_template.npz` end-to-end and not the old joint-regressor / transferred-weights pair.

---

## Quick Sanity Check

```bash
my_venv/bin/python -c "
import numpy as np
d = np.load('models/korean_mano_template.npz')
assert d['v_template'].shape == (778, 3)
assert d['weights'].shape == (778, 16)
assert np.allclose(d['weights'].sum(axis=1), 1.0, atol=1e-6)
print('korean_mano_template.npz: OK')
"
```

If this prints `OK`, the canonical file is intact. If anything fails, restore from git or regenerate with `scripts/fit_korean_shape.py`.
