# Project Handoff — Korean Hand Reconstruction
**Date**: 2026-05-27
**Status**: v40/v41 finishing, AIHub dataset 71647 being downloaded, ready to launch v42

This document is for a fresh Claude instance taking over the project after a GPU migration. It captures everything you need: state, what works, what doesn't, what to do next.

---

## 1. The 30-second project summary

We're building **a lightweight (23M param, 10ms inference) image-to-mesh hand reconstruction model with Korean-specific MANO**, for ACCV 2026 submission.

**Killer experiment already done**: Korean MANO requires **34% smaller shape deformations** than original MANO to fit Korean hands (||β||=2.31 vs 3.52, Cohen's d=4.60, won on 100% of 906 held-out scans). See `outputs/korean_fitting_paper_figure.png` and `outputs/korean_fitting_stats.json`.

**Current model performance** (v41, FreiHAND val):
- PA-MPJPE: ~7.0mm  (SOTA: 5.5mm Hamba — we're 1.5mm behind)
- Raw MPJPE: 12.6mm
- Rotation: 13.6° (at GT label-noise ceiling — can't break this with FreiHAND alone)
- Params: 23M (vs HaMeR's 670M)
- Latency: 9.8ms on RTX 3090 (vs HaMeR's 200ms)

**Next milestone**: train v42 on **AIHub dataset 71647** (1.7M Korean hand frames with mesh GT) — expected to push to SOTA-matching FreiHAND PA-MPJPE AND establish first Korean test benchmark.

---

## 2. What's actually running RIGHT NOW

| Process | GPU | Status | What it's doing |
|---|---|---|---|
| **v40** dual distillation | 0 | ep 73/100 (training) | HaMeR joint + corrected rotation distill, original teacher |
| **v41** full stack | 1 | ep 89/100 (almost done) | + fine-tuned joint teacher + 2D reprojection loss |

Both should finish within 12-24 hours of this handoff. Best checkpoints will be saved as `models/semgcn_hybrid_v{40,41}_*.pth`. After they finish, evaluate on FreiHAND test for the comparison table.

Monitor with: `bash scripts/monitor.sh`

---

## 3. The strategic plan in one table

| Phase | Action | Status | Expected outcome |
|---|---|---|---|
| 1 | Korean MANO prior strength experiment | ✅ DONE | 34% ||β|| reduction, Cohen d=4.60, p≈0 |
| 2 | Train v40/v41 with HaMeR distillation | 🔄 finishing | Plateau at ~12.5mm FH MPJPE |
| 3 | **Apply for AIHub 71647** | ⏳ user must do this | Approval in 1-3 days |
| 4 | Download minimum viable (Phase 1 = 15 GB labels) | ⏳ after approval | Verify dataset quality |
| 5 | Inspect labels with `inspect_aihub_71647_labels.py` | ⏳ | Go/no-go on Phase 2 |
| 6 | Download Phase 2 (164 GB val + 1.3 TB train RGB) | ⏳ needs 3TB drive | Full training data |
| 7 | Preprocess into our pipeline format | ⏳ | `ego_*.npy` arrays |
| 8 | Launch v42 = v41 recipe + ego data | ⏳ | Target FH PA-MPJPE 5.8-6.2mm |
| 9 | Evaluate baselines (HaMeR, MobRecon) on Korean test | ⏳ | The killer comparison table |
| 10 | Draft paper for ACCV (Jul 2026 deadline) | ⏳ | Submit |

---

## 4. Critical files (start here)

### Read first to understand state
- **`PAPER_PLAN.md`** — full paper strategy, reframed around Korean MANO prior strength
- **`PAPER_EVIDENCE.md`** — all verified numbers, ready for paper claims
- **`PLANNER.md`** — historical project log (12 chapters, dense)
- **`MEMORY.md`** in `/home/user/.claude/projects/-home-user-Documents-Handpose-project/memory/` — auto-memory entries, all confirmed facts

### Key data files (do NOT delete)
| File | Purpose |
|---|---|
| `data/손 데이터/` | **4,532 Korean hand 3D scans** (.obj, 3.2GB) |
| `models/korean_mano_template.npz` | **Korean MANO** (fitted from those scans) |
| `models/MANO_RIGHT.pkl` | Original MANO for comparison |
| `data/training_xyz.json` | FreiHAND GT joints |
| `data/rotation_targets_blended.npy` | FreiHAND GT rotations (87% clean + 13% pseudo) |
| `data/rotation_confidence.npy` | Per-sample confidence (1.0 = clean GT) |
| `data/hamer_train_joints.npy` | HaMeR joint predictions (130240, 21, 3) |
| `data/hamer_train_joints_finetuned.npy` | Fine-tuned HaMeR joints (cleaner) |
| `data/hamer_train_rotations.npy` | Raw HaMeR rotations (130240, 16, 3, 3) |
| `data/hamer_train_rotations_corrected.npy` | C @ R_hamer (5.94° error vs GT) |
| `data/hamer_correction_matrices.npy` | (16, 3, 3) per-joint correction |
| `data/hamer_correction_matrices_clean.npy` | Train-only (no val leakage), for paper |
| `data/korean_fitting_per_scan.csv` | **Killer experiment results** (906 scans) |
| `models/semgcn_hybrid_v22_dino_vertex_best_rot.pth` | Baseline init (use for fresh trainings) |
| `models/semgcn_hybrid_v41_full_stack.pth` | Current best image model |
| `models/hamer_finetuned_head_ep3.ckpt` | Fine-tuned HaMeR mano head |

### Key scripts (the ones that matter)
| Script | What it does |
|---|---|
| `scripts/train_hybrid_rgb_gcn.py` | Main training script (HybridRGBGCN model + all losses) |
| `scripts/fit_compare_korean_vs_original.py` | The killer experiment |
| `scripts/analyze_korean_fitting.py` | Stats + paper figure for killer experiment |
| `scripts/inspect_aihub_71647_labels.py` | **NEW** — analyze AIHub labels |
| `scripts/extract_aihub_71647.sh` | **NEW** — extract spanned-zip AIHub data |
| `scripts/cleanup_old_artifacts.sh` | **NEW** — free disk space before downloading |
| `scripts/monitor.sh` | Live training status (one-line monitor) |
| `scripts/make_presentation_v3.py` | Paper figure generation |
| `scripts/finetune_hamer_head.py` | Fine-tune HaMeR (we already did 3 epochs) |
| `scripts/extract_hamer_train_joints.py` | Re-extract HaMeR predictions if needed |
| `scripts/extract_hamer_train_rotations.py` | Re-extract HaMeR rotations |
| `scripts/launch_v40_dual_distill.sh` | v40 launch (reference for v42) |
| `scripts/launch_v41_full_stack.sh` | v41 launch (current best recipe) |

---

## 5. AIHub Dataset 71647 — full instructions

This is the **highest-impact action**. The dataset has 1.7M Korean hand frames with MANO params, 3D joints, 2D keypoints, multi-camera calibration, and 1920×1080 RGB.

### Step 1: User applies for access
- Go to https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71647
- Click "다운로드 신청" (Download Apply)
- Korean nationals only
- Approval typically takes 1-3 business days

### Step 2: Download what we need
**File breakdown (total dataset 1.44 TB)**:
- `Other.zip` (70 MB) — docs/calibration
- `TL.zip` (13 GB) — ALL training labels (MANO params, joints, etc.)
- `VL.zip` (1.66 GB) — ALL validation labels
- `TS.z01` through `TS.z12` + `TS.zip` (1.3 TB total) — training RGB (spanned zip)
- `VS.z01` + `VS.zip` (164 GB) — validation RGB (spanned zip)

**Recommended phased download**:

**Phase 1 (15 GB, ~30 min):** Labels only — verify dataset quality
```
Other.zip + TL.zip + VL.zip
```

**Phase 2 (164 GB):** Validation RGB
```
VS.z01 + VS.zip
```

**Phase 3 (1.3 TB, only if you have space):** Training RGB
```
TS.z01 through TS.z12 + TS.zip  (ALL 13 files needed together)
```

⚠️ **CRITICAL — spanned zip**: TS.z01-z12 and TS.zip are pieces of a single split archive. You MUST have all 13 to extract anything. Don't download only some.

### Step 3: Extract
```bash
# Save downloaded files to external drive
DOWNLOAD_DIR=/media/user/EgoDrive/aihub_71647
EXTRACT_DIR=/media/user/EgoDrive/aihub_71647_extracted

# Run extraction script (handles spanned-zip merge + unzip)
bash scripts/extract_aihub_71647.sh "$DOWNLOAD_DIR" "$EXTRACT_DIR"
```

### Step 4: Inspect labels (Phase 1 go/no-go)
```bash
my_venv/bin/python scripts/inspect_aihub_71647_labels.py \
    --tl-dir "$EXTRACT_DIR/TL" \
    --vl-dir "$EXTRACT_DIR/VL" \
    --other-dir "$EXTRACT_DIR/Other"
```

Pass criteria for proceeding to Phase 2:
- ≥100K train frames with MANO labels
- ≥10 unique subjects (for subject-stratified split)
- MANO params in 61-dim format (pose+shape+trans) or compatible
- 21 joints in 3D coordinate annotations
- Camera calibration available

If verdict is RED → don't download Phase 2/3, fall back to synthetic data plan.

### Step 5: Preprocess (template exists)
After Phase 2 downloads, adapt `scripts/preprocess_ego_3tb.py` to actual AIHub file structure (filenames will be visible after extraction):
```bash
my_venv/bin/python scripts/preprocess_ego_3tb.py \
    --data-root "$EXTRACT_DIR" \
    --output-dir data/aihub_71647/
```

Output: `data/aihub_71647/ego_landmarks.npy`, `ego_joints_3d.npy`, `ego_posed_verts.npy`, `ego_meta.json`.

### Step 6: Launch v42
Once preprocessed, launch v42 using v41 recipe + ego data sources. Template:
```bash
# scripts/launch_v42_with_ego.sh  (CREATE THIS)
# Same as launch_v41_full_stack.sh but add:
#   --ego-data-dir data/aihub_71647
#   --lambda-ego-pos 1.0   (direct GT joint supervision)
#   --lambda-ego-rot 1.0   (direct GT MANO rotation supervision)
#   --lambda-ego-mesh 0.5  (direct GT mesh L1)
# Init from v41:
#   --init-from models/semgcn_hybrid_v41_full_stack.pth
# Keep all v41 settings otherwise
```

---

## 6. What we learned (don't re-derive these)

### Bugs we already fixed
1. **`pos_head` missing from grad_clip** — caused all v36/v37/v38 to explode at Phase 3 transition (MPJPE 12 → 65mm). Fixed at `train_hybrid_rgb_gcn.py:2895-2900`.
2. **Phase 3 LR reset destroys Adam momentum** — fixed by keeping current LRs when distillation is on.
3. **Logging shows last-batch values, not epoch avg** — fixed; bracket `[pos=... posdistill=...]` now shows true epoch averages.
4. **`pos_head` gradient invisible** — added to grad logging.
5. **Visualize script used wrong arch (ief=1 instead of ief=3)** — fixed in `scripts/visualize_presentation.py`.
6. **Fine-tune script unfroze too much** (`'fc' in name` matched ViT MLP layers) — fixed with `name.startswith('mano_head.')`.

### Findings that surprised us
1. **Distillation has a teacher ceiling**: with HaMeR (raw 7mm MPJPE) as teacher, we can't go below ~12mm. Better teachers don't transfer beyond that.
2. **Rotation is at GT label noise floor (13°)**: 13% of FreiHAND rotation labels are pseudo-labels with ~30° noise. No amount of training or distillation can break this.
3. **HaMeR fine-tuning HURT rotation by +18°**: we use HYBRID teacher (fine-tuned for joints, original+correction for rotations).
4. **Correction direction A wins (C @ R, NOT R @ C)**: 5.94° vs 9.78° error on val.
5. **Korean MANO is LARGER than original** at index/middle MCP (+5%), not smaller as initially assumed.
6. **Korean MANO prior strength is the killer claim**: 34% ||β|| reduction, 100% win rate, Cohen d=4.60.

### Things that didn't help (don't try again)
- ❌ InterHand 2.6M dataset — rotation labels too noisy
- ❌ More HaMeR fine-tuning epochs — diminishing returns
- ❌ Different DINOv2 sizes — marginal gain, not worth compute
- ❌ Architecture replacement (PoseFormer etc.) — risky, doesn't fix label noise
- ❌ Stacking more aux losses (aux_2d, aux_3d, hm25d, collision) — added noise without gain

### Things that helped meaningfully
- ✅ PA-aligned joint distillation: -1.0mm FH PA-MPJPE
- ✅ Coordinate frame correction matrices: 32° → 4.65° rotation error vs GT
- ✅ Hybrid teacher (fine-tune for joints + original for rot): -0.5mm joints
- ✅ Removing redundant losses (lambda_z=0, lambda_tip=0): smoother training
- ✅ pos_head grad clip 50: prevents explosions

---

## 7. Architecture reference

```
HybridRGBGCN
├── Input: lm (B, 42) = 21 joints × 2D  +  image (B, 3, 224, 224)
├── SemGCN (gcn1-4): 2D lm → 21-joint graph features (~3M params)
├── DINOv2-S backbone (frozen, 22M): image → (B, 256, 384) patch features
├── img_proj: 384 → 128
├── Cross-attention fusion:
│     query = GCN joint features (21 tokens)
│     key/value = projected DINOv2 patches (256 tokens)
│     output = fused per-joint features (B, 21, gcn_hidden + 128)
├── pos_head (SemGraphConv): fused → 21 × 3 joint positions (mm, wrist-relative)
└── rot_head (IEF, 3 iters, residual to MANO mean):
      fused → 16 × 3 × 3 rotation matrices (Gram-Schmidt from 6D)
```

Output: pos_pred (B, 63), rot_pred (B, 16, 3, 3). FK on rot_pred → joints (used for fk_loss).

Key flags in training script:
- `--cnn-backbone dinov2_s` (don't change unless ablating)
- `--ief-iters 3` (3 refinement iterations)
- `--residual-rot` (predict offset from MANO mean pose, not absolute)
- `--pos-distill-pa-align` (Procrustes-align HaMeR joints before distillation)
- `--hamer-joints-path` and `--hamer-pseudo` (teacher data paths)
- `--phase3-epoch 0` (skip Phase 3, avoids the explosion zone)

---

## 8. Train/val split convention

**CRITICAL — same seed everywhere**: `np.random.RandomState(42).permutation(32560)`, first 3256 base IDs are val.

For augmented FH (130240 samples = 4 × 32560 base):
```python
N_FREI_BASE = 32560
rng = np.random.RandomState(42)
val_bases = set(rng.permutation(N_FREI_BASE)[:3256])
# A sample at global index i belongs to val if (i % N_FREI_BASE) in val_bases
```

All scripts use this convention. If preprocessing AIHub 71647, use **subject-stratified split** (different seed OK, but subjects must not appear in both train and test).

---

## 9. Reproducibility checklist

To re-run the killer experiment from scratch:
```bash
my_venv/bin/python scripts/fit_compare_korean_vs_original.py
my_venv/bin/python scripts/analyze_korean_fitting.py
# → produces outputs/korean_fitting_stats.json + paper figure
```

To re-train v41 from scratch (takes ~25h):
```bash
bash scripts/launch_v41_full_stack.sh 0   # GPU 0
# Monitor: bash scripts/monitor.sh
# Best checkpoint will land in models/semgcn_hybrid_v41_*.pth
```

To eval any checkpoint on FreiHAND val:
```bash
my_venv/bin/python scripts/evaluate_official_metrics.py \
    --checkpoint models/semgcn_hybrid_v41_full_stack.pth
# → reports PA-MPJPE, rotation error, etc.
```

---

## 10. Environment

- **Python venvs**:
  - `my_venv/bin/python` — main training venv (PyTorch 2.5, CUDA 12)
  - `hamer_venv/bin/python` — HaMeR inference (separate to avoid version conflicts)
- **GPUs available**: 2× RTX (check `nvidia-smi`)
- **External drives**:
  - `/media/user/My Passport/` (1.9 TB Passport — has Korean ego sample)
  - `/media/user/EgoDrive/` (3 TB drive — for AIHub 71647 if/when arrives)
- **Disk usage**: 86% root, ~123 GB free (cleanup script will free ~10-15 GB more)

---

## 11. Open todos when handing off

1. **APPLY** for AIHub 71647 on aihub.or.kr
2. **DOWNLOAD** Phase 1 (15 GB) when approved
3. **RUN** `inspect_aihub_71647_labels.py` — verify quality
4. **IF GREEN**: download Phase 2 + 3 to external drive
5. **PREPROCESS** with adapted `preprocess_ego_3tb.py`
6. **LAUNCH** v42 (write `launch_v42_with_ego.sh` based on v41)
7. **EVALUATE** v42 on FreiHAND val + new Korean test set
8. **RUN** HaMeR / MobRecon on Korean test set (baseline comparison)
9. **DRAFT** paper for ACCV (use `PAPER_PLAN.md` as outline)

---

## 12. Communication notes for next Claude

- User is Korean (Handong University), submitting to ACCV 2026
- User reads English fine but Korean dataset names are in 한글 — translate when relevant
- User prefers concise answers with concrete numbers
- User has explicitly asked for: rigor over speed, honest assessment over hype
- Major past corrections from user:
  - Don't use /compact (preserve full context)
  - Always pair numbers with visual checks (val numbers can lie)
  - Don't claim things without measuring them

---

## END OF HANDOFF

Look at `PAPER_EVIDENCE.md` next for the full numbers table.
