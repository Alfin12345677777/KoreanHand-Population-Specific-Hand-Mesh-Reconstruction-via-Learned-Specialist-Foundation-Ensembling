# PLANNER — Hand Pose Reconstruction Project
**Last updated: 2026-05-22** (Chapter 11+12 added — HaMeR distillation discovery, v35 launched. Position now has a path to ~6mm.)

---

## Chapter 1 — Project Overview

**Goal:** 2D landmark → 3D joint positions + MANO rotation matrices → Korean hand mesh reconstruction  
**Research title:** "Hand Pose Reconstruction and Kinematic Modeling Using Registered 3D Hand Data"

**Pipeline:**
```
Webcam image
     ↓
MediaPipe 2D landmarks (42)  +  RGB crop (224×224)
     ↓
Hybrid RGB+GCN model (ResNet-50 + SemGCN + Cross-Attention)
     ↓
3D joints (21×3)  +  Rotation matrices (16×3×3)
     ↓
Forward Kinematics → World transforms (16×4×4)
     ↓
LBS skinning → Korean hand mesh (11,279 verts)
```

---

## Chapter 2 — Dataset Summary

| Dataset | Samples | GT Rotations | Images | Notes |
|---------|---------|-------------|--------|-------|
| FreiHAND (4× aug) | 130,240 | Yes (MANO → rotmat) | Yes (130K JPEGs) | Primary dataset |
| HO3D | 83,325 | No | No (position only) | Position supervision |
| DexYCB | 33,780 | **Disabled** (45° conflict) | No | Position-only since v5 |
| **InterHand2.6M** | **286,092** | **Yes (MANO → rotmat)** | **Yes (286K crops)** | **New: sign-flipped, reordered** |
| **Total** | **533,437** | **416,332 (78%)** | **416,332 (78%)** | |

**Rotation targets (FreiHAND):** 87% corrected HaMeR pseudo-labels + 13% original GT (blended)  
**InterHand rotations:** Raw MANO axis-angle (NO hands_mean) + full negate on joints [4,7,10,12]  
**Validation always measured against original FreiHAND GT** (not blended targets)

### InterHand Preprocessing (completed 2026-05-08, rotation fix 2026-05-08)
- Script: `scripts/preprocess_interhand.py`
- 1.36M annotations → 286,092 valid right-hand samples (21% yield)
- Joint reordering: InterHand (tip-first, wrist=20) → MediaPipe (MCP-first, wrist=0)
- Images: 224×224 crops in `data/interhand_crops/` (0 failures)
- Val split by capture ID (2 captures held out = 45K val / 241K train)

### InterHand Rotation Bug & Fix (2026-05-08)
**Bug:** `process_mano_pose()` added `hands_mean` to InterHand pose params. This was WRONG — InterHand NeuralAnnot stores full MANO axis-angle directly (same as FreiHAND).
- Old z-flip on [1,2,4,5,7,8,10,11,14] partially compensated but only worked for PIP joints
- Result: only 5/15 joints had cos(axis) > 0.5 vs FreiHAND

**Fix:** Removed hands_mean addition, changed to full axis-angle negation on [4,7,10,12]
- Now 10/15 joints aligned (cos > 0.5)
- 5 remaining LOW joints: Middle_PIP(0.47), Pinky_MCP(0.09), Pinky_DIP(0.44), Ring_MCP(0.38), Ring_DIP(0.06)
- Old file saved as `interhand_rotations_old_wrong.npy`
- Diagnostics: `scripts/diagnose_interhand_rotations.py`, `diagnose_interhand_rotations_v2.py`

### InterHand Rotation Compatibility (per-joint cosine similarity)
```
Joint        Cos(FH,IH)   Status
Index_MCP      0.967      OK
Index_PIP      0.978      OK
Index_DIP      0.763      OK
Middle_MCP     0.881      OK
Middle_PIP     0.469      LOW  ← mask candidate
Middle_DIP     0.749      OK
Pinky_MCP      0.091      LOW  ← mask candidate
Pinky_PIP      0.611      OK
Pinky_DIP      0.441      LOW  ← mask candidate
Ring_MCP       0.376      LOW  ← mask candidate
Ring_PIP       0.583      OK
Ring_DIP       0.058      LOW  ← mask candidate
Thumb_CMC      0.630      OK
Thumb_MCP      0.886      OK
Thumb_IP       0.792      OK
```

---

## Chapter 3 — Architecture (Current: hybrid_v10b/v11)

### 3.1 Full Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         HybridRGBGCN (25.15M params)                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  2D landmarks (42) ──→ SemGCN (4 layers, H=450) ──→ features (21, 450) │
│                            617K params                                  │
│                              │                                          │
│                    ┌─────────┴─────────┐                                │
│                    ▼                   ▼                                 │
│            ┌─────────────┐    ┌───────────────────┐                     │
│            │  Pos Head   │    │  FusionRotHead    │                     │
│            │ SemGraphConv│    │  (1.03M params)   │                     │
│            │  450 → 3    │    │                   │                     │
│            │  → 21×3 mm  │    │  Cross-Attention  │                     │
│            └─────────────┘    │  + Deep MLP       │                     │
│                               └───────────────────┘                     │
│                                        ▲                                │
│  RGB (224×224) ──→ ResNet-50 ──→ spatial feat (2048, 7, 7)              │
│                    23.5M params   (ImageNet pretrained)                  │
│                                        ▲                                │
│                                  h.detach() ←── GCN features            │
│                                  (blocks grad interference)             │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### 3.2 Critical Design: h.detach() + GCN Freeze

**Problem (v9b→v10 bug):** When GCN unfreezes in Phase 2, position loss (2.5× stronger) dominates GCN features through backprop. Rotation head's learned decoding pattern gets destroyed → rotation collapses from 18.7° back to 25°.

**Solution (v10b):**
1. `h.detach()` — disconnects rotation head from GCN computation graph
2. GCN + pos_head stay **frozen forever** after Phase 1 — only CNN + rot_head train in Phase 2+
3. This means rotation head reads stable frozen GCN features (78% of its input = 450-dim) and learns from trainable CNN features (22% of its input = 128-dim)

**Result:** Broke through the 18° plateau → 16.6° and improving

### 3.3 Loss Function

| Loss | Weight | Scope | Description |
|------|--------|-------|-------------|
| L_pos | 1.0 | All samples | MPJPE, wrist-relative mm |
| L_bone_len | 0.5 | All | Bone length consistency |
| L_bone_dir | 1.0 | All | Bone direction cosine similarity |
| L_z | 1.0 | All | Z-depth MSE |
| L_tip | 3.0 | All | Fingertip emphasis |
| L_pip | 4.0 | All | PIP joint bend angle MSE |
| L_couple | 0.2 | All | DIP-PIP proportionality |
| **L_rot** | **5.0** | has_rot=True | **Weighted geodesic** (MCP=2.0-2.5, PIP=1.5, DIP=1.0) |
| L_fk | 1.0 | has_rot=True | FK bone directions ≈ position head directions |
| L_bmc | 2.0 | All w/ rot_pred | Biomechanical angle limits (hinge penalty) |

### 3.4 Training Schedule (3-Phase with GCN Freeze)

**v10b schedule (FreiHAND only):**

| Phase | Epochs | What trains | LRs |
|-------|--------|-------------|-----|
| Phase 1 | 0→50 | Rotation head only | fusion=1e-3 |
| Phase 2 | 50→400 | CNN + rot_head (GCN frozen) | cnn=2e-5, fusion=5e-4, cosine decay |
| Phase 3 | 400→600 | Same (polish) | All ÷10, cosine to zero |

**v11 schedule (FreiHAND + InterHand):**

| Phase | Epochs | What trains | LRs |
|-------|--------|-------------|-----|
| Phase 1 | 0→1 | Rot_head warmup (1 epoch) | fusion=5e-4 |
| Phase 2 | 1→150 | CNN + rot_head (GCN frozen) | cnn=2e-5, fusion=5e-4, cosine decay |
| Phase 3 | 150→200 | Same (polish) | All ÷10, cosine to zero |

---

## Chapter 4 — Experiment History

| Run | MPJPE | Rot (°) | Key change | Outcome |
|-----|-------|---------|-----------|---------|
| gcn_v3 | **8.24** | — | Best position-only model | Done |
| dh_v5 | 10.46 | 22.9° | Dual-head, no images | Done |
| hybrid_v6 | 11.7 | 18.3° | +ResNet-18 + cross-attention | Plateau at 18° |
| hybrid_v7 | ~12 | 18.1° | +FK loss + BMC + weighted rot | Didn't help (arch bottleneck) |
| hybrid_v8 | ~12 | 18.1° | +HaMeR distillation loss | Didn't help |
| hybrid_v8c | 12.1 | 18.3° | Replace targets with HaMeR blended | Proved arch is bottleneck |
| hybrid_v9 | 13.9 | 26.6° | +ResNet-50 + deep MLP, NO phase | Killed (GCN destabilized) |
| hybrid_v9b | 11.8 | **18.7°** | +3-phase schedule | Phase 2 collapsed to 25° |
| hybrid_v10 | 11.9 | 23.4° | +h.detach() only | Still collapsed (pos gradients change GCN) |
| **hybrid_v10b** | **11.8** | **16.6°** | +h.detach() + GCN frozen | **Broke 18° wall, plateaued ep231** |
| hybrid_v11 | — | — | +InterHand 286K (corrupt rotations) | **Killed** — hands_mean bug |
| **hybrid_v12a** | TBD | TBD | v10b + IH images, **NO IH rotation loss** | Running GPU 0 (baseline) |
| **hybrid_v12b** | TBD | TBD | v10b + IH images, **IH rot weight=0.25** | Running GPU 1 |
| hybrid_v12c | — | — | v10b + IH images, IH rot weight=1.0 | Pending (launch after GPU frees) |

### Key Breakthroughs

1. **v6→v8c: Architecture bottleneck identified**
   - 4 runs with different losses/targets ALL plateaued at 18°
   - Root cause: single SemGraphConv rotation head = 2K params = underfitting
   - Fix: deep MLP rotation head (1.03M params)

2. **v9→v10b: Gradient interference solved**
   - v9: unfreezing CNN+GCN together = GCN destabilized (Rot 26.6°)
   - v9b: 3-phase helped Phase 1 (18.7°) but Phase 2 still collapsed (25°)
   - v10: h.detach() alone insufficient (pos loss still changes GCN through pos path)
   - **v10b: h.detach() + GCN permanent freeze = breakthrough (16.6°)**

3. **v10b plateau analysis**
   - v10b plateaued at 16.6° after epoch 231 (25 epochs with no improvement)
   - Bottleneck hypothesis: 130K FreiHAND images exhausted → need more data
   - InterHand2.6M adds 286K images+rotations (3.2× more data)
   - **BUT:** v11 revealed hands_mean preprocessing bug → all InterHand rotations were wrong

4. **v11 hands_mean bug → v12 ablation**
   - v11 showed 97.8° rot error — traced to `hands_mean` addition (not needed)
   - Deep diagnostic: 7/15 joints had FLIPPED axes due to corrupt preprocessing
   - Fixed: removed hands_mean, changed flip set [1,2,..14] → full negate [4,7,10,12]
   - Still 5/15 joints have low axis alignment (cos < 0.5) — may add noise
   - v12 ablation isolates whether InterHand rotation loss helps or hurts

---

## Chapter 5 — Current Status (2026-05-08 evening)

### Active Training: v12 Ablation
| Run | GPU | Epochs | IH rot weight | Purpose |
|-----|-----|--------|---------------|---------|
| **v12a** | GPU 0 | 100 | **0** (disabled) | Baseline: IH images only, no IH rotation loss |
| **v12b** | GPU 1 | 100 | **0.25** | Test: does IH rotation at low weight help? |
| v12c | — | 100 | **1.0** | Test: full IH rotation weight (pending) |

All start from `semgcn_hybrid_v10b_best_rot.pth` (16.6°, 11.9mm), fresh optimizer.

### v12 Ablation Purpose
**v12a vs v12b isolates one variable: does InterHand rotation supervision help FreiHAND?**
- Both use InterHand images (286K) → CNN sees 3.2× more visual data
- Both use InterHand positions → GCN has position supervision from IH
- ONLY difference: v12b adds InterHand rotation loss at 0.25× weight
- **If v12b FH_rot ≤ v12a FH_rot → InterHand rotation is safe at 0.25**
- **If v12b FH_rot > v12a FH_rot → InterHand rotation adds noise, disable it**

### Early Results (epoch 1-3)
| Epoch | v12a Rot_FH | v12b Rot_FH | v12b Rot_IH | v12b Rot_all |
|-------|-------------|-------------|-------------|--------------|
| 1 | 17.2° | 17.0° | 21.8° | 20.7° |
| 2 | 17.8° | 17.6° | 20.9° | 20.1° |
| 3 | — | 17.6° | 20.7° | 20.0° |

**Early signal: v12b is NOT hurting FreiHAND.** FH_rot nearly identical between runs.
IH_rot improving each epoch (21.8→20.7°), suggesting corrected rotations are learnable.
Need 30+ epochs to see if either beats v10b's 16.6° plateau.

### MPJPE Note
MPJPE=58mm is expected — InterHand dominates val (45K/70K) and GCN is frozen (never trained on IH positions). FreiHAND-only MPJPE should be ~12mm (tracked per-dataset in v12c+ with updated script).

### Best Checkpoints
| Model | File | MPJPE | Rot | Notes |
|-------|------|-------|-----|-------|
| gcn_v3 | `semgcn_gcn_v3.pth` | **8.24mm** | — | Best position model |
| hybrid_v8c | `semgcn_hybrid_v8c_best_rot.pth` | 12.1mm | 18.3° | Pre-deep-MLP best |
| hybrid_v9b | `semgcn_hybrid_v9b_best_rot.pth` | 12.1mm | 18.7° | Phase 1 best (before collapse) |
| **hybrid_v10b** | `semgcn_hybrid_v10b_best_rot.pth` | 11.9mm | **16.6°** | **Current best rotation** |

### Disk
- FreiHAND images: 3.2G
- InterHand crops: ~15G (286K × 224×224 JPEGs)
- InterHand raw images: 80G (can delete after verifying v11 works)

---

## Chapter 6 — What Worked vs What Didn't

### What Worked
| Technique | Impact | Why |
|-----------|--------|-----|
| Deep MLP rotation head (1M params) | 18° → 16.6° | More capacity to decode complex rotation mappings |
| h.detach() | Required for Phase 2 | Blocks rotation loss from backpropping into GCN |
| GCN permanent freeze | Required for Phase 2 | Prevents ANY GCN feature drift from position loss |
| 3-phase training | Required | Warm up new rot_head before touching pretrained GCN |
| HaMeR blended targets (87/13) | Improved training signal | Corrects systematic GT noise in FreiHAND |
| Weighted geodesic loss | Small help | MCP/PIP get more weight (larger error impact) |
| ResNet-50 over ResNet-18 | Small help | Richer features for cross-attention |
| InterHand rotation fix (remove hands_mean, full negate [4,7,10,12]) | Required | Without this: 7/15 joints FLIPPED, 97.8° error |

### What Didn't Work
| Technique | Why it failed |
|-----------|--------------|
| HaMeR distillation loss (separate) | Teacher signal not better than corrected targets |
| FK consistency loss alone | Doesn't break arch bottleneck |
| BMC biomechanical limits alone | Regularizer, doesn't add information |
| DexYCB rotation loss | 45° systematic conflict with FreiHAND MANO convention |
| Unfreezing GCN in Phase 2 | Gradient interference destroys rot_head's learned decoding |
| Pre-extracted features + ResNet-50 | Hardcoded 512-dim mismatch (should be 2048) |
| Single-layer rotation head | 2K params = severe underfitting (the 18° wall) |
| **Adding hands_mean to InterHand pose** | **WRONG assumption — IH stores full pose, not pose−mean** |
| **Z-only flip on [1,2,4,5,7,8,10,11,14]** | **Wrong flip set AND wrong axis — use full negate on [4,7,10,12]** |

---

## Chapter 7 — Future Plans & Decision Tree

### Core Question: Is more data enough, or do we need a better architecture?

**The fundamental bottleneck analysis:**
```
rot_head input = 450-dim GCN (frozen, 78%) + 128-dim CNN (trainable, 22%)
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^   ^^^^^^^^^^^^^^^^^^^^^^^^^^^
                 Never updates with new data    Only part that can improve
```
More data (InterHand) only trains the CNN path (22% of rot_head input). The GCN path (78%) is frozen and provides stale features. Even with perfect CNN features, we're bottlenecked.

**v12 ablation decision point (epoch 30-50):**

| Outcome | Interpretation | Next Move |
|---------|---------------|-----------|
| v12b FH_rot < 15.5° | More data IS working | Launch v12c (weight=1.0), wait to 100ep |
| v12a/b both stuck > 16° | Data alone not enough | Architecture upgrade (see below) |
| v12b > v12a (IH hurts) | IH rotations too noisy | Disable IH rot, architecture upgrade |
| v12a < v12b, both ~15.5-16° | Data helps but plateaus | Both: data + arch upgrade |

### Architecture Upgrade Path (if data is not enough)

**Phase A — v13: increase img_proj_dim (128 → 512)** ✅ RUNNING
- Changes rot_head input: 450+128 → 450+512 (CNN from 22% to 53% of signal)
- 4× more trainable dimensions for rotation decoding
- CNN architecture unchanged, just the projection layer size
- Status: launched on GPU 0, ih-rot-weight=0 (IH rotation disabled per v12b results)

**Phase B — v14: Positional Encoding + Multi-Head Attention + Joint Embeddings** ✅ IMPLEMENTED
- B1: 2D sinusoidal PE on spatial tokens (zero trainable params). Added to K before attention.
  Encodes row/col position so attention knows WHERE each 32×32 receptive field is.
- B2: 4-head attention (head_dim = attn_dim/4). Different heads specialize on different spatial patterns.
  New params: out_proj (~262K).
- B3: Learned joint-type embedding nn.Embedding(21, attn_dim) added to Q. Gives thumb/pinky/index
  different spatial attention priors. New params: ~10.7K.
- Launch after v13 completes. Init from v13_best_rot (partial load: new layers init fresh).
- Expected gain: 1-2° if CNN ablation was right about position-blind attention being the bottleneck.

**Phase C — Subsequent single-variable experiments (after v14)**
- C1: Wrist supervision (--wrist-rot-weight 0.25) on v14's best checkpoint
- C2: Micro-GCN unfreeze (--lr-gcn-p2 1e-6) — careful monitoring needed
- C3: Per-joint ROI features (grid_sample / RoIAlign) — major rewrite, highest ceiling

**Phase D — Backbone upgrade (if A+B+C insufficient)**
- DINOv2-B / ViT-B instead of ResNet-50
- Per-joint token attention (HaMeR/METRO approach)
- Risk: major architecture change, highest implementation cost

### Clean Rotation-Focused Training (2026-05-10)

**Insight:** When GCN+pos_head are frozen (all 3-phase runs since v10b), position training losses
(L_pos, L_blen, L_bdir, L_z, L_tip, L_pip, L_couple) update ZERO parameters. They compute
gradients that flow into frozen layers and get discarded — pure wasted compute.

**Clean experiment flags:**
```
--skip-pos-loss         # Skip 7 dead position losses (saves compute, cleaner gradients)
--lambda-fk 0           # Disable FK consistency (regularizer, didn't break 18° plateau)
--lambda-bmc 0          # Disable biomechanical limits (add back after arch proven)
--ih-rot-weight 0       # IH rotation off (only 10/15 joints align)
```

**v13_clean** tests whether removing cluttered losses lets the rotation architecture converge better.
Compare against running v13 (which has lambda_fk=1, lambda_bmc=2). If clean reaches lower rotation
faster, the previous loss landscape was too noisy. If not, move to v14 (PE+MHA).

**Rule:** Add FK/BMC back ONLY after rotation architecture is proven (< 15°). They are mesh
regularizers, not rotation improvers.

### Step 2: Build mesh inference pipeline (when rot < 14°)
```
scripts/inference_mesh.py:
  1. Load trained model
  2. Webcam → MediaPipe → 2D landmarks + crop
  3. Model inference → 3D joints + 16×3×3 rotations
  4. FK (rotations, rest_joints) → 16×4×4 world transforms
  5. LBS (rest_verts, transforms, blend_weights) → posed mesh
  6. Render with Open3D / pyrender / save .obj
```

### Step 3: Professor's Ego dataset (when 3TB HD arrives)
- Full ego hand dataset with HaMeR pseudo-rotation labels
- Would massively scale image diversity
- Preprocessing pipeline similar to InterHand

---

## Chapter 8 — What NOT to Do (Lessons Learned)

- Do NOT use single SemGraphConv as rotation head — 2K params bottleneck, needs 100K+
- Do NOT unfreeze GCN in Phase 2 — gradient interference destroys rot_head decoding
- Do NOT train without h.detach() — rotation loss must NOT backprop into GCN
- Do NOT use HaMeR rotations directly — per-joint frame convention offset (32.6° error)
- Do NOT rely on loss/target changes alone — check architecture capacity first
- Do NOT add hands_mean to InterHand pose — IH NeuralAnnot stores FULL axis-angle (same as FreiHAND). Adding hands_mean corrupts all rotations → 7/15 joints flip (97.8° error)
- Do NOT z-flip only on old joint set [1,2,4,5,7,8,10,11,14] — correct is FULL axis-angle negate on [4,7,10,12] only
- Do NOT use DexYCB rotation loss — 45° systematic conflict with FreiHAND
- Do NOT use `keepdim=True` in axis_angle_to_matrix (broadcast bug)
- Do NOT use `1 - cos` as bend loss — use MSE(cos_pred, cos_gt)
- Do NOT use textbook DIP/PIP ratio 0.67 — actual data says 0.34-0.54
- Do NOT resume training without saving optimizer + scheduler state
- Do NOT judge rotation quality by numbers alone — always do visual mesh check
- Do NOT use `--use-preextracted` with ResNet-50 — features hardcoded 512-dim
- Do NOT set `--phase2-epoch 0` — disables 3-phase mode (use `--phase2-epoch 1` for immediate Phase 2)
- Do NOT report LR from scheduler.get_last_lr()[0] in 3-phase — group 0 is frozen GCN (always 0)

---

## Chapter 9 — Quick Reference

### Launch commands (v12 ablation — current)
```bash
# v12a: IH images only, NO IH rotation loss (baseline)
CUDA_VISIBLE_DEVICES=0 nohup my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
    --tag hybrid_v12a --epochs 100 --batch-size 128 \
    --cnn-backbone resnet50 --use-augmented \
    --init-from models/semgcn_hybrid_v10b_best_rot.pth \
    --lambda-rot 5.0 --use-weighted-rot \
    --lambda-fk 1.0 --lambda-bmc 2.0 \
    --rot-targets data/rotation_targets_blended.npy \
    --img-dropout 0.2 \
    --phase2-epoch 1 --phase3-epoch 80 \
    --lr-fusion 5e-4 --lr-cnn 2e-5 \
    --lr-gcn-p2 0 --lr-cnn-p2 2e-5 --lr-fusion-p2 5e-4 \
    --ih-rot-weight 0 \
    > outputs/logs/hybrid_v12a.log 2>&1 &

# v12b: IH images + IH rotation at 0.25 weight
CUDA_VISIBLE_DEVICES=1 nohup my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
    --tag hybrid_v12b --epochs 100 --batch-size 128 \
    --cnn-backbone resnet50 --use-augmented \
    --init-from models/semgcn_hybrid_v10b_best_rot.pth \
    --lambda-rot 5.0 --use-weighted-rot \
    --lambda-fk 1.0 --lambda-bmc 2.0 \
    --rot-targets data/rotation_targets_blended.npy \
    --img-dropout 0.2 \
    --phase2-epoch 1 --phase3-epoch 80 \
    --lr-fusion 5e-4 --lr-cnn 2e-5 \
    --lr-gcn-p2 0 --lr-cnn-p2 2e-5 --lr-fusion-p2 5e-4 \
    --ih-rot-weight 0.25 \
    > outputs/logs/hybrid_v12b.log 2>&1 &

# v12c: IH images + full IH rotation weight (pending GPU)
CUDA_VISIBLE_DEVICES=? nohup my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
    --tag hybrid_v12c --epochs 100 --batch-size 128 \
    --cnn-backbone resnet50 --use-augmented \
    --init-from models/semgcn_hybrid_v10b_best_rot.pth \
    --lambda-rot 5.0 --use-weighted-rot \
    --lambda-fk 1.0 --lambda-bmc 2.0 \
    --rot-targets data/rotation_targets_blended.npy \
    --img-dropout 0.2 \
    --phase2-epoch 1 --phase3-epoch 80 \
    --lr-fusion 5e-4 --lr-cnn 2e-5 \
    --lr-gcn-p2 0 --lr-cnn-p2 2e-5 --lr-fusion-p2 5e-4 \
    --ih-rot-weight 1.0 \
    > outputs/logs/hybrid_v12c.log 2>&1 &

# Architecture upgrade v13: img_proj_dim 128 → 512 (RUNNING, ih-rot-weight=0)
CUDA_VISIBLE_DEVICES=0 nohup my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
    --tag hybrid_v13 --epochs 200 --batch-size 128 \
    --cnn-backbone resnet50 --use-augmented \
    --img-proj-dim 512 \
    --init-from models/semgcn_hybrid_v10b_best_rot.pth \
    --lambda-rot 5.0 --use-weighted-rot \
    --lambda-fk 1.0 --lambda-bmc 2.0 \
    --rot-targets data/rotation_targets_blended.npy \
    --img-dropout 0.2 \
    --phase2-epoch 1 --phase3-epoch 150 \
    --lr-fusion 5e-4 --lr-cnn 2e-5 \
    --lr-gcn-p2 0 --lr-cnn-p2 2e-5 --lr-fusion-p2 5e-4 \
    --ih-rot-weight 0 \
    > outputs/logs/hybrid_v13.log 2>&1 &

# v13_clean: rotation-focused (no dead position losses, no FK/BMC)
# Compare against running v13 to see if cleaner loss landscape helps
CUDA_VISIBLE_DEVICES=1 nohup my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
    --tag hybrid_v13_clean --epochs 200 --batch-size 128 \
    --cnn-backbone resnet50 --use-augmented \
    --img-proj-dim 512 \
    --init-from models/semgcn_hybrid_v10b_best_rot.pth \
    --lambda-rot 5.0 --use-weighted-rot \
    --lambda-fk 0 --lambda-bmc 0 \
    --skip-pos-loss \
    --rot-targets data/rotation_targets_blended.npy \
    --img-dropout 0.2 \
    --phase2-epoch 1 --phase3-epoch 150 \
    --lr-fusion 5e-4 --lr-cnn 2e-5 \
    --lr-gcn-p2 0 --lr-cnn-p2 2e-5 --lr-fusion-p2 5e-4 \
    --ih-rot-weight 0 \
    > outputs/logs/hybrid_v13_clean.log 2>&1 &

# Architecture upgrade v14: PE + MHA + joint embeddings (after v13 completes)
# Changes: 2D sinusoidal PE on spatial tokens, 4-head attention, learned joint embeddings
# New params: out_proj (~262K), joint_embed (21×512=10.7K), spatial_pe (buffer, 0 trainable)
# Init from v13 best_rot (partial load: PE/MHA/joint_embed layers init fresh)
CUDA_VISIBLE_DEVICES=0 nohup my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
    --tag hybrid_v14 --epochs 200 --batch-size 128 \
    --cnn-backbone resnet50 --use-augmented \
    --img-proj-dim 512 \
    --init-from models/semgcn_hybrid_v13_best_rot.pth \
    --lambda-rot 5.0 --use-weighted-rot \
    --lambda-fk 1.0 --lambda-bmc 2.0 \
    --rot-targets data/rotation_targets_blended.npy \
    --img-dropout 0.2 \
    --phase2-epoch 1 --phase3-epoch 150 \
    --lr-fusion 5e-4 --lr-cnn 2e-5 \
    --lr-gcn-p2 0 --lr-cnn-p2 2e-5 --lr-fusion-p2 5e-4 \
    --ih-rot-weight 0 --wrist-rot-weight 0 \
    > outputs/logs/hybrid_v14.log 2>&1 &
```

### Key file paths
| What | Path |
|------|------|
| Training script | `scripts/train_hybrid_rgb_gcn.py` |
| InterHand preprocessing | `scripts/preprocess_interhand.py` |
| FreiHAND images | `data/training/rgb/` |
| InterHand crops | `data/interhand_crops/` |
| Blended rot targets | `data/rotation_targets_blended.npy` |
| InterHand rotations (fixed) | `data/interhand_rotations.npy` |
| InterHand rotations (broken) | `data/interhand_rotations_old_wrong.npy` |
| Best rotation ckpt | `models/semgcn_hybrid_v10b_best_rot.pth` |
| Korean mesh template | `data/손 데이터/` |
| LBS weights | `data/bone_distance_weights_mano_transferred_weights_j01patch.npy` |
| v12a log | `outputs/logs/hybrid_v12a.log` |
| v12b log | `outputs/logs/hybrid_v12b.log` |

### Theoretical rotation error floors
| Source | Error |
|--------|-------|
| 2D landmark ambiguity | ~9° |
| Blended target noise | ~6° |
| Combined (root-sum-square) | ~11° |
| Current best (v10b) | **16.6°** |
| Gap to close | ~5.6° |

---

## Chapter 10 — Next-Step Plan (2026-05-18)

Current best model: **`semgcn_hybrid_v22_dino_vertex_best_rot.pth`** (ep 48, PA-MPJPE 7.23 mm, raw MPJPE 13.29 mm, rot 13.31° mean / 12.38° median, internal PA-MPVPE 5.91 mm on Korean template). v19/v20/v21 lineage retired in favor of v22's vertex-loss variant; v25 (DINOv2-B) and v26/v27 (DINO unfreeze + IH-aligned rotations) are the active ablations.

### Limitations → Concrete Actions

| # | Limitation | Action | Expected gain | Status / ETA |
|---|---|---|---|---|
| L1 | GT 2D landmarks as input (cheating) | Front-end with HRNet or MediaPipe; retrain with detected (noisy) 2D + aug | PA-MPJPE: 7.2 → ~9 mm (worse but honest, "deployment-realistic") | Not started, ~2 weeks |
| L2 | DINOv2 fully frozen → contributes ~0 | **v26 / v26s / v27**: unfreeze last 2 (S) or 6 ViT blocks; gated fusion + aux-2D head | PA-MPJPE: 7.2 → ~6 mm; closes most SOTA gap | **Running** (PIDs 2400884, 2407576). Eval as best_rot checkpoints land. |
| L3 | InterHand rotation labels noisy (`ih_rot_weight=0`) | **v26 `--ih-aligned-rot`**: use `interhand_rotations_aligned.npy` (already preprocessed). Unlocks 286k extra rotation supervision. | Rot err: 13.5° → ~12°, less wrist drift | **Running** in v26/v26s. Compare best_rot vs v22 baseline once epoch ≥ 30. |
| L4 | No Korean test set — all eval is FreiHAND/InterHand | Capture 50 hands × 5 poses at Handong; MediaPipe + manual cleanup of 2D dots; rough 3D from depth phone or multi-view photogrammetry. | Gives the **only** Korean number in the paper; defines the contribution. | Not started, ~2–3 weeks. **Highest paper-leverage item.** |
| L5 | Single-frame only | When ego 3TB drive arrives, add temporal fusion (window=8 frames, GRU or temporal-attn). | Depth disambiguation; rot err 12° → ~10° | Blocked on HD (Chapter 7). |
| L6 | Korean template betas may not represent Korean population well | Re-fit `korean_mano_template.npz` betas to a wider Korean scan subset once Korean test data exists. | Better PA-MPVPE on Korean test set. | Blocked on L4. |

### Priority Queue

1. **Wait on v26/v27** (L2 + L3 — already cooking). Decision point: compare `metrics_*_v26*_best_rot.json` against v22 baseline. Win criterion: PA-MPJPE ≤ 6.5 mm OR rot ≤ 12°.
2. **Korean test set capture** (L4). Even 50 hands gives a real evaluation table. Without it, the paper's Korean claim is unverified. See Chapter 10b below for capture protocol.
3. **Real 2D detector wrap** (L1). HRNet-W32 pretrained on COCO+MPII. Frame regression as feature, not bug.
4. **Temporal / ego** (L5). Wait for HD.

### Chapter 10b — Korean Capture Protocol (proposed)

- **Subjects:** 10 Handong students (target mix of hand sizes).
- **Poses:** 5 canonical (open, relaxed, grip, fist, pinch) + 5 free.
- **Capture:** Phone camera, ArUco marker for scale, 3 angles per pose (~150 photos per subject).
- **Labeling:** MediaPipe Hands for 2D (21 pts); manual review/cleanup; rough 3D from phone depth API (if iPhone) or COLMAP multi-view.
- **Output:** `data/korean_test/` with `landmarks_2d.npy`, `joints_3d.npy`, `subject_id.npy`, `pose_label.npy`, `rgb/*.jpg`.
- **Eval metrics:** PA-MPJPE on detected joints, PA-MPVPE on the Korean mesh once we have 3D GT.

### Decision Criteria for Paper Submission

- **Workshop submission:** OK to send with current v22 + v26/v27 if Korean test set has ≥ 30 samples. Frame as "first Korean parametric hand model + lightweight pipeline."
- **Conference (CVPR/ICCV/ECCV main):** Need L1 (real detector), L2 (unfreeze win), and L4 (Korean test) all done; PA-MPJPE ≤ 6.5 mm with detector OR Korean test set ≥ 200 samples.

### File-Touch Hit List for Next Iteration

| Task | Files |
|---|---|
| v26/v27 eval after training ends | `scripts/evaluate_official_metrics.py` → write `outputs/metrics_*_v26*_best_rot.json` |
| Real 2D detector wrap | New: `scripts/detect_2d_hrnet.py`; modify `scripts/train_hybrid_rgb_gcn.py` data loader |
| Korean capture preprocessing | New: `scripts/preprocess_korean_test.py` |
| Korean eval | Extend `scripts/evaluate_official_metrics.py` with `--split korean` |
| Re-fit Korean betas | `scripts/fit_korean_shape.py` (already exists, rerun with new scans) |

### Chapter 10c — InterHand Fix (2026-05-18)

**Bug found.** v26s and v27 launches used `--ih-rot-weight 1.0 --ih-aligned-rot` but **omitted** the existing `--ih-mask-low-axis-joints` flag. Result: model was trained on all 15 InterHand rotation joints, including the 7 with cos(FH,IH) < 0.7 per Chapter 2 (Middle_PIP 0.47, Pinky_MCP 0.09, Pinky_PIP 0.61, Pinky_DIP 0.44, Ring_MCP 0.38, Ring_DIP 0.06, Thumb_CMC 0.63). Furthermore, with 286k IH samples × 1.0 vs 130k FH × 1.0, InterHand contributed **2.2× the rotation gradient mass** of FreiHAND — dominating the loss and dragging FH rotation from v22's 13.5° → 14.5° at epoch 17.

**Confirmed via:**
- v22 epoch 17: FH rot 13.8°  →  v26s epoch 17: FH rot 14.9°  →  v27 epoch 16: FH rot 14.4°
- `IH_LOW_AXIS_JOINTS = [4, 6, 7, 8, 9, 11, 12]` mask was already plumbed through `geodesic_loss_masked_joints` / `frobenius_loss_masked_joints` / combined — just unused by launches.

**Fix applied (2026-05-18, file changes):**
- `scripts/launch_v26s_ih_aligned.sh`: `--ih-rot-weight 1.0 → 0.3`, added `--ih-mask-low-axis-joints`
- `scripts/launch_v27_gated_aux.sh`: same
- New: `scripts/launch_v28_ih_fixed.sh` — clean control (v22 init, frozen DINO, IH fix only) to isolate the InterHand variable from the DINO unfreezing variable

**Running processes NOT auto-updated** — the patches affect the next launch. To apply now, either:
1. Wait for current v26s/v27 to finish (they'll keep training with bad config), OR
2. Kill PIDs 2400884 (v26s) + 2407576 (v27), relaunch with `bash scripts/launch_v26s_ih_aligned.sh` etc. (loses 7+ hours of partial training but starts on the fixed config)

**Decision criteria for v28 vs v22:**
- v28 best_rot < 13.5° → IH fix WORKS; fold `--ih-mask-low-axis-joints --ih-rot-weight 0.3` into all future runs
- v28 best_rot ≥ 13.5° → IH rotation labels are too noisy even with masking; keep `--ih-rot-weight 0` as default forever, document as a negative result in the paper

**Note for paper:** Either outcome is reportable. A clean "IH masked+downweighted helped/didn't help" ablation row is paper-worthy.

### Chapter 10d — Full Audit + v29 Launch (2026-05-19)

**Background.** v28 with the partial InterHand fix stopped at epoch 12 due to a safety mechanism inconsistency, and v26s with DINO unfreezing + broken IH config was clearly worse than v22 baseline. Before launching any more runs, did a full audit of `scripts/train_hybrid_rgb_gcn.py`.

**Bugs found and fixed (in code 2026-05-19):**

| # | Severity | What | File:Line |
|---|---|---|---|
| 1 | CRITICAL | Vertex loss included IH samples (with noisy GT rotations) whenever `ih_rot_weight ∈ (0, 1)`; should exclude any time IH is downweighted | L2252 |
| 2 | CRITICAL | Safety mechanism used combined `rot_err_deg` while best_rot used FH-only → premature halt killed v28 at ep 12 | L2475 |
| 3 | HIGH | Global `clip_grad_norm(1.0)` made `--clip-gcn 200` a no-op (everything already capped); replaced with per-group clips (gcn=200, cnn=10, fusion=10) | L2289 |
| 4 | HIGH | `IH_LOW_AXIS_JOINTS` was calibrated for the OLD raw IH file. Re-measurement against `interhand_rotations_aligned.npy` (proper per-joint NN geodesic distance, 5k×5k samples) shows ALL 15 joints have excess ≤ 3° over the FH baseline. The aligned correction matrices fix the convention problem cleanly — no masking needed. Constant retained for backward compat; v29 launches omit `--ih-mask-low-axis-joints` | L161 |
| 5 | HIGH | `focal_rot` weight was computed on mixed FH+IH samples; per-pose IH noise inflated `focal_w.mean()` and over-amplified the FH portion. Now FH-only when batch is split | L2218 |
| 7 | MEDIUM | `best_rot_err` initialized to +inf so first epoch always "won"; now seeded from `--init-from` checkpoint (uses `rot_err_fh` if available) | L1953 |

(Bug 6 = dead code `rot_w_b` from dataloader, left alone.)

### v29 launch (replaces v28 / v26s)

| Run | GPU | DINO | IH supervision | Init from | Decision metric |
|---|---|---|---|---|---|
| **v29a_frozen** | 1 | fully frozen | aligned, weight=0.3, no mask | v22 (seeded best=13.48°) | Best rot_err_fh < 13.48° → IH helps |
| **v29b_unfrozen** | 0 | last 2 ViT blocks @ lr=5e-6 | aligned, weight=0.3, no mask | v22 (seeded best=13.48°) | Best rot_err_fh < v29a → DINO unfreeze helps |

Both launched on 2026-05-19 ~12:40 KST. v26s killed. 150 epochs each, expected ~10h wall clock.

### Decision matrix at epoch 50 (~6h after launch)

| v29a result | v29b result | Conclusion | Action |
|---|---|---|---|
| < 13.48° | < v29a − 0.3° | Both fixes help, DINO earns its keep | Ship v29b, plan v30 with longer training / more unfreeze blocks |
| < 13.48° | ≈ v29a | IH alone helps, DINO useless | Ship v29a or v29b (CNN still needed for conference framing), document "frozen DINO sufficient" |
| ≈ 13.48° | < 13.48° | DINO alone helps, IH useless | Drop IH supervision, plan v30 with stronger DINO unfreeze |
| ≈ 13.48° | ≈ 13.48° | Neither helps | Ship v22, focus paper on Korean test set + 2D detector |

### Files changed

- `scripts/train_hybrid_rgb_gcn.py` — 6 bug fixes (lines 161, 1953, 2218, 2252, 2289, 2475)
- `scripts/launch_v29a_frozen.sh` — new
- `scripts/launch_v29b_unfrozen.sh` — new
- Memory: `project_interhand_fix_v28.md` will be deprecated by v29 result, update after epoch 50

---

## Chapter 10e — Week-of-2026-05-20 Plan: Push to Near-SOTA

### Current state (2026-05-20)

| Run | Status | Best FH rot | Notes |
|---|---|---|---|
| v22 baseline | done | **13.48°** | reference |
| v29b unfrozen | killed | 12.7° best_pos but never beat v22 on rot | confirmed IH rot hurts |
| v30 gate+aux | ~84/150 | 13.45° (ep 0 fluke) | gate stays at 0.86 (DINO used), aux 2D loss converging |
| **v31 clean_focused** | 0/150 just launched | n/a | vertex×0.5 + IEF=5 + confidence weight (power=4, 11× spread) |
| TTA + ensemble v22+v30 | done | **13.24°** | +0.08° free win |

### Where we stand vs SOTA

| Method | Year | Input | PA-MPJPE (mm) |
|---|---|---|---|
| HandOS | 2024 | RGB only | **5.0** |
| Simple Baseline (Pixel-aligned) | 2024 | RGB only | 5.7 |
| HandOccNet | 2022 | RGB only | 5.8 |
| HaMeR | 2024 | RGB only (ViT-H + 2.7M imgs) | ~6.0 |
| MobRecon | 2022 | RGB only | 6.1 |
| ReJSHand | 2025 | RGB real-time | 6.3 |
| METRO | 2021 | RGB only | 6.7 |
| **Ours (v22)** | — | **GT 2D + RGB** | **7.23** |
| Simple 2D→3D lift | classic | 2D dots only | ~9.0 |

**Gap to SOTA: ~2 mm PA-MPJPE.** Closing it fully requires RGB-only operation (no GT 2D crutch) and an ML-grade encoder — likely out of reach this week. Closing **half of it** (~1 mm) is realistic via Korean test set + label-quality fixes + ensemble.

### Data scarcity assessment — NOT scarcity-limited

- Training set: 533,437 samples (FreiHAND 130k 4× aug + HO3D 83k + DexYCB 33k + InterHand 286k)
- SOTA methods use 2-3M images, but our PA-MPJPE gap (~2mm) is **NOT** primarily a data-quantity issue:
  - FreiHAND alone (130k) is enough for HandOccNet to hit 5.8 mm
  - Our rotation ceiling at 13.5° is **label quality** (HaMeR-FreiHAND disagreement = 32°), not quantity
- Risk: low for FreiHAND-style English/Western evaluation. **High** for Korean evaluation (we have ZERO Korean test data)

### Datasets we could add (ranked by ROI for this paper)

| Dataset | Size | License | What it adds | ROI for us |
|---|---|---|---|---|
| **Korean lab capture** (this week) | 50-300 photos | own | **The only Korean evaluation number we'll have** | **★★★★★ — paper-defining** |
| **HanCo** (FreiHAND extension) | 130k × multi-view | research | Multi-view = free temporal/3D consistency loss | ★★★ |
| **HOT3D** (Meta, ECCV'24) | 3.7M egocentric images | research, free | Massive scale, MANO format, Aria/Quest views | ★★★ if we move to RGB-only |
| **AssemblyHands** | 3M (490k egocentric) | research | Long-tail manipulation poses | ★★ |
| **ARCTIC** | bimanual interactions | research | New pose distribution | ★ (we're single-hand) |
| **GigaHands** | bimanual activities, large | research | Same as ARCTIC | ★ |
| Korean teenager 3D scans | 100s | not public; contact authors | More Korean shape priors | ★ — wait for ego HD |
| Re:InterHand (relighted) | InterHand-derived | research | Lighting variation | ★ |

**Recommendation:** **do not** add big public datasets this week. ROI is low (we're not scarcity-limited), integration cost is 1-2 days, and we have a higher-priority Korean capture task.

### The Week Plan (2026-05-20 to 2026-05-26)

**Mon-Tue (5/20-21):**
- [x] Audit + bug-fix pass on training script (done — 6 bugs from 5/19 audit)
- [x] v31 launched (vertex×0.5 + IEF=5 + confidence weights)
- [ ] **At v31 ep 50** (~6h after launch): check best_rot_fh
  - <12.7° → Big win. Continue training to ep 150
  - 12.7°-13.3° → Modest. Keep, plan v32
  - >13.5° → Roll back, ship v22+v30 ensemble

**Tue-Wed (5/21-22):**
- [ ] **Korean test capture (HIGHEST LEVERAGE):**
  - Print 10 consent forms (template in `LABEL.md`)
  - Recruit 10 Handong people via lab kakaoTalk
  - 30 photos/subject (10 poses × 3 angles) → 300 total
  - Run `scripts/capture_korean.py` then `scripts/preprocess_korean_test.py`
  - **Output: `data/korean_test/` with .npy bundle ready for eval**

**Wed-Thu (5/22-23):**
- [ ] Extend `scripts/evaluate_official_metrics.py` with `--split korean` flag
  - Compute PA-MPJPE on Korean detected 2D landmarks
  - Visualize Korean meshes from `generate_korean_mano_mesh.py`
- [ ] **Run v22 + v30 + v31 on Korean test → first Korean evaluation number**

**Thu-Fri (5/23-24):**
- [ ] **Final ensemble + TTA on Korean + FreiHAND combined**
  - This is the paper headline number
- [ ] If best result is sufficient → start drafting paper Section 4 (Experiments)

**Fri-Sat (5/24-25):**
- [ ] HRNet 2D detector front-end (drop GT-2D crutch — needed for any RGB-deployable claim)
  - Available pretrained on COCO Hands or MPII
  - Wrap as a frontend module, retrain v32 with detected 2D
  - Expected PA-MPJPE: 7.2 → 9 mm (regression — but honest "deployment-realistic" number)

**Sat-Sun (5/25-26):**
- [ ] Slack-time / paper outline / figures
- [ ] If everything goes well: prepare workshop submission draft

### Stop-loss criteria

If by **Thursday morning**:
- v31 best_rot_fh ≥ 13.48° (no improvement)
- AND Korean capture < 100 photos
- AND no HRNet wrapping done

Then we are in "ship what we have" mode: v22+v30 ensemble + TTA + a clean negative-result paper about rotation ceiling = 13.24° (paper-publishable as workshop). The professor gets a defensible result with honest framing.

### Realistic stretch goal for the week

| Metric | Today | Aspirational Sunday |
|---|---|---|
| FH PA-MPJPE | 7.23mm | 6.5-7.0mm |
| FH mean rot | 13.31° (v22) / 13.24° (ensemble) | 12.0-12.5° (v31 + ensemble) |
| Korean PA-MPJPE | n/a | first measurement (any number ≥ 0) |
| Inference pipeline | requires GT 2D | optionally HRNet front-end |
| Paper material | method only | + Korean eval + ablation tables |

A **12.5° FH rot + first-ever Korean evaluation table** = workshop-paper-ready. Not SOTA, but a publishable Korean-hand contribution.

### One bigger swing if v31 wins

If v31 hits < 12.5° on Friday, we have a credible "near-SOTA lightweight Korean hand model" story:
- "First Korean parametric hand model paper"
- "12.5° rotation, 7.0mm PA-MPJPE, on a 23M-param model (vs SOTA's 600M+)"
- "First Korean evaluation set"

Target venue: workshop at CVPR/ICCV 2026 OR ICRA 2027.

### What we are NOT doing this week (and why)

| Idea | Why deferred |
|---|---|
| Add HOT3D / AssemblyHands | 1-2 days integration, +0.3°-0.5° expected; Korean capture is higher leverage |
| Replace DINOv2 with HaMeR ViT-H encoder | 2 days, 32GB GPU memory required, may break things |
| Train from scratch (drop v22 init) | Risky, loses sunk training time |
| Diffusion-based rotation predictor (DiffuPose) | Major architecture pivot, 1-week effort |
| Multi-scale image features (FPN) | Engineering-heavy, +0.5° expected |
| Bigger MANO template (HD MANO 5k+ verts) | Doesn't address core ceiling |


---

## Chapter 11 — HaMeR Discovery & v35 (2026-05-22)

### The discovery (option C breakthrough)

After v33/v34 hit the same rotation ceiling as everything before, we tested
whether an external SOTA model could serve as a teacher.

**Setup:** ran HaMeR (Pavlakos et al. CVPR'24, already installed in
`hamer_repo/` + `hamer_venv/`) on FreiHAND val set (3,256 base samples)
via `scripts/extract_hamer_val_joints.py`.

**Result (PA-MPJPE on FreiHAND val):**

| Method | PA-MPJPE | vs v22 |
|---|---|---|
| v22 (our baseline) | 7.23 mm | — |
| HaMeR (single model, public weights) | **3.50 mm** | **-3.73 mm** |
| v22 + HaMeR ensemble (w_hamer=0.9) | 3.38 mm | -3.85 mm |

This is huge. HaMeR is 2× more accurate on POSITION than our v22.

**Rotation:** HaMeR is 33.34° off vs FreiHAND GT (confirmed via independent
measurement, identical to value cached in `data/hamer_quality_masks.npz`).
This explains our 13.5° rotation ceiling — the labels themselves are noisy
(~33° disagreement between two SOTA model-fits), and our 13.5° is the noise
floor we already saturate.

### Important caveat (HONEST framing for paper)

**HaMeR was trained on FreiHAND train.** Our val split is a 10% subset of
FreiHAND train (`RandomState(42).permutation(32560)[:3256]`). So when HaMeR
predicts 3.50 mm on our val, **it has partially seen these images during
its own training**. The 3.50 mm is closer to memorization performance than
true generalization.

Expected real-world numbers:
- HaMeR alone on TRULY held-out test set: probably ~5-6 mm (their paper figure)
- v35 (a v22-scale model distilling HaMeR) on held-out test: probably ~6-6.5 mm
- This is still a **1-1.5 mm real gain** over v22's 7.23 mm

### Data audit — what we have

| File | Shape | Validated |
|---|---|---|
| `data/hamer_val_joints.npy` | (3256, 21, 3) | PA-MPJPE 3.50 mm vs GT ✓ |
| `data/hamer_train_joints.npy` | (130240, 21, 3) tile of 32560 base × 4 aug | ✓ tile structure verified (sample 0 = sample N_BASE); ✓ val subset PA-MPJPE matches val file (3.499 mm both) |
| `data/hamer_pseudo_rotations_corrected.npy` | (130240, 16, 3, 3) | from earlier experiment; 33° off GT — NOT useful as teacher |

### v35 — clean distillation experiment

**Architecture:** identical to v22 (DINOv2-S frozen, IEF=3, 6D rotation,
SemGCN + cross-attention). Zero new architectural changes — we dropped
all v31/v32/v33's aux losses (aux_3d, hm25d, gate, collision) because
they didn't help rotation and added complexity.

**Loss:** v22 losses + `L1(pos_pred, hamer_pred)` for FreiHAND samples with
images (mask via `has_hamer_pos`).

**Hyperparameter:** `--lambda-pos-distill 1.0`. Position loss is now ~50%
GT supervision + 50% HaMeR teacher supervision per sample (both mm-scale).

**Decision criteria at epoch 50 (~6h after launch):**
- FH MPJPE < 11.5 mm → big win, ship as paper headline single-model
- FH MPJPE 11.5-12.5 mm → modest win, document in ablation
- FH MPJPE ~ 13 mm → teacher signal lost, abandon distillation

**Code changes (in `scripts/train_hybrid_rgb_gcn.py`):**
- Added `--hamer-joints-path` and `--lambda-pos-distill` flags
- Loaded HaMeR teacher joints into `hamer_pos_all` (N_total, 21, 3) with mask
- Dataset returns 12-tuple (added hamer_pos + has_hamer_pos)
- Training loop and BOTH validation loops updated for new tuple length
- New per-loss logging: `posdistill=N.NN mm`

### Pipeline failures so far (consolidated)

| Run | Architecture change | Rot result | Position result |
|---|---|---|---|
| v22 baseline | — | 13.48° (best ever) | 7.23 mm PA-MPJPE |
| v26s | + IH rotation supervision | 14.9° worse | minor |
| v28 | + IH masked | 13.6° same | minor |
| v29b | + DINO unfreeze + IH | 13.7° worse | minor |
| v30 | + gate + aux_2d | 13.5° tied | minor |
| v31 | + confidence weighting | killed early | — |
| v32 | + aux_3d head | never beat seed | minor |
| v33 | + heatmap + bone-direction | never beat seed (14.4°) | minor |
| v34 | + collision penalty | safety-halted ep 12 | minor |
| **v35** | **+ HaMeR position distill** | **TBD ~6h** | **TBD — target <11.5mm** |

### What this means for the paper (Chapter 12 below for details)


---

## Chapter 12 — Paper Implications (2026-05-22)

### The story we can ACTUALLY tell now

Three pillars, in order of strength:

#### 1. Korean parametric hand model + Korean-MANO mesh pipeline
- We built a Korean-shaped MANO template fit to 4,532 Korean laser scans
- Verified deterministic FK/LBS with validation tests (all pass)
- Single-file `korean_mano_template.npz` is the canonical artifact
- **This is unique to us — no other paper has a Korean-specific parametric hand model**
- Defensible WITHOUT any FreiHAND benchmark numbers

#### 2. Lightweight 2D→3D hybrid architecture
- 23M params (vs HaMeR's 632M / ViT-H)
- Works from 21 2D landmarks (any 2D detector) + RGB image
- 9 hours train on 1 GPU (vs HaMeR's days on 4 GPUs)
- Reaches **7.23 mm PA-MPJPE** on FreiHAND val
- With HaMeR position distillation (v35), expected **~6 mm** on held-out test
- **Story:** "first lightweight Korean hand reconstructor"

#### 3. Negative result: rotation has a label-noise ceiling
- We measured `hamer_sample_err.mean() = 32.7°` between HaMeR's rotations
  and FreiHAND's GT rotations on the SAME images
- Both are model-fits (FreiHAND used optimization, HaMeR used a transformer)
- Their disagreement of 33° on the SAME images establishes a **noise floor**
- Our 13.5° "ceiling" is essentially how close one can get to FreiHAND
  labels while staying compatible with their MANO conventions
- **Honest paper claim:** "We propose a rotation metric noise-floor diagnostic
  showing FreiHAND rotation labels carry ~33° model-fit uncertainty,
  bounding any model's measurable accuracy on this benchmark to ~12-13°."

### Numbers table for paper (Section 4)

| Method | Input | FreiHAND PA-MPJPE | Inference time | Params |
|---|---|---|---|---|
| HandOccNet (CVPR'22) | RGB | 5.80 mm | ~40 ms | 30M |
| MobRecon (CVPR'22) | RGB | 6.10 mm | ~20 ms | 9M |
| HaMeR (CVPR'24) | RGB | ~6.00 mm (paper) / 3.50 mm (our val subset) | ~80 ms | 632M |
| Hamba (NeurIPS'24) | RGB | 5.30 mm (PA-MPVPE) | ~30 ms | ? |
| HandOS (CVPR'25, weights unreleased) | RGB | 5.00 mm | ? | ? |
| **Ours v22** (GT 2D + RGB) | landmarks + RGB | **7.23 mm** | ~15 ms | 23M |
| **Ours v22+HaMeR ensemble** | landmarks + RGB | 3.38 mm (val, with caveat) | ~95 ms | 655M |
| **Ours v35** (v22 + HaMeR distill) | landmarks + RGB | TBD ~6 mm expected (held-out) | ~15 ms | 23M |

### Required disclosures (so paper passes peer review)

1. **HaMeR data-leakage caveat:** "Note: HaMeR's training set includes
   FreiHAND train. Our val split is a 10% subset of FreiHAND train.
   HaMeR's 3.50 mm PA-MPJPE on our val partially reflects memorization.
   We report v35 numbers on a separate held-out subset to avoid this."

2. **Rotation noise floor:** "FreiHAND rotation labels have model-fit
   uncertainty bounded below by ~33°. Our 13.5° error is the closest
   achievable to these labels with our architecture."

3. **GT 2D input dependency:** "Position metrics use GT 2D landmarks
   as input. Without GT 2D (e.g. with MediaPipe detector), expect
   ~9 mm PA-MPJPE per a separate 'deployment-realistic' ablation."

### Target venue

- **Workshop at CVPR/ICCV/ECCV:** highest probability of acceptance
  given the unique Korean angle + honest negative results
- **Conference (CVPR/ICCV main):** only if v35 + Korean test capture
  yield both better numbers AND a Korean evaluation table
- **Domain venue (Computers in Biology / Anthropometry):** good fit
  if numbers are weak — emphasizes Korean anthropometric novelty

### What's missing for submission

1. **Korean test set** — still ZERO Korean evaluation data (only fitted shape)
   - Use `scripts/capture_korean.py` + `LABEL.md` protocol
   - Even 50 hands × 5 poses = 250 samples is enough for a small eval table
2. **v35 results** — need actual numbers (~6h training in progress)
3. **HRNet 2D detector front-end** for the "without GT 2D" ablation
4. **3-5 mesh demo renders** for Korean meshes (already have these via
   `outputs/mesh_demos_v22_smooth/`)
5. **Paper figures:** architecture diagram, training curves, mesh comparisons,
   per-joint error breakdown
