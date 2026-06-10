# v32 Design — Auxiliary 3D Position Head from Image Features

**Status:** code complete + launched on GPU 1 (PID 2885291, 2026-05-20 ~18:30 KST)
**Init:** v22 checkpoint (rot=13.48°, MPJPE=19.15mm)
**Decision point:** epoch 50, ~6h after launch

This document exists so another reviewer (or future Claude session) can audit
the v32 design before we commit ~10h of GPU time. If you find a bug or design
flaw, **kill the run** (`kill <PID>`) before it wastes the slot.

---

## 1. Project context (skip if you know it)

We're building a 3D hand reconstruction model called **HybridRGBGCN**. Inputs:
21 MediaPipe-style 2D landmarks + a 224×224 RGB image. Outputs: 21 3D joint
positions (mm) + 16 MANO rotation matrices.

**Current best baseline (v22):**
- PA-MPJPE = 7.23 mm on FreiHAND val
- Mean joint rotation error = 13.48° (FreiHAND only)
- Architecture: SemGCN backbone + DINOv2-S frozen + cross-attention rot head
- 6D rotation representation + IEF (3 iters) + residual from MANO mean pose

**The ceiling we keep hitting:** 5 separate runs (v22, v26s, v28, v29b, v30, v31)
all stuck around 13.5° rotation. We've ruled out:
- ✗ Rotation representation (already 6D + Gram-Schmidt)
- ✗ InterHand rotation supervision (always hurt — distribution mismatch)
- ✗ DINO unfreezing (last 2 blocks at lr=5e-6 didn't help)
- ✗ Gate fusion + aux 2D loss (v30 — gate stays at 0.86, DINO is used, no rot gain)
- ✗ Confidence weighting on rotation samples (v31 — still in early epochs)
- ✗ Test-time augmentation (model is too stable — averaging doesn't help)
- ✓ Ensemble v22+v30 → 13.24° (best free gain so far, +0.08°)

---

## 2. The hypothesis (why v32 might work)

**User's intuition (verbatim):** "we have to also train our rgb to learn finger
position too"

Looking at the current architecture:

```
2D landmarks → SemGCN → features ─┬─► pos_head ──► 3D positions
                                  │
                                  ↓        ┌── DINO image features
                              cross-attn ◄─┘
                                  │
                                  └─► rot_head ──► 16 rotations
```

**Key observation:** image features only inform rotation. Position prediction is
GCN-only. So whatever depth, shading, foreshortening signal is in the image
NEVER reaches the position branch. Worse — DINO is frozen, so it has no
incentive to learn position-relevant features.

**Hypothesis:** if we force DINO to predict 3D positions as an auxiliary task,
its features will encode depth and foreshortening cues. Those richer features
then propagate through the existing cross-attention into the rotation head.
The rotation head may use those cues to break the 13.5° ceiling.

This is **not the only plausible explanation**. The ceiling could be:
- Label noise in pose_params.npy (FreiHAND labels are model-fitted, not human GT;
  HaMeR disagrees by 32° on average — see PLANNER Chapter 10c)
- Genuine model-capacity limit
- Validation noise floor at this scale

But the user's intuition addresses a real architectural gap, and the cost is low.
Worth one experiment.

---

## 3. The design

### What's new in v32 vs v31

| Component | v31 | v32 |
|---|---|---|
| Aux 2D head (predicts 2D from image) | ✓ | ✓ unchanged |
| Gate fusion | ✓ | ✓ unchanged |
| IEF iters | 5 | 5 unchanged |
| Vertex loss weight | 0.5 | 0.5 unchanged |
| Confidence weighting on rot samples | power=4 | power=4 unchanged |
| **Aux 3D head (predicts 3D from image)** | ✗ | **✓ NEW** |
| **Aux 3D loss weight** | — | **0.3** |

**Only one thing changes.** Clean ablation: v32 vs v31 isolates aux_3d.

### The aux_3d head

A single linear layer:
```python
self.aux_3d_proj = nn.Linear(attn_dim, 3)   # 128 → 3
```

**Input:** `img_per_joint` (B, 21, 128) — the per-joint image features from
cross-attention, **BEFORE** gating (so the head sees raw image signal regardless
of whether the gate decides to mute it for rotation).

**Output:** `aux_3d` (B, 21, 3) — predicted 3D joint positions, treated as
wrist-relative mm.

**Loss:** plain L1 against ground-truth 3D joints (`j3d_b`, already wrist-centered
in mm), applied only to samples that have images (`has_img_b`):

```python
if args.lambda_aux_3d > 0 and aux_3d_pred is not None and has_img_b.any():
    img_mask = has_img_b.bool()
    gt_3d = j3d_b.view(-1, 21, 3)            # wrist-relative mm
    aux_3d_loss = F.l1_loss(aux_3d_pred[img_mask], gt_3d[img_mask])
    loss = loss + args.lambda_aux_3d * aux_3d_loss
```

**Weight:** `lambda_aux_3d = 0.3`. Smaller than `lambda_aux_2d = 0.5` because
3D regression is harder and has bigger numerical scale (mm vs normalized 2D).

### What's untouched

- `pos_head` — still GCN-only. **No risk of regressing the current 12.7mm FH MPJPE.**
- `rot_head` — still takes (GCN features + gated cross-attn features). **No risk of
  regressing rotation either.**
- All other losses (position, bone-length, bone-direction, FK, BMC, vertex,
  rotation, aux_2d) — unchanged.

### Output tuple format

Before v32, model returns either:
- `(pos, rot)` — no aux heads
- `(pos, rot, aux_2d)` — aux_2d head active

After v32:
- `(pos, rot, aux_2d_or_none, aux_3d_or_none)` — when either head is active

Training loop unpacks based on `len(model_out)`:
- 4-tuple → unpack all four
- 3-tuple → legacy aux_2d-only path
- 2-tuple → no aux heads

Validation only reads `model_out[0]` and `model_out[1]`, so works for any length.

---

## 4. Implementation map (which files, which lines)

All changes in `scripts/train_hybrid_rgb_gcn.py`:

| Change | Line | What |
|---|---|---|
| `FusionRotHead.__init__` adds `aux_3d_head` param + builds `self.aux_3d_proj` | ~672, ~766 | Conditional `nn.Linear(attn_dim, 3)` |
| `FusionRotHead.forward` computes aux_3d before gating | ~826 | `aux_3d = self.aux_3d_proj(img_per_joint)` |
| `FusionRotHead.forward` returns 3-tuple `(rot, aux_2d, aux_3d)` | ~875 | Tuple includes None for inactive heads |
| `HybridRGBGCN.__init__` adds `aux_3d_head` param + passes to FusionRotHead | ~894, ~932 | Forwarded down |
| `HybridRGBGCN.forward` returns 4-tuple `(pos, rot, aux_2d, aux_3d)` | ~1010 | When rot_out is 3-tuple |
| argparse `--lambda-aux-3d` flag | ~1351 | Default 0.0 |
| Auto-enable head when flag > 0 | ~1880 | `aux_3d_head=args.lambda_aux_3d > 0` |
| Training loop unpacks 4-tuple | ~2248 | Handles 2/3/4-tuple based on len |
| aux_3d loss computation | ~2425 | L1 against `j3d_b`, masked by `has_img_b` |
| Per-loss component logging | ~2473 | Adds `aux3d` to `_lc` dict |

---

## 5. Risk analysis

### What could go wrong

| Risk | Severity | Mitigation |
|---|---|---|
| aux_3d loss is too large (mm scale ~100s, dominates total loss) | HIGH | Set λ=0.3 (smaller than aux_2d's 0.5). Watch first epoch — if `aux3d` term in `_lc` dict is much bigger than other losses, we have a problem. |
| aux_3d gradients overwhelm DINO and destabilize cross-attn | MEDIUM | DINO is FROZEN (lr_cnn=0 throughout). Gradients only update aux_3d_proj (5K params) and cross-attn projections via backprop. Safety mechanism will halt if rot regresses by >2°. |
| Predicting 3D from frozen ImageNet features is just too hard | MEDIUM | aux_3d_loss will stay high, no rot gain. Worst case: wasted GPU time, no regression — kill at ep 50. |
| Init: v32 model has 6 fresh tensors (gate_proj, aux_2d_proj×2, aux_3d_proj×2). They'll be random at start. | LOW | Confirmed via dry-run: v22 ckpt loads 238/238 cleanly; the 6 fresh tensors get random init. |
| 4-tuple breaks downstream consumers (visualize_presentation.py, etc.) | LOW | Validation paths take `model_out[0]` and `[1]` only. Inference scripts use `load_model_from_checkpoint` which auto-detects from state dict keys. Confirmed test in audit. |
| Confidence weighting + aux_3d interact badly (both reweight) | LOW | They target different losses (rotation loss vs auxiliary 3D loss). No coupling. |

### What CANNOT go wrong (by design)

- **Main pos_head output unchanged** → FH MPJPE can't regress from this change alone
- **Main rot_head output not directly modified** → rotation has no architectural change
- **All v31 settings preserved** → if v32 is worse than v31, the aux_3d head is the cause

---

## 6. Decision criteria

| v32 best rot_fh at ep 50 | Verdict | Action |
|---|---|---|
| < 12.7° | **Big win** — aux_3d is the lever | Keep training, plan v33 with B (feed aux_3d into rot_head) |
| 12.7° – 13.3° | Modest win | Include in paper ablation, plan v33 cautiously |
| 13.3° – 13.5° | Marginal — within noise | Compare v32 vs v31; if similar, aux_3d isn't carrying weight |
| > 13.5° | No improvement | Aux_3d hypothesis disproven, ship v22+v30 ensemble |

**Compare to v31 specifically:** v32 differs from v31 only in `--lambda-aux-3d 0.3`.
Whatever number v31 lands on, v32 should beat it by the marginal contribution of
the aux_3d signal. If v32 ≈ v31, the auxiliary task adds no useful gradient.

---

## 7. Reasoning for specific design choices

### Why "auxiliary only" instead of feeding aux_3d into rot_head?

**Three reasons:**

1. **Safety.** Component A (aux head + loss only) doesn't touch any existing
   prediction pathway. If it fails, we lose nothing. Component B (feed aux_3d
   into rot_head) changes rot_head's input dim, which means v22 init can't
   transfer the rot_head weights cleanly — we'd have to retrain rot_head from
   scratch or fudge with a wider initial layer. That's risky.

2. **Isolation.** A clean ablation: v32 = v31 + aux_3d. If v32 wins by 0.3°,
   we know aux_3d itself is the cause. If we also changed rot_head input, we
   couldn't tell whether the win came from aux_3d learning or from rot_head
   getting an extra input.

3. **Progression.** If A works, B and C (image-position residual) become more
   informed next experiments. We learn one variable at a time.

### Why L1 loss instead of L2 / smooth L1?

L1 is what aux_2d uses (same place in pipeline, same intent). Consistency.
L1 is also more robust to outlier joints. We don't want a single bad finger
prediction to dominate the loss.

### Why λ=0.3 specifically?

Calibrated against aux_2d:
- aux_2d_loss settled around 0.1 in v30 (normalized 2D, so values are ~1)
- 3D positions are in mm with magnitude ~30-100mm per joint
- At λ=0.5 (same as aux_2d), aux_3d would contribute ~30-50 to total loss,
  swamping everything else (typical total loss is 500-700)
- At λ=0.3, expected contribution is ~10-15 — meaningful but not dominant
- Will watch first 2 epochs and adjust if it's too big or too small

### Why use pre-gate img_per_joint (not post-gate)?

The aux_3d head should see the raw image-derived features regardless of gate
state. The gate is for rotation — it decides per-joint whether image features
help rotation. But image features should always be usable for 3D prediction
(that's the whole point of the auxiliary task). So aux_3d reads from the
pre-gated cross-attn output.

### Why mm scale for aux_3d output, not normalized?

`j3d_b` is already in mm (wrist-centered). The position head outputs in mm too.
Matching units makes the loss interpretable: 1 unit of aux_3d_loss = 1mm error.
Easy to monitor: aux_3d_loss starting ~50 → settling ~15 = good signal.

### Why didn't I just add aux_3d to v22 directly (skip v30 and v31)?

We already paid the cost of training v30 and v31. Building on the v31 recipe
captures all the bug fixes from the 2026-05-19 audit. If we built on v22, we'd
lose the safety/clip/seed fixes and could re-introduce known bugs.

---

## 8. Alternatives considered and rejected

| Alternative | Why rejected |
|---|---|
| **Feed aux_3d into rot_head (Component B)** | Higher upside but changes rot_head input dim → v22 init partially incompatible → can't isolate the aux_3d effect from architecture change |
| **Pos residual: pos_final = pos_head + α·image_residual (Component C)** | Risks regressing the 12.7mm FH MPJPE we already have. Too aggressive for v32. Save for v33 if v32 wins. |
| **Replace DINOv2 with HaMeR encoder** | Requires 32GB GPU memory (ViT-H), 2 days to integrate, much bigger architecture pivot |
| **Use real human MoCap labels instead of FreiHAND-fit labels** | We don't have any. The Korean capture (this week) will partly address this. |
| **Predict per-joint depth (1D) instead of full 3D (xyz)** | Strictly less information. If aux head can predict z, it can predict xyz. |
| **Larger aux_3d head (MLP instead of linear)** | More params, longer training, marginal gain. Linear is the standard for aux heads. |
| **Make aux_3d loss adaptive (decay over training)** | Adds another hyperparameter. Try constant first; if too dominant later, decay. |
| **Use BOTH aux_2d and aux_3d on different feature scales** | Combinatorial complexity. One change at a time. |

---

## 9. Audit checklist for the reviewer

Please verify each of these. Reply if any fails.

### Code correctness
- [ ] `FusionRotHead.__init__` accepts `aux_3d_head=False` kwarg
- [ ] `self.aux_3d_proj = nn.Linear(attn_dim, 3)` only created when flag is True
- [ ] `aux_3d` is computed from `img_per_joint` BEFORE gating
- [ ] Forward returns `(cur_rot, aux_2d, aux_3d)` (3-tuple) when EITHER head is active
- [ ] `HybridRGBGCN.forward` handles 4-tuple: `(pos, rot, aux_2d, aux_3d)`
- [ ] Training loop unpacks 4-tuple when `len(model_out) == 4`
- [ ] `aux_3d_loss = F.l1_loss(aux_3d_pred[img_mask], gt_3d[img_mask])` — masked to image samples only
- [ ] `aux_3d_loss` is added to total `loss` with `args.lambda_aux_3d` multiplier
- [ ] `argparse` defines `--lambda-aux-3d` with default `0.0` (so disabled by default — no risk to other runs)

### Backward compat
- [ ] Old launches without `--lambda-aux-3d` flag still work (default 0 → head not built → returns 2-tuple/3-tuple as before)
- [ ] Inference scripts (`evaluate_official_metrics.py`, `inference_tta_ensemble.py`) load v32 ckpts via auto-detect — they look for `rot_head.aux_3d_proj` key in state dict
- [ ] v22 init loads cleanly into v32 (238/238 tensors, 6 fresh — confirmed in audit)

### Hyperparameters
- [ ] λ=0.3 is in same order of magnitude as other lambdas (lambda_rot=5, lambda_vertex=0.5, lambda_aux_2d=0.5, lambda_fk=1, lambda_bmc=2)
- [ ] Confidence weighting from v31 is preserved (`--rot-confidence-weights data/hamer_quality_masks.npz --rot-confidence-power 4.0`)
- [ ] Vertex loss weight 0.5 preserved
- [ ] IEF iters 5 preserved
- [ ] DINO frozen throughout (`lr_cnn=0` AND `lr_cnn_p2=0`)

### Safety
- [ ] Safety mechanism for rot regression > 2° still active (`--safety-rot-margin 2.0`)
- [ ] Best rot selection uses FH-only when `ih_rot_weight < 1.0` (v31 fix carried through)
- [ ] best_rot_err seeded from init ckpt = 13.48° (must IMPROVE, not match)
- [ ] Per-group gradient clipping (gcn=200, cnn=10, fusion=10) preserved

### Validation
- [ ] Validation paths still work (only read `[0]` and `[1]` from model output)
- [ ] No checkpoint format changes — saved ckpt dict has same keys as v31

---

## 10. What to do if you find a bug

If audit reveals a real issue:

```bash
# Kill v32 now
kill <PID>   # PID was 2885291 at launch; check with: ps aux | grep v32_aux3d
```

Then describe the bug in this doc (append section 11) and ping a human session
to fix and relaunch. **Do NOT silently modify and relaunch** — the human needs
to know what was wrong, since same-day failures suggest pattern issues.

---

## 11. Reviewer findings (append here)

[empty — pending audit]
