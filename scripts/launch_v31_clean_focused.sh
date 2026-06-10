#!/bin/bash
# v31 — v30 recipe + 3 surgical changes to attack the 13.5° rotation ceiling
#
# After all-bug audit, ensemble experiments, and TTA failure, the remaining
# attack surface is supervision quality + loss strength. Three changes vs v30:
#
#   1. Vertex loss weight 0.05 → 0.5  (10× stronger mesh-vertex supervision)
#      Reasoning: v30's vertex loss (0.05) was a tiny regularizer. Korean MANO
#      template gives a clean ground-truth mesh; using it more aggressively
#      pulls model toward correct mesh deformation independent of rotation
#      label noise.
#
#   2. IEF iterations 3 → 5  (more refinement at training time)
#      Reasoning: the rot_head is a shared MLP applied K times. More iters =
#      finer corrections learned. Same parameters; just deeper computation.
#      Cost: ~30% more compute per forward pass.
#
#   3. Per-sample confidence weighting on rotation loss (--rot-confidence-weights)
#      Reasoning: FreiHAND labels are model-fitted (not human MoCap). HaMeR is
#      another model on the same images. Their disagreement (hamer_sample_err)
#      is a proxy for label noise — samples where both agree are likely correct.
#      We weight rotation loss by 1/err^4 (clamped, mean-normalized), giving a
#      ~11x spread between most-confident and least-confident samples.
#
# Implementation notes (2026-05-20):
#   - All 6 rotation loss functions now support reduction='none' (per-sample).
#   - rot_weight_all infrastructure (previously dead code from Bug 6 audit) is
#     repurposed to carry per-sample weights through the dataloader.
#   - When confidence weighting is on, rot loss = (per_sample_loss * weights).sum()
#                                                 / weights.sum() instead of .mean().
#
# Decision criteria at epoch 50:
#   v31 best rot_fh < 12.7° → Big win. Confidence weighting is the lever.
#   v31 best rot_fh < 13.3° → Modest win, includes in paper ablation.
#   v31 best rot_fh ≥ 13.5° → No improvement; HaMeR-err signal too weak to help.

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
TAG="hybrid_v31_clean_focused"
GPU="${1:-0}"

echo "=== Launching v31 (audit-fixed v30 + vertex loss 0.5 + IEF=5 + confidence weighting) on GPU $GPU ==="
echo "  Init: $CHECKPOINT (must IMPROVE on rot=13.48°)"

CUDA_VISIBLE_DEVICES=$GPU nohup my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
    --tag $TAG \
    --init-from $CHECKPOINT \
    --cnn-backbone dinov2_s \
    --dino-unfreeze-blocks 0 \
    --img-proj-dim 128 \
    --no-detach-gcn-for-rot \
    --pos-grad-leak 0.01 \
    --lambda-rot 5.0 \
    --use-weighted-rot \
    --lambda-fk 1.0 \
    --lambda-bmc 2.0 \
    --lambda-vertex 0.5 \
    --ih-rot-weight 0 \
    --wrist-rot-weight 0 \
    --rot-loss-type combined \
    --ief-iters 5 \
    --residual-rot \
    --focal-rot \
    --gate-fusion \
    --lambda-aux-2d 0.5 \
    --rot-confidence-weights data/hamer_quality_masks.npz \
    --rot-confidence-power 4.0 \
    --lr-gcn 0 \
    --lr-cnn 0 \
    --lr-fusion 1e-4 \
    --phase2-epoch 5 \
    --phase3-epoch 100 \
    --lr-gcn-p2 2e-6 \
    --lr-cnn-p2 0 \
    --lr-fusion-p2 1e-4 \
    --batch-size 64 \
    --epochs 150 \
    --wd-fusion 0 \
    --wd-cnn 0 \
    --clip-gcn 200 \
    --safety-rot-margin 2.0 \
    --warmup-steps 500 \
    > outputs/logs/${TAG}.log 2>&1 &

echo "PID: $!"
echo "Log: outputs/logs/${TAG}.log"
echo ""
echo "Watch: bash scripts/monitor.sh"
echo "Decision at epoch 50 (~6h): check rot_err_fh in metadata vs v22's 13.48°"
