#!/bin/bash
# v38 — clean loss recipe for HaMeR distillation
#
# Diagnosed problems (2026-05-24):
#   1. loss_z (λ=1.0) double-counts the z component of loss_pos
#   2. loss_tip (λ=3.0) double-counts tip joints, making them 4× weighted
#      and over-anchored to GT — distillation can't move them
#   3. loss_pip (λ=4.0) over-constrains finger PIP angles when GT is noisy
#   4. lambda_pos_distill=1.0 + L1 vs pos_loss MSE means distill gradient
#      is ~1/20th the strength of pos_loss → drowned out
#
# v38 fixes:
#   --lambda-z 0           kill z redundancy
#   --lambda-tip 0         kill tip redundancy (let distill handle tips)
#   --lambda-pip 1.0       reduce over-constraint (was 4.0)
#   --lambda-pos-distill 10.0   boost to match pos_loss gradient scale
#
# Inherits all 2026-05-24 code fixes:
#   - wrist re-centering before distill loss
#   - 5-epoch distill warmup at Phase 2 start
#   - PA-align default
#   - true epoch-avg logging
#   - pos_head gradient now visible in [grad] line
#   - Phase 3 LR continuity (no scheduler reset when distill is on)
#
# Decision criteria at epoch 50 (~14h):
#   v38 FH MPJPE < 11mm   → loss cleanup unlocked distillation, ship v38
#   v38 FH MPJPE 11-12mm  → modest gain over v36/v37, valid for ablation
#   v38 FH MPJPE ~12mm    → bumping into HaMeR teacher quality ceiling

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
HAMER_JOINTS="data/hamer_train_joints.npy"
TAG="hybrid_v38_clean_distill"
GPU="${1:-0}"

if [ ! -f "$HAMER_JOINTS" ]; then
    echo "ERROR: HaMeR joints not found at $HAMER_JOINTS"
    exit 1
fi

echo "=== Launching v38 (clean loss recipe + boosted distill) on GPU $GPU ==="
echo "  Init: $CHECKPOINT"
echo "  Teacher: $HAMER_JOINTS"
echo "  Key changes: λ_z=0, λ_tip=0, λ_pip=1 (was 4), λ_pos_distill=10 (was 1)"

CUDA_VISIBLE_DEVICES=$GPU nohup my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
    --tag $TAG \
    --init-from $CHECKPOINT \
    --cnn-backbone dinov2_s \
    --dino-unfreeze-blocks 0 \
    --img-proj-dim 128 \
    --no-detach-gcn-for-rot \
    --pos-grad-leak 0.01 \
    --lambda-z 0 \
    --lambda-tip 0 \
    --lambda-pip 1.0 \
    --lambda-rot 5.0 \
    --use-weighted-rot \
    --lambda-fk 1.0 \
    --lambda-bmc 2.0 \
    --lambda-vertex 0.05 \
    --ih-rot-weight 0 \
    --wrist-rot-weight 0 \
    --rot-loss-type combined \
    --ief-iters 3 \
    --residual-rot \
    --focal-rot \
    --hamer-joints-path $HAMER_JOINTS \
    --lambda-pos-distill 10.0 \
    --pos-distill-pa-align \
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
echo "Watch (true epoch averages now):"
echo "  grep -E 'Epoch \[|grad\]' outputs/logs/${TAG}.log | tail -10"
