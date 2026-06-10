#!/bin/bash
# v21b_robust2d_warmup — Same as v21 but with LR warmup to prevent fresh-optimizer overshoot
#
# Goal: Same as v21 (reduce MediaPipe PA-MPJPE from 13.46mm toward 10-12mm)
#       but with 500-step linear LR warmup at each phase boundary
#
# Root cause of v20a/v20b failure: fresh Adam optimizer on converged checkpoint
# with LR=3e-4 caused immediate degradation from 13.8° to 14.3° in epoch 1.
# Warmup ramps LR from 0 → target over 500 steps, giving Adam time to build
# momentum/variance estimates before applying full-strength updates.
#
# Changes from v21:
#   --warmup-steps 500   (linear LR warmup at phase boundaries)
#
# Everything else identical to v21:
#   --landmark-source mixed, --landmark-noise-aug, --mix-mediapipe-prob 0.5
#   IEF 3 iters, residual rot, focal rot, combined rot loss
#   DINO frozen, GCN starts frozen then unfreezes at Phase 2

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_KoManoNet_v19_bestrot_13p8_SAFE.pth"
TAG="hybrid_v21b_robust2d_warmup"
GPU="${1:-1}"  # Pass GPU ID as first arg, default 1

echo "=== Launching v21b robust 2D + warmup on GPU $GPU ==="
echo "  Checkpoint: $CHECKPOINT"
echo "  Tag: $TAG"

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
    --ih-rot-weight 0 \
    --wrist-rot-weight 0 \
    --rot-loss-type combined \
    --ief-iters 3 \
    --residual-rot \
    --focal-rot \
    --lr-gcn 0 \
    --lr-cnn 0 \
    --lr-fusion 1e-4 \
    --phase2-epoch 5 \
    --phase3-epoch 100 \
    --lr-gcn-p2 5e-6 \
    --lr-cnn-p2 0 \
    --lr-fusion-p2 1e-4 \
    --batch-size 64 \
    --epochs 200 \
    --landmark-source mixed \
    --mix-mediapipe-prob 0.5 \
    --landmark-noise-aug \
    --warmup-steps 500 \
    > outputs/logs/${TAG}.log 2>&1 &

echo "PID: $!"
echo "Log: outputs/logs/${TAG}.log"
echo "Monitor: tail -f outputs/logs/${TAG}.log"
