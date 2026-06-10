#!/bin/bash
# v26s — DINOv2-S + FIXED InterHand rotations (control for v26)
#
# Same as v26 but with DINOv2-S backbone (v22 architecture)
# Purpose: isolate the effect of fixed IH rotations from backbone upgrade
# If v26s > v22 best → IH alignment helps
# If v26 > v26s → DINOv2-B helps on top
#
# 2026-05-18 InterHand fix:
#   - Added --ih-mask-low-axis-joints (mask 7 noisy joints per cos<0.7 analysis)
#   - Dropped --ih-rot-weight 1.0 → 0.3 (286k IH vs 130k FH = 2.2× gradient mass,
#     was drowning out clean FreiHAND rotation supervision)

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
TAG="hybrid_v26s_ih_aligned"
GPU="${1:-0}"

echo "=== Launching v26s (DINOv2-S + aligned IH) on GPU $GPU ==="

CUDA_VISIBLE_DEVICES=$GPU nohup my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
    --tag $TAG \
    --init-from $CHECKPOINT \
    --cnn-backbone dinov2_s \
    --dino-unfreeze-blocks 2 \
    --img-proj-dim 128 \
    --no-detach-gcn-for-rot \
    --pos-grad-leak 0.01 \
    --lambda-rot 5.0 \
    --use-weighted-rot \
    --lambda-fk 1.0 \
    --lambda-bmc 2.0 \
    --lambda-vertex 0.05 \
    --ih-rot-weight 0.3 \
    --ih-aligned-rot \
    --ih-mask-low-axis-joints \
    --wrist-rot-weight 0 \
    --rot-loss-type combined \
    --ief-iters 3 \
    --residual-rot \
    --focal-rot \
    --lr-gcn 0 \
    --lr-cnn 0 \
    --lr-fusion 1e-4 \
    --phase2-epoch 5 \
    --phase3-epoch 250 \
    --lr-gcn-p2 2e-6 \
    --lr-cnn-p2 5e-6 \
    --lr-fusion-p2 1e-4 \
    --batch-size 64 \
    --epochs 300 \
    --wd-fusion 0 \
    --wd-cnn 0 \
    --clip-gcn 200 \
    --reinit-cross-attn \
    --safety-rot-margin 2.0 \
    --warmup-steps 500 \
    > outputs/logs/${TAG}.log 2>&1 &

echo "PID: $!"
echo "Log: outputs/logs/${TAG}.log"
echo "Monitor: tail -f outputs/logs/${TAG}.log"
