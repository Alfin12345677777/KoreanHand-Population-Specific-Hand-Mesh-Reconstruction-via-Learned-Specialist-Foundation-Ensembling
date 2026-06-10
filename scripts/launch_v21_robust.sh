#!/bin/bash
# v21_robust2d_mixed — Robustness training with mixed GT/MediaPipe landmarks
#
# Goal: Reduce MediaPipe PA-MPJPE from 13.46mm toward 10-12mm
#       while preserving GT performance (~8mm)
#
# Changes from v19 baseline:
#   --landmark-source mixed        (50% GT, 50% MediaPipe per sample)
#   --landmark-noise-aug           (structured noise simulating detector errors)
#   --mix-mediapipe-prob 0.5       (50/50 GT/MediaPipe split)
#
# Everything else matches v19 best settings:
#   IEF 3 iters, residual rot, focal rot, combined rot loss
#   DINO frozen, GCN starts frozen then unfreezes at Phase 2
#   Low LRs for fine-tuning from v19 best checkpoint

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_KoManoNet_v19_bestrot_13p8_SAFE.pth"
TAG="hybrid_v21_robust2d_mixed"
GPU="${1:-0}"  # Pass GPU ID as first arg, default 0

echo "=== Launching v21 robust 2D training on GPU $GPU ==="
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
    > outputs/logs/${TAG}.log 2>&1 &

echo "PID: $!"
echo "Log: outputs/logs/${TAG}.log"
echo "Monitor: tail -f outputs/logs/${TAG}.log"
