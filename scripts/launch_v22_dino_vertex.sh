#!/bin/bash
# v22_dino_vertex — DINO unfreeze + vertex loss + cross-attn fix
#
# Goal: Make the image branch actually work + train mesh quality
#
# Key fixes from audit:
#   --wd-fusion 0              (prevent weight_decay from killing cross-attention)
#   --reinit-cross-attn        (re-init dead zero weights from v19 checkpoint)
#   --dino-unfreeze-blocks 2   (unfreeze last 2 ViT blocks so DINO learns hand features)
#   --lambda-vertex 0.05       (mesh surface loss for Korean MANO)
#   --warmup-steps 500         (prevent fresh optimizer overshoot)
#
# Phase schedule:
#   Phase 1 (0→5): rot_head only, cross-attn learns from scratch
#   Phase 2 (5→100): unfreeze DINO last 2 blocks + GCN, very low LRs
#   Phase 3 (100→200): all LRs /10, cosine to zero
#
# Init from v19 best (13.8 rot), but cross-attn weights will be re-initialized

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_KoManoNet_v19_bestrot_13p8_SAFE.pth"
TAG="hybrid_v22_dino_vertex"
GPU="${1:-1}"  # Default GPU 1 (v21 on GPU 0)

echo "=== Launching v22 DINO+vertex on GPU $GPU ==="
echo "  Checkpoint: $CHECKPOINT"
echo "  Tag: $TAG"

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
    --lr-cnn-p2 5e-6 \
    --lr-fusion-p2 1e-4 \
    --batch-size 64 \
    --epochs 200 \
    --wd-fusion 0 \
    --reinit-cross-attn \
    --warmup-steps 500 \
    > outputs/logs/${TAG}.log 2>&1 &

echo "PID: $!"
echo "Log: outputs/logs/${TAG}.log"
echo "Monitor: tail -f outputs/logs/${TAG}.log"
