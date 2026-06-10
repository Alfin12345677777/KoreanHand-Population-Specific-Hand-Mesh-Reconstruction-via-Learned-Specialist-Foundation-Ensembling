#!/bin/bash
# v23_dino_fixed — Resume from v22 best with weight decay + gradient fixes
#
# Fixes from v22 failure analysis:
#   1. --wd-cnn 0         (CRITICAL: prevent DINO unfrozen blocks from collapsing)
#   2. --wd-fusion 0      (keep: prevent cross-attention weight death)
#   3. --clip-gcn 200     (NEW: per-group GCN gradient clipping to prevent spikes)
#   4. --safety-rot-margin 2.0  (wider margin — 1.0 was too tight)
#   5. --lr-gcn-p2 2e-6   (halved from 5e-6 — reduce GCN gradient instability)
#   6. 300 epochs total   (v22 died at 50; now with fixes, train longer)
#
# What worked in v22 (keep):
#   - Cross-attention IS ALIVE (0.8 deg improvement with RGB)
#   - Vertex loss working (5.9mm PA-MPVPE)
#   - --reinit-cross-attn  (but NOT needed here — resuming from v22-best which has alive weights)
#   - --dino-unfreeze-blocks 2
#
# Resume from v22 best (epoch 49, 13.5 deg rotation, cross-attn alive)
# Phase 1 is short (5 epochs) to re-warm, then Phase 2 runs to 250, Phase 3 to 300

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
TAG="hybrid_v23_dino_fixed"
GPU="${1:-0}"

echo "=== Launching v23 DINO fixed on GPU $GPU ==="
echo "  Checkpoint: $CHECKPOINT (v22 best, 13.5 deg rot)"
echo "  Key fixes: wd_cnn=0, clip_gcn=200, lr_gcn=2e-6, safety=2.0 deg"
echo "  Training: 300 epochs (Phase1→5, Phase2→250, Phase3→300)"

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
    --phase3-epoch 250 \
    --lr-gcn-p2 2e-6 \
    --lr-cnn-p2 5e-6 \
    --lr-fusion-p2 1e-4 \
    --batch-size 64 \
    --epochs 300 \
    --wd-fusion 0 \
    --wd-cnn 0 \
    --clip-gcn 200 \
    --safety-rot-margin 2.0 \
    --warmup-steps 500 \
    > outputs/logs/${TAG}.log 2>&1 &

echo "PID: $!"
echo "Log: outputs/logs/${TAG}.log"
echo "Monitor: tail -f outputs/logs/${TAG}.log"
