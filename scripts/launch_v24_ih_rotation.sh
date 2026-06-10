#!/bin/bash
# v24_ih_rotation — v23 fixes + InterHand rotation supervision
#
# Same as v23 (all weight decay + gradient fixes) PLUS:
#   --ih-rot-weight 0.25       (enable InterHand rotation at 25% weight)
#   --ih-mask-low-axis-joints  (mask 7 joints with axis mismatch, keep 8)
#
# This gives +117% more rotation supervision:
#   FreiHAND: 130K × 15 joints = 1.95M joint-rotation pairs
#   InterHand: 286K × 8 joints × 0.25 weight = ~572K effective pairs
#
# Resume from v22 best (same as v23) — compare v23 vs v24 to isolate IH effect

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
TAG="hybrid_v24_ih_rotation"
GPU="${1:-1}"

echo "=== Launching v24 IH rotation on GPU $GPU ==="
echo "  Checkpoint: $CHECKPOINT (v22 best, 13.5 deg rot)"
echo "  Key change: InterHand rotation enabled (weight=0.25, 8/15 joints masked)"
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
    --ih-rot-weight 0.25 \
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
    --safety-rot-margin 2.0 \
    --warmup-steps 500 \
    > outputs/logs/${TAG}.log 2>&1 &

echo "PID: $!"
echo "Log: outputs/logs/${TAG}.log"
echo "Monitor: tail -f outputs/logs/${TAG}.log"
