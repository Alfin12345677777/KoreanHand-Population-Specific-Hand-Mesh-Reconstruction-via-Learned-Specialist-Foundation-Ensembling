#!/bin/bash
# v26_ih_aligned — DINOv2-B + FIXED InterHand rotations (all 15 joints, full weight)
#
# KEY CHANGE vs v25:
#   --ih-aligned-rot       (use corrected IH rotations — axis-aligned to FreiHAND)
#   --ih-rot-weight 1.0    (full weight — all 15 joints now usable!)
#   NO --ih-mask-low-axis-joints (not needed — alignment fixes all joints)
#
# This gives 3.2× more rotation supervision:
#   FreiHAND: 130K × 15 joints = 1.95M pairs
#   InterHand: 286K × 15 joints = 4.29M pairs (was only 8/15 joints before)
#   Total: 6.24M (vs 1.95M in v23)

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
TAG="hybrid_v26_ih_aligned"
GPU="${1:-1}"

echo "=== Launching v26 IH aligned on GPU $GPU ==="
echo "  Key: FIXED InterHand rotations + DINOv2-B + all v23 fixes"
echo "  IH rotations: axis-aligned, all 15 joints, weight=1.0"
echo "  Training: 300 epochs"

CUDA_VISIBLE_DEVICES=$GPU nohup my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
    --tag $TAG \
    --init-from $CHECKPOINT \
    --cnn-backbone dinov2_b \
    --dino-unfreeze-blocks 2 \
    --img-proj-dim 128 \
    --no-detach-gcn-for-rot \
    --pos-grad-leak 0.01 \
    --lambda-rot 5.0 \
    --use-weighted-rot \
    --lambda-fk 1.0 \
    --lambda-bmc 2.0 \
    --lambda-vertex 0.05 \
    --ih-rot-weight 1.0 \
    --ih-aligned-rot \
    --wrist-rot-weight 0 \
    --rot-loss-type combined \
    --ief-iters 3 \
    --residual-rot \
    --focal-rot \
    --lr-gcn 0 \
    --lr-cnn 0 \
    --lr-fusion 1e-4 \
    --phase2-epoch 10 \
    --phase3-epoch 250 \
    --lr-gcn-p2 2e-6 \
    --lr-cnn-p2 5e-6 \
    --lr-fusion-p2 1e-4 \
    --batch-size 48 \
    --epochs 300 \
    --wd-fusion 0 \
    --wd-cnn 0 \
    --clip-gcn 200 \
    --reinit-cross-attn \
    --safety-rot-margin 2.0 \
    --warmup-steps 1000 \
    > outputs/logs/${TAG}.log 2>&1 &

echo "PID: $!"
echo "Log: outputs/logs/${TAG}.log"
echo "Monitor: tail -f outputs/logs/${TAG}.log"
