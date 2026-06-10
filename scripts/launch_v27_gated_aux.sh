#!/bin/bash
# v27 — Gated Fusion + Auxiliary 2D Keypoint Loss (DINOv2 fix)
#
# Three changes vs v26s:
#   1. --gate-fusion: learnable per-joint gate on image features
#      - Model learns to shut off images where they hurt rotation
#      - Gate initialized open (sigmoid(2)=0.88), will close if images hurt
#   2. --lambda-aux-2d 0.5: auxiliary L1 loss predicting 2D landmarks
#      from cross-attention output. Forces DINOv2 to learn hand structure.
#   3. --dino-unfreeze-blocks 6: more unfrozen ViT blocks for hand-specific adaptation
#
# If v27 rotation < v26s → gated fusion + aux loss help DINOv2 contribute
# If v27 gate values → 0 → DINOv2 is fundamentally unhelpful for rotation
#
# 2026-05-18 InterHand fix:
#   - Added --ih-mask-low-axis-joints (mask 7 noisy joints per cos<0.7 analysis)
#   - Dropped --ih-rot-weight 1.0 → 0.3 (286k IH vs 130k FH was 2.2× gradient mass)

set -e
cd "$(dirname "$0")/.."

# Use v22 best as base (same as v26/v26s) — or swap to v26s best when available
CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
TAG="hybrid_v27_gated_aux"
GPU="${1:-0}"

echo "=== Launching v27 (Gated Fusion + Aux 2D) on GPU $GPU ==="
echo "  Key: gate_fusion + lambda_aux_2d=0.5 + 6 unfrozen DINO blocks"

CUDA_VISIBLE_DEVICES=$GPU nohup my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
    --tag $TAG \
    --init-from $CHECKPOINT \
    --cnn-backbone dinov2_s \
    --dino-unfreeze-blocks 6 \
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
    --gate-fusion \
    --lambda-aux-2d 0.5 \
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
