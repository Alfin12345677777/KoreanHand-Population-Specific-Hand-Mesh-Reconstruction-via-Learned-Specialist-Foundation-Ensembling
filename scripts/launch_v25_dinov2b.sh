#!/bin/bash
# v25_dinov2b — DINOv2-B (86M) + IH rotation + all v23 fixes
#
# Upgrade from v23/v24:
#   --cnn-backbone dinov2_b    (768-dim features, 86M params vs 22M)
#   --ih-rot-weight 0.25      (InterHand rotation, same as v24)
#   --ih-mask-low-axis-joints  (mask 7 misaligned joints)
#
# Note: Cannot init from v22 checkpoint (384-dim DINO → 768-dim mismatch)
#       Must train from scratch (fresh DINO-B + v22's GCN/rot_head weights)
#       Strategy: load v22 GCN+rot_head only, skip CNN weights
#
# Memory: ~4-5GB (fits on 24GB GPU)
# Speed: ~2× slower per epoch than ViT-S due to 4× attention cost

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
TAG="hybrid_v25_dinov2b"
GPU="${1:-0}"

echo "=== Launching v25 DINOv2-B on GPU $GPU ==="
echo "  Checkpoint: $CHECKPOINT (GCN+rot_head only, skip CNN)"
echo "  Backbone: DINOv2-B (ViT-B/14, 768-dim, 86M params)"
echo "  Training: 300 epochs (Phase1→10, Phase2→250, Phase3→300)"
echo "  NOTE: Longer Phase 1 (10 epochs) since cross-attn projections are fresh"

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
