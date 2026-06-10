#!/bin/bash
# v28 — v22 baseline + FIXED InterHand supervision (clean isolated test)
#
# This is the minimal change from v22: same architecture, same hyperparams,
# the ONLY differences are:
#   - Add InterHand rotation supervision at low weight (0.3 vs FreiHAND 1.0)
#   - Mask the 7 noisy InterHand joints (cos<0.7 vs FreiHAND convention)
#   - Use the aligned rotation file (interhand_rotations_aligned.npy)
#
# Purpose: prove or disprove that masked + downweighted InterHand HELPS.
# If v28 best_rot < v22 best (13.5°)  → IH supervision helps when used carefully
# If v28 best_rot >= v22 best         → IH rotation labels are too noisy even masked,
#                                         keep --ih-rot-weight 0 forever
#
# NO DINO unfreezing (--lr-cnn 0 enforces frozen ViT), NO architecture changes.
# This isolates the InterHand-fix variable. Run BEFORE v26/v27 conclusions.
#
# Why this exists separately from v26s:
#   - v26s also unfreezes 2 DINO blocks AND added IH → can't tell which helps
#   - v28 holds DINO frozen so the IH delta is clean

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
TAG="hybrid_v28_ih_fixed"
GPU="${1:-0}"

echo "=== Launching v28 (v22 + clean IH fix) on GPU $GPU ==="
echo "  Init: $CHECKPOINT"
echo "  Key: --ih-rot-weight 0.3 --ih-aligned-rot --ih-mask-low-axis-joints"
echo "  DINO frozen (lr-cnn=0) for clean comparison vs v22"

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
    --phase3-epoch 150 \
    --lr-gcn-p2 2e-6 \
    --lr-cnn-p2 0 \
    --lr-fusion-p2 1e-4 \
    --batch-size 64 \
    --epochs 200 \
    --wd-fusion 0 \
    --wd-cnn 0 \
    --clip-gcn 200 \
    --safety-rot-margin 2.0 \
    --warmup-steps 500 \
    > outputs/logs/${TAG}.log 2>&1 &

echo "PID: $!"
echo "Log: outputs/logs/${TAG}.log"
echo "Monitor: tail -f outputs/logs/${TAG}.log"
echo ""
echo "Decision criteria (check at epoch 50):"
echo "  best_rot < 13.5° → IH fix WORKS, fold into future runs"
echo "  best_rot ≥ 13.5° → IH supervision is fundamentally too noisy, keep ih-rot-weight=0"
