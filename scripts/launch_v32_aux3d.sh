#!/bin/bash
# v32 — v31 recipe + auxiliary 3D position head from image features
#
# User's intuition (2026-05-20): "we have to also train our rgb to learn finger
# position too". Currently the position head reads ONLY from GCN features.
# DINO image features only inform the rotation head via cross-attention.
# This wastes the depth/foreshortening signal in the image.
#
# v32 adds a small head:
#    image features (via cross-attn out)  →  aux_3d_proj  →  (B, 21, 3) positions
#    L1 loss against ground-truth 3D joints (mm, wrist-relative)
#
# Key design: this is PURELY AUXILIARY. We do NOT change the main pos_head
# output, so there's zero risk of regressing the current 12.7mm FH MPJPE.
# Instead, DINO learns 3D-position-relevant features as a side-effect of
# minimizing the aux loss. Those features flow through cross-attention into
# the rotation head, potentially helping it break the 13.5° ceiling.
#
# Identical to v31 EXCEPT for the new --lambda-aux-3d 0.3 flag.
#
# Decision criteria at epoch 50 (~6h):
#   v32 best rot_fh < 12.7° → DINO-position-features genuinely help rotation
#                              (paper-worthy: "auxiliary 3D supervision is the lever")
#   v32 best rot_fh < 13.3° → modest gain, include in ablation table
#   v32 best rot_fh >= 13.5° → aux_3d signal too weak; cap is fundamental

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
TAG="hybrid_v32_aux3d"
GPU="${1:-1}"

echo "=== Launching v32 (v31 recipe + aux_3d position head) on GPU $GPU ==="
echo "  Init: $CHECKPOINT (must IMPROVE on rot=13.48°)"
echo "  Key: --lambda-aux-3d 0.3 (image → 3D position auxiliary loss)"
echo "  All v31 features carried over: gate, aux_2d, IEF=5, vertex×0.5, conf weights"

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
    --lambda-vertex 0.5 \
    --ih-rot-weight 0 \
    --wrist-rot-weight 0 \
    --rot-loss-type combined \
    --ief-iters 5 \
    --residual-rot \
    --focal-rot \
    --gate-fusion \
    --lambda-aux-2d 0.5 \
    --lambda-aux-3d 0.3 \
    --rot-confidence-weights data/hamer_quality_masks.npz \
    --rot-confidence-power 4.0 \
    --lr-gcn 0 \
    --lr-cnn 0 \
    --lr-fusion 1e-4 \
    --phase2-epoch 5 \
    --phase3-epoch 100 \
    --lr-gcn-p2 2e-6 \
    --lr-cnn-p2 0 \
    --lr-fusion-p2 1e-4 \
    --batch-size 64 \
    --epochs 150 \
    --wd-fusion 0 \
    --wd-cnn 0 \
    --clip-gcn 200 \
    --safety-rot-margin 2.0 \
    --warmup-steps 500 \
    > outputs/logs/${TAG}.log 2>&1 &

echo "PID: $!"
echo "Log: outputs/logs/${TAG}.log"
echo ""
echo "Watch: bash scripts/monitor.sh"
echo "Watch aux_3d loss specifically: grep 'aux3d=' outputs/logs/${TAG}.log | tail -10"
echo "Decision at epoch 50 (~6h): check rot_err_fh in checkpoint vs v22's 13.48°"
