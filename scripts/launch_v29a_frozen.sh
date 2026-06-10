#!/bin/bash
# v29a — v22 init + InterHand supervision fixed + DINO STAYS FROZEN
#
# Purpose: clean test of "did fixing all the InterHand-related bugs help?"
# Variable: only IH supervision (aligned, weight 0.3, no joint mask — the
# 2026-05-19 recalibration shows aligned IH has all joints in the FH manifold).
# Control: DINO frozen (matches v22 architecture). If v29a > v22 baseline,
# the IH supervision itself adds signal.
#
# Bug fixes applied in train_hybrid_rgb_gcn.py (2026-05-19 audit):
#   - vertex loss now excludes IH whenever ih_rot_weight < 1.0 (was == 0)
#   - safety mechanism now uses the same metric as best_rot selection
#   - global clip_grad_norm(1.0) removed; per-group clips at 10 (cnn/rot) and 200 (gcn)
#   - focal_rot computed on FH samples only (not mixed FH+IH)
#   - best_rot_err seeded from init checkpoint (must IMPROVE, not match)
#
# Decision criteria (FH-only rot is the clean metric):
#   v29a FH rot < 13.5° → IH aligned supervision genuinely helps; keep IH on in v30
#   v29a FH rot >= 13.5° → IH labels still too noisy even aligned; ship v22 as baseline

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
TAG="hybrid_v29a_frozen"
GPU="${1:-1}"

echo "=== Launching v29a (frozen DINO, fixed IH, all bug fixes) on GPU $GPU ==="
echo "  Init: $CHECKPOINT (must improve on rot=13.5°)"
echo "  Key: aligned IH (no mask), --ih-rot-weight 0.3, DINO fully frozen"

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
echo "Decision at epoch 50 (~6h): compare best 'rot_err_fh' in checkpoint vs v22's 13.48°"
