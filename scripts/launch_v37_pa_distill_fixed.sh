#!/bin/bash
# v37 — v36 recipe + bug fixes (2026-05-24)
#
# What changed from v36:
#   1. Wrist re-centering of pos_pred before distillation L1/PA
#      (HaMeR is strict wrist-zero; ours was approximate → residual wrist
#      mismatch was polluting the gradient).
#   2. Distillation warmup over first 5 epochs of Phase 2
#      (lambda ramps 0 → 1, so newly-unfrozen pos_head isn't shock-loaded
#      by the strong teacher signal).
#   3. PA-align is the default (no longer a flag — kept for compat).
#   4. Logging fix: bracket values [pos=... posdistill=...] are now true
#      epoch averages (previously last-batch only, gave fake "explosions"
#       of 4→10mm despite stable training).
#
# Decision criteria at epoch 50 (~14h):
#   v37 FH MPJPE < 10mm   → bug fixes unlocked distillation, ship v37
#   v37 FH MPJPE 10-11mm  → modest but meaningful, include as headline
#   v37 FH MPJPE ~12mm    → distillation truly capped by HaMeR/GT conflict,
#                           ship v22 + write paper on Korean angle

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
HAMER_JOINTS="data/hamer_train_joints.npy"
TAG="hybrid_v37_pa_distill_fixed"
GPU="${1:-0}"

if [ ! -f "$HAMER_JOINTS" ]; then
    echo "ERROR: HaMeR joints not found at $HAMER_JOINTS"
    exit 1
fi

echo "=== Launching v37 (v36 + wrist-center + warmup + logging fix) on GPU $GPU ==="
echo "  Init: $CHECKPOINT"
echo "  Teacher: $HAMER_JOINTS"
echo "  Key fixes: wrist re-center, 5-epoch distill warmup, true epoch-avg logging"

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
    --ih-rot-weight 0 \
    --wrist-rot-weight 0 \
    --rot-loss-type combined \
    --ief-iters 3 \
    --residual-rot \
    --focal-rot \
    --hamer-joints-path $HAMER_JOINTS \
    --lambda-pos-distill 1.0 \
    --pos-distill-pa-align \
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
echo "Watch posdistill (true epoch average now, should drop smoothly):"
echo "  grep 'posdistill=' outputs/logs/${TAG}.log | tail -10"
