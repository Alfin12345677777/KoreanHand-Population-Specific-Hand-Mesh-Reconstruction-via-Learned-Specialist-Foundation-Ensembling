#!/bin/bash
# v35 — Clean v22 recipe + HaMeR position distillation
#
# Story: HaMeR achieves 3.50mm PA-MPJPE on FreiHAND val vs our v22's 7.23mm
# (a 2× stronger teacher, verified 2026-05-21). We distill its joint
# predictions into our model to lift position accuracy.
#
# Caveat: HaMeR was trained on FH train, so its val predictions are partially
# memorized. Real generalization gain on held-out data expected ~1-1.5mm,
# not the full 3.73mm gap.
#
# Why "clean" recipe (= v22 without v31/v32/v33's aux losses):
#   v31/v32/v33 stacked 10+ losses and rotation got WORSE (label noise floor).
#   v35 isolates the HaMeR-distillation variable: keep v22's stable training
#   recipe, add only --lambda-pos-distill 1.0. If v35 wins, distillation is
#   the lever. If not, we know position is also label-bottlenecked.
#
# Decision criteria at epoch 50 (~6h):
#   FH MPJPE < 11.5 mm → big position win, ship v35 as headline single-model
#   FH MPJPE < 12.5 mm → modest win, include in ablation
#   FH MPJPE ~ 13 mm → no improvement, HaMeR teacher signal lost in noise

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
HAMER_JOINTS="data/hamer_train_joints.npy"
TAG="hybrid_v35_hamer_distill"
GPU="${1:-0}"

if [ ! -f "$HAMER_JOINTS" ]; then
    echo "ERROR: HaMeR joints not found at $HAMER_JOINTS"
    echo "Run first: CUDA_VISIBLE_DEVICES=1 hamer_venv/bin/python scripts/extract_hamer_train_joints.py"
    exit 1
fi

echo "=== Launching v35 (v22 recipe + HaMeR pos distill) on GPU $GPU ==="
echo "  Init: $CHECKPOINT (PA-MPJPE 7.23mm → target <11.5mm raw FH MPJPE)"
echo "  Teacher: $HAMER_JOINTS"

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
echo "Watch position distillation term: grep 'posdistill=' outputs/logs/${TAG}.log | tail -10"
echo "  (should start ~7mm, decrease as model learns HaMeR's predictions)"
