#!/bin/bash
# v36 — v35 recipe + Procrustes-aligned position distillation
#
# v35 diagnosis: direct L1 distillation between our model and HaMeR was bouncing
# between 5-10mm per epoch instead of converging. Root cause: HaMeR's predictions
# live in HaMeR's coordinate frame (a systematic rotation + scale offset from
# ours), so direct L1 fights to close a gap that's mostly frame mismatch, not
# joint-structure error.
#
# v36 fix: align HaMeR's prediction to our model's frame via per-sample
# Procrustes (rotation + uniform scale) BEFORE computing L1. Alignment runs
# under torch.no_grad(), so gradient flows back through pred only, pulling it
# toward HaMeR's relative joint structure (the part we actually want to learn).
#
# Empirically verified on real HaMeR data:
#   direct L1: 3.28 mm  (most is systematic frame offset)
#   PA L1:     1.68 mm  (true relative-structure mismatch)
# v36 sees the 1.68mm signal; v35 sees 3.28mm of noise.
#
# Runs in PARALLEL with v35 on GPU 1 (v35 stays on GPU 0).
# Decision criteria at epoch 50 (~14h):
#   v36 FH MPJPE < 10mm  → big win, PA alignment unlocks distillation, ship v36
#   v36 FH MPJPE < 11.5mm → solid, both v35 and v36 land in same paper
#   v36 same as v35 (~12mm) → alignment didn't matter, ship v35

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
HAMER_JOINTS="data/hamer_train_joints.npy"
TAG="hybrid_v36_pa_distill"
GPU="${1:-1}"

if [ ! -f "$HAMER_JOINTS" ]; then
    echo "ERROR: HaMeR joints not found at $HAMER_JOINTS"
    exit 1
fi

echo "=== Launching v36 (v35 + PA-aligned distillation) on GPU $GPU ==="
echo "  Init: $CHECKPOINT"
echo "  Teacher: $HAMER_JOINTS"
echo "  Key: --pos-distill-pa-align (Procrustes per-sample alignment)"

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
echo "Watch posdistill (should drop FAST):"
echo "  grep 'posdistill=' outputs/logs/${TAG}.log | tail -10"
