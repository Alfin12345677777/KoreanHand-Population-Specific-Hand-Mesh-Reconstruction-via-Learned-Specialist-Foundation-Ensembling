#!/bin/bash
# v39 — v38 recipe with Phase 3 disabled + pos_head grad clip
#
# Lessons from v36/v37/v38:
#   - All three crashed at Phase 3 transition (epoch 101)
#   - Root cause was uncapped pos_head gradient (now clipped at 50)
#   - Phase 3 "polish" is unnecessary when distillation is on — distill
#     is already a polish-style fine-tuning
#
# v39 changes from v38:
#   --phase3-epoch 0    Disable Phase 3 entirely; Phase 2 runs to end
#   (inherits pos_head grad clip = 50 from code fix 2026-05-26)
#
# Expected: v22→v37→v38 plateaued at FH MPJPE 12.2mm. v39 should reach
# the same number safely without crashing, producing a clean checkpoint
# to use as init for v40 (rotation distillation).
#
# Decision criteria:
#   v39 finishes without explosion → use as v40 init
#   v39 FH MPJPE < 12.0 mm → bonus (the Phase 3 transition was actually
#                                   hurting the model)

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
HAMER_JOINTS="data/hamer_train_joints.npy"
TAG="hybrid_v39_no_phase3"
GPU="${1:-1}"

if [ ! -f "$HAMER_JOINTS" ]; then
    echo "ERROR: HaMeR joints not found at $HAMER_JOINTS"
    exit 1
fi

echo "=== Launching v39 (v38 + Phase3 disabled + grad clip) on GPU $GPU ==="
echo "  Init: $CHECKPOINT"
echo "  Teacher: $HAMER_JOINTS"
echo "  Key changes from v38: --phase3-epoch 0 (skip Phase 3 entirely)"
echo "  Inherits: pos_head grad clip 50, wrist-center, warmup, PA-align, epoch-avg logging"

CUDA_VISIBLE_DEVICES=$GPU nohup my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
    --tag $TAG \
    --init-from $CHECKPOINT \
    --cnn-backbone dinov2_s \
    --dino-unfreeze-blocks 0 \
    --img-proj-dim 128 \
    --no-detach-gcn-for-rot \
    --pos-grad-leak 0.01 \
    --lambda-z 0 \
    --lambda-tip 0 \
    --lambda-pip 1.0 \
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
    --lambda-pos-distill 10.0 \
    --pos-distill-pa-align \
    --lr-gcn 0 \
    --lr-cnn 0 \
    --lr-fusion 1e-4 \
    --phase2-epoch 5 \
    --phase3-epoch 0 \
    --lr-gcn-p2 2e-6 \
    --lr-cnn-p2 0 \
    --lr-fusion-p2 1e-4 \
    --batch-size 64 \
    --epochs 100 \
    --wd-fusion 0 \
    --wd-cnn 0 \
    --clip-gcn 200 \
    --safety-rot-margin 2.0 \
    --warmup-steps 500 \
    > outputs/logs/${TAG}.log 2>&1 &

echo "PID: $!"
echo "Log: outputs/logs/${TAG}.log"
echo ""
echo "Watch:"
echo "  bash scripts/monitor.sh"
echo "  grep 'pos_head=' outputs/logs/${TAG}.log | tail -5"
