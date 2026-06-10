#!/bin/bash
# v41 — Full stack: dual distillation (v40) + hybrid teacher + 2D reproj loss
#
# Built on top of v40 audit + new improvements (2026-05-26):
#
# Teacher upgrades:
#   - Joint teacher: FINE-TUNED HaMeR (val MPJPE 6.49mm, vs original 6.99mm = -0.5mm)
#     Source: models/hamer_finetuned_head_ep3.ckpt
#     Output: data/hamer_train_joints_finetuned.npy
#   - Rotation teacher: ORIGINAL HaMeR + correction matrices (val finger rot 4.65°)
#     Source: data/hamer_train_rotations_corrected.npy (kept from v40)
#     Why hybrid: fine-tune helped joints (+0.5mm) but hurt rotations (+18°),
#     so cherry-pick the best teacher per loss term.
#
# New supervision:
#   --lambda-reproj-2d 0.5  → 2D reprojection consistency (free signal from input lm)
#
# Inherits all stability fixes from v40 audit:
#   - PA-align joint distillation, wrist-centering, warmup, epoch-avg logging
#   - pos_head grad clip = 50
#   - Phase 3 disabled (no explosion zone)
#   - Separate rotdistill + posdistill + reproj2d logging
#
# Expected (cumulative gains):
#   v37/v38 baseline:    FH MPJPE 12.2mm, Rot 13.5°
#   + dual distill (v40):       expect ~11.5mm, ~12.5°
#   + better teacher (-0.5mm):  expect ~11mm
#   + 2D reproj (-0.5mm):       expect ~10.5mm  ← v41 target
#
# Decision: epoch 30 → if FH MPJPE < 11mm AND Rot < 12.5°, ship v41 as headline.

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
HAMER_JOINTS="data/hamer_train_joints_finetuned.npy"
HAMER_ROTS="data/hamer_train_rotations_corrected.npy"
TAG="hybrid_v41_full_stack"
GPU="${1:-1}"

for f in "$HAMER_JOINTS" "$HAMER_ROTS" "$CHECKPOINT"; do
    [ -f "$f" ] || { echo "ERROR: $f not found"; exit 1; }
done

echo "=== Launching v41 (full stack: hybrid teacher + 2D reproj) on GPU $GPU ==="
echo "  Init: $CHECKPOINT"
echo "  Joint teacher (fine-tuned): $HAMER_JOINTS  (val MPJPE 6.49mm)"
echo "  Rotation teacher (corrected): $HAMER_ROTS  (val rot 4.65°)"
echo "  New: --lambda-reproj-2d 0.5  (2D consistency)"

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
    --hamer-pseudo $HAMER_ROTS \
    --lambda-distill 0.5 \
    --lambda-reproj-2d 0.5 \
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
echo "Watch all 4 distill/aux losses:"
echo "  grep -E 'posdistill|rotdistill|reproj2d|Epoch \[' outputs/logs/${TAG}.log | tail -10"
