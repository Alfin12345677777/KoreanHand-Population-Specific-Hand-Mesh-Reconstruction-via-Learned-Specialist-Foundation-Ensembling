#!/bin/bash
# v40 — Dual distillation: joints + corrected rotations from HaMeR
#
# Audit complete (2026-05-26):
#   ✅ Correction direction: A (C @ R_hamer), confirmed on val + train
#   ✅ Corrected HaMeR rotation error vs GT: 4.65° fingers (vs our 13.5°)
#   ✅ 99.6% of samples agree within 15° (safe for distillation)
#   ✅ No per-sample leakage (C is per-joint constant)
#   ✅ Distill loss properly masks to has_rot samples
#   ✅ Separate logging: rot (GT loss) + rotdistill (HaMeR)
#   ✅ pos_head grad clip in place (50)
#   ✅ Phase 3 disabled (skip the explosion zone)
#
# Init: v22 (stable, safe baseline)
#   Note: tried v37 init but its safety-margin seeded best_rot may halt early;
#   v22 init is the conservative choice. v40 should beat v37 by epoch 30-40.
#
# Recipe:
#   --hamer-pseudo data/hamer_train_rotations_corrected.npy  (rotation teacher)
#   --lambda-distill 0.5    (START LOW — combine with GT rot loss 5.0)
#   --hamer-joints-path ...  (keep position distill, working)
#   --lambda-pos-distill 10.0  (from v38 success)
#   --phase3-epoch 0          (no Phase 3 explosion zone)
#
# Expected:
#   v22 init → epoch 10: rot 13.5° → 12°? Pos MPJPE 13.3 → 12.5mm?
#   Headroom: rot 13.5° → ~10° (HaMeR target), MPJPE → ~10mm via FK
#
# Decision criteria (epoch 30, ~10h):
#   v40 rot < 12°    → distillation working, ship
#   v40 rot 12-13°   → marginal gain, keep going
#   v40 rot ~13.5°   → no improvement, distill weight too low, try v40b w/ lambda=1.0

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
HAMER_JOINTS="data/hamer_train_joints.npy"
HAMER_ROTS="data/hamer_train_rotations_corrected.npy"
TAG="hybrid_v40_dual_distill"
GPU="${1:-0}"

for f in "$HAMER_JOINTS" "$HAMER_ROTS"; do
    [ -f "$f" ] || { echo "ERROR: $f not found"; exit 1; }
done

echo "=== Launching v40 (dual distillation: joints + rotations) on GPU $GPU ==="
echo "  Init: $CHECKPOINT"
echo "  Joint teacher: $HAMER_JOINTS"
echo "  Rotation teacher: $HAMER_ROTS  (corrected, audit-verified)"
echo "  Phase 3: DISABLED"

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
echo "Watch dual distillation:"
echo "  grep -E 'Epoch \[|rotdistill|posdistill' outputs/logs/${TAG}.log | tail -10"
