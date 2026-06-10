#!/bin/bash
# v34 — v33 recipe + self-collision penalty
#
# Adds an interpenetration loss that prevents finger bones from passing
# through each other. Addresses the user's observation that some predicted
# Korean meshes had fingers visibly going INSIDE the palm or other fingers.
#
# How it works (mathematically):
#   1. Forward Kinematics gives 16 posed joint positions per sample.
#   2. Each finger has 3 bones (parent → child segments).
#   3. For each pair of bones from DIFFERENT fingers (~80 pairs/sample, after
#      excluding wrist-anchored bones which naturally start at same point):
#        - Compute the minimum distance between the two segments using
#          Eberly's clamped closest-point algorithm.
#        - If distance < 2*radius + margin (default 7mm), apply hinge-squared
#          penalty = (threshold - distance)^2.
#   4. Average the penalty across all pairs.
#
# Calibration (verified empirically on the Korean MANO template):
#   - Rest-pose minimum inter-bone distance is 8.18mm (Pinky vs Ring fingers).
#   - Setting radius=3, margin=1 gives threshold=7mm → no false positives at
#     rest, fires only on actual interpenetration.
#
# Decision criteria at epoch 50 (~6h):
#   v34 rot_fh similar to v33 + visibly cleaner meshes → ship v34
#   v34 rot_fh worse than v33 by >0.5° → collision loss too strong, reduce λ
#   v34 produces same interpenetration as v33 → loss too weak, increase λ

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
TAG="hybrid_v34_collision"
GPU="${1:-0}"

echo "=== Launching v34 (v33 + self-collision penalty) on GPU $GPU ==="
echo "  Init: $CHECKPOINT (must IMPROVE on rot=13.48° AND produce cleaner meshes)"
echo "  Key new: --lambda-collision 0.5 (capsule-based, threshold=7mm)"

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
    --lambda-aux-3d-bone 10.0 \
    --lambda-hm25d 0.5 \
    --hm25d-depth-weight 0.5 \
    --lambda-collision 0.5 \
    --collision-radius 3.0 \
    --collision-margin 1.0 \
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
echo "Watch collision term: grep 'col=' outputs/logs/${TAG}.log | tail -10"
echo "  (should start ~0 and stay low if model converges without interpenetration)"
