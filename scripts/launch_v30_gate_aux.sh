#!/bin/bash
# v30 — clean v22 recipe + audit fixes + DINO earns its keep
#
# Goal: best FH rotation we can achieve while keeping CNN in the architecture
# (CNN is required for conference submission per user 2026-05-19).
#
# Recipe (vs v22):
#   - SAME: DINOv2-S, IEF 3-iter, residual rot, combined loss, frozen DINO
#   - SAME: no InterHand rotation supervision (proven to hurt across v26-v29)
#   - NEW : --gate-fusion (per-joint gate; self-diagnoses CNN usefulness)
#   - NEW : --lambda-aux-2d 0.5 (forces DINO to learn hand structure via 2D prediction)
#   - NEW : 150 epochs (v22 ran 49/200, was still slowly improving when killed)
#   - NEW : Phase 2 → epoch 100 (longer fusion+rot training)
#   - NEW : all 6 audit bug fixes (2026-05-19) carried over
#
# What the gate tells us:
#   - gate values > 0.5 at convergence  → CNN actively used, ship hybrid
#   - gate values ≈ 0.3                 → modest CNN contribution
#   - gate values < 0.1                 → CNN useless (paper: "negative result, GCN-only
#                                         suffices; we report the failure mode")
#
# Decision criteria at epoch 50 (~6h):
#   best_rot_fh < 13.0° → ship as v30, paper-headline model
#   best_rot_fh < 13.48° → marginal win, document in ablation table
#   best_rot_fh ≥ 13.48° → v22 ceiling unbreakable from this architecture; pivot to
#                          (1) Korean test data, (2) MoCap-quality 2D detector input

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
TAG="hybrid_v30_gate_aux"
GPU="${1:-1}"

echo "=== Launching v30 (gate fusion + aux 2D + audit fixes, 150 ep) on GPU $GPU ==="
echo "  Init: $CHECKPOINT (must IMPROVE on rot=13.48°)"
echo "  Key: --gate-fusion --lambda-aux-2d 0.5 --ih-rot-weight 0"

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
    --gate-fusion \
    --lambda-aux-2d 0.5 \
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
echo "Monitor gate values:"
echo "  grep 'gate' outputs/logs/${TAG}.log | tail -20"
echo "Decision at epoch 50 (~6h): check 'rot_err_fh' in checkpoint vs v22's 13.48°"
