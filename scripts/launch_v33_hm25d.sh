#!/bin/bash
# v33 — v32 recipe + 2.5D heatmap regression + bone-direction term in aux_3d
#
# Two NEW techniques layered on v32 (which is itself v31 + aux_3d):
#
#   1. 2.5D heatmap regression head (Iqbal et al., ECCV'18)
#      Per joint, predict (a) softmax-normalized heatmap H ∈ R^{16×16} over the
#      DINOv2 spatial grid, (b) scalar relative depth d.
#      Soft-argmax converts heatmap → continuous (u,v) ∈ [0,1]².
#      Loss = L1((u,v), GT_norm_2d) + 0.5 * L1(depth, GT_z / 100mm)
#      Why: spatially-grounded supervision is more learnable than abstract (u,v)
#      regression. Forces DINO to learn precise spatial localization.
#
#   2. Bone-direction term added inside aux_3d_loss (v32's auxiliary 3D head)
#      Bone vector v_b = pred_3d[child] - pred_3d[parent] for 20 finger bones.
#      Term: 1 - cos(v_b_pred, v_b_gt), averaged over 20 bones.
#      Why: forces predicted 3D to have correct finger geometry, not just
#      correct per-joint position.
#
# NOT included (per diagnosis):
#   - HaMeR distillation. Diagnosed why it failed: hamer_sample_err averages
#     32.7° (HaMeR disagrees with FreiHAND GT by 33°). Using HaMeR as a teacher
#     when teacher is worse than student pulls model toward worse predictions.
#     Need a better teacher (HandOS / HandOccNet pretrained) to revisit.
#
# Decision criteria at epoch 50 (~6h):
#   v33 best rot_fh < 12.5°  → big win, paper-headline ready
#   v33 best rot_fh < 13.0°  → modest improvement, include in ablation
#   v33 best rot_fh < 13.48° → same trajectory as v22, keep training
#   v33 best rot_fh >= 13.5° → no improvement, ship v22+v30 ensemble

set -e
cd "$(dirname "$0")/.."

CHECKPOINT="models/semgcn_hybrid_v22_dino_vertex_best_rot.pth"
TAG="hybrid_v33_hm25d"
GPU="${1:-0}"

echo "=== Launching v33 (v32 recipe + 2.5D heatmap + bone-direction aux) on GPU $GPU ==="
echo "  Init: $CHECKPOINT (must IMPROVE on rot=13.48°)"
echo "  Key new: --lambda-hm25d 0.5 --lambda-aux-3d-bone 10.0"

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
echo "Watch new loss terms: grep -E 'aux3d=|hm25d=' outputs/logs/${TAG}.log | tail -10"
echo "Decision at epoch 50 (~6h): check rot_err_fh in checkpoint vs v22's 13.48°"
