#!/bin/bash
# Ablation: M10d-style training but with STANDARD MANO template (not Korean).
# Tests the contribution of the Korean MANO template alone.
# Fires after M10d finishes so we have GPU0 free.
cd /home/user/Documents/Handpose_project

echo "[$(date)] No-Korean-MANO ablation watcher started."

# Wait for M10d to finish
echo "[$(date)] Waiting for M10d to finish..."
while pgrep -f 'tag hybrid_m10d_combined' > /dev/null; do
    sleep 60
done

# Also wait for any leftover M10c (defensive)
while pgrep -f 'tag hybrid_m10c_fh_fight' > /dev/null; do
    sleep 60
done

echo "[$(date)] All trainings done. Sleeping 60s for GPU release."
sleep 60

# Get AIHub HaMeR teacher (chain should have extracted it)
AIHUB_HJ="data/hamer_ft_korean_aihub_joints.npy"
if [ ! -f "$AIHUB_HJ" ]; then
    echo "[$(date)] WARN: $AIHUB_HJ missing — ablation won't have Korean teacher (still valid ablation)"
fi

# Use M10c as init (same as M10d) so this is a clean "swap only the template" ablation
INIT_CKPT="models/semgcn_hybrid_m10c_fh_fight_best_rot.pth"
if [ ! -f "$INIT_CKPT" ]; then
    INIT_CKPT="models/semgcn_hybrid_m10_max_best_rot.pth"
    echo "[$(date)] WARN: M10c best missing, using M10 as init"
fi
echo "[$(date)] Ablation init: $INIT_CKPT"

# Launch ablation training: identical to M10d but --mano-template standard
echo "[$(date)] Launching M10d-no-KoreanMANO ablation..."

HAMER_ARGS="--hamer-joints-path data/hamer_train_joints_finetuned.npy --lambda-pos-distill 6.0"
if [ -f "$AIHUB_HJ" ]; then
    HAMER_ARGS="$HAMER_ARGS --hamer-joints-aihub $AIHUB_HJ"
fi

nohup env CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
  --tag hybrid_m10d_noKoreanMANO --init-from "$INIT_CKPT" \
  --aihub-data-dir data/aihub_korean_train_150k --no-interhand \
  --cnn-backbone dinov2_s --dino-unfreeze-blocks 6 --img-proj-dim 192 \
  --freeze-cnn-epochs 0 --clip-gcn 200 \
  --lambda-z 1.0 --lambda-tip 1.0 --lambda-pip 2.0 \
  --lambda-rot 5.0 --use-weighted-rot --rot-all-high \
  --lambda-fk 2.0 --lambda-bmc 2.0 --lambda-vertex 0.3 \
  --ih-rot-weight 0 --wrist-rot-weight 0 \
  --rot-loss-type combined --ief-iters 6 --residual-rot --focal-rot \
  $HAMER_ARGS \
  --hamer-pseudo data/hamer_train_rotations_corrected_hmfix.npy --lambda-distill 1.0 \
  --lambda-reproj-2d 0.5 --lambda-laplacian 0.05 \
  --mano-template models/standard_mano_template.npz \
  --lr-gcn 1e-5 --lr-cnn 1e-6 --lr-fusion 3e-5 \
  --phase2-epoch 0 --phase3-epoch 0 \
  --lr-gcn-p2 1e-5 --lr-cnn-p2 1e-6 --lr-fusion-p2 3e-5 \
  --batch-size 64 --epochs 15 --wd-fusion 0 \
  > outputs/logs/hybrid_m10d_noKoreanMANO.log 2>&1 &
ABL_PID=$!
echo "[$(date)] Ablation launched PID $ABL_PID"
echo "  Init: $INIT_CKPT"
echo "  Template: standard_mano_template.npz (NOT Korean)"
echo "  Epochs: 15  ETA: ~3h"

# Wait + eval
wait $ABL_PID
echo "[$(date)] Ablation training done. Evaluating on Korean test..."

ABL_CKPT="models/semgcn_hybrid_m10d_noKoreanMANO_best_rot.pth"
if [ -f "$ABL_CKPT" ]; then
    # Joint eval
    env CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/eval_on_korean_test.py \
        --checkpoint "$ABL_CKPT" \
        > outputs/logs/m10d_noKoreanMANO_korean.log 2>&1

    # Note: mesh eval uses the model's prediction → Korean LBS in eval pipeline (NOT training template).
    # So even with standard MANO training, the mesh metric compares against Korean GT mesh.

    echo ""
    echo "[$(date)] === ABLATION RESULT ==="
    echo "--- M10d (NO Korean MANO) Korean joint eval ---"
    grep -E "PA-MPJPE|Raw MPJPE" outputs/logs/m10d_noKoreanMANO_korean.log | head -3
else
    echo "[$(date)] ERROR: ablation ckpt missing"
fi
echo "[$(date)] Ablation chain complete."
