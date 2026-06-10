#!/bin/bash
# M10d chain — best-of-both: M10c FH features + Korean HaMeR-FT teacher.
# Replaces the old M10b chain (which had a shape-assert bug).
cd /home/user/Documents/Handpose_project

echo "[$(date)] M10d chain started."

# 1. Wait for HaMeR-ext to finish (we need ep8 ckpt for AIHub teacher extraction)
echo "[$(date)] Waiting for HaMeR-ext to finish..."
while pgrep -f 'finetune_hamer_extended' > /dev/null; do
    sleep 60
done
echo "[$(date)] HaMeR-ext done. Sleeping 30s for ckpt flush."
sleep 30

# 2. Pick best HaMeR ckpt
HAMER_CKPT=""
for ep in 8 7 6 5 4 3; do
    if [ -f "models/hamer_head_finetuned_korean_ep${ep}.ckpt" ]; then
        HAMER_CKPT="models/hamer_head_finetuned_korean_ep${ep}.ckpt"
        echo "[$(date)] Using HaMeR teacher: $HAMER_CKPT"
        break
    fi
done

# 3. Extract HaMeR-FT-Korean predictions on AIHub (GPU1 should be free now)
AIHUB_HJ="data/hamer_ft_korean_aihub_joints.npy"
if [ ! -f "$AIHUB_HJ" ]; then
    echo "[$(date)] Extracting HaMeR-FT predictions on AIHub..."
    env CUDA_VISIBLE_DEVICES=1 hamer_venv/bin/python scripts/extract_hamer_aihub_predictions.py \
        --ckpt "$HAMER_CKPT" \
        --out-joints "$AIHUB_HJ" \
        --out-rot data/hamer_ft_korean_aihub_rotations.npy \
        > outputs/logs/hamer_extract_aihub.log 2>&1
    echo "[$(date)] AIHub HaMeR extraction done."
fi

if [ ! -f "$AIHUB_HJ" ]; then
    echo "[$(date)] ERROR: AIHub HaMeR joints missing. Aborting."
    tail -20 outputs/logs/hamer_extract_aihub.log
    exit 1
fi

# 4. Extract HaMeR predictions on FreiHAND eval (for ensemble)
if [ ! -f "data/hamer_freihand_eval_joints.npy" ]; then
    echo "[$(date)] Extracting HaMeR-FT predictions on FreiHAND eval..."
    env CUDA_VISIBLE_DEVICES=1 hamer_venv/bin/python scripts/extract_hamer_freihand_predictions.py \
        --ckpt "$HAMER_CKPT" \
        --out-prefix data/hamer_freihand_eval \
        > outputs/logs/hamer_extract_freihand.log 2>&1
    echo "[$(date)] FH HaMeR extraction done."
fi

# 5. Wait for M10c to finish
echo "[$(date)] Waiting for M10c to finish..."
while pgrep -f 'tag hybrid_m10c_fh_fight' > /dev/null; do
    sleep 60
done
echo "[$(date)] M10c done. Sleeping 60s for ckpt flush + GPU release."
sleep 60

# 6. Pick best M10c ckpt as init for M10d
M10C_CKPT="models/semgcn_hybrid_m10c_fh_fight_best_rot.pth"
if [ ! -f "$M10C_CKPT" ]; then
    echo "[$(date)] M10c best ckpt missing — fallback to M10."
    M10C_CKPT="models/semgcn_hybrid_m10_max_best_rot.pth"
fi
echo "[$(date)] M10d init: $M10C_CKPT"

# 7. Launch M10d — best of both: M10c init + FH HaMeR teacher + Korean HaMeR-FT teacher
echo "[$(date)] Launching M10d (best-of-both)..."
nohup env CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
  --tag hybrid_m10d_combined --init-from "$M10C_CKPT" \
  --aihub-data-dir data/aihub_korean_train_150k --no-interhand \
  --cnn-backbone dinov2_s --dino-unfreeze-blocks 6 --img-proj-dim 192 \
  --freeze-cnn-epochs 0 --clip-gcn 200 \
  --lambda-z 1.0 --lambda-tip 1.0 --lambda-pip 2.0 \
  --lambda-rot 5.0 --use-weighted-rot --rot-all-high \
  --lambda-fk 2.0 --lambda-bmc 2.0 --lambda-vertex 0.3 \
  --ih-rot-weight 0 --wrist-rot-weight 0 \
  --rot-loss-type combined --ief-iters 6 --residual-rot --focal-rot \
  --hamer-joints-path data/hamer_train_joints_finetuned.npy \
  --hamer-joints-aihub "$AIHUB_HJ" \
  --lambda-pos-distill 6.0 \
  --hamer-pseudo data/hamer_train_rotations_corrected_hmfix.npy --lambda-distill 1.0 \
  --lambda-reproj-2d 0.5 --lambda-laplacian 0.05 \
  --lr-gcn 1e-5 --lr-cnn 1e-6 --lr-fusion 3e-5 \
  --phase2-epoch 0 --phase3-epoch 0 \
  --lr-gcn-p2 1e-5 --lr-cnn-p2 1e-6 --lr-fusion-p2 3e-5 \
  --batch-size 64 --epochs 15 --wd-fusion 0 \
  > outputs/logs/hybrid_m10d_combined.log 2>&1 &
M10D_PID=$!
echo "[$(date)] M10d launched PID $M10D_PID"
echo "  Init: $M10C_CKPT"
echo "  FH teacher: data/hamer_train_joints_finetuned.npy"
echo "  Korean teacher: $AIHUB_HJ"
echo "  Epochs: 15 (short — strong init from M10c)"
echo "  ETA: ~3h"

# 8. Wait for M10d → run FH eval + Korean eval + ensemble
wait $M10D_PID
echo "[$(date)] M10d finished. Running evaluations..."

M10D_CKPT="models/semgcn_hybrid_m10d_combined_best_rot.pth"
if [ -f "$M10D_CKPT" ]; then
    # FH solo
    env CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/freihand_submit.py \
        --checkpoint "$M10D_CKPT" \
        --output outputs/freihand_pred_m10d.json \
        --batch-size 32 \
        > outputs/logs/freihand_eval_m10d.log 2>&1
    echo "[$(date)] M10d FH solo eval done."

    # Korean joint eval
    env CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/eval_on_korean_test.py \
        --checkpoint "$M10D_CKPT" \
        > outputs/logs/m10d_korean_joints.log 2>&1
    echo "[$(date)] M10d Korean joint eval done."

    # FH ensemble (HaMeR + M10d)
    my_venv/bin/python scripts/ensemble_freihand.py \
        --our-pred outputs/freihand_pred_m10d.json \
        --hamer-prefix data/hamer_freihand_eval \
        --label "M10d + HaMeR-FT-Korean ensemble" \
        > outputs/logs/ensemble_m10d.log 2>&1
    echo "[$(date)] M10d ensemble eval done."

    echo ""
    echo "[$(date)] === FINAL RESULTS ==="
    echo "--- M10d FH solo ---"
    grep -E "PA-MPJPE|Raw MPJPE|PA-MPVPE" outputs/logs/freihand_eval_m10d.log | head -5
    echo "--- M10d Korean joints ---"
    grep -E "PA-MPJPE|Raw MPJPE" outputs/logs/m10d_korean_joints.log | head -3
    echo "--- M10d + HaMeR ensemble FH ---"
    tail -10 outputs/logs/ensemble_m10d.log
fi
echo "[$(date)] M10d chain COMPLETE."
