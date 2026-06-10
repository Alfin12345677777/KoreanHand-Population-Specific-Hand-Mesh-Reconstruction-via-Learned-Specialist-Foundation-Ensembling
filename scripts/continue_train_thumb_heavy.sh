#!/bin/bash
# continue_train_thumb_heavy.sh
# ==============================
# Continue-training M8 specialist with HEAVY thumb-joint rotation loss
# weights. The aim is to push the under-rotated thumb CMC (joint 13)
# toward correct abduction without changing the rest of the model.
#
# Strategy:
#  - Init from existing M8 checkpoint (preserves 7.28/6.09 baseline)
#  - Custom JOINT_ROT_WEIGHTS table with 4-5x weight on thumb CMC
#  - Short (5-epoch) continued training so we don't drift from headline
#  - Save to a SEPARATE checkpoint (M8 stays untouched as fallback)
#
# Output:
#   models/semgcn_hybrid_m8_thumbfix_best_rot.pth
#   outputs/logs/thumb_finetune_train.log

cd /home/user/Documents/Handpose_project
mkdir -p outputs/logs

THRESHOLD_FREE_MIB=14000
POLL_SECONDS=120
echo "[$(date)] Thumb-finetune launcher started — polling for free GPU"
while true; do
    free_mem=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    chosen_gpu=-1; idx=0
    while IFS= read -r line; do
        line_clean=$(echo "$line" | tr -d ' ')
        if [ "$line_clean" -ge "$THRESHOLD_FREE_MIB" ] 2>/dev/null; then chosen_gpu=$idx; break; fi
        idx=$((idx+1))
    done <<< "$free_mem"
    if [ "$chosen_gpu" -ge 0 ]; then
        echo "[$(date)] GPU $chosen_gpu has enough memory. Launching."
        break
    fi
    echo "[$(date)] GPUs busy. Free mem (MiB): $free_mem"
    sleep "$POLL_SECONDS"
done

echo "[$(date)] === Thumb-heavy continued training (5 epochs) ==="
CUDA_VISIBLE_DEVICES="$chosen_gpu" my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
  --tag hybrid_m8_thumbfix \
  --init-from models/semgcn_hybrid_m8_fresh_rot_best_rot.pth \
  --aihub-data-dir data/aihub_korean_train_150k --no-interhand \
  --cnn-backbone dinov2_s --dino-unfreeze-blocks 6 --img-proj-dim 192 \
  --freeze-cnn-epochs 0 --clip-gcn 200 \
  --lambda-z 0 --lambda-tip 0 --lambda-pip 1.0 \
  --lambda-rot 6.0 --use-weighted-rot --rot-thumb-heavy \
  --lambda-fk 2.0 --lambda-bmc 2.0 --lambda-vertex 0.3 \
  --ih-rot-weight 0 --wrist-rot-weight 0 \
  --rot-loss-type combined --ief-iters 5 --residual-rot --focal-rot \
  --hamer-joints-path data/hamer_train_joints_finetuned.npy \
  --lambda-pos-distill 1.0 --pos-distill-pa-align \
  --hamer-pseudo data/hamer_train_rotations_corrected_hmfix.npy \
  --lambda-distill 0.5 \
  --lambda-reproj-2d 0.5 --lambda-laplacian 0.05 \
  --safety-rot-margin 20.0 \
  --lr-gcn 0 --lr-cnn 5e-7 --lr-fusion 1e-5 \
  --phase2-epoch 1 --phase3-epoch 0 \
  --lr-gcn-p2 0 --lr-cnn-p2 5e-7 --lr-fusion-p2 1e-5 \
  --batch-size 64 --epochs 5 --wd-fusion 0 \
  > outputs/logs/thumb_finetune_train.log 2>&1

ec=$?
echo "[$(date)] Training exit: $ec"
if [ "$ec" -ne 0 ]; then
    echo "FAILED" > outputs/thumb_finetune_done.flag
    tail -40 outputs/logs/thumb_finetune_train.log
    exit $ec
fi

echo "[$(date)] === Evaluating thumb-fixed checkpoint ==="
CUDA_VISIBLE_DEVICES="$chosen_gpu" my_venv/bin/python scripts/eval_thumb_finetune.py \
    > outputs/logs/thumb_finetune_eval.log 2>&1

echo "DONE" > outputs/thumb_finetune_done.flag
echo "[$(date)] Pipeline complete."
