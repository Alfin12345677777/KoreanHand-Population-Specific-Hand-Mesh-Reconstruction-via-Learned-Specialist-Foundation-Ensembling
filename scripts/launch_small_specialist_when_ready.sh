#!/bin/bash
# Autonomous launcher for within-corpus population shift experiment.
# Trains a SMALL-hand specialist on small-hand subjects only, then
# evaluates on small-hand test (in-distribution) and large-hand test
# (population-shifted) to test whether the specialist+HaMeR ensemble
# recipe generalizes to within-corpus shifts.

cd /home/user/Documents/Handpose_project
mkdir -p outputs/logs

THRESHOLD_FREE_MIB=14000   # Specialist training fits in ~12GB
POLL_SECONDS=120

echo "[$(date)] Small-specialist launcher started — polling for free GPU"

while true; do
    free_mem=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    chosen_gpu=-1
    idx=0
    while IFS= read -r line; do
        line_clean=$(echo "$line" | tr -d ' ')
        if [ "$line_clean" -ge "$THRESHOLD_FREE_MIB" ] 2>/dev/null; then
            chosen_gpu=$idx
            break
        fi
        idx=$((idx + 1))
    done <<< "$free_mem"

    if [ "$chosen_gpu" -ge 0 ]; then
        echo "[$(date)] GPU $chosen_gpu has enough memory. Launching."
        break
    fi
    echo "[$(date)] GPUs busy. Free mem (MiB): $free_mem"
    sleep "$POLL_SECONDS"
done

# Train SMALL-hand specialist for 30 epochs (~28K frames, similar to M8 recipe)
echo "[$(date)] === PHASE 1: training SMALL-hand specialist (30 epochs, ~3-4h) ==="
CUDA_VISIBLE_DEVICES="$chosen_gpu" my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
  --tag hybrid_small_hand_specialist \
  --init-from models/semgcn_hybrid_m8_fresh_rot_best_rot.pth \
  --aihub-data-dir data/aihub_korean_train_small_hand --no-interhand \
  --cnn-backbone dinov2_s --dino-unfreeze-blocks 6 --img-proj-dim 192 \
  --freeze-cnn-epochs 0 --clip-gcn 200 \
  --lambda-z 0 --lambda-tip 0 --lambda-pip 1.0 \
  --lambda-rot 5.0 --use-weighted-rot --rot-all-high \
  --lambda-fk 2.0 --lambda-bmc 2.0 --lambda-vertex 0.3 \
  --ih-rot-weight 0 --wrist-rot-weight 0 \
  --rot-loss-type combined --ief-iters 5 --residual-rot --focal-rot \
  --hamer-joints-path data/hamer_train_joints_finetuned.npy \
  --lambda-pos-distill 2.0 --pos-distill-pa-align \
  --hamer-pseudo data/hamer_train_rotations_corrected_hmfix.npy \
  --lambda-distill 1.0 \
  --lambda-reproj-2d 0.5 --lambda-laplacian 0.05 \
  --safety-rot-margin 20.0 \
  --lr-gcn 0 --lr-cnn 1e-6 --lr-fusion 2e-5 \
  --phase2-epoch 2 --phase3-epoch 0 \
  --lr-gcn-p2 0 --lr-cnn-p2 1e-6 --lr-fusion-p2 2e-5 \
  --batch-size 64 --epochs 30 --wd-fusion 0 \
  > outputs/logs/small_specialist_train.log 2>&1

train_exit=$?
echo "[$(date)] Training exit code: $train_exit"

if [ "$train_exit" -ne 0 ]; then
    echo "[$(date)] Training failed. Check log."
    echo "FAILED" > outputs/small_specialist_done.flag
    tail -30 outputs/logs/small_specialist_train.log
    exit $train_exit
fi

# Evaluate on the three slices: all 15, small-only, large-only
echo "[$(date)] === PHASE 2: evaluation across hand-size slices ==="
CUDA_VISIBLE_DEVICES="$chosen_gpu" my_venv/bin/python \
    scripts/eval_small_specialist_by_hand_size.py \
    > outputs/logs/small_specialist_eval.log 2>&1

eval_exit=$?
echo "[$(date)] Eval exit code: $eval_exit"

echo "DONE" > outputs/small_specialist_done.flag
echo "[$(date)] Pipeline complete. Results in outputs/small_specialist_results.json"
