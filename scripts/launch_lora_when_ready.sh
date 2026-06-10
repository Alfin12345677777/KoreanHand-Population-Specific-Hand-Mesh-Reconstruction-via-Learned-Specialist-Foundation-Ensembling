#!/bin/bash
# Autonomous launcher: wait for GPU memory to free, then run LoRA-HaMeR
# fine-tuning + evaluation. Survives terminal disconnect (nohup + setsid).
#
# Usage:
#   nohup bash scripts/launch_lora_when_ready.sh > outputs/logs/lora_launcher.log 2>&1 &
#
# Behavior:
#   1. Poll every 60s until a GPU has ≥18 GB free memory
#   2. Launch LoRA-HaMeR training on that GPU (8 epochs, ~6h)
#   3. When training completes, launch evaluation
#   4. Write final summary to outputs/lora_done.flag

cd /home/user/Documents/Handpose_project
mkdir -p outputs/logs

THRESHOLD_FREE_MIB=18000   # Need ~18 GB free for HaMeR + LoRA + batch 16
POLL_SECONDS=120

echo "[$(date)] LoRA launcher started — polling for free GPU (need >${THRESHOLD_FREE_MIB} MiB)"

while true; do
    # Read free memory per GPU
    free_mem=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    # Find first GPU with enough free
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
        echo "[$(date)] GPU $chosen_gpu has enough free memory. Launching training."
        break
    fi
    echo "[$(date)] GPUs busy:"
    echo "$free_mem" | head -5
    sleep "$POLL_SECONDS"
done

# =============================================================================
# Phase 1: LoRA training
# =============================================================================
echo "[$(date)] === PHASE 1: LoRA training (8 epochs, ~6h) ==="
CUDA_VISIBLE_DEVICES="$chosen_gpu" hamer_venv/bin/python \
    scripts/finetune_hamer_head_korean_lora.py \
    > outputs/logs/hamer_lora_korean_train.log 2>&1

train_exit=$?
if [ "$train_exit" -ne 0 ]; then
    echo "[$(date)] TRAINING FAILED with exit code $train_exit"
    echo "FAILED" > outputs/lora_done.flag
    tail -20 outputs/logs/hamer_lora_korean_train.log
    exit $train_exit
fi
echo "[$(date)] Training complete."

# =============================================================================
# Phase 2: Evaluation
# =============================================================================
echo "[$(date)] === PHASE 2: Evaluation ==="
CUDA_VISIBLE_DEVICES="$chosen_gpu" hamer_venv/bin/python \
    scripts/eval_hamer_lora_korean.py \
    > outputs/logs/hamer_lora_korean_eval.log 2>&1

eval_exit=$?
if [ "$eval_exit" -ne 0 ]; then
    echo "[$(date)] EVAL FAILED with exit code $eval_exit"
    echo "EVAL_FAILED" > outputs/lora_done.flag
    tail -30 outputs/logs/hamer_lora_korean_eval.log
    exit $eval_exit
fi

# =============================================================================
# Phase 3: Summary
# =============================================================================
echo "[$(date)] === DONE ==="
echo "DONE" > outputs/lora_done.flag

# Print headline results
echo ""
echo "=== Final LoRA-HaMeR-Korean results ==="
grep -A 20 "HEADLINE" outputs/logs/hamer_lora_korean_eval.log || tail -25 outputs/logs/hamer_lora_korean_eval.log

if [ -f outputs/hamer_lora_korean_eval.json ]; then
    echo ""
    echo "JSON results saved to outputs/hamer_lora_korean_eval.json:"
    cat outputs/hamer_lora_korean_eval.json | head -50
fi

echo ""
echo "[$(date)] LoRA pipeline complete. You can update the paper with results."
