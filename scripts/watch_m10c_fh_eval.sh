#!/bin/bash
# Watch for M10c to die, then run FreiHAND eval on the best ckpt.
cd /home/user/Documents/Handpose_project

echo "[$(date)] FH-eval watcher started, polling for M10c process death..."
while pgrep -f 'tag hybrid_m10c_fh_fight' > /dev/null; do
    sleep 120
done

echo "[$(date)] M10c process gone. Sleeping 60s for ckpt flush + GPU release."
sleep 60

M10C_CKPT="models/semgcn_hybrid_m10c_fh_fight_best_rot.pth"
if [ ! -f "$M10C_CKPT" ]; then
    echo "[$(date)] WARNING: $M10C_CKPT missing — M10c likely crashed. Check log."
    tail -20 outputs/logs/hybrid_m10c_fh_fight.log
    exit 1
fi

# Pick whichever GPU is free
GPU_ID=0
if pgrep -f 'hybrid_m10b_hamer_distill' > /dev/null; then
    GPU_ID=1
fi
echo "[$(date)] Running FreiHAND eval on $M10C_CKPT (GPU $GPU_ID)..."
env CUDA_VISIBLE_DEVICES=$GPU_ID my_venv/bin/python scripts/freihand_submit.py \
    --checkpoint "$M10C_CKPT" \
    --output outputs/freihand_pred_m10c.json \
    --batch-size 32 \
    > outputs/logs/freihand_eval_m10c.log 2>&1
echo "[$(date)] M10c FH eval done. Result:"
grep -E "PA-MPJPE|Raw MPJPE|PA-MPVPE" outputs/logs/freihand_eval_m10c.log | tail -5
