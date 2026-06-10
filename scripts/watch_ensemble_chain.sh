#!/bin/bash
# Watch for HaMeR-ext + M10c to die, then run HaMeR FH extraction + ensemble.
cd /home/user/Documents/Handpose_project

echo "[$(date)] ENSEMBLE chain watcher started."
echo "[$(date)] Waiting for HaMeR-ext to finish..."
while pgrep -f 'finetune_hamer_extended' > /dev/null; do
    sleep 60
done
echo "[$(date)] HaMeR-ext done. Sleeping 30s for GPU release."
sleep 30

# Pick best HaMeR ckpt (prefer ep8, fallback ep7, ep6, etc.)
HAMER_CKPT=""
for ep in 8 7 6 5 4 3; do
    if [ -f "models/hamer_head_finetuned_korean_ep${ep}.ckpt" ]; then
        HAMER_CKPT="models/hamer_head_finetuned_korean_ep${ep}.ckpt"
        echo "[$(date)] Using HaMeR ckpt: $HAMER_CKPT"
        break
    fi
done

# Extract HaMeR predictions on FH eval (GPU1 free at this point)
echo "[$(date)] Extracting HaMeR predictions on FreiHAND eval..."
env CUDA_VISIBLE_DEVICES=1 hamer_venv/bin/python scripts/extract_hamer_freihand_predictions.py \
    --ckpt "$HAMER_CKPT" \
    --out-prefix data/hamer_freihand_eval \
    > outputs/logs/hamer_extract_freihand.log 2>&1
echo "[$(date)] HaMeR FH extraction done. Tail:"
tail -10 outputs/logs/hamer_extract_freihand.log

# Wait for M10c to finish
echo "[$(date)] Waiting for M10c to finish..."
while pgrep -f 'tag hybrid_m10c_fh_fight' > /dev/null; do
    sleep 60
done
echo "[$(date)] M10c done. Waiting 60s for ckpt flush + GPU release..."
sleep 60

# M10c FH eval should already be running via watch_m10c_fh_eval.sh
# Wait for its output file
for try in 1 2 3 4 5 6 7 8 9 10; do
    if [ -f "outputs/freihand_pred_m10c.json" ]; then
        break
    fi
    echo "[$(date)] Waiting for outputs/freihand_pred_m10c.json (try $try/10)"
    sleep 60
done

# Ensemble!
echo "[$(date)] Running ensemble: M10c + HaMeR-FT..."
my_venv/bin/python scripts/ensemble_freihand.py \
    --our-pred outputs/freihand_pred_m10c.json \
    --hamer-prefix data/hamer_freihand_eval \
    --label "M10c + HaMeR-FT-Korean-ep_latest" \
    > outputs/logs/ensemble_freihand.log 2>&1

echo ""
echo "[$(date)] === ENSEMBLE RESULT ==="
cat outputs/logs/ensemble_freihand.log
echo "[$(date)] ENSEMBLE chain complete."
