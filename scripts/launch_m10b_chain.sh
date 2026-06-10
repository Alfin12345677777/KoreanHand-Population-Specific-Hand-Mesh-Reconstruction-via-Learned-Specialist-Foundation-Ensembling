#!/bin/bash
# Auto-chain: wait for M10 + HaMeR-extended → extract HaMeR-ep8 preds → launch M10b
cd /home/user/Documents/Handpose_project

echo "[$(date)] Waiting for M10 + HaMeR-extended to finish..."
while pgrep -f 'tag hybrid_m10_max' > /dev/null || pgrep -f 'finetune_hamer_extended' > /dev/null; do
    sleep 60
    M10_ALIVE=$(pgrep -f 'tag hybrid_m10_max' | wc -l)
    HFT_ALIVE=$(pgrep -f 'finetune_hamer_extended' | wc -l)
    echo "[$(date)] M10 procs: $M10_ALIVE  HaMeR-ext procs: $HFT_ALIVE"
done

echo "[$(date)] Both done. Sleeping 30s for GPU release..."
sleep 30

HAMER_CKPT="models/hamer_head_finetuned_korean_ep8.ckpt"
if [ ! -f "$HAMER_CKPT" ]; then
    HAMER_CKPT="models/hamer_head_finetuned_korean_ep3.ckpt"
    echo "[$(date)] ep8 not found, using ep3"
fi
echo "[$(date)] Using HaMeR teacher: $HAMER_CKPT"

echo "[$(date)] Extracting HaMeR predictions on AIHub..."
env CUDA_VISIBLE_DEVICES=0 hamer_venv/bin/python scripts/extract_hamer_aihub_predictions.py \
    --ckpt "$HAMER_CKPT" \
    --out-joints data/hamer_ft_korean_aihub_joints.npy \
    --out-rot data/hamer_ft_korean_aihub_rotations.npy \
    > outputs/logs/hamer_extract_aihub.log 2>&1

if [ ! -f "data/hamer_ft_korean_aihub_joints.npy" ]; then
    echo "[$(date)] ERROR: HaMeR extraction failed. Aborting M10b launch."
    tail -20 outputs/logs/hamer_extract_aihub.log
    exit 1
fi

M10_CKPT="models/semgcn_hybrid_m10_max_best_rot.pth"
if [ ! -f "$M10_CKPT" ]; then
    echo "[$(date)] M10 ckpt not found, using M8 instead"
    M10_CKPT="models/semgcn_hybrid_m8_fresh_rot_best_rot.pth"
fi

echo "[$(date)] Launching M10b..."
HJ="data/hamer_ft_korean_aihub_joints.npy"
HR_FH="data/hamer_train_rotations_corrected_hmfix.npy"

nohup env CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
  --tag hybrid_m10b_hamer_distill --init-from "$M10_CKPT" \
  --aihub-data-dir data/aihub_korean_train_150k --no-interhand \
  --cnn-backbone dinov2_s --dino-unfreeze-blocks 6 --img-proj-dim 192 \
  --freeze-cnn-epochs 0 --clip-gcn 200 \
  --lambda-z 0 --lambda-tip 0 --lambda-pip 1.0 \
  --lambda-rot 5.0 --use-weighted-rot --rot-all-high \
  --lambda-fk 2.0 --lambda-bmc 2.0 --lambda-vertex 0.3 \
  --ih-rot-weight 0 --wrist-rot-weight 0 \
  --rot-loss-type combined --ief-iters 6 --residual-rot --focal-rot \
  --hamer-joints-path "$HJ" --lambda-pos-distill 8.0 --pos-distill-pa-align \
  --hamer-pseudo "$HR_FH" --lambda-distill 2.0 \
  --lambda-reproj-2d 0.5 --lambda-laplacian 0.05 \
  --lr-gcn 0 --lr-cnn 1e-6 --lr-fusion 5e-5 \
  --phase2-epoch 1 --phase3-epoch 0 \
  --lr-gcn-p2 2e-6 --lr-cnn-p2 1e-6 --lr-fusion-p2 5e-5 \
  --batch-size 64 --epochs 25 --wd-fusion 0 \
  > outputs/logs/hybrid_m10b_hamer_distill.log 2>&1 &

M10B_PID=$!
echo "[$(date)] M10b launched with PID $M10B_PID"
echo "  Init: $M10_CKPT"
echo "  HaMeR teacher joints: $HJ"
echo "  Epochs: 25"
echo "Log: outputs/logs/hybrid_m10b_hamer_distill.log"
echo "ETA: ~6 hours"

# Run FreiHAND eval on M10 NOW (in background, GPU0 already free from M10 finishing)
echo "[$(date)] Running FreiHAND test eval on M10 best ckpt..."
env CUDA_VISIBLE_DEVICES=1 my_venv/bin/python scripts/freihand_submit.py \
    --checkpoint "$M10_CKPT" \
    --output outputs/freihand_pred_m10.json \
    --batch-size 32 \
    > outputs/logs/freihand_eval_m10.log 2>&1 &
FH_M10_PID=$!
echo "[$(date)] FreiHAND eval on M10 launched: PID $FH_M10_PID"

# Wait for M10b to finish, then eval M10b on FreiHAND
echo "[$(date)] Waiting for M10b to finish before final FreiHAND eval..."
wait $M10B_PID
echo "[$(date)] M10b finished. Running FreiHAND eval on M10b best ckpt..."
M10B_CKPT="models/semgcn_hybrid_m10b_hamer_distill_best_rot.pth"
if [ -f "$M10B_CKPT" ]; then
    env CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/freihand_submit.py \
        --checkpoint "$M10B_CKPT" \
        --output outputs/freihand_pred_m10b.json \
        --batch-size 32 \
        > outputs/logs/freihand_eval_m10b.log 2>&1
    echo "[$(date)] FreiHAND M10b eval done. Check outputs/logs/freihand_eval_m10b.log"
else
    echo "[$(date)] WARNING: $M10B_CKPT missing — skipping M10b FH eval"
fi
echo "[$(date)] Chain complete."
