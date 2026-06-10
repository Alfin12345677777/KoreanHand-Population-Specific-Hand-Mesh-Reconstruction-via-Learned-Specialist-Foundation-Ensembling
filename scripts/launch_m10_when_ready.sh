#!/bin/bash
# Auto-launch M10 the moment M_FH frees GPU 0.
cd /home/user/Documents/Handpose_project

echo "[$(date)] Waiting for M_FH to finish on GPU 0..."
while pgrep -f 'tag m_fh_from_m9' > /dev/null; do
    sleep 60
    echo "[$(date)] M_FH still running, waiting..."
done

echo "[$(date)] M_FH finished. Sleeping 30s for GPU release..."
sleep 30

CKPT="models/semgcn_hybrid_m8_fresh_rot_best_rot.pth"
HJ="data/hamer_train_joints_finetuned.npy"
HR="data/hamer_train_rotations_corrected_hmfix.npy"

nohup env CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
  --tag hybrid_m10_max --init-from "$CKPT" \
  --aihub-data-dir data/aihub_korean_train_150k --no-interhand \
  --cnn-backbone dinov2_s --dino-unfreeze-blocks 6 --img-proj-dim 192 \
  --freeze-cnn-epochs 0 --clip-gcn 200 \
  --lambda-z 0 --lambda-tip 0 --lambda-pip 1.0 \
  --lambda-rot 5.0 --use-weighted-rot --rot-all-high \
  --lambda-fk 2.0 --lambda-bmc 2.0 --lambda-vertex 0.2 \
  --ih-rot-weight 0 --wrist-rot-weight 0 \
  --rot-loss-type combined --ief-iters 5 --residual-rot --focal-rot \
  --hamer-joints-path "$HJ" --lambda-pos-distill 5.0 --pos-distill-pa-align \
  --hamer-pseudo "$HR" --lambda-distill 0.5 --lambda-reproj-2d 0.5 \
  --lr-gcn 0 --lr-cnn 1e-6 --lr-fusion 1e-4 \
  --phase2-epoch 1 --phase3-epoch 0 \
  --lr-gcn-p2 2e-6 --lr-cnn-p2 1e-6 --lr-fusion-p2 1e-4 \
  --batch-size 64 --epochs 40 --wd-fusion 0 \
  > outputs/logs/hybrid_m10_max.log 2>&1 &

M10_PID=$!
echo "[$(date)] M10 launched with PID $M10_PID"
echo "  Init from: M8 best_rot (best mesh model)"
echo "  DINO blocks unfrozen: 6 (was 4)"
echo "  IEF iters: 5 (was 3)"
echo "  img_proj_dim: 192 (was 128)"
echo "  Weights: ALL-HIGH"
echo "  lambda_vertex: 0.2"
echo "  Epochs: 40"
echo "Log: outputs/logs/hybrid_m10_max.log"
echo "ETA: ~9 hours"
