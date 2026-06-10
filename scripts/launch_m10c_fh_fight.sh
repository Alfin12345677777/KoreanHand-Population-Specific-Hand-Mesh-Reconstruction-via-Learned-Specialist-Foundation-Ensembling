#!/bin/bash
# M10c — Fight FreiHAND: unfreeze GCN + Z/tip supervision + drop PA-align on distill
# Init from M10 best to preserve rotation gains.
# Run on GPU0 (free now). M10b chain will wait for GPU0 (sequential).
cd /home/user/Documents/Handpose_project

echo "[$(date)] Launching M10c (FH fight)..."

nohup env CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
  --tag hybrid_m10c_fh_fight --init-from models/semgcn_hybrid_m10_max_best_rot.pth \
  --aihub-data-dir data/aihub_korean_train_150k --no-interhand \
  --cnn-backbone dinov2_s --dino-unfreeze-blocks 6 --img-proj-dim 192 \
  --freeze-cnn-epochs 0 --clip-gcn 200 \
  --lambda-z 1.0 --lambda-tip 1.0 --lambda-pip 2.0 \
  --lambda-rot 5.0 --use-weighted-rot --rot-all-high \
  --lambda-fk 2.0 --lambda-bmc 2.0 --lambda-vertex 0.3 \
  --ih-rot-weight 0 --wrist-rot-weight 0 \
  --rot-loss-type combined --ief-iters 6 --residual-rot --focal-rot \
  --hamer-joints-path data/hamer_train_joints_finetuned.npy --lambda-pos-distill 5.0 \
  --hamer-pseudo data/hamer_train_rotations_corrected_hmfix.npy --lambda-distill 0.5 \
  --lambda-reproj-2d 0.5 --lambda-laplacian 0.05 \
  --lr-gcn 0 --lr-cnn 1e-6 --lr-fusion 5e-5 \
  --phase2-epoch 2 --phase3-epoch 0 \
  --lr-gcn-p2 5e-5 --lr-cnn-p2 1e-6 --lr-fusion-p2 5e-5 \
  --batch-size 64 --epochs 25 --wd-fusion 0 \
  > outputs/logs/hybrid_m10c_fh_fight.log 2>&1 &

M10C_PID=$!
echo "[$(date)] M10c launched PID $M10C_PID (GPU0)"
echo "  Init: models/semgcn_hybrid_m10_max_best_rot.pth (rotation gains preserved)"
echo "  Changes from M10:"
echo "    --lambda-z 0 -> 1.0     (Z/depth supervision on)"
echo "    --lambda-tip 0 -> 1.0   (fingertip supervision on)"
echo "    --lambda-pip 1.0 -> 2.0 (PIP supervision up)"
echo "    --lr-gcn 0 -> 5e-5      (GCN unfrozen via phase2-epoch warmup)"
echo "    + --lambda-laplacian 0.05  (new mesh smoothness)"
echo "    + drop --pos-distill-pa-align (HaMeR distill teaches absolute depth)"
echo "  Phase 1 (ep 0-2): GCN frozen, fusion/DINO continue M10 training"
echo "  Phase 2 (ep 2-25): GCN unfreezes at LR 5e-5"
echo "  Epochs: 25  ETA: ~5h"
echo "Log: outputs/logs/hybrid_m10c_fh_fight.log"

# After M10c finishes, eval on FreiHAND
( wait $M10C_PID
  echo "[$(date)] M10c done. Running FreiHAND eval..."
  M10C_CKPT="models/semgcn_hybrid_m10c_fh_fight_best_rot.pth"
  if [ -f "$M10C_CKPT" ]; then
      env CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/freihand_submit.py \
          --checkpoint "$M10C_CKPT" \
          --output outputs/freihand_pred_m10c.json \
          --batch-size 32 \
          > outputs/logs/freihand_eval_m10c.log 2>&1
      echo "[$(date)] M10c FH eval done."
  else
      echo "[$(date)] WARNING: M10c best ckpt missing"
  fi
) &
WATCHER_PID=$!
echo "[$(date)] FH-eval watcher PID $WATCHER_PID"
