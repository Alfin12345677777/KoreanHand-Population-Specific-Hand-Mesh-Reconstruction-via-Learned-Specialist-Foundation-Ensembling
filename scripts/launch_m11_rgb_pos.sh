#!/bin/bash
# M11 — Add the RGB→joint residual head (--pos-rgb-residual)
# Goal: improve cross-dataset PA-MPJPE (FreiHAND 14, InterHand 11.7) by letting RGB
# contribute to position prediction in addition to landmarks.
# Init from M8 (pos_head_rgb is zero-init so M11 starts identical to M8 numerically).
# Runs on GPU1 in parallel with M10f on GPU0.
cd /home/user/Documents/Handpose_project

echo "[$(date)] Launching M11 — RGB+landmarks joint head experiment..."

nohup env CUDA_VISIBLE_DEVICES=1 my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
  --tag hybrid_m11_rgb_pos \
  --init-from models/semgcn_hybrid_m8_fresh_rot_best_rot.pth \
  --aihub-data-dir data/aihub_korean_train_150k --no-interhand \
  --cnn-backbone dinov2_s --dino-unfreeze-blocks 6 --img-proj-dim 192 \
  --freeze-cnn-epochs 0 --clip-gcn 200 \
  --pos-rgb-residual --lambda-pos-rgb-aux 0.5 \
  --lambda-z 0 --lambda-tip 0 --lambda-pip 1.0 \
  --lambda-rot 5.0 --use-weighted-rot --rot-all-high \
  --lambda-fk 2.0 --lambda-bmc 2.0 --lambda-vertex 0.3 \
  --ih-rot-weight 0 --wrist-rot-weight 0 \
  --rot-loss-type combined --ief-iters 5 --residual-rot --focal-rot \
  --hamer-joints-path data/hamer_train_joints_finetuned.npy \
  --hamer-joints-aihub data/ensemble_aihub_joints.npy \
  --lambda-pos-distill 5.0 --pos-distill-pa-align \
  --hamer-pseudo data/hamer_train_rotations_corrected_hmfix.npy \
  --hamer-pseudo-aihub data/ensemble_aihub_rotations.npy \
  --lambda-distill 1.5 \
  --lambda-reproj-2d 0.5 --lambda-laplacian 0.05 \
  --safety-rot-margin 20.0 \
  --lr-gcn 0 --lr-cnn 1e-6 --lr-fusion 3e-5 \
  --phase2-epoch 2 --phase3-epoch 0 \
  --lr-gcn-p2 0 --lr-cnn-p2 1e-6 --lr-fusion-p2 3e-5 \
  --batch-size 48 --epochs 50 --wd-fusion 0 \
  > outputs/logs/hybrid_m11_rgb_pos.log 2>&1 &

M11_PID=$!
echo "[$(date)] M11 launched PID $M11_PID (GPU1)"
echo "  Init: M8 (pos_head_rgb zero-init, so initial output identical to M8)"
echo "  Key change: --pos-rgb-residual + --lambda-pos-rgb-aux 0.5"
echo "  Goal: pos = pos_landmarks + pos_rgb_residual"
echo "  Batch 48 (vs 64) for GPU1 memory headroom alongside M10f on GPU0"
echo "  ETA: ~5-6h"

# Auto-eval when M11 finishes
( while pgrep -f 'tag hybrid_m11_rgb_pos' > /dev/null; do
      sleep 60
  done
  echo "[$(date)] M11 done. Sleeping 60s for ckpt flush."
  sleep 60
  CKPT="models/semgcn_hybrid_m11_rgb_pos_best_rot.pth"
  if [ -f "$CKPT" ]; then
      echo "[$(date)] Evaluating M11 on Korean test..."
      env CUDA_VISIBLE_DEVICES=1 my_venv/bin/python scripts/eval_on_korean_test.py \
          --checkpoint "$CKPT" > outputs/logs/m11_korean_joints.log 2>&1
      env CUDA_VISIBLE_DEVICES=1 my_venv/bin/python scripts/eval_mesh_korean.py \
          --checkpoint "$CKPT" --n-samples 3000 > outputs/logs/m11_korean_mesh.log 2>&1
      echo "[$(date)] Evaluating M11 cross-dataset..."
      env CUDA_VISIBLE_DEVICES=1 my_venv/bin/python scripts/eval_cross_dataset.py \
          --checkpoint "$CKPT" --out outputs/cross_dataset_m11.json \
          > outputs/logs/m11_cross_dataset.log 2>&1

      echo ""
      echo "[$(date)] === M11 FINAL RESULTS ==="
      echo "--- Korean joints ---"
      grep -E "PA-MPJPE|Raw MPJPE" outputs/logs/m11_korean_joints.log | tail -3
      echo "--- Korean mesh ---"
      grep -E "MPVPE|F@5|F@15" outputs/logs/m11_korean_mesh.log | tail -5
      echo "--- Cross-dataset ---"
      tail -10 outputs/logs/m11_cross_dataset.log
  fi
) > outputs/logs/m11_eval_watcher.log 2>&1 &
echo "[$(date)] M11 eval watcher PID $!"
