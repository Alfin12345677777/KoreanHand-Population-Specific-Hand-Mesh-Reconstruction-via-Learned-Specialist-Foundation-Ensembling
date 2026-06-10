#!/bin/bash
# M10e: init from M8 (the Korean champion at 6.09mm MPVPE)
# Add Korean HaMeR teacher (new signal) + Laplacian smoothness
# DO NOT unfreeze GCN, DO NOT add Z/tip supervision (M10c's mistakes)
cd /home/user/Documents/Handpose_project

echo "[$(date)] Launching M10e — Korean specialist with Korean teacher..."
echo "  Init: M8 (Korean MPVPE 6.09 baseline)"
echo "  New signals vs M8:"
echo "    + --hamer-joints-aihub  (Korean HaMeR-FT-ep8 teacher on AIHub)"
echo "    + --lambda-laplacian 0.05  (new smoothness term)"
echo "    + --lambda-vertex 0.2 -> 0.3 (slight vertex weight bump)"
echo "  Safety changes vs M10d:"
echo "    - --lr-gcn 0 (never unfreeze GCN — M10c's mistake)"
echo "    - --lr-fusion 1e-4 -> 3e-5 (3x lower — avoid destabilizing)"
echo "    - --phase2-epoch 1 -> 2 (longer warmup)"
echo "    - keep --pos-distill-pa-align (FH stability)"
echo ""

nohup env CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
  --tag hybrid_m10e_korean_specialist \
  --init-from models/semgcn_hybrid_m8_fresh_rot_best_rot.pth \
  --aihub-data-dir data/aihub_korean_train_150k --no-interhand \
  --cnn-backbone dinov2_s --dino-unfreeze-blocks 6 --img-proj-dim 192 \
  --freeze-cnn-epochs 0 --clip-gcn 200 \
  --lambda-z 0 --lambda-tip 0 --lambda-pip 1.0 \
  --lambda-rot 5.0 --use-weighted-rot --rot-all-high \
  --lambda-fk 2.0 --lambda-bmc 2.0 --lambda-vertex 0.3 \
  --ih-rot-weight 0 --wrist-rot-weight 0 \
  --rot-loss-type combined --ief-iters 5 --residual-rot --focal-rot \
  --hamer-joints-path data/hamer_train_joints_finetuned.npy \
  --hamer-joints-aihub data/hamer_ft_korean_aihub_joints.npy \
  --lambda-pos-distill 5.0 --pos-distill-pa-align \
  --hamer-pseudo data/hamer_train_rotations_corrected_hmfix.npy --lambda-distill 0.5 \
  --lambda-reproj-2d 0.5 --lambda-laplacian 0.05 \
  --lr-gcn 0 --lr-cnn 1e-6 --lr-fusion 3e-5 \
  --phase2-epoch 2 --phase3-epoch 0 \
  --lr-gcn-p2 0 --lr-cnn-p2 1e-6 --lr-fusion-p2 3e-5 \
  --batch-size 64 --epochs 20 --wd-fusion 0 \
  > outputs/logs/hybrid_m10e_korean_specialist.log 2>&1 &

M10E_PID=$!
echo "[$(date)] M10e launched PID $M10E_PID"
echo "  ETA: ~3-4h"
echo "  Log: outputs/logs/hybrid_m10e_korean_specialist.log"

# Auto-eval on Korean test (mesh + joints) when M10e finishes
( while pgrep -f 'tag hybrid_m10e_korean_specialist' > /dev/null; do
      sleep 60
  done
  echo "[$(date)] M10e done. Sleeping 30s for ckpt flush."
  sleep 30
  M10E_CKPT="models/semgcn_hybrid_m10e_korean_specialist_best_rot.pth"
  if [ -f "$M10E_CKPT" ]; then
      env CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/eval_mesh_korean.py \
          --checkpoint "$M10E_CKPT" --n-samples 3000 \
          > outputs/logs/m10e_korean_mesh.log 2>&1
      env CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/eval_on_korean_test.py \
          --checkpoint "$M10E_CKPT" \
          > outputs/logs/m10e_korean_joints.log 2>&1
      echo "[$(date)] === M10e FINAL Korean numbers ==="
      grep -E "MPVPE|F@5|F@15" outputs/logs/m10e_korean_mesh.log | tail -5
      grep -E "PA-MPJPE|Raw MPJPE" outputs/logs/m10e_korean_joints.log | tail -3
  else
      echo "[$(date)] WARN: M10e ckpt missing"
  fi
) > outputs/logs/m10e_eval_watcher.log 2>&1 &
echo "[$(date)] M10e eval watcher PID $!"
