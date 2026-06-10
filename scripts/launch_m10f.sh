#!/bin/bash
# M10f — ensemble-distilled single 22M model
# Init from best of {M10e, M8}, distill from M8+HaMeR-FT joint ensemble + SLERP rotation ensemble
cd /home/user/Documents/Handpose_project

echo "[$(date)] M10f watcher started — waiting for M10e to finish..."
while pgrep -f 'tag hybrid_m10e_korean_specialist' > /dev/null; do
    sleep 60
done
echo "[$(date)] M10e done. Sleeping 60s for ckpt flush + GPU release."
sleep 60

# Pick best init: prefer M10e if it exists, else M8
INIT_CKPT="models/semgcn_hybrid_m10e_korean_specialist_best_rot.pth"
if [ ! -f "$INIT_CKPT" ]; then
    INIT_CKPT="models/semgcn_hybrid_m8_fresh_rot_best_rot.pth"
    echo "[$(date)] M10e ckpt missing, using M8"
fi
echo "[$(date)] M10f init: $INIT_CKPT"

# Verify ensemble teacher files exist
for f in data/ensemble_aihub_joints.npy data/ensemble_aihub_rotations.npy; do
    if [ ! -f "$f" ]; then
        echo "[$(date)] ERROR: $f missing. Run build_ensemble_teachers_aihub.py first."
        exit 1
    fi
done

# Launch M10f
echo "[$(date)] Launching M10f..."
nohup env CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/train_hybrid_rgb_gcn.py \
  --tag hybrid_m10f_ensemble_distill \
  --init-from "$INIT_CKPT" \
  --aihub-data-dir data/aihub_korean_train_150k --no-interhand \
  --cnn-backbone dinov2_s --dino-unfreeze-blocks 6 --img-proj-dim 192 \
  --freeze-cnn-epochs 0 --clip-gcn 200 \
  --lambda-z 0 --lambda-tip 0 --lambda-pip 1.0 \
  --lambda-rot 5.0 --use-weighted-rot --rot-all-high \
  --lambda-fk 2.0 --lambda-bmc 2.0 --lambda-vertex 0.3 \
  --ih-rot-weight 0 --wrist-rot-weight 0 \
  --rot-loss-type combined --ief-iters 5 --residual-rot --focal-rot \
  --hamer-joints-path data/hamer_train_joints_finetuned.npy \
  --hamer-joints-aihub data/ensemble_aihub_joints.npy \
  --lambda-pos-distill 6.0 --pos-distill-pa-align \
  --hamer-pseudo data/hamer_train_rotations_corrected_hmfix.npy \
  --hamer-pseudo-aihub data/ensemble_aihub_rotations.npy \
  --lambda-distill 1.5 \
  --lambda-reproj-2d 0.5 --lambda-laplacian 0.05 \
  --safety-rot-margin 20.0 \
  --lr-gcn 0 --lr-cnn 1e-6 --lr-fusion 2e-5 \
  --phase2-epoch 2 --phase3-epoch 0 \
  --lr-gcn-p2 0 --lr-cnn-p2 1e-6 --lr-fusion-p2 2e-5 \
  --batch-size 64 --epochs 50 --wd-fusion 0 \
  > outputs/logs/hybrid_m10f_ensemble_distill.log 2>&1 &

M10F_PID=$!
echo "[$(date)] M10f launched PID $M10F_PID"
echo "  Init: $INIT_CKPT"
echo "  Joint teacher: data/ensemble_aihub_joints.npy (α=0.7 HaMeR + 0.3 M8)"
echo "  Rotation teacher: data/ensemble_aihub_rotations.npy (SLERP α=0.5)"
echo "  Epochs: 18, ETA ~4-6h"

# Wait + eval
wait $M10F_PID
echo "[$(date)] M10f done. Running Korean test eval..."

M10F_CKPT="models/semgcn_hybrid_m10f_ensemble_distill_best_rot.pth"
if [ -f "$M10F_CKPT" ]; then
    env CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/eval_mesh_korean.py \
        --checkpoint "$M10F_CKPT" --n-samples 3000 \
        > outputs/logs/m10f_korean_mesh.log 2>&1
    env CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/eval_on_korean_test.py \
        --checkpoint "$M10F_CKPT" \
        > outputs/logs/m10f_korean_joints.log 2>&1
    echo ""
    echo "[$(date)] === M10f FINAL NUMBERS ==="
    echo "--- Korean mesh ---"
    grep -E "MPVPE|F@5|F@15" outputs/logs/m10f_korean_mesh.log | tail -5
    echo "--- Korean joints ---"
    grep -E "PA-MPJPE|Raw MPJPE" outputs/logs/m10f_korean_joints.log | tail -3
    echo ""
    echo "Compare against:"
    echo "  M8 alone:           Korean MPVPE 6.09, PA-MPJPE 7.28"
    echo "  HaMeR-FT alone:     Korean MPVPE 5.70, PA-MPJPE 5.78"
    echo "  Ensemble (target):  Korean MPVPE 5.28, PA-MPJPE 5.43"
fi
echo "[$(date)] M10f pipeline complete."
