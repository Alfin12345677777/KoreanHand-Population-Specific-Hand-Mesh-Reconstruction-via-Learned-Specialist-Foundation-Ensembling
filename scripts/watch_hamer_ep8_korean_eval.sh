#!/bin/bash
# Wait for chain's HaMeR-FT extraction to finish, then run HaMeR-FT-ep8 on Korean test.
# Polls for the AIHub extraction process AND the FH extraction process.
# Once both are done, runs mesh + joint eval on Korean test for ep8.
cd /home/user/Documents/Handpose_project

echo "[$(date)] HaMeR-FT-ep8 Korean eval watcher started"

# Wait for AIHub extraction to finish
echo "[$(date)] Waiting for AIHub HaMeR extraction..."
while pgrep -f 'extract_hamer_aihub_predictions' > /dev/null; do
    sleep 30
done

# Wait for FH extraction to finish (chain runs it second)
echo "[$(date)] Waiting for FH HaMeR extraction..."
while pgrep -f 'extract_hamer_freihand_predictions' > /dev/null; do
    sleep 30
done

echo "[$(date)] Extractions done. Sleeping 20s for GPU release."
sleep 20

# Eval HaMeR-FT-ep8 on Korean test — MESH (most important for paper)
echo "[$(date)] HaMeR-FT-ep8 Korean MESH eval (3000 samples)..."
env CUDA_VISIBLE_DEVICES=1 hamer_venv/bin/python scripts/eval_hamer_mesh_korean.py \
    --ckpt models/hamer_head_finetuned_korean_ep8.ckpt \
    --n-samples 3000 \
    > outputs/logs/hamer_ep8_korean_mesh.log 2>&1
echo "[$(date)] Mesh result:"
grep -E "MPVPE|F@5|F@15" outputs/logs/hamer_ep8_korean_mesh.log | tail -5

# Eval HaMeR-FT-ep8 on Korean test — JOINTS
echo "[$(date)] HaMeR-FT-ep8 Korean JOINTS eval (3000 samples)..."
env CUDA_VISIBLE_DEVICES=1 hamer_venv/bin/python scripts/eval_hamer_korean_ft.py \
    --ckpt models/hamer_head_finetuned_korean_ep8.ckpt \
    > outputs/logs/hamer_ep8_korean_joints.log 2>&1
echo "[$(date)] Joint result:"
grep -E "PA-MPJPE" outputs/logs/hamer_ep8_korean_joints.log | tail -3

echo ""
echo "[$(date)] === HaMeR-FT ALL EPOCHS Korean comparison ==="
echo "Mesh JSON summary:"
my_venv/bin/python -c "
import json
try:
    e = json.load(open('outputs/hamer_korean_mesh.json'))
    for r in e:
        print(f'  {r[\"label\"]:50s}  MPVPE={r[\"mpvpe_mean_mm\"]:.2f}mm  F@5={r[\"f5_pct\"]:.1f}%')
except Exception as ex:
    print(f'  could not read: {ex}')
"
echo ""
echo "Joints JSON summary:"
my_venv/bin/python -c "
import json
try:
    e = json.load(open('outputs/hamer_korean_ablation.json'))
    for r in e:
        print(f'  {r[\"label\"]:50s}  PA-MPJPE={r[\"mean_mm\"]:.2f}mm')
except Exception as ex:
    print(f'  could not read: {ex}')
"
echo "[$(date)] HaMeR-FT-ep8 Korean eval complete."
