#!/bin/bash
# cleanup_old_artifacts.sh
# ========================
# Removes old/superseded experiment artifacts to free disk space before
# downloading the AIHub dataset. Conservative: keeps everything cited
# in the paper or used as init for current experiments.
#
# REVIEW BEFORE RUNNING — list all rm operations with --dry-run first.
#
# Usage:
#   bash scripts/cleanup_old_artifacts.sh --dry-run   # show what would be deleted
#   bash scripts/cleanup_old_artifacts.sh             # actually delete

set -e
DRY_RUN=0
[ "$1" = "--dry-run" ] && DRY_RUN=1 && echo "=== DRY RUN — no files will be deleted ==="

cd "$(dirname "$0")/.."

# What we KEEP (do NOT delete):
#   v22_dino_vertex_best_rot      ← original baseline, used as init for v40/v41
#   v37_pa_distill_fixed          ← best position so far (FH 12.2mm)
#   v38_clean_distill_best_rot    ← best rotation so far (13.41°)
#   v40_dual_distill_best_rot     ← dual distillation winner (current)
#   v41_full_stack                ← current best (12.5mm FH MPJPE)
#   korean_mano_template.npz      ← THE Korean MANO
#   MANO_RIGHT.pkl                ← reference MANO
#   korean_mano_template (Korean) ← Korean rest pose

DELETE_CHECKPOINTS=(
    # Pre-v22 development (superseded)
    "models/semgcn_hybrid_v6_best_rot.pth"
    "models/semgcn_hybrid_v8.pth"
    "models/semgcn_hybrid_v8_best_rot.pth"
    "models/semgcn_hybrid_v8b.pth"
    "models/semgcn_hybrid_v8b_best_rot.pth"
    "models/semgcn_hybrid_v8c.pth"
    "models/semgcn_hybrid_v8c_best_rot.pth"
    "models/semgcn_hybrid_v9.pth"
    "models/semgcn_hybrid_v9_best_rot.pth"
    "models/semgcn_hybrid_v9b.pth"
    "models/semgcn_hybrid_v9b_best_rot.pth"
    "models/semgcn_hybrid_v10.pth"
    "models/semgcn_hybrid_v10b.pth"
    "models/semgcn_hybrid_v10b_best_rot.pth"
    "models/semgcn_hybrid_v11.pth"
    "models/semgcn_hybrid_v11_best_rot.pth"
    "models/semgcn_hybrid_v12a.pth"
    "models/semgcn_hybrid_v12a_best_rot.pth"
    "models/semgcn_hybrid_v12b.pth"
    "models/semgcn_hybrid_v12b_best_rot.pth"
    "models/semgcn_hybrid_v13.pth"
    "models/semgcn_hybrid_v13_best_rot.pth"
    "models/semgcn_hybrid_v13_clean.pth"
    "models/semgcn_hybrid_v13_clean_best_rot.pth"
    "models/semgcn_hybrid_v14.pth"
    "models/semgcn_hybrid_v14_best_rot.pth"
    "models/semgcn_hybrid_v15_gcn_unfreeze.pth"
    "models/semgcn_hybrid_v15_gcn_unfreeze_best_rot.pth"
    "models/semgcn_hybrid_v15b_rot_only_gcn.pth"
    "models/semgcn_hybrid_v15b_rot_only_gcn_best_rot.pth"
    "models/semgcn_hybrid_v17_gtclean.pth"
    "models/semgcn_hybrid_v17_gtclean_best_rot.pth"
    "models/semgcn_hybrid_v17b_gtclean_leak.pth"
    "models/semgcn_hybrid_v17b_gtclean_leak_best_rot.pth"
    "models/semgcn_hybrid_v18_dino_frozen.pth"
    "models/semgcn_hybrid_v18_dino_frozen_best_rot.pth"
    "models/semgcn_hybrid_v19_ief.pth"
    "models/semgcn_hybrid_v19_ief_best_rot.pth"
    "models/semgcn_hybrid_v19b_ief_long_p1.pth"
    "models/semgcn_hybrid_v19b_ief_long_p1_best_rot.pth"
    "models/semgcn_hybrid_v20a_vertex.pth"
    "models/semgcn_hybrid_v20a_vertex_best_rot.pth"
    "models/semgcn_hybrid_v20b_dino2.pth"
    "models/semgcn_hybrid_v20b_dino2_best_rot.pth"
    "models/semgcn_hybrid_v21_robust2d_mixed.pth"
    "models/semgcn_hybrid_v21_robust2d_mixed_best_rot.pth"
    "models/semgcn_hybrid_v21b_robust2d_warmup.pth"
    "models/semgcn_hybrid_v21b_robust2d_warmup_best_rot.pth"
    "models/semgcn_hybrid_v23_dino_fixed.pth"
    "models/semgcn_hybrid_v23_dino_fixed_best_rot.pth"
    "models/semgcn_hybrid_v25_dinov2b.pth"
    "models/semgcn_hybrid_v25_dinov2b_best_rot.pth"
    "models/semgcn_hybrid_v26_ih_aligned.pth"
    "models/semgcn_hybrid_v26_ih_aligned_best_rot.pth"
    "models/semgcn_hybrid_v26s_ih_aligned.pth"
    "models/semgcn_hybrid_v26s_ih_aligned_best_rot.pth"
    "models/semgcn_hybrid_v27_gated_aux.pth"
    "models/semgcn_hybrid_v27_gated_aux_best_rot.pth"
    "models/semgcn_hybrid_v28_ih_fixed.pth"
    "models/semgcn_hybrid_v28_ih_fixed_best_rot.pth"
    "models/semgcn_hybrid_v29a_frozen.pth"
    "models/semgcn_hybrid_v29b_unfrozen.pth"
    "models/semgcn_hybrid_v30_gate_aux.pth"
    "models/semgcn_hybrid_v30_gate_aux_best_rot.pth"
    "models/semgcn_hybrid_v31_clean_focused.pth"
    "models/semgcn_hybrid_v32_aux3d.pth"
    "models/semgcn_hybrid_v33_hm25d.pth"
    "models/semgcn_hybrid_v34_collision.pth"
    "models/semgcn_hybrid_v35_hamer_distill.pth"
    "models/semgcn_hybrid_v36_pa_distill.pth"
    "models/semgcn_hybrid_v38_clean_distill.pth"  # keep _best_rot version
    "models/semgcn_hybrid_v40_dual_distill.pth"   # keep _best_rot version
    # HaMeR fine-tune intermediate epochs (keep only ep3)
    "models/hamer_finetuned_head_ep1.ckpt"
    "models/hamer_finetuned_head_ep2.ckpt"
)

# Stale log files (>1 month, dead runs)
DELETE_LOGS=(
    "outputs/logs/hybrid_v18*.log"
    "outputs/logs/hybrid_v19*.log"
    "outputs/logs/hybrid_v20*.log"
    "outputs/logs/hybrid_v21*.log"
    "outputs/logs/hybrid_v23*.log"
    "outputs/logs/hybrid_v25*.log"
    "outputs/logs/hybrid_v26*.log"
    "outputs/logs/hybrid_v27*.log"
    "outputs/logs/hybrid_v28*.log"
    "outputs/logs/hybrid_v29*.log"
    "outputs/logs/hybrid_v30*.log"
    "outputs/logs/hybrid_v31*.log"
    "outputs/logs/hybrid_v32*.log"
    "outputs/logs/hybrid_v33*.log"
    "outputs/logs/hybrid_v34*.log"
    "outputs/logs/hybrid_v35*.log"
    "outputs/logs/hybrid_v36*.log"
    "outputs/logs/hybrid_v39*.log"
)

total_freed=0
echo ""
echo "=== Old checkpoints ==="
for f in "${DELETE_CHECKPOINTS[@]}"; do
    if [ -f "$f" ]; then
        size=$(du -b "$f" | cut -f1)
        size_h=$(du -h "$f" | cut -f1)
        echo "  rm $f ($size_h)"
        total_freed=$((total_freed + size))
        [ $DRY_RUN -eq 0 ] && rm -f "$f"
    fi
done

echo ""
echo "=== Stale log files ==="
for pattern in "${DELETE_LOGS[@]}"; do
    for f in $pattern; do
        if [ -f "$f" ]; then
            size=$(du -b "$f" | cut -f1)
            size_h=$(du -h "$f" | cut -f1)
            echo "  rm $f ($size_h)"
            total_freed=$((total_freed + size))
            [ $DRY_RUN -eq 0 ] && rm -f "$f"
        fi
    done
done

echo ""
echo "=== Summary ==="
echo "  Total freed: $(numfmt --to=iec $total_freed)"
echo ""
echo "=== KEEPING (critical artifacts) ==="
cat << 'KEEP'
  models/semgcn_hybrid_v22_dino_vertex_best_rot.pth  ← baseline, init for v40/v41
  models/semgcn_hybrid_v37_pa_distill_fixed.pth      ← best position checkpoint
  models/semgcn_hybrid_v38_clean_distill_best_rot.pth ← best rotation checkpoint
  models/semgcn_hybrid_v40_dual_distill_best_rot.pth ← dual distill winner
  models/semgcn_hybrid_v41_full_stack.pth            ← current best (FH 12.5mm)
  models/korean_mano_template.npz                    ← Korean MANO
  models/korean_mano_template (Korean dataset)
  models/MANO_RIGHT.pkl                              ← original MANO
  models/MANO_RIGHT_numpy.pkl
  models/hamer_finetuned_head_ep3.ckpt               ← fine-tuned teacher
  data/korean_fitting_per_scan.csv                   ← paper killer experiment
  data/hamer_train_joints.npy                        ← distillation teacher
  data/hamer_train_joints_finetuned.npy              ← fine-tuned teacher joints
  data/hamer_train_rotations.npy                     ← raw HaMeR rotations
  data/hamer_train_rotations_corrected.npy           ← corrected HaMeR rotations
  data/hamer_correction_matrices.npy                 ← per-joint correction
  data/hamer_correction_matrices_clean.npy           ← train-only clean version
  All v40/v41/v22/v37/v38 logs in outputs/logs/
  All scripts in scripts/
KEEP

if [ $DRY_RUN -eq 1 ]; then
    echo ""
    echo "=== DRY RUN complete. Run without --dry-run to actually delete. ==="
fi
