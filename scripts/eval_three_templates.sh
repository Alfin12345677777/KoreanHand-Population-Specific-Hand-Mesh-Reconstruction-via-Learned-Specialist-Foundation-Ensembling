#!/bin/bash
# Compare M8 / M10e / M10f across three MANO templates: Korean, Standard, Handy
# Run AFTER we receive Handy and run convert_handy_to_npz.py
cd /home/user/Documents/Handpose_project

CKPT="${1:-models/semgcn_hybrid_m8_fresh_rot_best_rot.pth}"
LABEL=$(basename "$CKPT" .pth)

echo "=== Template comparison ablation for $LABEL ==="
echo "Each run uses the same model, only the MANO template differs"
echo ""

for tmpl in korean_mano_template standard_mano_template handy_mano_template; do
    tmpl_path="models/${tmpl}.npz"
    if [ ! -f "$tmpl_path" ]; then
        echo "[$tmpl] MISSING ($tmpl_path) — skipping"
        continue
    fi
    log="outputs/logs/eval_${LABEL}_${tmpl}.log"
    echo "[$tmpl] Running..."
    env CUDA_VISIBLE_DEVICES=1 my_venv/bin/python scripts/eval_mesh_korean.py \
        --checkpoint "$CKPT" \
        --n-samples 3000 \
        --template "$tmpl_path" \
        > "$log" 2>&1
    echo "[$tmpl] Result:"
    grep -E "MPVPE|F@5|F@15" "$log" | head -5
    echo ""
done

echo ""
echo "=== Summary table (paste into paper) ==="
printf "%-22s %10s %8s %8s\n" "Template" "MPVPE" "F@5mm" "F@15mm"
for tmpl in korean_mano_template standard_mano_template handy_mano_template; do
    log="outputs/logs/eval_${LABEL}_${tmpl}.log"
    if [ -f "$log" ]; then
        mpvpe=$(grep "MPVPE (PA)" "$log" | grep -oE '[0-9]+\.[0-9]+' | head -1)
        f5=$(grep "F@5mm" "$log" | grep -oE '[0-9]+\.[0-9]+%' | head -1)
        f15=$(grep "F@15mm" "$log" | grep -oE '[0-9]+\.[0-9]+%' | head -1)
        printf "%-22s %10s %8s %8s\n" "$tmpl" "${mpvpe:-?}" "${f5:-?}" "${f15:-?}"
    fi
done
