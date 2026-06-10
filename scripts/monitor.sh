#!/bin/bash
# monitor.sh — one-screen status of all live training runs + GPU
# Usage:
#   bash scripts/monitor.sh           # one-shot snapshot
#   watch -n 30 bash scripts/monitor.sh   # auto-refresh every 30s
#
# From your MacBook via SSH:
#   ssh user@<host> 'bash -s' < scripts/monitor.sh
#   ssh user@<host> 'watch -n 30 bash ~/Documents/Handpose_project/scripts/monitor.sh'

cd "$(dirname "$0")/.."

# ANSI colors
G='\033[0;32m'; Y='\033[1;33m'; R='\033[0;31m'; C='\033[0;36m'; N='\033[0m'; B='\033[1m'

echo -e "${B}========== Handpose Training Monitor ==========${N}  $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

# GPU summary
echo -e "${B}GPU${N}"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.free --format=csv,noheader,nounits 2>/dev/null \
  | awk -F', ' '{printf "  GPU %s: %3s%% util, %5s/%5s MB used\n", $1, $2, $3, $3+$4}'
echo ""

# Active runs (heuristic: any v22+/v29+/v30+ training process)
echo -e "${B}Running training jobs${N}"
RUNNING=$(ps aux | grep "train_hybrid_rgb_gcn" | grep -v grep | grep -- "--tag" | awk '{
  for (i=1;i<=NF;i++) if ($i=="--tag") print $2, $(i+1), $9
}' | sort -u)

if [ -z "$RUNNING" ]; then
  echo -e "  ${Y}none${N}"
else
  echo "$RUNNING" | while read pid tag start; do
    echo -e "  ${G}PID $pid${N}  tag=${C}$tag${N}  started=$start"
  done
fi
echo ""

# Per-run summary
for log in outputs/logs/hybrid_*.log; do
  [ -f "$log" ] || continue
  tag=$(basename "$log" .log)
  mtime=$(stat -c '%Y' "$log")
  age=$(( $(date +%s) - mtime ))
  # Skip logs not written in last 24h
  [ $age -gt 86400 ] && continue

  last_epoch=$(grep "^Epoch \[" "$log" | tail -1 | sed -E 's/.*Epoch \[\s*([0-9]+).*/\1/')
  total_epoch=$(grep "^Epoch \[" "$log" | tail -1 | sed -E 's/.*Epoch \[\s*[0-9]+\/([0-9]+).*/\1/')
  # FH MPJPE is the first FH= in the line (inside MPJPE breakdown). FH rot is
  # the second FH= (inside the Rot: breakdown when ih_rot_weight!=0) or appears
  # right after "Rot: NN.N°" when only FreiHAND contributes to rotation.
  last_fh_mpjpe=$(grep "^Epoch \[" "$log" | tail -1 | grep -oE 'FH=[0-9.]+' | head -1 | tr -d 'FH=')
  last_fh_rot=$(grep "^Epoch \[" "$log" | tail -1 | grep -oE 'Rot:\s+[0-9.]+' | grep -oE '[0-9.]+')
  last_mpjpe=$(grep "^Epoch \[" "$log" | tail -1 | grep -oE 'MPJPE: [0-9.]+mm' | grep -oE '[0-9.]+')
  best_rot=$(grep "Best rot" "$log" | tail -1 | grep -oE '[0-9.]+°' | head -1 | tr -d '°')
  last_gate=$(grep "\[gate\]" "$log" | tail -1 | grep -oE 'sigmoid\(bias\)=[0-9.]+' | tr -d 'sigmoid(bias)=')

  # Detect ended/dead
  status="${G}LIVE${N}"
  if [ $age -gt 600 ]; then
    if grep -q "===========" "$log"; then
      status="${C}FINISHED${N}"
    else
      status="${R}STALE (no write in $((age/60))m)${N}"
    fi
  fi

  printf -- "----------\n"
  printf "${B}%s${N}  [${status}]\n" "$tag"
  printf "  epoch    %s / %s\n" "${last_epoch:-?}" "${total_epoch:-?}"
  printf "  MPJPE    %s mm  (FH MPJPE: %s mm)\n" "${last_mpjpe:-?}" "${last_fh_mpjpe:-?}"
  printf "  Rot      %s°  (best so far %s°)\n" "${last_fh_rot:-?}" "${best_rot:-running}"
  if [ -n "$last_gate" ]; then
    printf "  gate     %s\n" "$last_gate"
  fi
done

echo ""
echo -e "${B}Last 3 epochs per active run (with posdistill + grad)${N}"
for log in outputs/logs/hybrid_*.log; do
  [ -f "$log" ] || continue
  mtime=$(stat -c '%Y' "$log")
  age=$(( $(date +%s) - mtime ))
  # Only show logs written in last 30 min (= currently active)
  [ $age -gt 1800 ] && continue
  tag=$(basename "$log" .log)
  echo -e "  ${C}${tag}${N}"
  grep "^Epoch \[" "$log" | tail -3 | sed -E 's/^/    /'
  grad=$(grep "\[grad\]" "$log" | tail -1)
  [ -n "$grad" ] && echo "$grad" | sed -E 's/^/    /'
done

echo ""
echo -e "${B}Recent best checkpoint metrics (from .json files)${N}"
ls -t outputs/metrics_*.json 2>/dev/null | head -3 | while read f; do
  pa=$(grep -oE '"pa_mpjpe_mm": [0-9.]+' "$f" | head -1 | grep -oE '[0-9.]+')
  rot=$(grep -oE '"mean_rot_err_deg": [0-9.]+' "$f" | head -1 | grep -oE '[0-9.]+')
  echo "  $(basename $f .json)"
  echo "    PA-MPJPE = ${pa:-?} mm, rot = ${rot:-?}°"
done

echo ""
echo -e "${B}Disk${N}"
df -h /home/user 2>/dev/null | awk 'NR==2 {printf "  /home: %s used of %s (%s)\n", $3, $2, $5}'
