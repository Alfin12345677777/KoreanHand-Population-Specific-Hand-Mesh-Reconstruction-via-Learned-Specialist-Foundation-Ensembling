#!/bin/bash
# make_migration_archive.sh
# =========================
# Creates a tar archive of the project for migration to a new GPU machine.
# Excludes venvs (rebuild on new machine) and other junk.
#
# Estimated archive size: ~109 GB
#
# REQUIRES: training must be STOPPED first (otherwise checkpoints may be corrupt)
#
# Usage:
#   bash scripts/make_migration_archive.sh                                  # default: write to /media/user/My Passport/
#   bash scripts/make_migration_archive.sh /media/user/EgoDrive/            # custom output dir
#
# To restore on new machine:
#   cd ~/Documents
#   tar -xf /path/to/handpose_migration_YYYYMMDD.tar
#   cd Handpose_project
#   python -m venv my_venv && source my_venv/bin/activate
#   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
#   pip install numpy scipy matplotlib pandas tqdm trimesh opencv-python pillow scikit-image timm

set -e

OUT_DIR="${1:-/media/user/My Passport}"
mkdir -p "$OUT_DIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
ARCHIVE_NAME="handpose_migration_${TIMESTAMP}.tar"
ARCHIVE_PATH="${OUT_DIR}/${ARCHIVE_NAME}"
MANIFEST_PATH="${OUT_DIR}/${ARCHIVE_NAME%.tar}_manifest.txt"

cd /home/user/Documents/Handpose_project

# Safety check 1: confirm training is stopped
echo "=== Pre-flight check ==="
RUNNING=$(ps aux | grep "train_hybrid_rgb_gcn" | grep -v grep | wc -l)
if [ "$RUNNING" -gt 0 ]; then
    echo ""
    echo "🚨 WARNING: $RUNNING training processes still running!"
    echo "   Checkpoints will be in unstable state if archived now."
    echo ""
    echo "   To stop training first:"
    echo "     ps aux | grep train_hybrid_rgb_gcn | grep -v grep | awk '{print \$2}' | xargs kill"
    echo "     sleep 5 && ps aux | grep train_hybrid_rgb_gcn | grep -v grep  # should be empty"
    echo ""
    read -p "Continue anyway? [y/N] " yn
    [ "$yn" != "y" ] && exit 1
fi

# Safety check 2: verify destination has enough free space (need ~120 GB)
NEEDED_GB=120
AVAIL_GB=$(df --output=avail -BG "$OUT_DIR" 2>/dev/null | tail -1 | tr -d 'G')
if [ -z "$AVAIL_GB" ] || [ "$AVAIL_GB" -lt "$NEEDED_GB" ]; then
    echo "🚨 WARNING: destination $OUT_DIR has $AVAIL_GB GB free, need ≥ $NEEDED_GB GB"
    read -p "Continue anyway? [y/N] " yn
    [ "$yn" != "y" ] && exit 1
fi

echo ""
echo "=== Archive plan ==="
echo "  Output:   $ARCHIVE_PATH"
echo "  Manifest: $MANIFEST_PATH"
echo ""
echo "  INCLUDING:"
echo "    scripts/                              — all code (1.9 MB)"
echo "    data/                                 — all training data (99 GB)"
echo "    models/                               — checkpoints (3.4 GB)"
echo "    outputs/                              — logs + figures (168 MB)"
echo "    meshes/, chumpy/                      — auxiliary (1.5 MB)"
echo "    hamer_repo/ (sans demo tar + venv)   — HaMeR code + weights (~6 GB)"
echo "    HANDOFF.md, PAPER_EVIDENCE.md, etc.  — all docs"
echo ""
echo "  EXCLUDING (rebuild on new machine):"
echo "    my_venv/                              — 7.5 GB (recreate with pip install)"
echo "    hamer_venv/                           — 6.1 GB (recreate)"
echo "    hamer_repo/hamer_demo_data.tar.gz    — 5.7 GB (demo data, not needed)"
echo "    All __pycache__/                      — Python bytecode (~MB)"
echo "    .git/objects/pack/                    — git history pack (optional speedup)"
echo ""

# Build the tar (no compression — data is mostly already-compressed npy/jpg)
echo "=== Building archive ==="
echo "  Using tar (no compression) — fastest for already-compressed data"
echo "  Started: $(date)"

# List included paths and excluded patterns
tar \
    --exclude='my_venv' \
    --exclude='hamer_venv' \
    --exclude='hamer_repo/hamer_demo_data.tar.gz' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='.cache' \
    --exclude='*.swp' \
    --exclude='.DS_Store' \
    --exclude='.ipynb_checkpoints' \
    -cf "$ARCHIVE_PATH" \
    --transform='s,^,Handpose_project/,' \
    scripts/ \
    data/ \
    models/ \
    outputs/ \
    meshes/ \
    chumpy/ \
    hamer_repo/ \
    docs/ \
    *.md \
    *.json \
    *.yaml 2>/dev/null \
    pyrightconfig.json 2>/dev/null \
    fix_venv.sh 2>/dev/null \
    .gitignore 2>/dev/null \
    || true

echo "  Finished: $(date)"
echo ""

# Verify
echo "=== Verifying archive ==="
ARCHIVE_SIZE=$(du -h "$ARCHIVE_PATH" | cut -f1)
FILE_COUNT=$(tar -tf "$ARCHIVE_PATH" | wc -l)
echo "  Archive size: $ARCHIVE_SIZE"
echo "  Files in archive: $FILE_COUNT"

# Quick integrity test (read whole archive)
echo "  Running integrity check (this takes ~5 min)..."
if tar -tf "$ARCHIVE_PATH" > /dev/null 2>&1; then
    echo "  ✓ Archive readable end-to-end"
else
    echo "  ✗ Archive integrity check FAILED"
    exit 1
fi

# Write manifest
echo "=== Writing manifest ==="
cat > "$MANIFEST_PATH" << EOF
Handpose Project Migration Archive
====================================
Created: $(date)
Source:  /home/user/Documents/Handpose_project
Archive: $ARCHIVE_PATH
Size:    $ARCHIVE_SIZE
Files:   $FILE_COUNT
SHA256:  $(sha256sum "$ARCHIVE_PATH" | cut -d' ' -f1)

Contents (top-level):
$(tar -tf "$ARCHIVE_PATH" | awk -F/ '{print $1"/"$2}' | sort -u | head -30)

Excluded:
  my_venv/                          (rebuild via pip)
  hamer_venv/                       (rebuild via pip)
  hamer_repo/hamer_demo_data.tar.gz (demo data, not needed)
  __pycache__/, *.pyc               (Python bytecode)
  .cache/                           (HF/torch model cache)

To restore on new machine:
  cd ~/Documents
  tar -xf $(basename "$ARCHIVE_PATH")
  cd Handpose_project
  python3.11 -m venv my_venv
  source my_venv/bin/activate
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
  pip install numpy scipy matplotlib pandas tqdm trimesh opencv-python pillow scikit-image timm

Then verify everything works:
  my_venv/bin/python -c "import torch; print(torch.cuda.is_available())"
  my_venv/bin/python scripts/inspect_aihub_71647_labels.py --help

Reference docs (READ FIRST):
  HANDOFF.md         — full project handoff
  PAPER_EVIDENCE.md  — verified numbers for the paper
  PAPER_PLAN.md      — paper strategy + ACCV submission plan
EOF

echo "  Manifest: $MANIFEST_PATH"
echo ""
echo "=========================================="
echo "ARCHIVE COMPLETE"
echo "  Archive:  $ARCHIVE_PATH ($ARCHIVE_SIZE)"
echo "  Manifest: $MANIFEST_PATH"
echo ""
echo "  Verify on new machine:"
echo "    sha256sum -c <(cat '$MANIFEST_PATH' | grep SHA256 | sed 's/SHA256: *//;s/$/  $(basename $ARCHIVE_PATH)/')"
echo "=========================================="
