#!/bin/bash
# extract_aihub_71647.sh
# ======================
# Extracts the AIHub Dataset 71647 (Object Manipulation Hand Motion 3D Data).
# Files are split-zip ("spanned zip") format — must be merged before unzip.
#
# Spanned zip naming: TS.z01, TS.z02, ..., TS.z12, TS.zip
#   - .z01-.z12 are continuation segments
#   - .zip is the FINAL segment containing the central directory
#   - All parts MUST be present together
#
# Usage:
#   bash scripts/extract_aihub_71647.sh <download_dir> <extract_dir>
# Example:
#   bash scripts/extract_aihub_71647.sh /media/ext/aihub_71647 /media/ext/aihub_71647_extracted

set -e

DOWNLOAD_DIR="${1:-/media/user/EgoDrive/aihub_71647}"
EXTRACT_DIR="${2:-/media/user/EgoDrive/aihub_71647_extracted}"

mkdir -p "$EXTRACT_DIR"
cd "$DOWNLOAD_DIR"

echo "=========================================="
echo "AIHub 71647 extraction"
echo "  download dir: $DOWNLOAD_DIR"
echo "  extract dir:  $EXTRACT_DIR"
echo "=========================================="
echo ""

# Verify required files exist
required_solo=("Other.zip" "TL.zip" "VL.zip")
for f in "${required_solo[@]}"; do
    if [ ! -f "$f" ]; then
        echo "MISSING: $f"
        exit 1
    fi
    echo "  found: $f ($(du -h $f | cut -f1))"
done

# Function to merge + extract spanned zip
extract_spanned() {
    local prefix=$1
    local n_parts=$2

    echo ""
    echo "=== Extracting $prefix (spanned zip) ==="

    # Verify all parts exist
    for i in $(seq -f "%02g" 1 $n_parts); do
        if [ ! -f "${prefix}.z${i}" ]; then
            echo "MISSING: ${prefix}.z${i}"
            return 1
        fi
    done
    if [ ! -f "${prefix}.zip" ]; then
        echo "MISSING: ${prefix}.zip (final segment)"
        return 1
    fi

    echo "  All parts present (${n_parts} segments + final .zip)"

    # Merge using zip -s 0 (concatenates spanned parts into single zip)
    echo "  Merging..."
    local merged="${prefix}_merged.zip"
    zip -s 0 "${prefix}.zip" --out "$merged" -q

    if [ ! -s "$merged" ]; then
        echo "  ERROR: merge produced empty file"
        return 1
    fi
    echo "  Merged: $merged ($(du -h $merged | cut -f1))"

    # Extract
    echo "  Unzipping to $EXTRACT_DIR/${prefix}/..."
    mkdir -p "$EXTRACT_DIR/${prefix}"
    unzip -q "$merged" -d "$EXTRACT_DIR/${prefix}"

    # Cleanup merged temp file (keep original parts in case re-extract needed)
    rm -f "$merged"

    echo "  Done. Files in $EXTRACT_DIR/${prefix}:"
    ls "$EXTRACT_DIR/${prefix}" | head -5
    echo "  (showing first 5 of $(ls $EXTRACT_DIR/${prefix} | wc -l) entries)"
}

# 1. Extract labels (small, fast — do these first)
echo "=== Extracting labels (small files) ==="
mkdir -p "$EXTRACT_DIR/Other"
unzip -q Other.zip -d "$EXTRACT_DIR/Other"
echo "  Other.zip → $EXTRACT_DIR/Other"

mkdir -p "$EXTRACT_DIR/TL"
unzip -q TL.zip -d "$EXTRACT_DIR/TL"
echo "  TL.zip (training labels) → $EXTRACT_DIR/TL"

mkdir -p "$EXTRACT_DIR/VL"
unzip -q VL.zip -d "$EXTRACT_DIR/VL"
echo "  VL.zip (val labels) → $EXTRACT_DIR/VL"

# 2. Extract validation source (spanned: VS.z01 + VS.zip)
if [ -f "VS.z01" ] && [ -f "VS.zip" ]; then
    extract_spanned "VS" 1
fi

# 3. Extract training source (spanned: TS.z01-z12 + TS.zip)
if [ -f "TS.z01" ] && [ -f "TS.zip" ]; then
    extract_spanned "TS" 12
fi

echo ""
echo "=========================================="
echo "EXTRACTION COMPLETE"
echo "  Output: $EXTRACT_DIR"
echo "=========================================="
df -h "$EXTRACT_DIR"
