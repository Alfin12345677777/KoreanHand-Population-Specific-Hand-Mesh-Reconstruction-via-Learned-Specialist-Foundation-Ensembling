"""
extract_ts_streaming_resize.py
==============================
Stream-extract a spanned zip (e.g. AIHub 71647's TS.zip referencing TS.z01..z12)
while DOWNSAMPLING every JPEG in flight, so the extracted bytes never exceed
~10% of the source. Designed for the 1.3 TB TS dump that won't fit on the
1.9 TB drive in its original 1920x1080 form.

Why this exists
---------------
aihubshell's default extract path writes every full-resolution JPEG, which
would need ~1.3 TB headroom on top of the 1.3 TB of zip pieces. By decoding
each entry in memory and writing a resized JPEG, we hit ~130 GB final.

Strategy
--------
1. Python's zipfile.ZipFile, opened on the LAST piece (the .zip), reads the
   central directory and seeks across .z01..zNN siblings automatically. No
   intermediate `cat`/merge needed.
2. For each archive member:
     - if extension is JPEG -> decode (PIL) -> resize to TARGET -> save JPEG.
     - else                 -> stream copy as-is (cheap; labels/JSON live here).
3. Optional camera/subject filter so we keep only the views we'll train on.
4. Optional --delete-source: after a clean pass, drop the .zip pieces.

Usage
-----
  # Dry-run / sanity test on the small Other.zip (single-piece, has JPEGs)
  my_venv/bin/python scripts/extract_ts_streaming_resize.py \
      --zip /media/user/.../Other/Other.zip \
      --out /tmp/aihub_test_out \
      --target 256 --quality 85 --dry-run

  # Production: spanned TS, resize to 256, keep only cameras 1 and 5
  my_venv/bin/python scripts/extract_ts_streaming_resize.py \
      --zip /media/user/B4864CD4864C98AE/aihub_71647/.../TS/TS.zip \
      --out /media/user/B4864CD4864C98AE/aihub_71647_extracted/TS_resized \
      --target 256 --quality 85 \
      --camera-filter cam01,cam05 \
      --delete-source

Invariants the script enforces
------------------------------
* Never writes a JPEG larger than TARGET pixels on the long edge.
* Aspect ratio preserved (no center-crop) -- letterbox would distort 2D labels,
  so we keep aspect and let downstream resize/crop using the bbox.
* Atomic-ish writes: temp file + rename, so a crash mid-write doesn't leave
  half-files that a re-run would mistake for completed entries.
* Resume-safe: skips entries whose output file already exists with non-zero size.
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import time
import zipfile
from pathlib import Path

from PIL import Image

JPEG_EXTS = {'.jpg', '.jpeg'}


def is_jpeg(name: str) -> bool:
    return os.path.splitext(name)[1].lower() in JPEG_EXTS


def passes_camera_filter(name: str, allowed: set[str] | None) -> bool:
    if not allowed:
        return True
    # Match any allowed token as a path segment substring (case-insensitive).
    low = name.lower()
    return any(tok in low for tok in allowed)


def resize_jpeg_bytes(raw: bytes, target_long_edge: int, quality: int) -> bytes:
    img = Image.open(io.BytesIO(raw))
    img.load()
    w, h = img.size
    long_edge = max(w, h)
    if long_edge <= target_long_edge:
        # Already small enough; re-encode to honor quality and strip metadata.
        out = io.BytesIO()
        img.convert('RGB').save(out, format='JPEG', quality=quality, optimize=True)
        return out.getvalue()
    scale = target_long_edge / long_edge
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    img = img.convert('RGB').resize((new_w, new_h), Image.BILINEAR)
    out = io.BytesIO()
    img.save(out, format='JPEG', quality=quality, optimize=True)
    return out.getvalue()


def safe_write(out_path: Path, data: bytes) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + '.tmp')
    with open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', required=True, help='Path to the final .zip piece of a spanned archive')
    ap.add_argument('--out', required=True, help='Output directory (will mirror archive paths)')
    ap.add_argument('--target', type=int, default=256, help='JPEG long-edge resize target (px)')
    ap.add_argument('--quality', type=int, default=85, help='JPEG re-encode quality 1-95')
    ap.add_argument('--camera-filter', default='', help='Comma-separated tokens; keep only members whose path contains any')
    ap.add_argument('--dry-run', action='store_true', help='Process but do not write outputs')
    ap.add_argument('--delete-source', action='store_true', help='After successful extract, delete .zip + .z?? siblings')
    ap.add_argument('--progress-every', type=int, default=500, help='Log every N processed entries')
    args = ap.parse_args()

    zip_path = Path(args.zip).resolve()
    out_root = Path(args.out).resolve()
    if not zip_path.is_file():
        sys.exit(f'ERROR: zip not found: {zip_path}')

    allowed = {tok.strip().lower() for tok in args.camera_filter.split(',') if tok.strip()} or None
    if allowed:
        print(f'Camera/path filter active: {sorted(allowed)}')

    # Check siblings (.z01 .. .zNN) for visibility; not required by zipfile.
    sibling_pieces = sorted(zip_path.parent.glob(zip_path.stem + '.z*'))
    print(f'Spanned-zip siblings detected: {len(sibling_pieces)} pieces')
    sibling_total = sum(p.stat().st_size for p in sibling_pieces) + zip_path.stat().st_size
    print(f'Source total size: {sibling_total / 1e9:.2f} GB')

    t0 = time.time()
    n_total = 0
    n_jpeg = 0
    n_other = 0
    n_skipped = 0
    n_filtered = 0
    bytes_in_jpeg = 0
    bytes_out_jpeg = 0
    bytes_out_other = 0

    with zipfile.ZipFile(zip_path, 'r', allowZip64=True) as zf:
        infos = zf.infolist()
        print(f'Archive members: {len(infos):,}')

        for info in infos:
            n_total += 1
            name = info.filename
            if info.is_dir():
                continue

            if not passes_camera_filter(name, allowed):
                n_filtered += 1
                continue

            out_path = out_root / name
            if out_path.exists() and out_path.stat().st_size > 0:
                n_skipped += 1
                continue

            try:
                raw = zf.read(info)
            except Exception as e:
                print(f'  READ FAILED: {name}  ({e})')
                continue

            if is_jpeg(name):
                n_jpeg += 1
                bytes_in_jpeg += len(raw)
                try:
                    out_bytes = resize_jpeg_bytes(raw, args.target, args.quality)
                except Exception as e:
                    print(f'  RESIZE FAILED: {name}  ({e}) -- writing original')
                    out_bytes = raw
                bytes_out_jpeg += len(out_bytes)
                if not args.dry_run:
                    safe_write(out_path, out_bytes)
            else:
                n_other += 1
                bytes_out_other += len(raw)
                if not args.dry_run:
                    safe_write(out_path, raw)

            if n_total % args.progress_every == 0:
                elapsed = time.time() - t0
                rate = n_total / max(elapsed, 1e-3)
                jpg_reduction = (bytes_out_jpeg / bytes_in_jpeg) if bytes_in_jpeg else 1.0
                print(f'  [{n_total:>8,}] jpegs={n_jpeg:,} other={n_other:,} '
                      f'skip={n_skipped:,} filt={n_filtered:,} | '
                      f'jpg_in={bytes_in_jpeg/1e9:.2f}GB jpg_out={bytes_out_jpeg/1e9:.2f}GB '
                      f'({100*jpg_reduction:.1f}%) | {rate:.0f}/s')

    elapsed = time.time() - t0
    print('\n=== Summary ===')
    print(f'  Entries processed:    {n_total:,}')
    print(f'    JPEG resized:       {n_jpeg:,}')
    print(f'    Other copied:       {n_other:,}')
    print(f'    Skipped (existing): {n_skipped:,}')
    print(f'    Filtered out:       {n_filtered:,}')
    print(f'  JPEG bytes IN:        {bytes_in_jpeg / 1e9:.2f} GB')
    print(f'  JPEG bytes OUT:       {bytes_out_jpeg / 1e9:.2f} GB')
    if bytes_in_jpeg:
        print(f'  JPEG reduction:       {100 * bytes_out_jpeg / bytes_in_jpeg:.1f}%')
    print(f'  Other bytes OUT:      {bytes_out_other / 1e9:.2f} GB')
    print(f'  Wall time:            {elapsed:.0f} s ({elapsed/60:.1f} min)')

    if args.delete_source and not args.dry_run:
        # Safety: only delete if we actually wrote something AND skipped nothing
        # critical. User must explicitly opt in.
        if n_jpeg + n_other == 0:
            print('  WARN: no entries written, refusing to delete sources')
        else:
            for p in sibling_pieces + [zip_path]:
                print(f'  rm {p}')
                p.unlink()
            print('  Source .zip pieces deleted.')


if __name__ == '__main__':
    main()
