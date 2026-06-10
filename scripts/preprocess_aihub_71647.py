"""
preprocess_aihub_71647.py
=========================
Build a clean, subject-stratified, deduplicated Korean evaluation/training bundle
from AIHub 71647 (Object Manipulation Hand Motion 3D Data).

TRACK A (default): builds the Korean TEST bundle used for the paper's killer table
(our model + zero-shot HaMeR/MobRecon, all evaluated on the SAME Korean frames).
Only POSITION is needed for PA-MPJPE, so this path is unaffected by the MANO
rotation-convention question (that only matters for Track B training).

Verified label facts (see docs/PLAN_BEAT_MOBRECON.md §13.G):
  - Units = centimeters  -> x10 to mm
  - Joint order = MP21 already (wrist=0, thumb 1-4, index 5-8, mid 9-12, ring 13-16, pinky 17-20)
  - hand.3D_pose_per_cam (21,3) camera-space cm ; projected_2D_pose_per_cam (21,2) px
  - Mesh[0].mano_pose (45) finger axis-angle, mano_betas (10), mano_trans (3), side=right
  - calibration.intrinsic (3,3) / extrinsic (3,4) per frame
  - JSON is UTF-8-BOM -> read with utf-8-sig
  - Label path  {trial}/annotation/{cam}/{cam}_N.json
    Image path  {trial}/rgb/{cam}/{cam}_N.jpg   (in the VS/TS source zip)

Dedup + stratify: avoid temporal redundancy (manipulation video) inflating the set.
We split by SUBJECT (path token S\\d+) so no subject leaks across train/test.

Output (out-dir):
  joints3d_mm.npy     (N,21,3) float32  wrist-centered mm, MP21
  landmarks2d.npy     (N,42)   float32  normalized (wrist-rel, /||wrist->mid_tip||), clipped
  landmarks2d_px.npy  (N,21,2) float32  raw pixel coords (for HaMeR/MobRecon + overlay)
  betas.npy           (N,10)   float32
  mano_pose.npy       (N,45)   float32  RAW finger axis-angle (Track B; convention UNVERIFIED)
  intrinsics.npy      (N,3,3)  float32
  meta.json           per-frame subject/object/grasp + global manifest
  rgb/<idx>.jpg                selectively extracted full-res images (if --extract-images)

Usage (Korean test bundle, mas camera, ~3000 frames):
  my_venv/bin/python scripts/preprocess_aihub_71647.py \
      --vl-zip ".../Validation/02.라벨링데이터/VL.zip" \
      --vs-zip ".../Validation/01.원천데이터/VS.zip" \
      --out-dir data/aihub_korean_test \
      --camera mas --max-frames 3000 --frame-stride 5 --extract-images
"""
from __future__ import annotations
import argparse, io, json, os, re, zipfile, random, subprocess, shutil, tempfile
from collections import defaultdict
import numpy as np

# NOTE: AIHub source zips (VS/TS) are Info-ZIP SPANNED archives (.z01 + .zip).
# Python's zipfile and Info-ZIP `unzip` both REFUSE these. Only 7z reads them.
# Label zips (VL/TL) are single-piece -> Python zipfile is fine for those.

MP_MID_TIP = 12  # MediaPipe/MP21 middle fingertip index (for 2D scale norm)


def read_json_bom(zf, name):
    return json.load(io.TextIOWrapper(zf.open(name), encoding='utf-8-sig'))


def subject_of(path):
    m = re.search(r'(S\d+)', path)
    return m.group(1) if m else 'UNK'


def trial_of(path):
    # everything up to /annotation/
    return path.rsplit('/annotation/', 1)[0]


def frame_num(path):
    m = re.search(r'_(\d+)\.json$', path)
    return int(m.group(1)) if m else -1


def normalize_2d(px):
    """px: (21,2) pixel coords -> (42,) wrist-relative, scaled by wrist->mid_tip, clipped."""
    lm = px.astype(np.float64).copy()
    lm -= lm[0:1]
    scale = np.linalg.norm(lm[MP_MID_TIP])
    if scale < 1e-6:
        scale = 1.0
    lm /= scale
    return np.clip(lm.reshape(-1), -5.0, 5.0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vl-zip', required=True, help='Label zip (VL or TL)')
    ap.add_argument('--vs-zip', default='', help='Source/RGB zip (VS or TS) for image extraction')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--cameras', default='mas', help="Comma list or 'all' (mas,sub1,sub2,sub3)")
    ap.add_argument('--subjects-include', default='', help='Comma list; keep ONLY these subjects (held-out test set)')
    ap.add_argument('--subjects-exclude', default='', help='Comma list; drop these subjects (train set)')
    ap.add_argument('--max-frames', type=int, default=3000, help='Cap total frames after stratify')
    ap.add_argument('--frame-stride', type=int, default=5, help='Keep 1 of every N frames per (trial,cam) (temporal dedup)')
    ap.add_argument('--extract-images', action='store_true', help='Selectively extract RGB from --vs-zip')
    ap.add_argument('--crop-size', type=int, default=224, help='Output hand-crop size (px)')
    ap.add_argument('--crop-pad', type=float, default=1.8, help='Square crop = max(bbox) * this factor')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)

    zf = zipfile.ZipFile(args.vl_zip)
    all_cams = ['mas', 'sub1', 'sub2', 'sub3']
    cams = set(all_cams if args.cameras.strip() == 'all'
               else [c.strip() for c in args.cameras.split(',') if c.strip()])
    inc = {s.strip() for s in args.subjects_include.split(',') if s.strip()}
    exc = {s.strip() for s in args.subjects_exclude.split(',') if s.strip()}
    print(f'Cameras: {sorted(cams)} | include={sorted(inc) or "ALL"} | exclude={sorted(exc) or "none"}')

    def cam_of(p):
        m = re.search(r'/annotation/(\w+?)/', p)
        return m.group(1) if m else '?'

    ann = []
    for n in zf.namelist():
        if not n.endswith('.json'):
            continue
        if cam_of(n) not in cams:
            continue
        s = subject_of(n)
        if inc and s not in inc:
            continue
        if exc and s in exc:
            continue
        ann.append(n)
    print(f'Label zip: {len(ann):,} annotations after camera+subject filter')

    # group by (trial, camera), sort by frame, apply temporal stride
    by_seq = defaultdict(list)
    for n in ann:
        by_seq[(trial_of(n), cam_of(n))].append(n)
    selected = []
    for _, frames in by_seq.items():
        frames.sort(key=frame_num)
        selected.extend(frames[::args.frame_stride])
    print(f'After stride {args.frame_stride}: {len(selected):,} frames across {len(by_seq):,} (trial,cam) sequences')

    # subject-stratified cap: round-robin across subjects so no subject dominates
    by_subj = defaultdict(list)
    for n in selected:
        by_subj[subject_of(n)].append(n)
    for s in by_subj:
        rng.shuffle(by_subj[s])
    subjects = sorted(by_subj.keys())
    print(f'Subjects: {len(subjects)}')
    picked = []
    i = 0
    while len(picked) < args.max_frames and any(by_subj.values()):
        s = subjects[i % len(subjects)]
        if by_subj[s]:
            picked.append(by_subj[s].pop())
        i += 1
    picked = picked[:args.max_frames]
    print(f'Picked {len(picked):,} frames (stratified across {len(subjects)} subjects)')

    def aa_to_R(aa):
        """Single axis-angle (3,) -> rotation matrix (3, 3) via Rodrigues."""
        a = np.linalg.norm(aa)
        if a < 1e-7:
            return np.eye(3, dtype=np.float32)
        ax = aa / a
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]], dtype=np.float32)
        return (np.eye(3, dtype=np.float32) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)).astype(np.float32)

    J3, LM2, LM2PX, BETA, POSE, KMAT, ROT16 = [], [], [], [], [], [], []
    meta = []
    img_jobs = []  # (out_idx, image_zip_path)
    for idx, n in enumerate(picked):
        d = read_json_bom(zf, n)
        hand = d['hand']
        j3 = np.array(hand['3D_pose_per_cam'], dtype=np.float64)      # (21,3) cm cam-space
        j3 = (j3 - j3[0:1]) * 10.0                                     # wrist-center, cm->mm
        px = np.array(hand['projected_2D_pose_per_cam'], dtype=np.float64)  # (21,2)
        mesh = d['Mesh'][0]
        betas = np.array(mesh['mano_betas'], dtype=np.float32).reshape(-1)   # (10,)
        pose = np.array(mesh['mano_pose'], dtype=np.float32).reshape(-1)     # (45,)
        K = np.array(d['calibration']['intrinsic'], dtype=np.float32)        # (3,3)

        J3.append(j3.astype(np.float32))
        LM2.append(normalize_2d(px))
        LM2PX.append(px.astype(np.float32))
        BETA.append(betas)
        POSE.append(pose)
        KMAT.append(K)
        # v_rotation: convert AIHub mano_pose (45-dim, 15 finger axis-angle, standard MANO
        # convention verified 2026-05-31) to (16, 3, 3) rotation matrices.
        # Wrist = identity (global orientation handled separately via camera extrinsic;
        # not directly used by our pipeline since we operate in wrist-centered space).
        pose_15x3 = pose.reshape(15, 3).astype(np.float64)
        R_fingers = np.stack([aa_to_R(pose_15x3[i]) for i in range(15)])  # (15, 3, 3)
        ROT16.append(np.concatenate([np.eye(3, dtype=np.float32)[None], R_fingers], axis=0))
        meta.append(dict(
            idx=idx, subject=subject_of(n), object=d.get('object', {}).get('name', '?'),
            grasp=mesh.get('class_name', '?'), frame=frame_num(n),
            label_path=n,
        ))
        # image path in source zip: annotation/<cam>/<cam>_N.json -> rgb/<cam>/<cam>_N.jpg
        img_rel = re.sub(r'/annotation/(\w+?)/', r'/rgb/\1/', n).replace('.json', '.jpg')
        # store pixel bbox for hand-centered crop
        x0, y0 = px[:, 0].min(), px[:, 1].min()
        x1, y1 = px[:, 0].max(), px[:, 1].max()
        img_jobs.append((idx, img_rel, (float(x0), float(y0), float(x1), float(y1))))

    J3 = np.stack(J3); LM2 = np.stack(LM2); LM2PX = np.stack(LM2PX)
    BETA = np.stack(BETA); POSE = np.stack(POSE); KMAT = np.stack(KMAT)
    ROT16 = np.stack(ROT16)  # (N, 16, 3, 3) MANO order: wrist=identity + 15 finger

    np.save(os.path.join(args.out_dir, 'joints3d_mm.npy'), J3)
    np.save(os.path.join(args.out_dir, 'landmarks2d.npy'), LM2)
    np.save(os.path.join(args.out_dir, 'landmarks2d_px.npy'), LM2PX)
    np.save(os.path.join(args.out_dir, 'betas.npy'), BETA)
    np.save(os.path.join(args.out_dir, 'mano_pose.npy'), POSE)
    np.save(os.path.join(args.out_dir, 'intrinsics.npy'), KMAT)
    np.save(os.path.join(args.out_dir, 'rotations.npy'), ROT16)

    # sanity numbers
    bone = np.linalg.norm(J3[:, 9] - J3[:, 0], axis=1)  # wrist->mid MCP
    manifest = dict(
        n_frames=len(picked), cameras=sorted(cams), frame_stride=args.frame_stride,
        n_subjects=len(subjects), subjects=subjects,
        wrist_to_midMCP_mm=dict(mean=float(bone.mean()), std=float(bone.std())),
        joints3d_units='mm wrist-centered MP21', note='Track A position bundle; mano_pose convention UNVERIFIED',
    )
    with open(os.path.join(args.out_dir, 'meta.json'), 'w') as f:
        json.dump(dict(manifest=manifest, frames=meta), f, indent=1)

    print(f'\nSaved bundle to {args.out_dir}/')
    print(f'  joints3d_mm {J3.shape}  wrist->midMCP {bone.mean():.1f}+-{bone.std():.1f}mm')
    print(f'  landmarks2d {LM2.shape}  betas {BETA.shape}  mano_pose {POSE.shape}')

    if args.extract_images:
        if not args.vs_zip:
            print('  --extract-images set but no --vs-zip; skipping')
            return
        rgb_dir = os.path.join(args.out_dir, 'rgb')
        os.makedirs(rgb_dir, exist_ok=True)
        # Source zips are SPANNED -> must use 7z (zipfile/unzip refuse them).
        # Extract all needed entries (full paths preserved) to a staging dir via a
        # single 7z call driven by a listfile, then copy each to its indexed name.
        from PIL import Image
        staging = tempfile.mkdtemp(prefix='aihub7z_')
        listfile = os.path.join(staging, '_entries.txt')
        with open(listfile, 'w') as f:
            for _, rel, _ in img_jobs:
                f.write(rel + '\n')
        print(f'  7z extracting {len(img_jobs)} entries from spanned zip...')
        r = subprocess.run(['7z', 'x', args.vs_zip, f'@{listfile}', f'-o{staging}', '-y'],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print('  7z FAILED:\n', r.stdout[-800:], r.stderr[-800:])
            shutil.rmtree(staging, ignore_errors=True)
            return
        cs = args.crop_size
        crop_boxes = {}  # out_idx -> (x0,y0,side) for optional 2D remap
        ok = miss = 0
        for out_idx, rel, (x0, y0, x1, y1) in img_jobs:
            src = os.path.join(staging, rel)
            if not os.path.isfile(src):
                miss += 1
                continue
            im = Image.open(src).convert('RGB')
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            side = max(x1 - x0, y1 - y0) * args.crop_pad
            side = max(side, 1.0)
            l, t = cx - side / 2, cy - side / 2
            crop = im.crop((int(l), int(t), int(l + side), int(t + side))).resize((cs, cs), Image.BILINEAR)
            crop.save(os.path.join(rgb_dir, f'{out_idx:06d}.jpg'), quality=95)
            crop_boxes[out_idx] = [l, t, side]
            ok += 1
        shutil.rmtree(staging, ignore_errors=True)
        np.save(os.path.join(args.out_dir, 'crop_boxes.npy'),
                np.array([crop_boxes.get(i, [0, 0, 0]) for i in range(len(img_jobs))], dtype=np.float32))
        print(f'  images: {ok} cropped to {cs}x{cs}, {miss} missing -> {rgb_dir}/')


if __name__ == '__main__':
    main()
