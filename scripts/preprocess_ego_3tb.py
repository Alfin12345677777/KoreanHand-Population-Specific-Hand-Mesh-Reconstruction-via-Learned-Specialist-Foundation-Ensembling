"""
preprocess_ego_3tb.py — 3TB Ego Dataset Preprocessing Pipeline
==============================================================
Processes the full 3TB ego-vision dataset into training-ready arrays.
Memory-efficient: processes in chunks, writes incrementally, supports resume.

Handles two data layouts:
  A. Multiple zip files:  DATA_ROOT/*.zip  (each zip = one sequence)
  B. Directory tree:      DATA_ROOT/seq_*/  containing *_mesh_R.obj + *_rgb.json

Output (saved to OUTPUT_DIR):
  ego_landmarks.npy      (N, 42)         float32 — wrist-relative, j12-normalised
  ego_posed_verts.npy    (N, 11279, 3)   float32 — Korean-topology mm (memmap-ready)
  ego_joints_3d.npy      (N, 21, 3)      float32 — wrist-relative 3D joints mm (for L_lift)
  ego_meta.json                          per-frame metadata (sequence, frame_id, quality)

Resume support: chunks are saved to OUTPUT_DIR/chunks/ and skipped if already done.
Delete OUTPUT_DIR/chunks/ to force full reprocessing.

Usage:
  # Set DATA_ROOT below, then:
  my_venv/bin/python scripts/preprocess_ego_3tb.py

  # Custom paths:
  my_venv/bin/python scripts/preprocess_ego_3tb.py \
    --data-root /media/user/EgoDrive/ego_sequences/ \
    --output-dir data/ego_3tb/
"""

import os, sys, json, zipfile, ast, io, argparse, time, traceback
import numpy as np
import trimesh
from scipy.spatial import cKDTree

# ── Configuration ─────────────────────────────────────────────────────────────

PROJECT_ROOT = '/home/user/Documents/Handpose_project'

# Where the 3TB ego data lives — update this when the hard drive arrives
DATA_ROOT    = '/media/user/EgoDrive/ego_sequences'   # ← set to actual path

# Where to save outputs
OUTPUT_DIR   = os.path.join(PROJECT_ROOT, 'data', 'ego_3tb')

# Korean template
KOREAN_TMPL  = os.path.join(PROJECT_ROOT, 'meshes', 'AVERAGE_KOREAN_HAND_CENTERED.obj')

# Processing config
CHUNK_SIZE        = 500     # frames per chunk — tune based on RAM (500 × 11279 × 3 × 4 ≈ 68MB)
MIN_ICP_FITNESS   = 0.3     # skip sequence if ICP fitness below this
MAX_NN_DIST_MM    = 40.0    # skip frame if median NN distance > this (bad alignment)
MIN_VALID_JOINTS  = 18      # skip frame if fewer valid 2D landmarks

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_obj_bytes(raw):
    verts = []
    for line in raw.decode('utf-8', errors='ignore').splitlines():
        if line.startswith('v '):
            p = line.split()
            verts.append([float(p[1]), float(p[2]), float(p[3])])
    return np.array(verts, dtype=np.float32)


def align_ego_to_korean(ev, s, R_icp):
    ev_c    = ev - ev.mean(0)
    ev_flip = ev_c * np.array([1.0, -1.0, 1.0])
    ev_norm = ev_flip * s
    return (R_icp @ ev_norm.T).T.astype(np.float32)


def normalise_landmarks(kp2d):
    """Wrist-relative, scale by wrist→middle TIP (joint 12). Returns (42,)."""
    lm = kp2d.copy().astype(np.float32)
    lm -= lm[0:1]
    scale = np.linalg.norm(lm[12]) + 1e-6
    lm /= scale
    return np.clip(lm.flatten(), -5.0, 5.0)


def compute_registration(ref_ev, kv):
    """Compute scale s and ICP rotation R from a reference ego mesh to Korean template."""
    ref_c    = ref_ev - ref_ev.mean(0)
    ref_flip = ref_c * np.array([1.0, -1.0, 1.0])
    s        = float(kv[:, 1].ptp() / (ref_flip[:, 1].ptp() + 1e-6))
    ref_norm = ref_flip * s

    try:
        import open3d as o3d
        src = o3d.geometry.PointCloud()
        tgt = o3d.geometry.PointCloud()
        src.points = o3d.utility.Vector3dVector(ref_norm.astype(np.float64))
        tgt.points = o3d.utility.Vector3dVector(kv.astype(np.float64))
        result = o3d.pipelines.registration.registration_icp(
            src, tgt, 30.0,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200),
        )
        R_icp   = result.transformation[:3, :3].astype(np.float64)
        fitness = result.fitness
    except ImportError:
        matrix, _ = trimesh.registration.icp(ref_norm, kv, max_iterations=100)
        R_icp   = matrix[:3, :3].astype(np.float64)
        fitness = 1.0   # trimesh doesn't report fitness

    return s, R_icp, fitness


# ── Source discovery ──────────────────────────────────────────────────────────

class ZipSource:
    """Iterates frames from a single zip file (one ego sequence)."""
    def __init__(self, path):
        self.path = path
        self.name = os.path.splitext(os.path.basename(path))[0]
        self._zf  = None

    def open(self):
        self._zf = zipfile.ZipFile(self.path)
        names         = self._zf.namelist()
        self.obj_list = sorted(f for f in names if f.endswith('_mesh_R.obj'))
        json_list     = sorted(f for f in names if f.endswith('_rgb.json'))
        self.json_map = {jp.split('/')[-1].replace('_rgb.json', ''): jp for jp in json_list}
        return self

    def close(self):
        if self._zf:
            self._zf.close()

    def __enter__(self): return self.open()
    def __exit__(self, *a): self.close()

    def ref_mesh(self):
        raw = self._zf.read(self.obj_list[0])
        return load_obj_bytes(raw).astype(np.float64)

    def __len__(self): return len(self.obj_list)

    def iter_frames(self):
        for obj_path in self.obj_list:
            fid = obj_path.split('/')[-1].replace('_mesh_R.obj', '')
            if fid not in self.json_map:
                continue
            try:
                raw_obj  = self._zf.read(obj_path)
                raw_json = self._zf.read(self.json_map[fid]).decode('utf-8')
                yield fid, load_obj_bytes(raw_obj).astype(np.float64), raw_json
            except Exception:
                continue


class DirSource:
    """Iterates frames from a directory containing mesh_R.obj + rgb.json files."""
    def __init__(self, path):
        self.path = path
        self.name = os.path.basename(path.rstrip('/'))

    def open(self): return self
    def close(self): pass
    def __enter__(self): return self.open()
    def __exit__(self, *a): self.close()

    def ref_mesh(self):
        objs = sorted(f for f in os.listdir(self.path) if f.endswith('_mesh_R.obj'))
        if not objs:
            raise RuntimeError(f'No _mesh_R.obj files in {self.path}')
        verts = load_obj_bytes(open(os.path.join(self.path, objs[0]), 'rb').read())
        return verts.astype(np.float64)

    def __len__(self):
        return sum(1 for f in os.listdir(self.path) if f.endswith('_mesh_R.obj'))

    def iter_frames(self):
        objs = sorted(f for f in os.listdir(self.path) if f.endswith('_mesh_R.obj'))
        for obj_fname in objs:
            fid      = obj_fname.replace('_mesh_R.obj', '')
            json_path = os.path.join(self.path, fid + '_rgb.json')
            if not os.path.exists(json_path):
                continue
            try:
                raw_obj  = open(os.path.join(self.path, obj_fname), 'rb').read()
                raw_json = open(json_path).read()
                yield fid, load_obj_bytes(raw_obj).astype(np.float64), raw_json
            except Exception:
                continue


def discover_sources(data_root):
    """Find all ego sources (zip files and sequence directories) under data_root."""
    sources = []
    for entry in sorted(os.scandir(data_root), key=lambda e: e.name):
        if entry.is_file() and entry.name.endswith('.zip'):
            sources.append(ZipSource(entry.path))
        elif entry.is_dir():
            # Check if it directly contains frames
            files = os.listdir(entry.path)
            if any(f.endswith('_mesh_R.obj') for f in files):
                sources.append(DirSource(entry.path))
            else:
                # One level deeper (e.g., sequence/subject/frames/)
                for sub in sorted(os.scandir(entry.path), key=lambda e: e.name):
                    if sub.is_dir():
                        subfiles = os.listdir(sub.path)
                        if any(f.endswith('_mesh_R.obj') for f in subfiles):
                            sources.append(DirSource(sub.path))
    return sources


# ── Frame processing ───────────────────────────────────────────────────────────

def process_frame(fid, ev_raw, raw_json, kv, kv_tree, s, R_icp):
    """
    Process one frame. Returns dict with landmarks, posed_verts, joints_3d
    or None if the frame should be skipped.
    """
    # ── Register ego mesh → Korean space ─────────────────────────────────
    ev_reg = align_ego_to_korean(ev_raw, s, R_icp)   # (7180, 3) mm

    # ── Quality check: NN distance to Korean template ─────────────────────
    tree_ego     = cKDTree(ev_reg)
    d, nn_idx    = tree_ego.query(kv)                 # (11279,)
    if np.median(d) > MAX_NN_DIST_MM:
        return None

    posed_korean = ev_reg[nn_idx].astype(np.float32)  # (11279, 3) mm

    # ── Parse annotations ─────────────────────────────────────────────────
    d_json   = json.loads(raw_json)
    kp_ann   = next((a for a in d_json['annotations'] if a['type'] == 'keypoint_b'), None)
    if kp_ann is None:
        return None
    kp       = ast.literal_eval(kp_ann['data'])
    kp_r     = np.array(kp[0], dtype=np.float32)      # (21, 3): [px_x, px_y, z_mm]

    # ── Validity check ────────────────────────────────────────────────────
    # Use z_mm != 0 as a validity proxy (annotated joints have non-zero depth)
    valid = (kp_r[:, 2] != 0.0)
    if valid.sum() < MIN_VALID_JOINTS:
        return None

    # ── 2D normalised landmarks ───────────────────────────────────────────
    kp2d     = kp_r[:, :2].copy()                     # (21, 2) pixel coords
    lm_norm  = normalise_landmarks(kp2d)               # (42,)

    # ── 3D joints from z_mm (wrist-relative, mm) ─────────────────────────
    # The annotation provides z_mm (camera-space depth).
    # We construct approximate 3D joints: (pixel_x - cx)*z/f is unavailable
    # without intrinsics, so we use the NN-mapped Korean mesh to extract joint
    # positions. We use known MANO tip/joint vertex proximity heuristic:
    # the MediaPipe landmark closest to each annotated 2D point maps to the
    # nearest Korean vertex in the registered mesh.
    #
    # For now: build wrist-relative 3D positions using (u, v, z) with a
    # canonical focal assumption. These are approximate but useful for L_lift.
    # If camera intrinsics are available in the JSON, use them instead.
    focal    = d_json.get('focal_length', [1000.0, 1000.0])   # fallback
    princpt  = d_json.get('principal_pt', [256.0,  256.0])    # fallback
    if isinstance(focal, (int, float)):
        focal = [focal, focal]
    fx, fy   = focal[0], focal[1]
    cx, cy   = princpt[0], princpt[1]

    joints_3d = np.zeros((21, 3), dtype=np.float32)
    for j in range(21):
        z = kp_r[j, 2]
        if z > 1.0:                              # valid depth in mm
            joints_3d[j, 0] = (kp_r[j, 0] - cx) * z / fx
            joints_3d[j, 1] = (kp_r[j, 1] - cy) * z / fy
            joints_3d[j, 2] = z
        else:
            joints_3d[j] = np.nan

    # Wrist-relative
    wrist_3d = joints_3d[0].copy()
    if not np.isnan(wrist_3d).any():
        joints_3d -= wrist_3d

    return {
        'landmarks':   lm_norm,
        'posed_verts': posed_korean,
        'joints_3d':   joints_3d,
        'nn_dist_med': float(np.median(d)),
    }


# ── Chunk I/O ─────────────────────────────────────────────────────────────────

def save_chunk(chunk_dir, idx, lm, pv, j3d, meta):
    path = os.path.join(chunk_dir, f'chunk_{idx:05d}.npz')
    np.savez_compressed(path, landmarks=lm, posed_verts=pv, joints_3d=j3d)
    with open(path.replace('.npz', '_meta.json'), 'w') as f:
        json.dump(meta, f)
    return path


def load_chunk(chunk_dir, idx):
    path = os.path.join(chunk_dir, f'chunk_{idx:05d}.npz')
    meta_path = path.replace('.npz', '_meta.json')
    d = np.load(path)
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else []
    return d['landmarks'], d['posed_verts'], d['joints_3d'], meta


def chunk_exists(chunk_dir, idx):
    return os.path.exists(os.path.join(chunk_dir, f'chunk_{idx:05d}.npz'))


# ── Merge ─────────────────────────────────────────────────────────────────────

def merge_chunks(chunk_dir, output_dir, n_chunks):
    """Merge all chunks into final .npy files using memmap for posed_verts."""
    print('\n[Merge] Counting total frames ...')
    total = 0
    all_meta = []
    for i in range(n_chunks):
        lm, pv, j3d, meta = load_chunk(chunk_dir, i)
        total    += len(lm)
        all_meta += meta
    print(f'[Merge] {total} total frames across {n_chunks} chunks.')

    lm_out  = os.path.join(output_dir, 'ego_landmarks.npy')
    pv_out  = os.path.join(output_dir, 'ego_posed_verts.npy')
    j3d_out = os.path.join(output_dir, 'ego_joints_3d.npy')

    # Pre-allocate memmap arrays
    pv_mm  = np.lib.format.open_memmap(pv_out,  mode='w+', dtype='float32', shape=(total, 11279, 3))
    j3d_mm = np.lib.format.open_memmap(j3d_out, mode='w+', dtype='float32', shape=(total, 21, 3))

    all_lm = []
    row = 0
    for i in range(n_chunks):
        lm, pv, j3d, _ = load_chunk(chunk_dir, i)
        n = len(lm)
        all_lm.append(lm)
        pv_mm[row:row+n]  = pv
        j3d_mm[row:row+n] = j3d
        row += n
        print(f'  Merged chunk {i+1}/{n_chunks}  ({row}/{total} frames)', end='\r')
    print()

    lm_arr = np.concatenate(all_lm, axis=0).astype(np.float32)
    np.save(lm_out, lm_arr)

    del pv_mm, j3d_mm   # flush memmap

    # Save metadata
    with open(os.path.join(output_dir, 'ego_meta.json'), 'w') as f:
        json.dump(all_meta, f, indent=2)

    print(f'[Merge] Done.')
    print(f'  {lm_out}   shape={lm_arr.shape}')
    print(f'  {pv_out}   shape=({total}, 11279, 3)  ({total*11279*3*4/1e9:.2f} GB)')
    print(f'  {j3d_out}  shape=({total}, 21, 3)')
    print(f'  ego_meta.json  ({len(all_meta)} entries)')
    return total


# ── Main ──────────────────────────────────────────────────────────────────────

def main(data_root, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    chunk_dir = os.path.join(output_dir, 'chunks')
    os.makedirs(chunk_dir, exist_ok=True)

    # ── Load Korean template ──────────────────────────────────────────────
    print('[Init] Loading Korean template ...')
    kor = trimesh.load(KOREAN_TMPL, process=False)
    kv  = np.array(kor.vertices, dtype=np.float32)    # (11279, 3) mm
    kv_tree = cKDTree(kv)
    print(f'[Init] Korean template: {len(kv)} verts')

    # ── Discover sources ──────────────────────────────────────────────────
    print(f'[Scan] Scanning {data_root} ...')
    sources = discover_sources(data_root)
    print(f'[Scan] Found {len(sources)} sequences.')
    if not sources:
        print('  No ego data found. Check DATA_ROOT path.')
        sys.exit(1)

    # ── Process sequences ─────────────────────────────────────────────────
    chunk_idx   = 0
    total_ok    = 0
    total_skip  = 0
    chunk_lm    = []
    chunk_pv    = []
    chunk_j3d   = []
    chunk_meta  = []

    t0 = time.time()

    for seq_idx, source in enumerate(sources):
        print(f'\n[Seq {seq_idx+1}/{len(sources)}] {source.name}  ({len(source)} frames)')

        try:
            with source:
                # ── ICP registration for this sequence ────────────────────
                ref_ev = source.ref_mesh()
                s, R_icp, fitness = compute_registration(ref_ev, kv)
                print(f'  ICP fitness={fitness:.3f}  scale={s:.4f}')

                if fitness < MIN_ICP_FITNESS:
                    print(f'  SKIPPED — ICP fitness too low ({fitness:.3f} < {MIN_ICP_FITNESS})')
                    total_skip += len(source)
                    continue

                # ── Process frames ─────────────────────────────────────────
                seq_ok = 0
                for fid, ev_raw, raw_json in source.iter_frames():
                    result = process_frame(fid, ev_raw, raw_json, kv, kv_tree, s, R_icp)

                    if result is None:
                        total_skip += 1
                        continue

                    chunk_lm.append(result['landmarks'])
                    chunk_pv.append(result['posed_verts'])
                    chunk_j3d.append(result['joints_3d'])
                    chunk_meta.append({
                        'seq': source.name, 'frame': fid,
                        'nn_dist_med': result['nn_dist_med'],
                    })
                    total_ok += 1
                    seq_ok   += 1

                    # ── Flush chunk ────────────────────────────────────────
                    if len(chunk_lm) >= CHUNK_SIZE:
                        if not chunk_exists(chunk_dir, chunk_idx):
                            save_chunk(chunk_dir, chunk_idx,
                                       np.stack(chunk_lm),
                                       np.stack(chunk_pv),
                                       np.stack(chunk_j3d),
                                       chunk_meta)
                            elapsed = time.time() - t0
                            fps = total_ok / elapsed
                            print(f'  Chunk {chunk_idx} saved  '
                                  f'({total_ok} frames total, {fps:.1f} fps, '
                                  f'{elapsed/60:.1f} min elapsed)')
                        chunk_idx  += 1
                        chunk_lm    = []
                        chunk_pv    = []
                        chunk_j3d   = []
                        chunk_meta  = []

                print(f'  {seq_ok} frames OK  (running total: {total_ok})')

        except Exception as e:
            print(f'  ERROR in {source.name}: {e}')
            traceback.print_exc()
            continue

    # ── Save final partial chunk ──────────────────────────────────────────
    if chunk_lm:
        if not chunk_exists(chunk_dir, chunk_idx):
            save_chunk(chunk_dir, chunk_idx,
                       np.stack(chunk_lm), np.stack(chunk_pv),
                       np.stack(chunk_j3d), chunk_meta)
        chunk_idx += 1

    print(f'\n[Done] {total_ok} frames processed, {total_skip} skipped.')
    print(f'[Done] {chunk_idx} chunks saved to {chunk_dir}')

    if chunk_idx == 0:
        print('No chunks produced — check data path and format.')
        sys.exit(1)

    # ── Merge chunks ──────────────────────────────────────────────────────
    total = merge_chunks(chunk_dir, output_dir, chunk_idx)

    print(f'\n=== Preprocessing complete ===')
    print(f'  {total} frames ready for training.')
    print(f'\nNext steps:')
    print(f'  1. Update EGO_LANDMARKS_NPY / EGO_POSED_VERTS_NPY in train_unified_model.py')
    print(f'     to point to {output_dir}/')
    print(f'  2. Restart training — EgoMeshDataset auto-detects large files and uses memmap.')
    print(f'  3. Raise LAMBDA_EGO_MESH from 0.005 → 0.05 (more data, stronger signal).')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root',  default=DATA_ROOT,  help='Root dir of 3TB ego data')
    parser.add_argument('--output-dir', default=OUTPUT_DIR, help='Where to save outputs')
    args = parser.parse_args()
    main(args.data_root, args.output_dir)
