"""
build_handy_mano_template.py
=============================
Project the Handy 7231-vertex mean shape down to the MANO 778-vertex topology
via nearest-neighbor in the rest pose, then save as handy_mano_template.npz
matching our standard_mano_template.npz / korean_mano_template.npz format.

This enables our `--mano-template` flag to swap Handy in for direct comparison
against Korean and standard MANO on the same eval pipeline.
"""
import os, pickle
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load Handy mean shape (7231 verts)
with open(os.path.join(PROJECT_ROOT, 'data/handy/Handy_Models/Right_Hand_Shape.pkl'), 'rb') as f:
    h = pickle.load(f)
handy_v_7k = np.array(h['v_template'], dtype=np.float64)
print(f'Loaded Handy mean shape: {handy_v_7k.shape}')

# Load standard MANO (778 verts) — coordinate frame reference
std = np.load(os.path.join(PROJECT_ROOT, 'models/standard_mano_template.npz'))
std_v = np.asarray(std['v_template'])
print(f'Loaded standard MANO: {std_v.shape}')

# Nearest-neighbor projection: for each MANO vert, find closest Handy vert
print('Computing nearest-neighbor projection (778 → 7231)...')
from scipy.spatial import cKDTree
tree = cKDTree(handy_v_7k)
distances, indices = tree.query(std_v, k=1)
print(f'  Mean NN distance: {distances.mean()*1000:.2f} mm')
print(f'  Max NN distance: {distances.max()*1000:.2f} mm')

handy_v_mano = handy_v_7k[indices]  # (778, 3) — Handy positions at MANO vertex locations

# Inherit skeletal/topological assets from standard MANO
out_path = os.path.join(PROJECT_ROOT, 'models/handy_mano_template.npz')
np.savez(out_path,
         v_template=handy_v_mano.astype(np.float64),
         betas=np.zeros(10, dtype=np.float64),
         faces=np.asarray(std['faces']),
         weights=np.asarray(std['weights']),
         J=np.asarray(std['J_regressor']) @ handy_v_mano.astype(np.float64),
         J_regressor=np.asarray(std['J_regressor']),
         posedirs=np.asarray(std['posedirs']),
         alignment_scale=np.array(1.0, dtype=np.float64),
         alignment_R=np.eye(3, dtype=np.float64),
         alignment_t=np.zeros(3, dtype=np.float64))
print(f'\nSaved -> {out_path}')

# Compare all three templates
ko = np.load(os.path.join(PROJECT_ROOT, 'models/korean_mano_template.npz'))
ko_v = np.asarray(ko['v_template'])
d_h_std = np.linalg.norm(handy_v_mano - std_v, axis=-1).mean() * 1000
d_h_ko  = np.linalg.norm(handy_v_mano - ko_v, axis=-1).mean() * 1000
d_std_ko = np.linalg.norm(std_v - ko_v, axis=-1).mean() * 1000
print(f'\nMean per-vertex distance (mm):')
print(f'  Handy  vs Std MANO:  {d_h_std:.2f}')
print(f'  Handy  vs Korean:    {d_h_ko:.2f}')
print(f'  StdMANO vs Korean:   {d_std_ko:.2f}')
