"""
convert_handy_to_npz.py
========================
Once we receive Handy's MANO-compatible model (Left_Hand_Shape.pkl), convert it
to the same .npz format as korean_mano_template.npz / standard_mano_template.npz
so it slots into our --mano-template flag directly.

Usage:
  my_venv/bin/python scripts/convert_handy_to_npz.py \\
      --handy-pkl /path/to/handy/models/Left_Hand_Shape.pkl \\
      --out models/handy_mano_template.npz \\
      [--num-comp 30] [--betas 0,0,0,0,0,0,0,0,0,0]
"""
import os, pickle, argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--handy-pkl', required=True, help='Path to Handy Left_Hand_Shape.pkl')
    ap.add_argument('--out', default='models/handy_mano_template.npz')
    ap.add_argument('--num-comp', type=int, default=10,
                    help='Number of PCA components to use as betas (default 10 to match MANO)')
    ap.add_argument('--betas', default=None,
                    help='Comma-separated shape coefficients (default: zeros = mean shape)')
    args = ap.parse_args()

    with open(args.handy_pkl, 'rb') as f:
        h = pickle.load(f)
    print(f'Handy keys: {list(h.keys())}')

    v_template = np.array(h['v_template'], dtype=np.float64)
    components = np.array(h['components'], dtype=np.float64)
    eigenvalues = np.array(h['eigenvalues'], dtype=np.float64)
    faces = np.array(h['f'], dtype=np.int32)
    print(f'  v_template: {v_template.shape}')
    print(f'  components: {components.shape}')
    print(f'  eigenvalues: {eigenvalues.shape}')
    print(f'  faces: {faces.shape}')

    # Apply optional shape coefficients
    n_comp = min(args.num_comp, len(eigenvalues))
    if args.betas is None:
        betas = np.zeros(n_comp, dtype=np.float64)  # mean shape
    else:
        betas = np.array([float(b) for b in args.betas.split(',')], dtype=np.float64)
        assert len(betas) == n_comp, f'{len(betas)} betas vs {n_comp} components'

    # Apply: v = T + (U^T @ w).reshape(N,3) where U is components, w is betas scaled by sqrt(e)
    w = betas * np.sqrt(eigenvalues[:n_comp])
    v_template_shifted = v_template + (components[:n_comp].T @ w).reshape(v_template.shape)
    print(f'  v_template (after betas applied): range x=[{v_template_shifted[:,0].min():.4f}, {v_template_shifted[:,0].max():.4f}]')

    # Handy is MANO-compatible: 778 verts, 1538 faces, same skeleton
    assert v_template_shifted.shape == (778, 3), f'Unexpected shape {v_template_shifted.shape}'
    assert faces.shape == (1538, 3), f'Unexpected faces shape {faces.shape}'

    # Inherit weights, J_regressor, posedirs from MANO (Handy uses MANO topology)
    # Load from our existing standard_mano_template.npz
    std = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'standard_mano_template.npz'))
    weights = np.array(std['weights'], dtype=np.float64)
    J_regressor = np.array(std['J_regressor'], dtype=np.float64)
    posedirs = np.array(std['posedirs'], dtype=np.float64)
    print(f'  Inherited from standard MANO: weights {weights.shape}, J_regressor {J_regressor.shape}, posedirs {posedirs.shape}')

    # Compute J from regressor applied to Handy v_template
    J = J_regressor @ v_template_shifted
    print(f'  J (from regressor on Handy v_template): {J.shape}')

    # Save in our canonical format
    out_path = args.out if os.path.isabs(args.out) else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', args.out)
    np.savez(out_path,
             v_template=v_template_shifted,
             betas=betas if len(betas) == 10 else np.pad(betas, (0, max(0, 10 - len(betas)))),
             faces=faces,
             weights=weights,
             J=J,
             J_regressor=J_regressor,
             posedirs=posedirs,
             alignment_scale=np.array(1.0, dtype=np.float64),
             alignment_R=np.eye(3, dtype=np.float64),
             alignment_t=np.zeros(3, dtype=np.float64))
    print(f'\nSaved -> {out_path}')

    # Quick comparison with Korean template
    ko = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'korean_mano_template.npz'))
    ko_v = np.array(ko['v_template'])
    diff_handy_korean = np.linalg.norm(v_template_shifted - ko_v, axis=-1).mean() * 1000
    std_v = np.array(std['v_template'])
    diff_handy_standard = np.linalg.norm(v_template_shifted - std_v, axis=-1).mean() * 1000
    print(f'\nMean per-vertex distance:')
    print(f'  Handy vs Korean:    {diff_handy_korean:.2f} mm')
    print(f'  Handy vs std MANO:  {diff_handy_standard:.2f} mm')


if __name__ == '__main__':
    main()
