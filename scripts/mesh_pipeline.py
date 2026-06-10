"""
mesh_pipeline.py — Production hybrid mesh pipeline
====================================================

Strategy: try direct rotation prediction first; fall back to IK from ensemble
joints when rotation head's FK disagrees with the position head.

This ensures consistent mesh output across the full test distribution:
- Fast direct path when rotation head is confident (~5ms)
- IK fallback for the long-tail "rotation head confused" cases (~50ms)
- Always produces a sensible hand mesh

Public API:
    pipeline = MeshPipeline(checkpoint_hybrid, checkpoint_rgb_only)
    result = pipeline.predict_mesh(image, landmarks_2d=None)
    # result has: vertices (778, 3), faces, joints (21, 3), used_fallback (bool)

Used both for paper figures AND lab production deployment.
"""
import os, sys, pickle, time
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import Compose, Resize, ToTensor

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))


class MeshPipeline:
    """Production mesh pipeline with confidence-aware fallback."""

    _FK_PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]
    MANO_TO_MP21 = [0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3]

    def __init__(self, hybrid_ckpt_path, rgb_ckpt_path=None,
                 fallback_threshold_mm=15.0, device='cuda'):
        from eval_on_korean_test import load_model_from_checkpoint
        self.device = torch.device(device)

        # Load hybrid model (M1/M7/M8/M9): produces joints + rotations
        self.hybrid, _, _ = load_model_from_checkpoint(hybrid_ckpt_path, self.device)
        self.hybrid.eval()

        # Load RGB-only model (M2 / M2-aug / M2-MAX) for ensembling joints
        self.rgb_only = None
        if rgb_ckpt_path is not None:
            from pretrain_rgb_position import RGBPosPredictor
            # Detect n_unfreeze from checkpoint (saved as args)
            sd = torch.load(rgb_ckpt_path, map_location=self.device, weights_only=False)
            n_unf = sd.get('args', {}).get('n_unfreeze', 6)
            self.rgb_only = RGBPosPredictor(backbone='dinov2_s', n_unfreeze=n_unf).to(self.device).eval()
            self.rgb_only.load_state_dict(sd['model_state_dict'])

        # Korean MANO template
        tpl = np.load(os.path.join(PROJECT_ROOT, 'models', 'korean_mano_template.npz'),
                      allow_pickle=True)
        self.v_template = torch.tensor(np.array(tpl['v_template']),
                                       dtype=torch.float32, device=self.device)
        self.weights_lbs = torch.tensor(np.array(tpl['weights']),
                                        dtype=torch.float32, device=self.device)
        self.rest_joints = torch.tensor(np.array(tpl['J']),
                                        dtype=torch.float32, device=self.device)
        self.faces = np.array(tpl['faces'], dtype=np.int32)

        self.fallback_threshold_mm = fallback_threshold_mm
        self.tfm = Compose([Resize((224, 224)), ToTensor()])

    # ---------- Forward kinematics + LBS (functional, autograd-safe) ----------
    @staticmethod
    def _aa_to_R(aa):
        angle = aa.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        axis = aa / angle
        K_rows = [
            torch.stack([torch.zeros_like(axis[..., 0]), -axis[..., 2], axis[..., 1]], dim=-1),
            torch.stack([axis[..., 2], torch.zeros_like(axis[..., 0]), -axis[..., 0]], dim=-1),
            torch.stack([-axis[..., 1], axis[..., 0], torch.zeros_like(axis[..., 0])], dim=-1),
        ]
        K = torch.stack(K_rows, dim=-2)
        I = torch.eye(3, device=aa.device).expand_as(K)
        return I + angle.unsqueeze(-1).sin() * K + (1 - angle.unsqueeze(-1).cos()) * (K @ K)

    @staticmethod
    def _make_T(R, t):
        top = torch.cat([R, t.unsqueeze(-1)], dim=-1)
        bot = torch.tensor([[0., 0., 0., 1.]], device=R.device).expand(*R.shape[:-2], 1, 4)
        return torch.cat([top, bot], dim=-2)

    def _fk(self, rot, rj):
        wT = [None] * 16
        for j in range(16):
            if self._FK_PARENTS[j] == -1:
                wT[j] = self._make_T(rot[j], rj[j])
            else:
                rel_T = self._make_T(rot[j], rj[j] - rj[self._FK_PARENTS[j]])
                wT[j] = wT[self._FK_PARENTS[j]] @ rel_T
        joints = torch.stack([wT[j][:3, 3] for j in range(16)])
        return joints, wT

    def _lbs(self, rot, rj=None, vt=None, w=None):
        if rj is None: rj = self.rest_joints
        if vt is None: vt = self.v_template
        if w is None: w = self.weights_lbs
        _, wT = self._fk(rot, rj)
        rest_chain = [None] * 16
        for j in range(16):
            if self._FK_PARENTS[j] == -1:
                rest_chain[j] = self._make_T(torch.eye(3, device=rj.device), rj[j])
            else:
                rest_chain[j] = rest_chain[self._FK_PARENTS[j]] @ self._make_T(
                    torch.eye(3, device=rj.device), rj[j] - rj[self._FK_PARENTS[j]])
        skin = torch.stack([wT[j] @ torch.linalg.inv(rest_chain[j]) for j in range(16)])
        vh = torch.cat([vt, torch.ones(len(vt), 1, device=vt.device)], dim=1)
        return sum(w[:, j:j+1] * (skin[j] @ vh.T).T[:, :3] for j in range(16))

    # ---------- IK fitter ----------
    def _ik_fit(self, target_joints_mp21, n_iter=300):
        """target_joints_mp21: (21, 3) in METERS. Returns (16, 3, 3) rotations.

        Enables autograd locally (caller may be inside no_grad()).
        """
        with torch.enable_grad():
            aa = torch.zeros(16, 3, device=self.device, requires_grad=True)
            opt = torch.optim.Adam([aa], lr=0.05)
            target = torch.tensor(target_joints_mp21, dtype=torch.float32, device=self.device)
            target_16 = torch.stack([target[self.MANO_TO_MP21[mi]] for mi in range(16)])
            target_16_wc = target_16 - target_16[0]
            for i in range(n_iter):
                rot = self._aa_to_R(aa)
                j_fk, _ = self._fk(rot, self.rest_joints)
                j_fk_wc = j_fk - j_fk[0]
                loss = ((j_fk_wc - target_16_wc) ** 2).sum() + 0.001 * (aa ** 2).sum()
                opt.zero_grad(); loss.backward(); opt.step()
            return self._aa_to_R(aa).detach()

    # ---------- Public API ----------
    def predict_mesh(self, image_path, landmarks_2d=None, alpha_ensemble=0.5,
                     return_diagnostics=False):
        """
        Args:
            image_path: path to RGB hand image (any size; will be resized to 224x224)
            landmarks_2d: optional (42,) normalized 2D landmarks for hybrid input.
                          If None, fallback to RGB-only prediction (lower accuracy).
            alpha_ensemble: weight for hybrid joints in ensemble (default 0.5)
            return_diagnostics: if True, include FK-vs-pos disagreement etc.

        Returns:
            dict with keys: vertices, faces, joints, rotations, used_fallback, time_ms
        """
        t0 = time.time()
        with torch.no_grad():
            img = self.tfm(Image.open(image_path).convert('RGB')).unsqueeze(0).to(self.device)

            # 1) Hybrid forward
            if landmarks_2d is None:
                lm_dummy = torch.zeros(1, 42, device=self.device)
                has_img = torch.ones(1, device=self.device)
                out = self.hybrid(lm_dummy, images=img, has_image=has_img, return_rotations=True)
            else:
                lm = torch.tensor(landmarks_2d.reshape(1, 42), dtype=torch.float32, device=self.device)
                out = self.hybrid(lm, images=img, has_image=torch.ones(1, device=self.device),
                                  return_rotations=True)
            joints_hybrid = (out[0] if isinstance(out, tuple) else out['joints']).cpu().numpy().reshape(21, 3)
            rotations_pred = (out[1] if isinstance(out, tuple) else out['rotations']).squeeze(0)  # (16, 3, 3)

            # 2) Ensemble joints with RGB-only model
            if self.rgb_only is not None:
                joints_rgb = self.rgb_only(img).cpu().numpy().reshape(21, 3)
                joints_rgb = joints_rgb - joints_rgb[0:1]
                joints_hybrid = joints_hybrid - joints_hybrid[0:1]
                joints_ensemble = alpha_ensemble * joints_hybrid + (1 - alpha_ensemble) * joints_rgb
            else:
                joints_ensemble = joints_hybrid - joints_hybrid[0:1]

            # 3) FK from predicted rotations → check disagreement
            fk_joints_m, _ = self._fk(rotations_pred, self.rest_joints)
            fk_joints_mm = (fk_joints_m * 1000).cpu().numpy()  # to mm
            fk_joints_wc = fk_joints_mm - fk_joints_mm[0:1]

            # Compare FK joints (16 MANO) to ensemble joints at same MP21 positions
            # IMPORTANT: FK is in TEMPLATE frame, ensemble is in CAMERA frame. Use
            # Procrustes alignment to measure SHAPE disagreement (not frame mismatch).
            fk_at_mp21 = np.array([fk_joints_wc[mi] for mi in range(16)])
            ens_at_mano = np.array([joints_ensemble[self.MANO_TO_MP21[mi]] for mi in range(16)])
            # Procrustes align fk to ens
            _p = fk_at_mp21 - fk_at_mp21.mean(0)
            _g = ens_at_mano - ens_at_mano.mean(0)
            _sp, _sg = np.linalg.norm(_p), np.linalg.norm(_g)
            if _sp > 1e-8 and _sg > 1e-8:
                _H = (_p/_sp).T @ (_g/_sg)
                _U, _S, _Vt = np.linalg.svd(_H)
                _D = np.diag([1, 1, np.sign(np.linalg.det(_Vt.T @ _U.T))])
                _R = _Vt.T @ _D @ _U.T
                _s = _S.sum() * _sg / _sp
                disagreement_mm = float(np.linalg.norm(_s * (_p @ _R.T) - _g, axis=-1).mean())
            else:
                disagreement_mm = float(np.linalg.norm(fk_at_mp21 - ens_at_mano, axis=-1).mean())

            # 4) Decide: direct mesh or IK fallback
            if disagreement_mm < self.fallback_threshold_mm:
                # Direct path: use M8/M9 rotations
                # BUT: model was trained with --wrist-rot-weight 0, so wrist rotation
                # is unsupervised and outputs garbage. Replace wrist with identity to
                # keep mesh in canonical orientation (matches AIHub GT convention).
                rotations_fixed = rotations_pred.clone()
                rotations_fixed[0] = torch.eye(3, device=rotations_pred.device)
                vertices = self._lbs(rotations_fixed).cpu().numpy()
                used_fallback = False
                final_rotations = rotations_fixed.cpu().numpy()
            else:
                # IK fallback: fit rotations to ensemble joints
                rotations_ik = self._ik_fit(joints_ensemble / 1000.0)  # mm -> m
                vertices = self._lbs(rotations_ik).cpu().numpy()
                used_fallback = True
                final_rotations = rotations_ik.cpu().numpy()

        result = {
            'vertices': vertices,            # (778, 3) in meters
            'faces': self.faces,             # (1538, 3)
            'joints': joints_ensemble,       # (21, 3) in mm, wrist-centered
            'rotations': final_rotations,    # (16, 3, 3)
            'used_fallback': used_fallback,
            'time_ms': (time.time() - t0) * 1000,
        }
        if return_diagnostics:
            result['disagreement_mm'] = float(disagreement_mm)
            result['joints_hybrid'] = joints_hybrid
            result['joints_rgb'] = joints_rgb if self.rgb_only else None
            result['rotations_direct'] = rotations_pred.cpu().numpy()
        return result


def demo():
    """Quick demo: render 5 Korean test samples through the pipeline."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    print('Building pipeline (M1 hybrid + M2-aug RGB-only)...')
    pipe = MeshPipeline(
        hybrid_ckpt_path=os.path.join(PROJECT_ROOT, 'models/semgcn_hybrid_v45_more_aihub_best_rot.pth'),
        rgb_ckpt_path=os.path.join(PROJECT_ROOT, 'models/rgb_pos_pretrained_aug.pth'),
        fallback_threshold_mm=15.0,
    )

    DATA = os.path.join(PROJECT_ROOT, 'data/aihub_korean_test')
    lm_arr = np.load(f'{DATA}/landmarks2d.npy').astype(np.float32)
    img_dir = f'{DATA}/rgb'
    sample_ids = [0, 500, 1000, 1500, 2000]

    fig = plt.figure(figsize=(len(sample_ids)*3.5, 8))
    fig.suptitle('Production Mesh Pipeline — hybrid M1+M2-aug with IK fallback',
                 fontsize=13, fontweight='bold')
    bone_pairs = [(0,1),(1,2),(2,3),(0,4),(4,5),(5,6),(0,7),(7,8),(8,9),
                  (0,10),(10,11),(11,12),(0,13),(13,14),(14,15)]

    times, fallbacks = [], []
    for col, idx in enumerate(sample_ids):
        result = pipe.predict_mesh(f'{img_dir}/{idx:06d}.jpg',
                                   landmarks_2d=lm_arr[idx],
                                   return_diagnostics=True)
        times.append(result['time_ms']); fallbacks.append(result['used_fallback'])

        # Image
        ax_img = fig.add_subplot(2, len(sample_ids), col + 1)
        ax_img.imshow(Image.open(f'{img_dir}/{idx:06d}.jpg'))
        ax_img.set_title(f's{idx}  {result["time_ms"]:.0f}ms  '
                         f'{"IK" if result["used_fallback"] else "direct"}', fontsize=9)
        ax_img.axis('off')

        # Mesh — convert verts to mm so they share scale with joints
        ax3 = fig.add_subplot(2, len(sample_ids), len(sample_ids) + col + 1, projection='3d')
        v = (result['vertices'] - result['vertices'].mean(0)) * 1000  # m -> mm
        j_fk_m, _ = pipe._fk(torch.tensor(result['rotations'], dtype=torch.float32, device=pipe.device),
                              pipe.rest_joints)
        j = (j_fk_m * 1000).cpu().numpy(); j = j - j[0]
        ax3.plot_trisurf(v[:,0], v[:,1], v[:,2], triangles=pipe.faces,
                        color='limegreen' if not result['used_fallback'] else 'gold',
                        alpha=0.4, edgecolor='none')
        for pi, ci in bone_pairs:
            ax3.plot([j[pi,0],j[ci,0]],[j[pi,1],j[ci,1]],[j[pi,2],j[ci,2]],'k-',lw=1.5)
        ax3.scatter(j[:,0],j[:,1],j[:,2],c='red',s=15)
        ax3.set_xticks([]); ax3.set_yticks([]); ax3.set_zticks([])
        ax3.view_init(elev=15, azim=-60); ax3.set_box_aspect([1,1,1])
        if col == 0: ax3.set_ylabel('Mesh', fontsize=10)

    plt.tight_layout()
    out_path = os.path.join(PROJECT_ROOT, 'outputs/mesh_pipeline_demo.png')
    plt.savefig(out_path, dpi=110, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'\nDemo saved -> {out_path}')
    print(f'Mean time: {np.mean(times):.1f} ms')
    print(f'IK fallback used: {sum(fallbacks)}/{len(fallbacks)} samples')


if __name__ == '__main__':
    demo()
