# KoreanHand: Population-Specialized Hand Mesh Reconstruction

Code and the Korean MANO template for population-specialized monocular hand mesh reconstruction. The paper describing the method is under peer review and not included in this public release; it will be added once published.

We release **(i)** a Korean MANO `v_template` fit to 4,532 Korean hand scans, **(ii)** a 22M-parameter specialist that pairs a SemGCN over 2D landmarks with DINOv2-S image features and an iterative MANO-rotation head, and **(iii)** a learned per-rotation α-gating network that combines our specialist with HaMeR at inference.

## Method overview

<p align="center">
  <img src="assets/architecture.png" width="85%" alt="System architecture: 22M specialist + HaMeR-FT combined via learned per-rotation α-gating MLP, with SLERP on SO(3)^16 and LBS on the Korean MANO template.">
</p>

The full pipeline takes a single RGB image plus 21 MediaPipe 2-D landmarks, runs the lightweight specialist (SemGCN + DINOv2-S + IEF) in parallel with HaMeR-FT, and a 700K-parameter gating MLP predicts per-rotation SLERP weights. The blended rotations are posed on the Korean MANO template via LBS and (optionally) Loop-subdivided to a 12,337-vertex smooth mesh.

## Qualitative results

<p align="center">
  <img src="assets/qualitative_samples.png" width="92%" alt="Side-by-side hand mesh comparison: ground truth vs HaMeR-FT vs fixed-α ensemble vs our learned-α ensemble, on representative Korean test images.">
</p>

For each input RGB (left column), we show the ground-truth mesh, the HaMeR-FT prediction, the fixed-α ensemble, and our learned-α ensemble (right). All meshes per row are Procrustes-aligned to GT and rendered with the same camera; orientation differences are absorbed so the reader sees pose differences directly.

## Threshold-robust accuracy

<p align="center">
  <img src="assets/f_score_curves.png" width="92%" alt="F@epsilon threshold-robust accuracy curves on Korean test, joints (left) and mesh vertices (right).">
</p>

F@ε is the fraction of test images whose Procrustes-aligned error is below threshold ε. The learned-α ensemble (red, solid) dominates across every threshold in both panels, with the largest improvement in the 3-6 mm regime that matters most for downstream applications.

## Learned per-rotation α gating

<p align="center">
  <img src="assets/alpha_distribution.png" width="85%" alt="Distribution of learned per-rotation α values across 3,000 Korean test images.">
</p>

The gating MLP learns that the wrist joint should defer almost entirely to HaMeR (α ≈ 1.0 for global orientation) while finger joints favor a 0.55–0.65 blend (specialist contributes articulation information). The per-image variation is genuine (mean joint-spread per image ≈ 0.14), not collapse to a single global α.

## Repository layout

```
.
├── README.md
├── assets/                    # Images shown in this README
├── scripts/                   # Training, evaluation, figure generation
│   ├── train_hybrid_rgb_gcn.py
│   ├── evaluate_official_metrics.py
│   ├── finetune_hamer_head_korean.py        # full mano_head FT
│   ├── finetune_hamer_head_korean_lora.py   # LoRA rank-16 FT
│   ├── eval_m8_on_freihand_cpu.py           # specialist on FreiHAND
│   ├── eval_hamer_lora_korean.py
│   ├── eval_small_specialist_by_hand_size.py
│   ├── build_small_hand_subset.py
│   ├── make_paper_figures.py
│   ├── regen_paper_figs.py                  # learned-α corrected F-score curves
│   └── render_qualitative_white.py          # 12k-vertex smooth Korean mesh renders
├── models/                    # Small, public artifacts only
│   ├── korean_mano_template.npz             # ← our contribution
│   ├── standard_mano_template.npz           # MANO 31-subject baseline
│   ├── MANO_RIGHT.pkl
│   ├── bone_length_prior.json
│   ├── k_mano_joint_regressor.json
│   ├── korean_hand_skeleton.json
│   └── hand_landmarker.task                 # MediaPipe Hands
└── meshes/                    # Static OBJs used by figures
    ├── AVERAGE_KOREAN_HAND_CENTERED.obj
    ├── MANO_ALIGNED_TO_KOREA.obj
    └── MANO_TEMPLATE.obj
```

Large artifacts (trained checkpoints, the 92K-frame training corpus, generated outputs) live outside the repo. See **Setup** below.

## Setup

```bash
git clone https://github.com/Alfin12345677777/Hand_pose_project.git
cd Hand_pose_project

python3 -m venv my_venv
source my_venv/bin/activate
pip install -r requirements.txt       # torch, scipy, trimesh, pyrender, ...

# Install HaMeR (foundation model) for distillation/ensembling
git clone https://github.com/geopavlakos/hamer.git hamer_repo
cd hamer_repo && pip install -e . && cd ..

# Korean MANO template is already in models/korean_mano_template.npz
```

## Data

- **AIHub Korean Hand Dataset** — 92K training frames, 3K test frames.
  Download separately ([https://aihub.or.kr](https://aihub.or.kr) login required).
  Place under `data/aihub_korean_train_150k/` and `data/aihub_korean_test/`.
- **FreiHAND** — used for joint training and as the foundation-model regression baseline.

## Train

```bash
# Train the 22M specialist (SemGCN + DINOv2-S + IEF head)
python scripts/train_hybrid_rgb_gcn.py \
  --tag hybrid_m8 \
  --aihub-data-dir data/aihub_korean_train_150k \
  --cnn-backbone dinov2_s --dino-unfreeze-blocks 6 \
  --use-weighted-rot --rot-all-high \
  --hamer-joints-path data/hamer_train_joints_finetuned.npy \
  --hamer-pseudo data/hamer_train_rotations_corrected_hmfix.npy \
  --batch-size 64 --epochs 30

# Fine-tune HaMeR's mano_head on the same Korean corpus (baseline)
python scripts/finetune_hamer_head_korean.py --epochs 8 --lr 5e-5

# LoRA-PEFT variant of the above
python scripts/finetune_hamer_head_korean_lora.py --rank 16 --alpha 32 --epochs 8
```

## Evaluate

```bash
# Korean test set: specialist + HaMeR ensemble with learned-α gating
python scripts/evaluate_official_metrics.py \
  --ckpt models/semgcn_hybrid_m8_fresh_rot_best_rot.pth

# Cross-dataset (FreiHAND, InterHand2.6M, HO-3D, DexYCB)
python scripts/eval_m8_on_freihand_cpu.py
python scripts/eval_hamer_lora_korean.py
```

## Generate figures

```bash
# Main results / F-score curves / α distribution / qualitative samples
python scripts/make_paper_figures.py
python scripts/regen_paper_figs.py
python scripts/render_qualitative_white.py
```

## Key contributions

1. **Korean MANO template + 92K-frame corpus + 3K subject-disjoint test partition.**
2. **22M specialist** (SemGCN over MediaPipe landmarks + DINOv2-S over RGB, fused via cross-attention, with an iterative-error-feedback rotation head over SO(3)¹⁶).
3. **Test-time additive ensemble**: SLERP between specialist and HaMeR, gated by a small MLP that predicts the per-joint blend weight from per-image disagreement.

## Citation

The paper is currently under peer review; citation information will be added when it is published.

## License

Code: MIT. Korean MANO template: research-only, see `models/LICENSE.txt`. AIHub source data is subject to its own licence.

## Acknowledgements

This work uses HaMeR (Pavlakos et al., CVPR 2024) as a teacher and ensemble partner; DINOv2 (Oquab et al., 2023) for image features; SemGCN (Zhao et al., 2019) for landmark-graph reasoning; MediaPipe Hands (Zhang et al., 2020) for 2D landmark detection.
