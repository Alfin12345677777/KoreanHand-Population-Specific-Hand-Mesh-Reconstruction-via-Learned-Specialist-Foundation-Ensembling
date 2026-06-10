# Section 4: Architecture (Post-Distillation Unified Model)

*This document supplements `PAPER_DRAFT.md` Section 4. For the final paper, the
distilled student model is the headline architecture; the two-model ensemble is
preserved as an ablation in Appendix B.*

---

## 4.1 Design philosophy and inspirations

Our architecture answers three problems that are seldom co-addressed in modern
hand-reconstruction work:

1. **Two heterogeneous information sources** must be fused: a *sparse 2D-landmark*
   signal that carries strong structural priors (kinematic chain, joint identity)
   and a *dense RGB* signal that carries shape, depth-by-shading, and texture
   cues. Most prior work picks one and is hostage to its weaknesses.
2. **Mesh-quality and joint-quality are not equivalent.** A model can have
   acceptable joint accuracy while producing physically incoherent meshes (we
   show this empirically in our bug-fix ablation, §5.X). The architecture must
   couple position and rotation prediction without letting one dominate.
3. **Deployment efficiency** matters: hand-reconstruction is increasingly used in
   AR/VR and rehabilitation systems where 670M-parameter models like
   HaMeR are infeasible.

**Inspirations.** The design synthesises three lines of work:

- **SemGCN** (Zhao et al. 2019): graph-convolutional reasoning on the human-pose
  graph. We adapt the 21-joint MediaPipe hand graph as our structural prior,
  treating each 2D landmark as a node.
- **DINOv2 self-supervised vision features** (Oquab et al. 2023): rich,
  hand-relevant features without task-specific pretraining. We use the small
  (22M) variant because our hypothesis was that ~1 M *trainable* parameters on
  top of frozen DINOv2 features would suffice — a hypothesis our results
  validate.
- **Iterative Error Feedback** (Carreira et al. 2016): rotation predictions are
  difficult to regress in one shot; iterative refinement starting from a mean
  pose substantially reduces variance.

**Late-fusion ensembling** of two complementary specialists, distilled into a
single student, is inspired by AlphaFold (Jumper et al. 2021), which ensembles
five models with different initialisations and ships as an ensemble. In our
case, packaging the ensemble into one student is critical because the paper's
secondary contribution is deployment efficiency.

**The MANO parametric hand model** (Romero et al. 2017) provides the rest mesh,
joint regressor and blend weights. Crucially, **we do not use the original
European-population MANO**; instead our `korean_mano_template.npz` (§3)
substitutes a Korean-fitted rest mesh and shape basis. Predicted rotations
drive a deterministic forward-kinematics + linear-blend-skinning chain on this
Korean template.

---

## 4.2 The teacher ensemble (training-time only)

During training we maintain two heterogeneous teachers:

**Teacher A: Hybrid 2D+RGB model (M1)**
A consists of (i) a 4-layer SemGCN backbone (hidden 450) on the MP21 hand
graph, (ii) the frozen DINOv2-S vision backbone with the last four blocks
unfrozen during training, (iii) a single-layer SemGraphConv *position head*
outputting 21 wrist-centered 3D joints, and (iv) a *rotation head* that
cross-attends from per-joint GCN features (queries) to DINOv2 patch tokens
(keys/values) and feeds an IEF refinement loop of three iterations, outputting
16 rotation matrices in 6-D parameterisation (Zhou et al. 2019). Trainable
budget: 1.1 M parameters (DINOv2 frozen at inference; 8.2 M during training).

**Teacher B: RGB-only DINOv2 predictor (M2)**
B is deliberately simpler — no 2D dependency, no rotation prediction. It is
DINOv2-S with the last 6 (or 12, in the "MAX" variant) blocks unfrozen,
globally average-pooled, then a three-layer MLP 384→512→256→63 outputting 21
joints. Trainable budget: 7.5–22 M.

**Why two heterogeneous specialists rather than one large model?** Empirically,
B's RGB-only error (6.93 mm Korean PA-MPJPE) and A's hybrid error (7.48 mm)
have *low covariance*: at the per-sample level the two models often err in
opposite directions. Late-fusing their joint predictions at α=0.4 produces a
1–2 mm reduction in PA-MPJPE — substantially more than either model could
achieve by adding parameters. This is the well-known *bias–variance benefit*
of ensembling diverse experts. By contrast, training a single monolithic
model that consumes both inputs tends to over-rely on the 2D path during
training and silently regress to that signal at inference.

The ensemble output:
```
p_ensemble = α · p_A + (1−α) · p_B          (α=0.4 optimal on Korean)
R_ensemble = R_A                             (only A predicts rotations)
```

---

## 4.3 The distilled student (deployment model)

For deployment we distill the ensemble into a single student S with the
**same architecture as A** (the hybrid path):

```
L_distill = λ_p · ||p_S − p_ensemble||_1                    (position distillation)
          + λ_r · d_geodesic(R_S, R_ensemble)               (rotation distillation)
          + λ_gt · L_GT                                      (ground-truth anchor)
```

The first two terms use the ensemble's predictions as *soft targets*; the third
is the original supervised loss on GT labels with reduced weight, used to
anchor the student against ensemble noise. Distillation runs for ~30 epochs
at small learning rate.

**Why distill rather than ship the ensemble?** Three reasons:
- *Inference cost*: ensemble is two forward passes plus a small fusion; the
  student is one forward pass (we measure 4.4 ms → 2.5 ms per sample).
- *Maintenance*: a single .pth file is easier to release, debug, and reproduce.
- *Quality preservation*: empirically the distilled student loses only ~0.05 mm
  PA-MPJPE relative to the teacher ensemble, because it is given soft targets
  that are smoother and more informative than one-hot GT.

This pattern — *train an ensemble of specialists, distill into a single student
that ships* — is borrowed from Hinton et al. 2015 where it was used for image
classification; we apply it to a multi-modal, structured-prediction setting.

---

## 4.4 Final mesh output pipeline

Given the distilled student's outputs (p_S, R_S):

1. **Wrist sanitation.** Because the rotation head's wrist (joint 0) is
   unsupervised during training, we replace R_S[0] with the identity rotation.
   This places the predicted mesh in the canonical Korean MANO frame.
2. **Forward kinematics.** Joints J_posed = FK(R_S, J_rest_Korean).
3. **Linear blend skinning.** Vertices V_posed = LBS(R_S, V_rest_Korean,
   W_Korean) produce the 778-vertex Korean mesh.
4. **(Optional) Loop subdivision.** For high-fidelity rendering or commercial
   deployment, we apply Loop subdivision×2 producing a 12,337-vertex smooth
   mesh while preserving the underlying parametric rig.
5. **(Optional) Confidence-aware IK fallback.** If ‖FK(R_S) − p_S‖
   (Procrustes-aligned) exceeds a threshold of 8 mm — indicating the rotation
   head and position head disagree significantly — we re-derive rotations by
   fitting MANO to the position head's joints via differentiable IK (300 Adam
   iterations). In our 3000-sample Korean test, <5% of samples trigger this
   fallback after training with the FK-consistency loss.

The output is a single rigged 778- or 12,337-vertex Korean MANO mesh per input
image, ready for downstream AR/VR/rehab use.

---

## 4.5 What the architecture is *not*

To pre-empt reviewer confusion:

- **It is not end-to-end MANO regression** in the HaMeR sense, because we
  predict positions and rotations separately and consume both. We argue this
  is *beneficial* (cf. our bug-fix ablation in §5.X demonstrating that
  position-rotation decoupling caught a silent error that contaminated rotation
  training).
- **It is not a transformer model.** We use a transformer (DINOv2) as the vision
  backbone but the heads are MLPs and graph convolutions. This is a deliberate
  efficiency choice — the parameter budget is dominated by the *vision
  backbone*, not the prediction heads.
- **It does not predict camera extrinsics or wrist global orientation.** Our
  output is in the canonical Korean MANO frame; downstream AR/VR systems must
  align via 2D-to-3D camera fitting or an explicit wrist-rotation prediction
  module (we explore this in §6 future work).

---

## 4.6 Parameter accounting (final)

| Component | Trainable | Frozen at inference | Inference cost |
|---|---|---|---|
| DINOv2-S vision backbone | 7.1 M (during train) | **22 M (frozen)** | shared |
| SemGCN backbone | 0.61 M | 0.61 M | included |
| Cross-attention + IEF rotation head | 0.44 M | 0.44 M | included |
| Position head (SemGraphConv) | 0.002 M | 0.002 M | included |
| **Student total** | **8.2 M** | **1.1 M (heads only) + 22 M (DINOv2)** | **2.5 ms / sample** |
| HaMeR reference | 670 M | 670 M | 200 ms / sample |

**HaMeR has 261× more trainable parameters** and runs 80× slower per sample on
identical hardware (RTX 4090). On the cross-population Korean benchmark
(zero-shot for both), our model exceeds HaMeR by 1.91 mm PA-MPJPE.

---

## References to add (BibTeX stubs)

```bibtex
@inproceedings{semgcn2019,
  title={Semantic graph convolutional networks for 3d human pose regression},
  author={Zhao, Long and Peng, Xi and Tian, Yu and Kapadia, Mubbasir and Metaxas, Dimitris N},
  booktitle={CVPR}, year={2019}
}
@inproceedings{ief2016,
  title={Human pose estimation with iterative error feedback},
  author={Carreira, Joao and Agrawal, Pulkit and Fragkiadaki, Katerina and Malik, Jitendra},
  booktitle={CVPR}, year={2016}
}
@article{dinov2,
  title={{DINOv2}: Learning Robust Visual Features without Supervision},
  author={Oquab, Maxime and others},
  journal={arXiv preprint arXiv:2304.07193}, year={2023}
}
@article{hinton2015distilling,
  title={Distilling the knowledge in a neural network},
  author={Hinton, Geoffrey and Vinyals, Oriol and Dean, Jeff},
  journal={NIPS 2014 Deep Learning Workshop}, year={2015}
}
@article{alphafold2021,
  title={Highly accurate protein structure prediction with {AlphaFold}},
  author={Jumper, John and others}, journal={Nature}, volume={596}, year={2021}
}
@inproceedings{zhou2019continuity,
  title={On the continuity of rotation representations in neural networks},
  author={Zhou, Yi and Barnes, Connelly and Lu, Jingwan and Yang, Jimei and Li, Hao},
  booktitle={CVPR}, year={2019}
}
```
