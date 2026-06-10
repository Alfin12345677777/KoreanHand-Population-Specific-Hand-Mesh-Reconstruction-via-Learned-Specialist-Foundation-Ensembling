# Full Pipeline: RGB Image to Posed Mesh

## Overview

```
RGB Image (224x224) + 2D Landmarks (21x2)
        |
        v
  ┌─────────────────────────────────┐
  │      HybridRGBGCN Model         │
  │                                 │
  │  ┌───────────┐  ┌────────────┐  │
  │  │ SemGCN    │  │ DINOv2-S   │  │
  │  │ Backbone  │  │ CNN        │  │
  │  │ (2D→feat) │  │ (RGB→feat) │  │
  │  └─────┬─────┘  └─────┬──────┘  │
  │        │               │        │
  │        v               v        │
  │  ┌─────────────────────────┐    │
  │  │  Cross-Attention Fusion │    │
  │  │  + IEF (3 iterations)   │    │
  │  └────────┬────────────────┘    │
  │           │                     │
  │     ┌─────┴──────┐              │
  │     v            v              │
  │  Position     Rotation          │
  │  Head         Head              │
  │  (21x3 mm)   (16x3x3 SO(3))    │
  └─────┬────────────┬─────────────┘
        │            │
        │            v
        │   ┌────────────────────┐
        │   │ Forward Kinematics │  Deterministic
        │   │ (16 joint transforms)│ (not learned)
        │   └────────┬───────────┘
        │            v
        │   ┌────────────────────┐
        │   │ Linear Blend       │  Deterministic
        │   │ Skinning (LBS)     │  (not learned)
        │   │ 778 verts + weights│
        │   └────────┬───────────┘
        │            v
        │   ┌────────────────────┐
        │   │ Loop Subdivision   │  Optional
        │   │ (778→3093→12337)   │  (post-LBS)
        │   └────────┬───────────┘
        │            v
        │        Posed Mesh
        │        (OBJ file)
        v
   3D Skeleton
   (21 joints, mm)
```

---

## Stage 1: Input

| Input | Shape | Source |
|-------|-------|--------|
| RGB image | (3, 224, 224) | Camera / FreiHAND dataset |
| 2D landmarks | (21, 2) | MediaPipe or GT annotations |

---

## Stage 2: Feature Extraction (Learned)

### GCN Backbone (SemGCN)
- Input: 2D landmarks (21x2) normalized to [-1, 1]
- Architecture: 6-layer SemGCN with adjacency learning
- Output: per-joint features (21, 128)
- Trainable: Yes

### CNN Backbone (DINOv2-S, frozen)
- Input: RGB image (3, 224, 224)
- Architecture: DINOv2 ViT-Small (pretrained, frozen)
- Output: spatial features (1, 384, 14, 14) projected to (1, 128, 14, 14)
- Trainable: No (frozen in v18/v19)

---

## Stage 3: Fusion + Prediction Heads (Learned)

### Cross-Attention Fusion
- GCN joint features attend to CNN spatial features
- Query: GCN features (21, 128) -> projected
- Key/Value: CNN features (196, 128) -> projected
- Output: fused features per joint (21, 128)

### Position Head
- MLP: fused features -> 21x3 joint positions (mm, wrist-relative)
- Loss: SmoothL1 + bone length + bone direction

### Rotation Head (FusionRotHead with IEF)
- **Residual rotation**: initialized from MANO hands_mean pose
- **IEF loop** (3 iterations):
  1. Encode current rotation as 6D (per joint)
  2. Concatenate with base fused features
  3. MLP predicts delta rotation (6D -> 3x3 via SVD)
  4. Compose: `R_new = R_delta @ R_current`
- Output: 16 rotation matrices (16, 3, 3) in SO(3)
- Loss: Combined geodesic + Frobenius, with focal per-joint weighting

---

## Stage 4: Forward Kinematics (Deterministic)

- Input: 16 local rotation matrices + rest joints from template
- MANO kinematic tree (16 joints):
  ```
  wrist(0) -> I_MCP(1) -> I_PIP(2) -> I_DIP(3)
           -> M_MCP(4) -> M_PIP(5) -> M_DIP(6)
           -> P_MCP(7) -> P_PIP(8) -> P_DIP(9)
           -> R_MCP(10) -> R_PIP(11) -> R_DIP(12)
           -> T_CMC(13) -> T_MCP(14) -> T_IP(15)
  ```
- For each joint j: `T_world[j] = T_world[parent[j]] @ T_local[j]`
- Output: 16 world transforms (16, 4, 4) + posed joint positions (16, 3)

---

## Stage 5: Linear Blend Skinning (Deterministic)

- Input: rest vertices (778, 3), blend weights (778, 16), world transforms (16, 4, 4)
- Template: Korean-shaped MANO (`korean_mano_template.npz`)
  - Fitted betas (max |beta| = 3.0) for Korean hand proportions
  - Min bone ratio: 0.909, max direction error: 5 deg vs MANO
- Skinning: `v_posed[i] = sum_j(w[i,j] * T_skin[j] @ v_rest[i])`
  - Where `T_skin[j] = T_world[j] @ T_rest[j]^-1`
- Output: posed vertices (778, 3)

---

## Stage 6: Post-Processing (Optional)

### Loop Subdivision
- After LBS (never before — subdivision must happen post-pose)
- 0 iters: 778 verts, 1538 faces (fast, for training/debug)
- 1 iter: ~3093 verts (paper figures)
- 2 iters: ~12337 verts (high-quality rendering)

### Output Modes
| Mode | Space | Units | Use Case |
|------|-------|-------|----------|
| canonical | MANO rest-pose frame | meters | FK quality check |
| aligned | Procrustes to GT skeleton | mm | Paper overlay figures |
| export | wrist-centered | mm | Blender, 3D printing |

---

## What Is Learned vs Deterministic

| Component | Learned? | Parameters |
|-----------|----------|------------|
| SemGCN backbone | Yes | ~2.5M |
| DINOv2-S backbone | No (frozen) | 22M (not updated) |
| Image projection | Yes | ~50K |
| Cross-attention | Yes | ~130K |
| Position head | Yes | ~80K |
| Rotation head (IEF) | Yes | ~200K |
| Forward Kinematics | No | 0 (deterministic) |
| LBS Skinning | No | 0 (deterministic) |
| Blend weights | No | Fixed from template |
| Rest pose / betas | No | Fixed from template |

**Total trainable: ~3M parameters**

---

## Training Losses (v19)

| Loss | Weight | What it supervises |
|------|--------|--------------------|
| Position (SmoothL1) | 1.0 | 21 joint positions |
| Bone length | 1.0 | Anatomical proportions |
| Bone direction | 1.0 | Joint angles |
| Rotation (geodesic+Frobenius) | 5.0 | 15 finger rotations (wrist excluded) |
| FK consistency | 1.0 | Rotation-position agreement |
| Bone symmetry (BMC) | 2.0 | Left-right consistency |
| **Vertex (planned v20)** | **0.1** | **778 mesh vertices via differentiable LBS** |

---

## Files

| File | Role |
|------|------|
| `scripts/train_hybrid_rgb_gcn.py` | Training script (model + losses) |
| `scripts/generate_korean_mano_mesh.py` | Mesh generation from predictions |
| `scripts/visualize_presentation.py` | Paper-quality figures |
| `scripts/generate_mano_mesh.py` | Debug baseline (pure MANO mesh) |
| `models/korean_mano_template.npz` | Korean-shaped MANO template |
| `models/MANO_RIGHT.pkl` | Original MANO model |

---

## Current Status

- **v18**: GPU 1, exploded at epoch 101 (best saved: epoch 91, 14.98 deg / 19.2mm)
- **v19**: GPU 0, training now (Frobenius + IEF + residual + focal)
- **Mesh pipeline**: Fully working (generate_korean_mano_mesh.py tested)
- **Next**: v20 vertex loss (differentiable LBS in training loop)
