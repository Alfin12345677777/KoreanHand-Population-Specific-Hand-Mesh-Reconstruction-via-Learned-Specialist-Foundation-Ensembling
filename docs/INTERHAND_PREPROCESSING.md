# InterHand2.6M Preprocessing Guide
**For integrating into Handpose_project training pipeline**  
**Written: 2026-05-06**

---

## 1. Overview

We want to extract from InterHand2.6M:
- **2D landmarks** (42-dim, normalized) — for GCN input
- **3D joints** (21x3 mm, wrist-centered) — for position supervision
- **MANO rotations** (16x3x3 rotation matrices) — for rotation supervision
- **RGB images** (224x224 crops) — for CNN input

All must match FreiHAND's conventions exactly so the model sees consistent data.

---

## 2. What to Filter (Keep Only These)

From 1.36M total train annotations, keep samples where:
1. `hand_type == "right"` (discard left + interacting) → ~343K
2. `hand_type_valid == 1` (annotator confident)
3. All 21 right-hand joints valid in `joint_valid` field
4. MANO fit exists for this (capture, frame) in MANO_NeuralAnnot.json
5. Image file exists on disk

Expected yield: ~300-340K usable samples.

---

## 3. Joint Ordering Mapping

### InterHand → MediaPipe (21 joints)

InterHand uses **tip-first** ordering per finger. MediaPipe uses **MCP-first**.

```
InterHand right hand (indices 0-20):
  0:thumb_tip  1:thumb_IP   2:thumb_MCP  3:thumb_CMC
  4:index_tip  5:index_DIP  6:index_PIP  7:index_MCP
  8:mid_tip    9:mid_DIP    10:mid_PIP   11:mid_MCP
  12:ring_tip  13:ring_DIP  14:ring_PIP  15:ring_MCP
  16:pinky_tip 17:pinky_DIP 18:pinky_PIP 19:pinky_MCP
  20:wrist

MediaPipe (our standard, indices 0-20):
  0:wrist
  1:thumb_CMC  2:thumb_MCP  3:thumb_IP   4:thumb_tip
  5:index_MCP  6:index_PIP  7:index_DIP  8:index_tip
  9:mid_MCP    10:mid_PIP   11:mid_DIP   12:mid_tip
  13:ring_MCP  14:ring_PIP  15:ring_DIP  16:ring_tip
  17:pinky_MCP 18:pinky_PIP 19:pinky_DIP 20:pinky_tip
```

**Reorder array:**
```python
# IH_joints_3d shape: (21, 3) in InterHand order
# Convert to MediaPipe order:
IH_TO_MP = [20, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16]
mp_joints = ih_joints[IH_TO_MP]  # now in MediaPipe order
```

---

## 4. MANO Rotation Processing

### 4.1 Add Mean Pose Back

InterHand stores: `pose = actual_axis_angle - hands_mean`

```python
import pickle
with open('models/MANO_RIGHT_numpy.pkl', 'rb') as f:
    mano_model = pickle.load(f, encoding='latin1')
hands_mean = mano_model['hands_mean']  # (45,) — 15 finger joints only

# InterHand pose is (48,): [wrist(3), fingers(45)]
pose = np.array(entry['right']['pose'])  # (48,)
pose[3:48] += hands_mean  # Add mean back to finger joints
# Wrist (pose[0:3]) is already actual axis-angle, NOT mean-subtracted
```

### 4.2 Convert to Rotation Matrices

```python
# Reshape to (16, 3) axis-angle
aa = pose.reshape(16, 3)
# Convert to (16, 3, 3) rotation matrices
rot_mat = axis_angle_to_matrix(torch.from_numpy(aa)).numpy()
```

### 4.3 Sign Flip Fix (CRITICAL)

InterHand uses opposite flex sign on 9 out of 15 finger joints.
These joints need their z-axis rotation component negated:

```python
_FLIP_JOINTS = [1, 2, 4, 5, 7, 8, 10, 11, 14]
# These are MANO joint indices (0=wrist, 1=index_MCP, ..., 15=thumb_IP)

# After converting to axis-angle but BEFORE converting to rotation matrix:
for j in _FLIP_JOINTS:
    aa[j, 2] *= -1  # negate z-component of axis-angle
```

**IMPORTANT:** Verify this fix by comparing InterHand rotations to FreiHAND.
After the fix, per-joint mean angles should be similar between datasets.
If they diverge by > 10°, the flip indices may need adjustment.

### 4.4 Verification Script

After processing, run this sanity check:
```python
# Compare InterHand vs FreiHAND rotation distributions
ih_angles = angles_from_identity(ih_rot[:, 1:])  # skip wrist
frei_angles = angles_from_identity(frei_rot[:, 1:])

# These should be within ~5° of each other per joint
for j in range(15):
    diff = abs(ih_angles[:, j].mean() - frei_angles[:, j].mean())
    assert diff < 15, f"Joint {j}: InterHand={ih_angles[:,j].mean():.1f}° vs FreiHAND={frei_angles[:,j].mean():.1f}° — MISMATCH"
```

---

## 5. 2D Landmark Extraction

Two options (Option A preferred):

### Option A: Project 3D joints using camera params (recommended)

```python
# Load camera params
with open('annotations/train/InterHand2.6M_train_camera.json') as f:
    cameras = json.load(f)

capture_id = str(annotation['capture'])
camera_name = str(annotation['camera'])

campos = np.array(cameras[capture_id]['campos'][camera_name])
camrot = np.array(cameras[capture_id]['camrot'][camera_name])  # 3x3
focal = np.array(cameras[capture_id]['focal'][camera_name])    # [fx, fy]
princpt = np.array(cameras[capture_id]['princpt'][camera_name]) # [cx, cy]

# World → Camera coordinates
joints_cam = (camrot @ (joints_world - campos).T).T  # (21, 3)

# Camera → 2D pixel coordinates (perspective projection)
x_2d = joints_cam[:, 0] / joints_cam[:, 2] * focal[0] + princpt[0]
y_2d = joints_cam[:, 1] / joints_cam[:, 2] * focal[1] + princpt[1]
landmarks_2d = np.stack([x_2d, y_2d], axis=-1)  # (21, 2) in pixels
```

### Option B: Run MediaPipe on images

Slower but gives landmarks in the same format our model sees at inference time.
Use only if Option A has issues.

---

## 6. 2D Landmark Normalization

**MUST match FreiHAND/HO3D normalization exactly:**

```python
# 1. Wrist-center
lm = landmarks_2d.copy()  # (21, 2) in pixels
lm -= lm[0:1]  # subtract wrist (joint 0 in MP order)

# 2. Scale by wrist → middle fingertip distance
mid_tip = lm[12]  # MediaPipe joint 12 = middle fingertip
scale = np.linalg.norm(mid_tip)
if scale < 1e-6:
    scale = 1.0  # degenerate, skip sample
lm /= scale

# 3. Flatten to (42,)
lm_flat = lm.flatten()  # (42,)

# 4. Clip extreme values
lm_flat = np.clip(lm_flat, -5.0, 5.0)
```

**DO NOT** normalize by per-sample std (DexYCB bug, causes 2.2x scale mismatch).

---

## 7. 3D Joint Normalization

```python
# InterHand 3D joints are in WORLD coordinates (mm)
# Our pipeline needs wrist-centered (mm)

joints_3d_mp = ih_joints_3d[IH_TO_MP]  # reorder to MediaPipe
joints_3d_mp -= joints_3d_mp[0:1]       # wrist-center (subtract wrist)
# Shape: (21, 3) in mm, wrist at origin
```

Check scale: bone lengths should be 20-80mm (similar to FreiHAND).
```python
index_bone = np.linalg.norm(joints_3d_mp[6] - joints_3d_mp[5])  # index PIP-MCP
assert 15 < index_bone < 100, f"Suspicious bone length: {index_bone}mm"
```

---

## 8. Image Cropping

InterHand images are full-frame (multiple camera views), NOT pre-cropped.
Each annotation has a `bbox: [xmin, ymin, width, height]`.

```python
from PIL import Image

img = Image.open(image_path)
x, y, w, h = annotation['bbox']

# Square crop with padding (same as FreiHAND's 224x224)
cx, cy = x + w/2, y + h/2
side = max(w, h) * 1.3  # 30% padding
x1 = max(0, int(cx - side/2))
y1 = max(0, int(cy - side/2))
x2 = min(img.width, int(cx + side/2))
y2 = min(img.height, int(cy + side/2))

crop = img.crop((x1, y1, x2, y2))
crop = crop.resize((224, 224), Image.BILINEAR)
crop.save(output_path, 'JPEG', quality=95)
```

**Adjust 2D landmarks accordingly:**
```python
# Landmarks were in original image pixel coords
# After crop, remap:
lm_pixel[:, 0] = (lm_pixel[:, 0] - x1) / (x2 - x1) * 224
lm_pixel[:, 1] = (lm_pixel[:, 1] - y1) / (y2 - y1) * 224
# Then normalize as in Section 6
```

---

## 9. Output Files

Save preprocessed data as NumPy arrays matching FreiHAND format:

| File | Shape | Type | Description |
|------|-------|------|-------------|
| `interhand_landmarks.npy` | (N, 42) | float32 | Normalized 2D landmarks |
| `interhand_joints_3d.npy` | (N, 21, 3) | float32 | Wrist-centered 3D joints (mm) |
| `interhand_rotations.npy` | (N, 16, 3, 3) | float32 | MANO rotation matrices |
| `interhand_image_paths.json` | list of N strings | — | Paths to cropped 224x224 JPEGs |

---

## 10. Integration into Training Script

In `train_hybrid_rgb_gcn.py`, add after DexYCB loading:

```python
IH_LM_NPY  = os.path.join(DATA_DIR, 'interhand_landmarks.npy')
IH_J3D_NPY = os.path.join(DATA_DIR, 'interhand_joints_3d.npy')
IH_ROT_NPY = os.path.join(DATA_DIR, 'interhand_rotations.npy')

if os.path.exists(IH_LM_NPY):
    lm_ih  = np.load(IH_LM_NPY).astype(np.float32)
    j3d_ih = np.load(IH_J3D_NPY).astype(np.float32)
    rot_ih = np.load(IH_ROT_NPY).astype(np.float32)
    N_ih   = len(lm_ih)
    parts_lm.append(lm_ih)
    parts_j3d.append(j3d_ih)
    parts_rot.append(rot_ih)
    parts_hrot.append(np.ones(N_ih, dtype=np.float32))   # HAS rotation!
    parts_himg.append(np.ones(N_ih, dtype=np.float32))   # HAS images!
    parts_fidx.append(np.full(N_ih, -1, dtype=np.int64)) # custom image loading
    print(f'  InterHand: {N_ih} samples (position + rotation + images)')
```

**Image loading:** Will need custom path logic since InterHand images are in a different directory structure than FreiHAND. Either:
- Save cropped images to `data/interhand_crops/` with sequential naming
- Or modify `HybridDataset.__getitem__` to handle InterHand paths

---

## 11. Checklist Before Training

- [ ] Joint reorder IH→MP verified (compare skeleton visualization)
- [ ] Mean pose added back (`pose[3:48] += hands_mean`)
- [ ] Sign flip applied on joints `[1, 2, 4, 5, 7, 8, 10, 11, 14]`
- [ ] 2D normalization: wrist-centered, scaled by wrist→middle_tip distance
- [ ] 3D joints: wrist-centered, mm units, bone lengths 20-80mm
- [ ] Rotation matrices: det ≈ 1.0, per-joint angles match FreiHAND distribution
- [ ] Images: 224x224 square crops, hand centered, ~30% padding
- [ ] No left-hand or interacting samples leaked in
- [ ] Val split: by subject or capture (not random) to avoid leakage

---

## 12. Common Pitfalls

| Pitfall | Impact | How to Avoid |
|---------|--------|-------------|
| Forget `+= hands_mean` | Rotations ~23° off, all fingers look slightly open | Always add mean pose to `pose[3:48]` |
| Wrong joint reorder | 3D joints garbled, bones cross each other | Verify with skeleton visualization |
| Skip sign flip | 9/15 joints have wrong flex direction, flat hands | Apply on `_FLIP_JOINTS` before axis_angle_to_matrix |
| Normalize by per-sample std | 2.2x scale mismatch with FreiHAND (DexYCB bug) | Always use wrist→middle_tip distance |
| Use camera coords instead of world coords | Scale/orientation mismatch | Use `world_coord` from joint_3d.json |
| Include left hands | Model trained on right-hand only | Filter `hand_type == "right"` |
| Include interacting hands | Occluded/ambiguous joints | Filter `hand_type == "right"` only |
| Random val split | Same hand from different cameras in train+val | Split by `capture` or `subject` |

---

## 13. Estimated Resources

| Step | Time | Disk |
|------|------|------|
| Download images (80GB) | 4-8 hours | 126GB (tar) + 80GB (unzipped) |
| Crop to 224x224 | ~2 hours | ~15GB (340K JPEGs) |
| Extract landmarks + rotations | ~30 min | ~500MB (.npy files) |
| Total after cleanup | — | ~95GB (crops + npy) |

After cropping, delete original full-resolution images to save ~80GB.
After unzipping, delete tar parts to save ~126GB.
