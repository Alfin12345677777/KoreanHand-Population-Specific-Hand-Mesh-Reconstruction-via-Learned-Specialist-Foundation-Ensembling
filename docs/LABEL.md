# Korean Hand Test Set — Capture Protocol

Use this checklist when collecting the Korean evaluation data. Keep a printed
copy at the capture station so you don't have to context-switch mid-session.

---

## 1. Equipment Checklist

- [ ] Laptop with webcam **OR** phone with tripod
- [ ] Plain background — a white sheet, a wall, or a folded poster board
- [ ] **Scale reference** — a credit card or ruler kept in frame (lets you recover physical size from pixels later)
- [ ] Soft side lighting (window, lamp at 45°) — **avoid** overhead fluorescent (kills depth shading)
- [ ] Printed consent forms × number of subjects
- [ ] This checklist

Optional but recommended:
- [ ] Tripod / phone stand (handheld shake = blurry edges = bad landmarks)
- [ ] iPhone with LiDAR if you want depth ground truth

---

## 2. Consent Form Template

Print one per subject. Keep signed copies offline; do NOT commit them to git.

```
─────────────────────────────────────────────────────────────────
Korean Hand Reconstruction Research — Photo Consent

I, ____________________________ (printed name)

agree that photographs of my hand may be captured for academic
research at Handong Global University, used to evaluate a 3D hand
reconstruction model, and may appear (anonymized — no face) in
academic papers, posters, and presentations.

I understand:
  - No personally identifying information beyond my hand will be
    captured. My face will not be photographed.
  - I may withdraw at any time during the session.
  - The images will be stored on the project's research computer
    and will not be sold or licensed to third parties.

Signature: ____________________________   Date: ________________

Subject ID assigned (filled by researcher): s____
─────────────────────────────────────────────────────────────────
```

Save signed forms locally at `data/korean_test/consent/s01_signed.pdf`
(this folder must be in `.gitignore`).

---

## 3. Subject Roster

Fill in as you go. Target 5 (minimum) to 10 (paper-ready).

| ID  | Date | Hand size | Sex | Notes |
|-----|------|-----------|-----|-------|
| s01 |      |           |     |       |
| s02 |      |           |     |       |
| s03 |      |           |     |       |
| s04 |      |           |     |       |
| s05 |      |           |     |       |
| s06 |      |           |     |       |
| s07 |      |           |     |       |
| s08 |      |           |     |       |
| s09 |      |           |     |       |
| s10 |      |           |     |       |

(*Hand size: measure middle-finger length tip → MCP in cm.*)

---

## 4. Pose List — Capture all 10 per subject

| # | Pose name | Description |
|---|-----------|-------------|
| 1 | `open`     | Hand flat, fingers extended, palm down |
| 2 | `relaxed`  | Natural rest pose, slight curl |
| 3 | `grip`     | Holding an imaginary cylinder (mug) |
| 4 | `fist`     | Closed fist, thumb on outside |
| 5 | `pinch`    | Thumb tip touching index tip |
| 6 | `ok`       | Thumb + index forming a circle, other fingers up |
| 7 | `thumbsup` | Closed fist with thumb extended up |
| 8 | `point`    | Index extended, others curled |
| 9 | `L`        | Thumb + index extended at 90°, others curled |
| 10 | `writing` | Holding an imaginary pen |

---

## 5. Angle List — 3 per pose

| Code    | Description |
|---------|-------------|
| `top`   | Camera directly above the hand (top-down) |
| `45`    | Camera ~45° from above-right |
| `front` | Camera at the side, palm facing camera |

**Per subject:** 10 poses × 3 angles = **30 photos**.

---

## 6. Capture Steps

For each subject:

1. Subject signs consent. Researcher assigns next free `s##`.
2. Subject sits at the table. Right hand resting comfortably on the background.
3. Scale reference (card / ruler) flat in frame, **outside the hand region**.
4. Launch the capture tool:
   ```bash
   my_venv/bin/python scripts/capture_korean.py --subject s05
   ```
5. The window shows live MediaPipe skeleton overlay.
   - **Wait until the skeleton looks right** before pressing space.
   - HUD shows current `(subject, pose, angle, taken)`.
6. For each of the 10 poses:
   - Subject forms the pose.
   - For each of 3 angles:
     - Verify skeleton overlay matches the hand cleanly.
     - Press **SPACE** → file saved as `s05_open_top.jpg` (plus `.json` with the live landmarks).
     - Press **A** → cycle to next angle.
   - After 3 angles, press **N** → cycle to next pose. Angle resets to `top`.
7. After all 10 poses (30 photos), press **S** → cycle to next subject. Pose + angle reset.

Hotkeys: `SPACE`=save · `N`=next pose · `A`=next angle · `S`=next subject · `Q`/`ESC`=quit.

---

## 7. Quality Control During Capture

Reject and re-take immediately if any of:

- Hand is partially out of frame
- Skeleton overlay is jumping wildly between frames
- A finger appears doubled or misplaced in the overlay
- Hand is motion-blurred
- Subject's face is in frame (privacy)
- Background has another hand visible

If the same pose × angle keeps failing → adjust lighting or angle and try again.
**Better to capture 25 clean photos per subject than 30 noisy ones.**

---

## 8. Post-Capture Processing

After all subjects are done (or after each subject if you prefer):

```bash
my_venv/bin/python scripts/preprocess_korean_test.py
```

This:
- Re-runs MediaPipe on every photo (or uses the sidecar JSON if already detected)
- Crops & resizes to 224×224, saved to `data/korean_test/rgb/`
- Saves `.npy` arrays for landmarks / labels / validity
- Writes `data/korean_test/manifest.json` with per-subject counts

Expected throughput: ~2 photos/sec on a CPU.

---

## 9. Sanity Checks

After preprocessing:

```bash
my_venv/bin/python -c "
import numpy as np, json
m = json.load(open('data/korean_test/manifest.json'))
print('samples:', m['n_samples'], '| invalid skipped:', m['n_invalid_skipped'])
print('subjects:', m['n_subjects'], '| poses:', m['n_poses'])
lm = np.load('data/korean_test/landmarks_2d.npy')
print('landmarks_2d:', lm.shape, 'NaN frac:', np.isnan(lm).mean())
"
```

Sanity rules:
- `n_invalid_skipped` should be < 10% of total
- `n_subjects` should match your roster
- `landmarks_2d.shape == (N, 21, 2)` (MediaPipe outputs 21 landmarks)
- NaN fraction should be 0.0 unless you used `--keep-invalid`

---

## 10. What's Next (after you have ≥ 150 photos)

1. **Run v22 on the Korean set** — gives the first Korean number for the paper.
   (Eval script update is a separate task — ping Claude.)
2. **Re-run with v26 / v27** once those finish — gives the Korean ablation row.
3. **(Optional) Capture 3D ground truth** with iPhone LiDAR or COLMAP multi-view
   if you want PA-MPVPE on real Korean meshes.

---

## 11. Folder Layout Reference

```
data/korean_test/
├── CONSENT.txt              # plain-text log of who consented when
├── consent/                 # *.pdf signed forms (NOT in git)
├── raw/                     # capture output, one .jpg + .json per shot
│   ├── s01_open_top.jpg
│   ├── s01_open_top.json
│   ├── s01_open_45.jpg
│   └── ...
├── rgb/                     # preprocessed 224x224 crops
│   ├── 0000.jpg
│   ├── 0001.jpg
│   └── ...
├── landmarks_2d.npy         # (N, 21, 2) pixel coords in original image
├── landmarks_norm.npy       # (N, 21, 2) normalized 0-1 coords
├── subject_id.npy           # (N,)
├── pose_label.npy           # (N,)
├── angle.npy                # (N,)
├── valid.npy                # (N,) bool
├── bbox.npy                 # (N, 4) crop bbox in original image
└── manifest.json
```

Add `data/korean_test/consent/` and any signed PDFs to `.gitignore`. Do **NOT** commit consent forms.
