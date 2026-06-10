# Korean Hand Reconstruction — Presentation Script

Each section has:
- **Slide:** short text to put on the slide
- **Say:** what to actually say (full sentences, simple words)

Total: 10 slides, ~10–12 minutes.

---

## Slide 1 — Title

**Slide:**
> **A 3D Hand Model for Korean Hands**
> From 2D Landmarks + a Photo
>
> [Your name]
> [Date]

**Say:**
> Hi everyone. My project is about building a 3D hand model for Korean people. The big idea is: you give the system one photo of a hand and 2D dots on the fingers, and it gives back a full 3D hand that looks like a real Korean hand. Today I'll show what we built, why we built it this way, what works, and what's next.

---

## Slide 2 — The Problem

**Slide:**
> **Why Korean hands?**
> - Most hand models are made from Western hands (MANO)
> - Korean hands have different proportions
> - We need accuracy for AR, VR, medical use
> - **No public Korean hand model exists**

**Say:**
> Almost every 3D hand model used in research today was built from Western people's hands. The most popular one is called MANO. The problem is that Korean hands are not the same shape. Finger lengths, palm width, joint positions are all a little different. If you use a Western model on a Korean hand, it never quite fits. So for any real use case — AR, VR, ergonomic studies, medical — you want a model that was built for Korean hands. Right now, there isn't one. That's the gap we're filling.

---

## Slide 3 — What We Had to Work With

**Slide:**
> **Our raw materials**
> - 4,532 Korean hand 3D scans (from a laser scanner)
> - 130,000 photos with 2D dots + pose labels (FreiHAND)
> - 286,000 InterHand photos
> - 83,000 HO3D photos
> - 33,000 DexYCB photos
> - **Total: ~533,000 training samples**

**Say:**
> We had two kinds of data. First, we have 4,532 real 3D scans of Korean hands from a laser scanner. These tell us what a Korean hand actually looks like in 3D. Second, we have hundreds of thousands of regular hand photos from public datasets, with labels for the 2D finger positions and the joint angles. The catch: none of those photo datasets are Korean. So we have Korean shape, but Western poses. The trick of the whole project is putting these two together.

---

## Slide 4 — What We Built

**Slide:**
> **Our model: HybridRGBGCN**
>
> ```
> 2D hand dots (21 points) ─► Graph Network (SemGCN)
> Hand photo (224×224)     ─► Vision Transformer (DINOv2)
>                                    │
>                              Mix the two
>                                    │
>                         ┌──────────┴──────────┐
>                   3D joints (21 mm)     Joint angles (16 rotations)
>                                                   │
>                                       Korean hand template
>                                                   │
>                                         Korean 3D hand mesh
> ```

**Say:**
> Here is the model. It takes two things as input. One: the 2D dot positions of the 21 hand landmarks. Two: the photo. The 2D dots go through a small graph network — it knows that finger joints connect to each other in a specific way, so it uses the hand's bone structure. The photo goes through a pretrained vision model called DINOv2, which gives us features like shading and shape. We mix these two together, and then two small heads predict the answer: one head predicts where each joint is in 3D space, the other head predicts how each joint is rotated. Once we have the rotations, we apply them to a Korean hand template — that gives us the final 3D Korean hand mesh.

---

## Slide 5 — Training Recipe

**Slide:**
> **How we trained**
> - 51 epochs, batch size 64, ~9 hours on one GPU
> - 4 phases:
>   2. Warm up the fusion layer
>   3. Train everything
>   4. Fine-tune
> - 7 loss functions teach the model:
>   - position of joints
>   - rotation of joints
>   - bone length stays correct
>   - bone direction stays correct
>   - rotations match positions
>   - mesh looks right (vertex loss)

**Say:**
> We trained for 50 epochs, which took about 9 hours on a single GPU. We did it in three phases. First, we warm up the mixing layer alone so it learns to combine the image and the dots without breaking what's already inside. Then we train everything together. Then we fine-tune. We used six loss functions at the same time. They each teach the model a different thing — get the joints in the right place, get the angles right, keep the bones the correct length, point them in the correct direction, make sure the rotations and positions agree with each other, and finally, make sure the final 3D mesh looks correct. Each loss has a weight. We tuned the weights over about 20 experiments.

---

## Slide 6 — Why We Picked These Choices

**Slide:**
> **Why this design?**
>
> | Choice | Reason |
> |---|---|
> | Graph network (SemGCN) | The hand IS a graph (joints + bones) |
> | DINOv2 (frozen at first) | Pretrained on millions of images, gives free vision features |
> | Predict rotations, not vertices | Rotations are small (16×3), vertices are big (778×3) |
> | Korean-shaped MANO template | Keeps MANO's math, swaps in Korean shape |
> | Iterative refinement (IEF) | Predicting once is hard. Predicting and fixing 3 times is easier. |

**Say:**
> Every choice we made was for a reason. We use a graph network because a hand really is a graph — fingers connect to knuckles, knuckles connect to the wrist. The graph network can use that structure for free. We use DINOv2 because it was trained on millions of natural images, so it already knows about shading and edges; we don't need to relearn that. We predict joint rotations instead of every single mesh vertex because rotations are only 16 numbers per hand, while a mesh has thousands of vertices. Smaller output, easier learning. For the Korean part, we didn't rebuild MANO from scratch — we kept all of MANO's math, but swapped in Korean shape parameters. So we get Korean geometry for free. And finally, predicting 3D from 2D is hard in one shot, so the model predicts once, looks at how wrong it is, and corrects itself three times in a row. We call this iterative refinement.

---

## Slide 7 — Results vs Other Methods

**Slide:**
> **Numbers on FreiHAND validation**
>
> | Method | Input | PA-MPJPE (mm) ↓ |
> |---|---|---|
> | HandOccNet (2022) | photo only | **5.8** |
> | HaMeR (2024) | photo only | ~6.0 |
> | METRO (2021) | photo only | 6.7 |
> | MobRecon (2022) | photo only | 6.1 |
> | **Ours (v22)** | **photo + 2D dots** | **7.2** |
> | Simple 2D→3D lift | 2D dots only | ~9.0 |
>
> - Mean joint rotation error: **13.5°**
> - On Korean mesh (internal): vertex error **5.9 mm**, F@5mm **53%**

**Say:**
> Let's look at the numbers. The standard metric on the FreiHAND benchmark is called PA-MPJPE — basically how far off each finger joint is from the truth, in millimeters. The very best methods score around 5.8 to 6.0 millimeters. They use only the photo as input, no extra information. Our model scores 7.2 millimeters, which is about one millimeter behind. But — and this is important — those top methods are huge transformer models trained on millions of images. We're a much smaller model. If we compare to methods that take 2D dots like we do, the simple baseline is around 9 millimeters, and we're at 7.2 — so we're a clear improvement in our category. Our rotation error is 13.5 degrees on average, which is competitive. And on the Korean mesh we built, the vertex error is just under 6 millimeters.

---

## Slide 8 — Visual Results

**Slide:**
> *(Show `presentation_main.png` and `presentation_mesh_skeleton_smooth.png`)*
>
> **Five test poses:** Open Hand • Relaxed • Grip • Fist • Pinch
> - GT skeleton (blue) — what the truth is
> - Predicted skeleton (red) — what our model says
> - Korean mesh — what the final hand looks like

**Say:**
> Numbers are one thing, but you also want to see if the hands look right. Here we picked five different hand poses — open hand, relaxed, grip, fist, and pinch — and ran them through the model. The blue skeleton is the ground truth, the red one is our prediction. You can see the predictions match the truth pretty closely. The bottom row shows the final 3D mesh in Korean hand shape. The mesh smoothly follows the joints, fingers curl naturally. The pinch and fist poses are the hardest, and they're still close. This is the kind of figure we'll put in the paper to show that the system works.

---

## Slide 9 — Honest Limits

**Slide:**
> **What's not perfect yet**
> - We use GT 2D dots as input — real world would use a 2D detector
> - DINOv2 is frozen — it doesn't learn hand-specific features
> - InterHand rotation labels still have noise — we can't fully use them yet
> - No Korean test set — we evaluate Korean shape on Western photo data

**Say:**
> I want to be honest about what's not perfect yet. First, we're using the ground truth 2D dots from the dataset. In a real product, you'd use a 2D detector like MediaPipe to find those dots, and that adds error. Second, the vision model DINOv2 is frozen — we don't update its weights. That means it doesn't get any better at understanding hands specifically. We're trying to fix that right now in our v26 and v27 experiments. Third, we have a giant dataset called InterHand with 286,000 hands, but its rotation labels use a different convention from ours, and we're still working out the alignment. Fourth, and this is the big one — we built a Korean hand model, but we don't have Korean test data. We measure quality on Western photo datasets. So we can't quantitatively prove the Korean part yet. That's the next data collection job.

---

## Slide 10 — What's Next + Paper Plan

**Slide:**
> **Roadmap**
> 1. Unfreeze DINOv2 → expect 1–2 mm gain (running now)
> 2. Add a real 2D detector for end-to-end testing
> 3. Collect 50 Korean hand photos for evaluation
> 4. Try temporal data (when ego-hand drive arrives)
>
> **Paper plan**
> - Section: problem (Korean hands are different)
> - Section: method (GCN + DINOv2 + Korean template + IEF)
> - Section: experiments (3 tables — vs SOTA, ablation, per-joint)
> - Section: Korean evaluation (key contribution)
> - Target: a workshop or short conference paper first

**Say:**
> Looking forward: we're running an experiment right now that unfreezes the vision model, and we expect that alone to cut the error by 1 to 2 millimeters. After that, we'll plug in a real 2D dot detector so the system works on any photo without help. The most important next step is collecting actual Korean hand photos — even fifty would give us a real Korean evaluation number, which is what makes this paper actually about Korean hands and not just another FreiHAND number. Long term, when we get the 3-terabyte ego video dataset, we'll add motion as another cue.
>
> For the paper itself, I'm thinking four sections. First, the problem — Western models on Korean hands. Second, the method we just walked through. Third, the experiments — three tables: comparison with state-of-the-art, an ablation showing which component matters how much, and per-joint error breakdown. Fourth, and most important, the Korean evaluation. I'd aim for a workshop paper first, because the Korean shape contribution is novel even if our raw numbers on Western benchmarks aren't yet beating the giants. Once we have Korean test data, we can target a stronger venue.
>
> Thank you. Happy to take questions.

---

## Tips for delivery

- **Pace:** read the "Say" text slowly. Each slide is about 60–90 seconds.
- **Numbers:** when you say "7.2 millimeters", point at the row in the table.
- **Figures:** for slide 8, switch between the skeleton image and the mesh image — don't squeeze both at once.
- **Questions you'll probably get:**
  - *"Why not just use HaMeR?"* → HaMeR is RGB-only and huge. We're lighter and we plug in a Korean template. Different goal.
  - *"How much does the Korean template actually help?"* → We can't say quantitatively until we have Korean test photos. That's why it's the next milestone.
  - *"What's the inference time?"* → [Fill in after timing — model is small, should be well under 50 ms on a GPU.]
  - *"Why graph network instead of MLP?"* → A hand has a known connectivity (fingers, knuckles, wrist). MLPs ignore that. Graph nets use it for free.

---

## Files to show on slides

| Slide | File |
|---|---|
| 4 | (architecture diagram — make one in Keynote/PowerPoint) |
| 7 | `outputs/presentation_error_analysis.png` (if you want a chart) |
| 8 | `outputs/presentation_main.png` + `outputs/presentation_mesh_skeleton_smooth.png` |
| 9 | `outputs/presentation_training_progress.png` (shows convergence is real) |
| 10 | (roadmap — text only is fine) |
