#!/usr/bin/env python3
"""
Audit 3+4: Tiny overfit test + gradient flow check for v14.
Trains on 64 samples for 50 epochs. Must overfit (loss → near zero).
Logs gradient norms for every module.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from scripts.train_hybrid_rgb_gcn import (
    HybridRGBGCN, gram_schmidt_6d, geodesic_loss_no_wrist,
    axis_angle_to_matrix, MANO16_FROM_MP21
)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load real data (64 FreiHAND samples)
    lm = np.load('data/landmarks_2d.npy').astype(np.float32)[:64]
    import json
    with open('data/training_xyz.json') as f:
        xyz = json.load(f)
    j3d_all = np.array(xyz, dtype=np.float32) * 1000.0  # m → mm
    j3d_all -= j3d_all[:, 0:1]  # wrist-relative
    j3d = j3d_all[:64]

    rot_targets = np.load('data/rotation_targets_blended.npy').astype(np.float32)[:64]
    if rot_targets.ndim == 4 and rot_targets.shape[-2:] == (3, 3):
        rot_mat = torch.from_numpy(rot_targets)  # already rotation matrices
    else:
        rot_mat = axis_angle_to_matrix(torch.from_numpy(rot_targets))

    # Load images
    from PIL import Image
    from torchvision import transforms
    img_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    images = []
    for i in range(64):
        img_path = f'data/training/rgb/{i:08d}.jpg'
        img = Image.open(img_path).convert('RGB')
        images.append(img_transform(img))
    images = torch.stack(images)

    lm_t = torch.from_numpy(lm).to(device)
    j3d_t = torch.from_numpy(j3d).to(device)
    rot_t = rot_mat.to(device)
    images = images.to(device)
    has_image = torch.ones(64, dtype=torch.bool, device=device)

    # Create v14 model (PE + MHA + joint embed)
    model = HybridRGBGCN(img_proj_dim=512, pretrained_cnn=True, cnn_backbone='resnet50').to(device)

    # Freeze GCN + pos_head only (same as Phase 2 of real training — CNN is UNFROZEN)
    gcn_params = []
    for name, p in model.named_parameters():
        if any(x in name for x in ['gcn1', 'gcn2', 'gcn3', 'gcn4', 'bn1', 'bn2', 'bn3', 'bn4', 'pos_head']):
            p.requires_grad = False
            gcn_params.append(name)
        # Ensure CNN + rot_head are explicitly unfrozen
        elif 'cnn' in name or 'rot_head' in name:
            p.requires_grad = True

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Model: {sum(p.numel() for p in model.parameters()):,} total params")
    print(f"Trainable: {sum(p.numel() for p in trainable):,} params")
    print(f"Frozen: {len(gcn_params)} param groups (GCN + pos_head)")

    optimizer = torch.optim.Adam(trainable, lr=3e-3)

    print(f"\n{'='*70}")
    print(f"AUDIT 3: Overfit test — 64 samples, 200 epochs, lr=3e-3")
    print(f"{'='*70}")

    for epoch in range(200):
        model.train()
        optimizer.zero_grad()

        pos_pred, rot_pred = model(lm_t, images=images, has_image=has_image, return_rotations=True)

        # Pure rotation loss (same as v13_clean)
        rot_loss = geodesic_loss_no_wrist(rot_pred, rot_t)
        loss = 5.0 * rot_loss

        loss.backward()

        if epoch % 25 == 0 or epoch == 199:
            # Compute rotation error in degrees for monitoring
            with torch.no_grad():
                R_diff = rot_pred[:, 1:].transpose(-1, -2) @ rot_t[:, 1:]
                trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
                angles = torch.acos(((trace - 1) / 2).clamp(-1+1e-7, 1-1e-7))
                rot_deg = angles.rad2deg().mean().item()

            print(f"\nEpoch {epoch:3d}  loss={loss.item():.4f}  rot_loss={rot_loss.item():.4f}  rot_deg={rot_deg:.2f}°")

            # AUDIT 4: Gradient flow per module
            print(f"  {'Module':<35s} {'grad_norm':>10s}  {'param_norm':>10s}  {'ratio':>8s}")
            print(f"  {'-'*35} {'-'*10}  {'-'*10}  {'-'*8}")
            module_grads = {}
            for name, p in model.named_parameters():
                if p.grad is not None and p.requires_grad:
                    # Group by module
                    parts = name.split('.')
                    if 'rot_head' in name:
                        if 'q_proj' in name: mod = 'rot_head.q_proj'
                        elif 'k_proj' in name: mod = 'rot_head.k_proj'
                        elif 'v_proj' in name: mod = 'rot_head.v_proj'
                        elif 'out_proj' in name: mod = 'rot_head.out_proj'
                        elif 'joint_embed' in name: mod = 'rot_head.joint_embed'
                        elif 'global_proj' in name: mod = 'rot_head.global_proj'
                        elif 'rot_mlp' in name: mod = 'rot_head.rot_mlp'
                        else: mod = 'rot_head.other'
                    elif 'cnn' in name: mod = 'cnn'
                    else: mod = 'other'

                    if mod not in module_grads:
                        module_grads[mod] = {'grad': 0.0, 'param': 0.0}
                    module_grads[mod]['grad'] += p.grad.norm().item() ** 2
                    module_grads[mod]['param'] += p.norm().item() ** 2

            for mod in sorted(module_grads.keys()):
                gn = module_grads[mod]['grad'] ** 0.5
                pn = module_grads[mod]['param'] ** 0.5
                ratio = gn / (pn + 1e-8)
                flag = ' *** DEAD' if gn < 1e-7 else ''
                print(f"  {mod:<35s} {gn:10.4f}  {pn:10.4f}  {ratio:8.5f}{flag}")

        optimizer.step()

    print(f"\n{'='*70}")
    print(f"OVERFIT RESULT: final loss={loss.item():.6f}  rot_deg={rot_deg:.2f}°")
    if rot_deg < 3.0:
        print("PASS — model can overfit small batch")
    elif rot_deg < 8.0:
        print("MARGINAL — model is learning but slowly")
    else:
        print("FAIL — model cannot overfit 64 samples, likely a bug")
    print(f"{'='*70}")

if __name__ == '__main__':
    main()
