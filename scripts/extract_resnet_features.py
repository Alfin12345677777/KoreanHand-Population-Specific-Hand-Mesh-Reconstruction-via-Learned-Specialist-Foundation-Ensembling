"""
extract_resnet_features.py
==========================
Pre-extract frozen ResNet-18 features for all training images.

1. FreiHAND: 130,240 augmented images (224x224 JPEGs) -> (130240, 512)
2. HO3D: stream from HO3D_v2.zip, crop around hand using 3D->2D projection,
   resize to 224x224 -> (N_valid, 512). Only frames with both meta AND image.

Outputs:
  data/freihand_resnet_features.npy  (130240, 512) float32
  data/ho3d_resnet_features.npy      (N, 512) float32
  data/ho3d_valid_mask.npy           (83325,) bool — which original HO3D samples have images

Usage:
  CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/extract_resnet_features.py
"""

import os, sys, pickle, zipfile, io
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from glob import glob

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
HO3D_DIR = os.path.join(DATA_DIR, 'ho3d', 'train')
HO3D_ZIP = os.path.join(DATA_DIR, 'HO3D_v2.zip')
IMG_DIR = os.path.join(DATA_DIR, 'training', 'rgb')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── MANO → MediaPipe joint reorder (same as preprocess_ho3d.py) ──────────
MANO_TO_MP = [
    0, 13, 14, 15, 20, 1, 2, 3, 16, 4, 5, 6, 17, 10, 11, 12, 19, 7, 8, 9, 18,
]


def build_resnet18():
    """Frozen ResNet-18 feature extractor -> 512-dim."""
    resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    # Remove final FC, keep up to avgpool
    modules = list(resnet.children())[:-1]  # everything except fc
    model = nn.Sequential(*modules)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model.to(device)


def get_transform():
    """ImageNet normalization (matching training script)."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


@torch.no_grad()
def extract_batch(model, images_tensor):
    """Run batch through ResNet-18 -> (B, 512)."""
    out = model(images_tensor.to(device))  # (B, 512, 1, 1)
    return out.squeeze(-1).squeeze(-1).cpu()  # (B, 512)


def crop_hand_from_image(img, pixel_coords, margin=40):
    """Crop hand region from full image using 2D joint pixel coordinates.

    Returns cropped PIL Image, or None if crop is invalid.
    """
    w, h = img.size

    # Clip pixel coords to image bounds first
    pixel_coords = pixel_coords.copy()
    pixel_coords[:, 0] = np.clip(pixel_coords[:, 0], 0, w - 1)
    pixel_coords[:, 1] = np.clip(pixel_coords[:, 1], 0, h - 1)

    u_min, v_min = pixel_coords.min(axis=0)
    u_max, v_max = pixel_coords.max(axis=0)

    # Skip if bounding box is too small (degenerate projection)
    if u_max - u_min < 10 or v_max - v_min < 10:
        return None

    # Add margin
    u_min = max(0, int(u_min - margin))
    v_min = max(0, int(v_min - margin))
    u_max = min(w, int(u_max + margin))
    v_max = min(h, int(v_max + margin))

    # Make square
    side = max(u_max - u_min, v_max - v_min)
    cx = (u_min + u_max) // 2
    cy = (v_min + v_max) // 2
    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    x2 = min(w, x1 + side)
    y2 = min(h, y1 + side)

    if x2 <= x1 or y2 <= y1:
        return None

    return img.crop((x1, y1, x2, y2))


# ════════════════════════════════════��═════════════════════════════════════
# Part 1: FreiHAND features
# ══════════��════════════════���══════════════════════════════════════════════

def extract_freihand(model, transform, batch_size=256):
    out_path = os.path.join(DATA_DIR, 'freihand_resnet_features.npy')
    if os.path.exists(out_path):
        feats = np.load(out_path)
        print(f'  FreiHAND features already exist: {feats.shape}')
        return feats

    # Find all images
    img_files = sorted(glob(os.path.join(IMG_DIR, '*.jpg')))
    n = len(img_files)
    print(f'  FreiHAND: {n} images')

    features = np.zeros((n, 512), dtype=np.float32)
    batch = []
    batch_indices = []

    for i, fpath in enumerate(img_files):
        img = Image.open(fpath).convert('RGB')
        batch.append(transform(img))
        batch_indices.append(i)

        if len(batch) == batch_size or i == n - 1:
            imgs_t = torch.stack(batch)
            feats = extract_batch(model, imgs_t)
            for j, idx in enumerate(batch_indices):
                features[idx] = feats[j].numpy()
            if (i + 1) % (batch_size * 10) == 0 or i == n - 1:
                print(f'    {i+1}/{n} images processed', flush=True)
            batch = []
            batch_indices = []

    np.save(out_path, features)
    print(f'  Saved: {out_path} {features.shape}')
    return features


# ══��═══════════════════════════════════════════════════════��═══════════════
# Part 2: HO3D features (stream from zip)
# ══════��════════════════════════════════════════════════════��══════════════

def extract_ho3d(model, transform, batch_size=128):
    out_feat = os.path.join(DATA_DIR, 'ho3d_resnet_features.npy')
    out_mask = os.path.join(DATA_DIR, 'ho3d_valid_mask.npy')
    if os.path.exists(out_feat) and os.path.exists(out_mask):
        feats = np.load(out_feat)
        mask = np.load(out_mask)
        print(f'  HO3D features already exist: {feats.shape}, mask sum={mask.sum()}')
        return feats, mask

    # Replicate the EXACT filtering from preprocess_ho3d.py to maintain index alignment
    pkl_files = sorted(glob(os.path.join(HO3D_DIR, '*/meta/*.pkl')))
    print(f'  HO3D: {len(pkl_files)} meta files')

    # Finger bones for validation (same as preprocess_ho3d.py)
    FINGER_BONES = [
        (1,2),(2,3),(3,4), (5,6),(6,7),(7,8), (9,10),(10,11),(11,12),
        (13,14),(14,15),(15,16), (17,18),(18,19),(19,20),
    ]
    TIP_RATIO = 1.2

    # First pass: determine valid samples and their zip paths
    print('  Pass 1: identifying valid frames with images...')
    valid_info = []  # list of (original_83k_index, zip_path, cam, j3d_mano)
    valid_83k_idx = 0  # tracks position in the original 83K array
    total_valid_with_img = 0
    total_valid_no_img = 0

    zf = zipfile.ZipFile(HO3D_ZIP, 'r')
    zip_names = set(zf.namelist())

    for i, pkl_path in enumerate(pkl_files):
        if (i + 1) % 20000 == 0:
            print(f'    {i+1}/{len(pkl_files)} meta files scanned...', flush=True)

        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)

        j3d_mano = np.array(data['handJoints3D'], dtype=np.float32)
        cam = np.array(data['camMat'], dtype=np.float32)

        # Same filtering as preprocess_ho3d.py
        if np.isnan(j3d_mano).any() or np.abs(j3d_mano).max() > 5.0:
            continue

        # Reorder, wrist-relative, mm
        j3d_mp = j3d_mano[MANO_TO_MP] - j3d_mano[MANO_TO_MP][0:1]
        j3d_mm = j3d_mp * 1000.0

        # Fix tips
        for dip, tip, pip in [(3,4,2), (7,8,6), (11,12,10), (15,16,14), (19,20,18)]:
            pip_dip = j3d_mm[dip] - j3d_mm[pip]
            pip_dip_len = np.linalg.norm(pip_dip)
            if pip_dip_len > 1e-3:
                j3d_mm[tip] = j3d_mm[dip] + (pip_dip / pip_dip_len) * pip_dip_len * TIP_RATIO

        # Validate bones
        bad = False
        for p, c in FINGER_BONES:
            bl = np.linalg.norm(j3d_mm[c] - j3d_mm[p])
            if bl > 60.0 or bl < 1.0:
                bad = True
                break
        if bad:
            continue

        # This frame passed filtering → it's in the original 83K
        # Check if image exists in zip
        # pkl_path: .../data/ho3d/train/ABF10/meta/0042.pkl
        parts = pkl_path.replace('\\', '/').split('/')
        seq_idx = parts.index('train') + 1
        seq = parts[seq_idx]
        frame = parts[-1].replace('.pkl', '')
        zip_img_path = f'train/{seq}/rgb/{frame}.png'

        if zip_img_path in zip_names:
            valid_info.append((valid_83k_idx, zip_img_path, cam, j3d_mano))
            total_valid_with_img += 1
        else:
            total_valid_no_img += 1

        valid_83k_idx += 1

    zf.close()

    total_83k = valid_83k_idx
    print(f'  Total valid (83K check): {total_83k}')
    print(f'  With images: {total_valid_with_img}')
    print(f'  Without images: {total_valid_no_img}')

    # Create mask: which of the 83K samples have images
    has_image_mask = np.zeros(total_83k, dtype=bool)
    features = np.zeros((total_83k, 512), dtype=np.float32)

    # Second pass: iterate zip SEQUENTIALLY for fast access
    # Build lookup: zip_path -> (idx_83k, cam, j3d_mano)
    print(f'  Pass 2: building zip path lookup...')
    zip_lookup = {}
    for idx_83k, zip_path, cam, j3d_mano in valid_info:
        zip_lookup[zip_path] = (idx_83k, cam, j3d_mano)

    print(f'  Pass 2: extracting features by iterating zip sequentially...')
    zf = zipfile.ZipFile(HO3D_ZIP, 'r')

    batch = []
    batch_indices = []
    count = 0

    for info in zf.infolist():
        if info.filename not in zip_lookup:
            continue

        idx_83k, cam, j3d_mano = zip_lookup[info.filename]

        # Read image
        img_data = zf.read(info.filename)
        img = Image.open(io.BytesIO(img_data)).convert('RGB')

        # Project 3D joints -> 2D pixel coords for cropping
        # HO3D uses OpenGL convention: Z is negative in front of camera
        j3d_proj = j3d_mano.copy()
        j3d_proj[:, 2] = -j3d_proj[:, 2]
        proj = (cam @ j3d_proj.T).T
        z = proj[:, 2:3].clip(min=1e-6)
        pixel_2d = proj[:, :2] / z

        # Crop around hand
        cropped = crop_hand_from_image(img, pixel_2d, margin=40)
        if cropped is None:
            continue

        # Transform
        batch.append(transform(cropped))
        batch_indices.append(idx_83k)
        has_image_mask[idx_83k] = True
        count += 1

        if len(batch) == batch_size:
            imgs_t = torch.stack(batch)
            feats = extract_batch(model, imgs_t)
            for j, idx in enumerate(batch_indices):
                features[idx] = feats[j].numpy()
            if count % (batch_size * 10) == 0:
                print(f'    {count}/{total_valid_with_img} images processed', flush=True)
            batch = []
            batch_indices = []

    # Flush remaining
    if batch:
        imgs_t = torch.stack(batch)
        feats = extract_batch(model, imgs_t)
        for j, idx in enumerate(batch_indices):
            features[idx] = feats[j].numpy()
        print(f'    {count}/{total_valid_with_img} images processed', flush=True)

    zf.close()

    np.save(out_feat, features)
    np.save(out_mask, has_image_mask)
    print(f'  Saved: {out_feat} {features.shape}')
    print(f'  Saved: {out_mask} {has_image_mask.shape} (sum={has_image_mask.sum()})')
    return features, has_image_mask


# ═════��═��══════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

def main():
    print(f'Device: {device}')
    print(f'Building ResNet-18 (frozen, ImageNet pretrained)...')
    model = build_resnet18()
    transform = get_transform()

    print(f'\n--- FreiHAND ---')
    extract_freihand(model, transform)

    print(f'\n--- HO3D ---')
    if os.path.exists(HO3D_ZIP):
        extract_ho3d(model, transform)
    else:
        print(f'  HO3D_v2.zip not found at {HO3D_ZIP}, skipping')

    print(f'\nDone!')


if __name__ == '__main__':
    main()
