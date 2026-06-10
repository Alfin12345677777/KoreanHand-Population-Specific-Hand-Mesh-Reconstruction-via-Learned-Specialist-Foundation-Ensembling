"""
eval_hamer_lora_korean.py
=========================
Evaluate a LoRA-fine-tuned HaMeR checkpoint on (a) Korean test and
(b) FreiHAND eval. Compares against the full-FT baseline (same eval
protocol) so the ablation is apples-to-apples.

Outputs:
  outputs/hamer_lora_korean_eval.json
"""
import os, sys, json, math
import numpy as np
import torch
import torch.nn as nn
import cv2
from scipy.linalg import orthogonal_procrustes
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAMER_ROOT = os.path.join(PROJECT_ROOT, 'hamer_repo')
sys.path.insert(0, HAMER_ROOT)
os.chdir(HAMER_ROOT)
from hamer.models import load_hamer


class LoRALayer(nn.Module):
    def __init__(self, base_linear, rank, alpha, dropout=0.0):
        super().__init__()
        self.base = base_linear
        in_f, out_f = base_linear.in_features, base_linear.out_features
        self.lora_A = nn.Parameter(torch.empty(in_f, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_B = nn.Parameter(torch.zeros(rank, out_f))
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.base(x) + self.dropout(x) @ self.lora_A @ self.lora_B * self.scaling


def inject_lora(model, rank=8, alpha=16, dropout=0.0):
    targets = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(kw in name for kw in ('to_qkv', 'to_kv', 'to_q', 'to_out')):
            targets.append((name, mod))
    for name, mod in targets:
        parts = name.split('.')
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p) if not p.isdigit() else parent[int(p)]  # type: ignore[index]
        setattr(parent, parts[-1], LoRALayer(mod, rank, alpha, dropout))
    return len(targets)


def preprocess(img_bgr, target_size):
    img_resized = cv2.resize(img_bgr, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    img_rgb = img_resized[:, :, ::-1].copy()
    img_tensor = torch.from_numpy(img_rgb).float().permute(2, 0, 1)
    img_tensor = (img_tensor / 255.0 - 0.5) * 2.0
    return img_tensor


def pa_mpjpe(p, g):
    p = p.astype(np.float64); g = g.astype(np.float64)
    t1 = g.mean(0); t2 = p.mean(0)
    m1 = g - t1; m2 = p - t2
    s1 = np.linalg.norm(m1) + 1e-8; s2 = np.linalg.norm(m2) + 1e-8
    R, s = orthogonal_procrustes(m1 / s1, m2 / s2)
    p_aligned = (m2 / s2) @ R.T * s * s1 + t1
    return np.linalg.norm(g - p_aligned, axis=-1).mean()


def eval_on(model, model_cfg, device, image_dir, joint_gt_mm, indices,
             dataset_name='', filename_width=6):
    """Returns mean PA-MPJPE in mm over the indexed images.
    filename_width: 6 for Korean (000123.jpg), 8 for FreiHAND (00000123.jpg)."""
    target_size = model_cfg.MODEL.IMAGE_SIZE
    errs = []
    BATCH = 32
    for s in tqdm(range(0, len(indices), BATCH), desc=dataset_name):
        e = min(s + BATCH, len(indices))
        idx_b = indices[s:e]
        imgs = []
        for i in idx_b:
            path = os.path.join(image_dir, f'{i:0{filename_width}d}.jpg')
            img = cv2.imread(path)
            if img is None:
                img = np.zeros((target_size, target_size, 3), dtype=np.uint8)
            imgs.append(preprocess(img, target_size))
        imgs = torch.stack(imgs).to(device)
        with torch.no_grad():
            out = model({'img': imgs})
        pred_j = out['pred_keypoints_3d'].cpu().numpy() * 1000.0  # m -> mm
        pred_j_w = pred_j - pred_j[:, 0:1]
        gt_j_w = joint_gt_mm[idx_b] - joint_gt_mm[idx_b][:, 0:1]
        for k in range(len(idx_b)):
            errs.append(pa_mpjpe(pred_j_w[k], gt_j_w[k]))
    errs = np.array(errs)
    return {
        'mean': float(errs.mean()),
        'median': float(np.median(errs)),
        'p90': float(np.percentile(errs, 90)),
        'p99': float(np.percentile(errs, 99)),
        'f5': float((errs < 5).mean() * 100),
        'f15': float((errs < 15).mean() * 100),
        'n': len(errs),
    }


def load_lora_ckpt(ckpt_path, model, device):
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    lora_state = state['lora_state']
    cfg = state.get('config', {})
    rank = cfg.get('rank', 8); alpha = cfg.get('alpha', 16)
    # Inject LoRA structure (must match training-time injection)
    inject_lora(model.mano_head, rank=rank, alpha=alpha)
    model = model.to(device)
    # Load LoRA weights
    cur = model.state_dict()
    cur.update(lora_state)
    model.load_state_dict(cur, strict=False)
    return model, cfg


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    results = {}

    # Find all LoRA epochs
    for ep in range(1, 9):
        ckpt_path = os.path.join(PROJECT_ROOT, 'models', f'hamer_head_lora_korean_ep{ep}.ckpt')
        if not os.path.exists(ckpt_path):
            print(f'ep{ep}: ckpt not found, skipping')
            continue

        print(f'\n=== Epoch {ep} ===')
        # Reload base model fresh each time
        torch.cuda.empty_cache()
        model, model_cfg = load_hamer('_DATA/hamer_ckpts/checkpoints/hamer.ckpt')
        model = model.to(device).eval()
        for p in model.parameters(): p.requires_grad = False
        model, cfg = load_lora_ckpt(ckpt_path, model, device)
        model.eval()

        # Eval on Korean test
        KO_TEST = os.path.join(PROJECT_ROOT, 'data/aihub_korean_test')
        ko_j = np.load(os.path.join(KO_TEST, 'joints3d_mm.npy')).astype(np.float32)
        ko_indices = np.arange(len(ko_j))
        ko_metrics = eval_on(model, model_cfg, device,
                              os.path.join(KO_TEST, 'rgb'),
                              ko_j, ko_indices, f'Korean ep{ep}')
        print(f'  Korean PA-MPJPE: {ko_metrics["mean"]:.2f}mm')

        # Eval on FreiHAND eval
        FH_IMG = os.path.join(PROJECT_ROOT, 'data/FreiHAND_eval/evaluation/rgb')
        FH_J_JSON = os.path.join(PROJECT_ROOT, 'data/FreiHAND_eval/evaluation_xyz.json')
        if os.path.exists(FH_IMG) and os.path.exists(FH_J_JSON):
            with open(FH_J_JSON) as f:
                fh_j_raw = json.load(f)  # list of (21,3) lists in meters
            fh_j = np.array(fh_j_raw, dtype=np.float32) * 1000.0  # m -> mm
            # FreiHAND has 3960 base frames with 4x background augmentation
            # Eval images are 00000000.jpg..00003959.jpg covering only base frames here
            fh_indices = np.arange(min(len(fh_j), 3960))
            fh_metrics = eval_on(model, model_cfg, device, FH_IMG,
                                  fh_j, fh_indices, f'FreiHAND ep{ep}',
                                  filename_width=8)
            print(f'  FreiHAND PA-MPJPE: {fh_metrics["mean"]:.2f}mm')
        else:
            fh_metrics = None
            print(f'  FreiHAND eval data not found at {FH_IMG} — skipping')

        results[f'ep{ep}'] = {'korean': ko_metrics, 'freihand': fh_metrics, 'lora_config': cfg}
        with open(os.path.join(PROJECT_ROOT, 'outputs/hamer_lora_korean_eval.json'), 'w') as f:
            json.dump(results, f, indent=2)

    # Print headline summary
    print('\n\n=== HEADLINE ===')
    print(f'{"Epoch":>6}  {"Korean PA-MPJPE":>16}  {"FreiHAND PA-MPJPE":>18}')
    for k, v in results.items():
        ko = v['korean']['mean']
        fh = v['freihand']['mean'] if v['freihand'] else None
        fh_str = f'{fh:.2f}' if fh else 'n/a'
        print(f'{k:>6}  {ko:>16.2f}  {fh_str:>18}')

    print('\nDone. Compare against full-FT baseline:')
    print('  HaMeR original:        Korean 8.14 / FreiHAND 6.50')
    print('  HaMeR full-FT (ep8):   Korean 5.78 / FreiHAND 9.05 (+39%)')


if __name__ == '__main__':
    main()
