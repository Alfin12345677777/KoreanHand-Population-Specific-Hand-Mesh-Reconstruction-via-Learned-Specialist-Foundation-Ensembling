"""
init_m8_fresh_rot_head.py
==========================
Create M8 init checkpoint: take M7's full state, REINITIALIZE rotation head
to random weights. Preserves CNN + GCN + position head (all good).

The rotation head's broken-style outputs are baked into ~440k parameters
across rot_head, ief layers, residual_rot modules, etc. Resetting these
forces the model to learn rotations from the FIXED supervision sources
(FH+hm, HaMeR+hm, AIHub) without fighting v40's broken anchor.

Usage:
  my_venv/bin/python scripts/init_m8_fresh_rot_head.py \\
      --src models/semgcn_hybrid_m7_full_fix_best_pos.pth \\
      --dst models/semgcn_hybrid_m8_fresh_rot_init.pth
"""
import argparse, os, torch, torch.nn as nn

# Module prefixes belonging to the rotation pipeline — reset these.
# Everything else (cnn.*, gcn*, pos_head.*) is preserved.
# Per inspection: rot_head is the only rotation-specific module (0.44M params).
# IEF, cross-attention, residual rotation are all encapsulated inside rot_head.*
ROT_PREFIXES = [
    'rot_head.',
]
# Constants/buffers inside rot_head that must NOT be reset:
#   mean_rot     = MANO hands_mean as (16, 3, 3) rotation matrices
#   mano16_idx   = joint index mapping
PRESERVE_NAMES = {
    'rot_head.mean_rot',
    'rot_head.mano16_idx',
}


def is_rot_param(name):
    if name in PRESERVE_NAMES:
        return False
    return any(name.startswith(p) or ('.' + p) in name for p in ROT_PREFIXES)


def reset_param(param, name):
    """Re-init using standard schemes per shape."""
    if param.dim() >= 2:
        nn.init.xavier_uniform_(param)
    elif param.dim() == 1:
        if 'bias' in name:
            nn.init.zeros_(param)
        else:
            nn.init.normal_(param, std=0.02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    ckpt = torch.load(args.src, map_location='cpu', weights_only=False)
    sd = ckpt['model_state_dict']

    print(f'Source checkpoint: {args.src}')
    print(f'  epoch: {ckpt.get("epoch", "?")}, MPJPE: {ckpt.get("mpjpe", "?"):.2f}, Rot: {ckpt.get("rot_err_deg", "?"):.2f}')

    # Identify rotation params
    rot_keys = [k for k in sd if is_rot_param(k)]
    non_rot_keys = [k for k in sd if not is_rot_param(k)]
    n_rot_params = sum(sd[k].numel() for k in rot_keys)
    n_preserved = sum(sd[k].numel() for k in non_rot_keys)
    print(f'\nWill RESET {len(rot_keys)} keys ({n_rot_params/1e6:.2f}M params):')
    for k in sorted(rot_keys):
        print(f'  - {k:60s} shape={tuple(sd[k].shape)}')
    print(f'\nWill PRESERVE {len(non_rot_keys)} keys ({n_preserved/1e6:.2f}M params)')
    print(f'  Examples: {sorted(non_rot_keys)[:5]} ...')

    if args.dry_run:
        return

    # Reset rotation keys
    for k in rot_keys:
        reset_param(sd[k], k)

    # Save new checkpoint
    out = {
        'model_state_dict': sd,
        'epoch': 0,
        'mpjpe': float('inf'),
        'rot_err_deg': float('inf'),
        'note': 'M8 init: M7 weights + fresh rotation head',
    }
    torch.save(out, args.dst)
    print(f'\nSaved -> {args.dst}')
    print(f'Now launch M8 with:')
    print(f'  --init-from {args.dst}')


if __name__ == '__main__':
    main()
