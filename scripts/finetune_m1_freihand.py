"""
finetune_m1_freihand.py
========================
Fine-tune M1 (HybridRGBGCN) on FreiHAND ONLY to create M_FH, a FreiHAND-specialist
variant. Goal: drop FreiHAND-v2 test PA-MPJPE from 7.63 mm → 6.0–6.5 mm to match
HaMeR. Trade-off: Korean performance will degrade (we keep M1 separately for that).

Strategy:
  - Init from best M1 checkpoint (semgcn_hybrid_v45_more_aihub_best_rot.pth or M7 if better)
  - Train ONLY on FH (130K aug samples) — no Korean, HO3D, DexYCB dilution
  - Low LR, short schedule (~5-8 epochs) — we're refining, not retraining
  - Full FH loss stack: pos, blen, bdir, rot, fk, vtx, reproj-2d
  - Skip HaMeR distill (HaMeR pseudo-labels add noise vs. clean FH GT)
  - Keep wrist-rot=0, focal-rot, IEF (architectural choices that worked)

Usage:
  CUDA_VISIBLE_DEVICES=0 my_venv/bin/python scripts/finetune_m1_freihand.py \\
      --init-from models/semgcn_hybrid_v45_more_aihub_best_rot.pth \\
      --out-tag m_fh_v1 --epochs 8 --lr 5e-5
"""
import argparse, os, sys, subprocess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init-from', required=True,
                    help='Path to M1 checkpoint to init from')
    ap.add_argument('--out-tag', default='m_fh_v1')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--lr-fusion', type=float, default=5e-5,
                    help='Fusion+rot LR for fine-tuning (lower than 1e-4 to refine, not retrain)')
    ap.add_argument('--lr-cnn', type=float, default=5e-7,
                    help='DINO LR (very low to preserve features)')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--dry-run', action='store_true',
                    help='Print command without executing')
    args = ap.parse_args()

    cmd = [
        'my_venv/bin/python', 'scripts/train_hybrid_rgb_gcn.py',
        '--tag', args.out_tag, '--init-from', args.init_from,
        # FH ONLY — no other datasets
        '--no-interhand',
        # Architecture (match M1 exactly)
        '--cnn-backbone', 'dinov2_s', '--dino-unfreeze-blocks', '4',
        '--img-proj-dim', '128',
        '--freeze-cnn-epochs', '0', '--clip-gcn', '200',
        # Loss weights (match M1)
        '--lambda-z', '0', '--lambda-tip', '0', '--lambda-pip', '1.0',
        '--lambda-rot', '5.0', '--use-weighted-rot',
        '--lambda-fk', '1.0', '--lambda-bmc', '2.0', '--lambda-vertex', '0.05',
        '--ih-rot-weight', '0', '--wrist-rot-weight', '0',
        '--rot-loss-type', 'combined', '--ief-iters', '3',
        '--residual-rot', '--focal-rot',
        # SKIP HaMeR distillation: clean FH GT is better than noisy pseudo-labels
        # for FH-specific fine-tuning
        '--lambda-pos-distill', '0', '--lambda-distill', '0',
        '--lambda-reproj-2d', '0.5',
        # LR (fine-tune: low, no Phase 2 LR bump)
        '--lr-gcn', '0', '--lr-cnn', str(args.lr_cnn), '--lr-fusion', str(args.lr_fusion),
        '--phase2-epoch', '1', '--phase3-epoch', '0',
        '--lr-gcn-p2', '0', '--lr-cnn-p2', str(args.lr_cnn), '--lr-fusion-p2', str(args.lr_fusion),
        # Short training
        '--batch-size', str(args.batch_size),
        '--epochs', str(args.epochs),
        '--wd-fusion', '0',
    ]

    print('Launch command:')
    print('  ' + ' \\\n    '.join(cmd))
    print()
    print(f'Log will go to: outputs/logs/{args.out_tag}.log')
    print()

    if args.dry_run:
        return

    log_path = os.path.join(PROJECT_ROOT, 'outputs', 'logs', f'{args.out_tag}.log')
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, 'w') as log_f:
        subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=log_f, stderr=subprocess.STDOUT,
                         start_new_session=True)
    print(f'Launched. tail -f {log_path}')


if __name__ == '__main__':
    main()
