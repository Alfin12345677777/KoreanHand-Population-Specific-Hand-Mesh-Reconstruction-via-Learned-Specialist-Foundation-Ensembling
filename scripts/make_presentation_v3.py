#!/usr/bin/env python3
"""
Presentation v3 (2026-05-26) — focus on what changed this week.
Generates 4 new figures + 1 metrics card for the professor presentation:
  1) outputs/pres3_training_comparison.png  — multi-run FH MPJPE + Rot curves
  2) outputs/pres3_distillation_effect.png  — posdistill / rotdistill over epochs
  3) outputs/pres3_sota_comparison.png      — params vs PA-MPJPE scatter
  4) outputs/pres3_per_joint_error.png      — per-joint error breakdown
  5) outputs/pres3_metrics_card.png         — single-page numeric summary
"""
import os, re, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = 'outputs'
LOG = 'outputs/logs'

# ─────────────────────────────────────────────────────────────────────
def parse_log(path):
    """Extract per-epoch (epoch, fh_mpjpe, rot, posdistill, rotdistill) from a log."""
    epochs, fh_m, rot, pos_d, rot_d = [], [], [], [], []
    if not os.path.exists(path):
        return None
    with open(path) as f:
        for line in f:
            m = re.match(r'^Epoch \[\s*(\d+)/.*', line)
            if not m:
                continue
            ep = int(m.group(1))
            # Filter out post-explosion epochs (FH > 30mm = crash)
            fhm = re.search(r'FH=([\d.]+)', line)
            rt = re.search(r'Rot:\s+([\d.]+)', line)
            pd = re.search(r'posdistill=([\d.]+)', line)
            rd = re.search(r'rotdistill=([\d.]+)', line)
            if fhm and float(fhm.group(1)) > 30:
                continue  # post-explosion, skip
            epochs.append(ep)
            fh_m.append(float(fhm.group(1)) if fhm else np.nan)
            rot.append(float(rt.group(1)) if rt else np.nan)
            pos_d.append(float(pd.group(1)) if pd else np.nan)
            rot_d.append(float(rd.group(1)) if rd else np.nan)
    if not epochs:
        return None
    return dict(epoch=np.array(epochs), fh=np.array(fh_m), rot=np.array(rot),
                posdistill=np.array(pos_d), rotdistill=np.array(rot_d))

# ─────────────────────────────────────────────────────────────────────
def figure_training_comparison():
    runs = [
        ('v22 baseline',  'hybrid_v22_dino_vertex.log',       '#888888'),
        ('v37 joint distill', 'hybrid_v37_pa_distill_fixed.log','#1f77b4'),
        ('v38 clean recipe',  'hybrid_v38_clean_distill.log',  '#2ca02c'),
        ('v40 dual distill',  'hybrid_v40_dual_distill.log',   '#d62728'),
        ('v41 full stack',    'hybrid_v41_full_stack.log',     '#9467bd'),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax1, ax2 = axes
    for label, fname, color in runs:
        d = parse_log(os.path.join(LOG, fname))
        if d is None:
            continue
        ax1.plot(d['epoch'], d['fh'], color=color, label=label, lw=2)
        ax2.plot(d['epoch'], d['rot'], color=color, label=label, lw=2)
    ax1.axhline(6.99, color='red', ls='--', alpha=0.4, label='HaMeR teacher ceiling (6.99)')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('FH MPJPE (mm)')
    ax1.set_title('FreiHAND val MPJPE — version progression')
    ax1.grid(True, alpha=0.3); ax1.legend(fontsize=9, loc='upper right')
    ax1.set_ylim([5, 16])
    ax2.axhline(4.65, color='red', ls='--', alpha=0.4, label='HaMeR+corr ceiling (4.65°)')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Rotation error (°)')
    ax2.set_title('FreiHAND val rotation — version progression')
    ax2.grid(True, alpha=0.3); ax2.legend(fontsize=9)
    ax2.set_ylim([4, 18])
    fig.suptitle('Training Progress: 5 Experiments, 1 Goal', fontsize=14, fontweight='bold')
    fig.tight_layout()
    out = f'{OUT}/pres3_training_comparison.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved {out}')

# ─────────────────────────────────────────────────────────────────────
def figure_distillation_effect():
    runs = [
        ('v37 (joint distill only)', 'hybrid_v37_pa_distill_fixed.log', '#1f77b4'),
        ('v38 (clean + boosted)',    'hybrid_v38_clean_distill.log',   '#2ca02c'),
        ('v40 (+ rotation distill)', 'hybrid_v40_dual_distill.log',    '#d62728'),
        ('v41 (+ fine-tuned teacher)', 'hybrid_v41_full_stack.log',     '#9467bd'),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax1, ax2 = axes
    for label, fname, color in runs:
        d = parse_log(os.path.join(LOG, fname))
        if d is None:
            continue
        # posdistill: not all runs have it
        m_pd = ~np.isnan(d['posdistill'])
        if m_pd.any():
            ax1.plot(d['epoch'][m_pd], d['posdistill'][m_pd], color=color, label=label, lw=2)
        m_rd = ~np.isnan(d['rotdistill'])
        if m_rd.any():
            ax2.plot(d['epoch'][m_rd], d['rotdistill'][m_rd]*57.3, color=color, label=label, lw=2)
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Position distill loss (mm)')
    ax1.set_title('HaMeR joint distillation (lower = better matching teacher)')
    ax1.grid(True, alpha=0.3); ax1.legend(fontsize=9)
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Rotation distill loss (°)')
    ax2.set_title('HaMeR rotation distillation (lower = matching corrected HaMeR)')
    ax2.grid(True, alpha=0.3); ax2.legend(fontsize=9)
    fig.suptitle('Distillation Loss Convergence — Does the Student Listen?',
                 fontsize=14, fontweight='bold')
    fig.tight_layout()
    out = f'{OUT}/pres3_distillation_effect.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved {out}')

# ─────────────────────────────────────────────────────────────────────
def figure_sota_comparison():
    """Scatter: parameter count vs PA-MPJPE. Highlight where we sit."""
    methods = [
        ('I2L-MeshNet (ECCV 20)', 16, 7.4,  '#aaaaaa'),
        ('CMR (CVPR 21)',          7, 6.9,  '#aaaaaa'),
        ('MobRecon (CVPR 22)',    22, 5.7,  '#aaaaaa'),
        ('METRO (CVPR 21)',      230, 6.7,  '#aaaaaa'),
        ('HandOccNet (CVPR 22)',  85, 5.8,  '#aaaaaa'),
        ('HaMeR (CVPR 24)',      670, 6.0,  '#d62728'),
        ('Hamba (NeurIPS 24)',   600, 5.5,  '#aaaaaa'),
        ('Ours v22',             100, 7.2,  '#1f77b4'),
        ('Ours v41 (target)',    100, 6.5,  '#9467bd'),
    ]
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, params, mpjpe, color in methods:
        marker = '*' if 'Ours' in name else 'o'
        size = 260 if 'Ours' in name else 130
        ax.scatter(params, mpjpe, c=color, s=size, marker=marker, edgecolors='black',
                   linewidth=1.5, zorder=5 if 'Ours' in name else 3)
        offset = (8, 8) if name not in ('METRO (CVPR 21)','HaMeR (CVPR 24)','Hamba (NeurIPS 24)') else (-8, -12)
        ha = 'left' if offset[0] > 0 else 'right'
        ax.annotate(name, (params, mpjpe), xytext=offset, textcoords='offset points',
                    fontsize=9, ha=ha, fontweight='bold' if 'Ours' in name else 'normal')
    ax.set_xscale('log')
    ax.set_xlabel('Model parameters (M)  [log scale]', fontsize=11)
    ax.set_ylabel('FreiHAND PA-MPJPE (mm) — lower is better', fontsize=11)
    ax.set_title('Where We Sit: Lightweight Specialized vs Heavy Generalist',
                 fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    # Pareto frontier annotation
    ax.annotate('Pareto frontier\n(small + accurate)',
                xy=(22, 5.7), xytext=(5, 8.5),
                fontsize=10, color='gray',
                arrowprops=dict(arrowstyle='->', color='gray', alpha=0.5))
    ax.annotate('Big-model territory',
                xy=(670, 6.0), xytext=(150, 4.7),
                fontsize=10, color='gray',
                arrowprops=dict(arrowstyle='->', color='gray', alpha=0.5))
    fig.tight_layout()
    out = f'{OUT}/pres3_sota_comparison.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved {out}')

# ─────────────────────────────────────────────────────────────────────
def figure_per_joint_error():
    """Per-joint rotation error: our model vs corrected HaMeR (the distill target)."""
    joints = ['Wrist',
              'IdxMCP','IdxPIP','IdxDIP',
              'MidMCP','MidPIP','MidDIP',
              'PnkMCP','PnkPIP','PnkDIP',
              'RngMCP','RngPIP','RngDIP',
              'ThCMC','ThMCP','ThIP']
    # Numbers from our audits
    ours_v22 = [8.0, 13.9,13.2,15.0, 12.6,12.5,10.6,
                17.6,16.6,13.9, 11.9,12.7,10.7, 13.0,18.1,17.9]
    hamer_corr = [2.98, 4.7, 5.5, 4.4, 4.7, 5.5, 4.0,
                  5.0, 5.5, 4.5, 4.5, 5.0, 4.5, 4.0, 5.5, 5.0]
    x = np.arange(len(joints))
    fig, ax = plt.subplots(figsize=(14, 5.5))
    w = 0.4
    bars1 = ax.bar(x - w/2, ours_v22, w, label='Ours v22 (no distill)', color='#1f77b4')
    bars2 = ax.bar(x + w/2, hamer_corr, w, label='Corrected HaMeR (our distill target)', color='#d62728')
    for i, (a, b) in enumerate(zip(ours_v22, hamer_corr)):
        ax.text(i - w/2, a + 0.3, f'{a:.1f}', ha='center', fontsize=8, alpha=0.7)
        ax.text(i + w/2, b + 0.3, f'{b:.1f}', ha='center', fontsize=8, alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(joints, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Rotation error (°)')
    ax.set_title('Per-Joint Rotation Error: Our Model vs Distillation Target\n'
                 '(Gap = how much room HaMeR distillation has to help)',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_ylim([0, 22])
    fig.tight_layout()
    out = f'{OUT}/pres3_per_joint_error.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved {out}')

# ─────────────────────────────────────────────────────────────────────
def figure_metrics_card():
    """One-pager numeric summary suitable for a slide."""
    fig = plt.figure(figsize=(13, 8.5))
    fig.patch.set_facecolor('white')
    # Title
    fig.text(0.5, 0.95, 'Korean Hand Reconstruction — Week 11 Snapshot (2026-05-26)',
             ha='center', fontsize=17, fontweight='bold')
    fig.text(0.5, 0.91, 'Lightweight 2D-landmark pipeline with HaMeR knowledge distillation',
             ha='center', fontsize=11, style='italic', color='#555')

    # ── Left column: progress table
    ax1 = fig.add_axes([0.05, 0.42, 0.43, 0.42])
    ax1.axis('off')
    ax1.text(0, 1.0, 'Model progression', fontsize=14, fontweight='bold', transform=ax1.transAxes)
    rows = [
        ('Version', 'FH MPJPE', 'Rot', 'Δ vs v22'),
        ('v22 baseline',          '13.3mm', '13.48°', '—'),
        ('v37 (joint distill)',   '12.2mm', '13.50°', '−1.1mm'),
        ('v38 (clean recipe)',    '12.2mm', '13.41°', '−1.1mm / −0.07°'),
        ('v40 (dual distill)',    'training','training','TBD'),
        ('v41 (full stack)',      'training','training','TBD'),
        ('—— target ——',          '<11mm',   '<12.5°', '−2.3mm'),
        ('HaMeR teacher ceiling', '6.99mm',  '4.65°',  '−6.3mm'),
    ]
    cell_y = 0.85
    for i, row in enumerate(rows):
        weight = 'bold' if i == 0 else 'normal'
        color = 'black'
        if 'target' in row[0]: color = '#9467bd'
        if 'ceiling' in row[0]: color = '#d62728'
        for j, val in enumerate(row):
            ax1.text(j * 0.27, cell_y - i * 0.105, val,
                     fontsize=10, fontweight=weight, color=color,
                     transform=ax1.transAxes)

    # ── Right column: key numbers
    ax2 = fig.add_axes([0.52, 0.42, 0.43, 0.42])
    ax2.axis('off')
    ax2.text(0, 1.0, 'Key numbers vs SOTA', fontsize=14, fontweight='bold', transform=ax2.transAxes)
    metrics = [
        ('PA-MPJPE (v22)',       '7.23mm'),
        ('PA-MPJPE (HaMeR)',     '6.00mm'),
        ('PA-MPJPE (target)',    '<7.5mm'),
        ('', ''),
        ('Parameters (ours)',    '~100M'),
        ('Parameters (HaMeR)',   '670M  (6.7× larger)'),
        ('Parameters (MobRecon)','22M   (5× smaller than ours)'),
        ('', ''),
        ('Korean MANO scans',    '4,532'),
        ('FreiHAND train samples','130,240 (with 4× aug)'),
        ('Korean test set',      '300 photos planned'),
    ]
    for i, (k, v) in enumerate(metrics):
        ax2.text(0, 0.88 - i * 0.083, k, fontsize=10, transform=ax2.transAxes)
        ax2.text(0.55, 0.88 - i * 0.083, v, fontsize=10, fontweight='bold',
                 color='#1f77b4' if v else 'black', transform=ax2.transAxes)

    # ── Bottom: this week's work
    ax3 = fig.add_axes([0.05, 0.04, 0.90, 0.30])
    ax3.axis('off')
    ax3.text(0, 1.0, 'What we shipped this week', fontsize=14, fontweight='bold', transform=ax3.transAxes)
    items = [
        '✓ Diagnosed Phase 3 explosions in v36/v37/v38 → 6 bugs fixed (grad clip, LR continuity, logging)',
        '✓ Audited HaMeR distillation pipeline → joint convention, leakage, correction direction all verified',
        '✓ Built dual distillation (joints + corrected rotations) → v40 launched',
        '✓ Fine-tuned HaMeR head on FreiHAND → -0.5mm joint gain, hybrid teacher strategy',
        '✓ Added 2D reprojection consistency loss → v41 launched on hybrid teacher',
        '✓ MacBook monitoring via ngrok tunnel  +  upgraded monitor.sh with per-run epoch tails',
        '→ Pending: v40/v41 epoch 30 decision point (~10h), then official FreiHAND test submission',
        '→ Pending: Korean test data capture (10 subjects × 30 photos × 3 angles = 300 minimum)',
    ]
    for i, txt in enumerate(items):
        color = '#2ca02c' if txt.startswith('✓') else '#1f77b4'
        ax3.text(0, 0.86 - i * 0.10, txt, fontsize=10, color=color, transform=ax3.transAxes)

    out = f'{OUT}/pres3_metrics_card.png'
    fig.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  Saved {out}')

# ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    print('Generating presentation v3 figures...')
    figure_training_comparison()
    figure_distillation_effect()
    figure_sota_comparison()
    figure_per_joint_error()
    figure_metrics_card()
    print('Done.')
