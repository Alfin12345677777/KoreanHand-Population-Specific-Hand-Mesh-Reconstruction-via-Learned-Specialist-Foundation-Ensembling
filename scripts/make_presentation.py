#!/usr/bin/env python3
"""
Weekly Lab Presentation Generator — May 18, 2026
Korean Hand Pose Estimation: SemGCN + DINOv2 + IEF
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import numpy as np
import os, sys, json, torch
from pathlib import Path
from datetime import datetime

OUT_DIR = 'outputs'
os.makedirs(OUT_DIR, exist_ok=True)

# ── Color palette ──────────────────────────────────────────────────────────
C_BG = '#0f1117'
C_CARD = '#1a1d27'
C_ACCENT = '#4f8ff7'
C_GREEN = '#2ecc71'
C_RED = '#e74c3c'
C_ORANGE = '#f39c12'
C_PURPLE = '#9b59b6'
C_TEXT = '#e8e8e8'
C_MUTED = '#8899aa'
C_GRID = '#2a2d37'

plt.rcParams.update({
    'figure.facecolor': C_BG,
    'axes.facecolor': C_CARD,
    'axes.edgecolor': C_GRID,
    'text.color': C_TEXT,
    'axes.labelcolor': C_TEXT,
    'xtick.color': C_MUTED,
    'ytick.color': C_MUTED,
    'grid.color': C_GRID,
    'font.family': 'DejaVu Sans',
    'font.size': 11,
})


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 1: Title + Key Results
# ═══════════════════════════════════════════════════════════════════════════
def slide_title():
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor(C_BG)

    # Title
    fig.text(0.5, 0.82, 'Korean Hand Pose Estimation', fontsize=36, fontweight='bold',
             ha='center', va='center', color=C_TEXT)
    fig.text(0.5, 0.73, 'SemGCN + DINOv2 Cross-Attention + Iterative Error Feedback',
             fontsize=16, ha='center', va='center', color=C_MUTED)
    fig.text(0.5, 0.67, 'Weekly Lab Meeting — May 18, 2026',
             fontsize=14, ha='center', va='center', color=C_ACCENT)

    # Key metrics boxes
    metrics = [
        ('PA-MPJPE', '8.05 mm', 'FreiHAND test (GT 2D)', C_GREEN),
        ('Rotation Error', '13.48°', 'v22 best (15 finger joints)', C_ACCENT),
        ('Vertex Error', '5.13 mm', 'Korean MANO mesh', C_PURPLE),
        ('Model Size', '~1M', 'effective params (excl. DINOv2)', C_ORANGE),
    ]

    box_w = 0.18
    start_x = 0.5 - (len(metrics) * box_w + (len(metrics)-1) * 0.02) / 2
    for i, (label, value, desc, color) in enumerate(metrics):
        x = start_x + i * (box_w + 0.02)
        ax = fig.add_axes([x, 0.30, box_w, 0.28])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xticks([]); ax.set_yticks([])
        ax.patch.set_facecolor(C_CARD)
        for spine in ax.spines.values():
            spine.set_color(color); spine.set_linewidth(2)
        ax.text(0.5, 0.75, label, fontsize=12, ha='center', va='center', color=C_MUTED)
        ax.text(0.5, 0.45, value, fontsize=24, fontweight='bold', ha='center', va='center', color=color)
        ax.text(0.5, 0.15, desc, fontsize=8, ha='center', va='center', color=C_MUTED, wrap=True)

    # Pipeline summary
    fig.text(0.5, 0.18, '2D Landmarks  →  SemGCN (skeleton)  →  DINOv2 Cross-Attention  →  IEF ×3  →  Korean MANO Mesh',
             fontsize=13, ha='center', va='center', color=C_MUTED,
             bbox=dict(boxstyle='round,pad=0.5', facecolor=C_CARD, edgecolor=C_GRID))
    fig.text(0.5, 0.08, 'Input: GT 2D + RGB  |  Output: 16-joint rotations (SO(3)) + 778-vertex Korean mesh',
             fontsize=11, ha='center', va='center', color=C_MUTED)

    fig.savefig(f'{OUT_DIR}/pres_01_title.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('  [1/7] Title slide')


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 2: Architecture Diagram
# ═══════════════════════════════════════════════════════════════════════════
def slide_architecture():
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor(C_BG)
    fig.text(0.5, 0.94, 'Model Architecture — HybridRGBGCN', fontsize=24, fontweight='bold',
             ha='center', color=C_TEXT)

    ax = fig.add_axes([0.05, 0.08, 0.9, 0.78])
    ax.set_xlim(0, 10); ax.set_ylim(0, 6)
    ax.set_xticks([]); ax.set_yticks([])
    ax.patch.set_facecolor(C_BG)
    for spine in ax.spines.values():
        spine.set_visible(False)

    def draw_box(x, y, w, h, label, sublabel='', color=C_ACCENT, fontsize=12):
        rect = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.1',
                               facecolor=color+'22', edgecolor=color, linewidth=2)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h*0.6, label, fontsize=fontsize, fontweight='bold',
                ha='center', va='center', color=color)
        if sublabel:
            ax.text(x + w/2, y + h*0.25, sublabel, fontsize=8,
                    ha='center', va='center', color=C_MUTED)

    def arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color=C_MUTED, lw=1.5))

    # Input
    draw_box(0.1, 4.5, 1.5, 1.0, '2D Landmarks', '(B, 42)', C_GREEN)
    draw_box(0.1, 2.5, 1.5, 1.0, 'RGB Image', '(B, 3, 224, 224)', C_ORANGE)

    # GCN
    draw_box(2.3, 4.5, 1.8, 1.0, 'SemGCN ×4', '450-dim, skeleton\nadjacency', C_ACCENT)
    arrow(1.6, 5.0, 2.3, 5.0)

    # Position head
    draw_box(4.8, 5.0, 1.5, 0.7, 'Position Head', '21×3 joints', C_GREEN)
    arrow(4.1, 5.2, 4.8, 5.3)

    # DINOv2
    draw_box(2.3, 2.5, 1.8, 1.0, 'DINOv2-S', '384-dim, ViT-S/14\n6 blocks unfrozen', C_ORANGE)
    arrow(1.6, 3.0, 2.3, 3.0)

    # Cross-attention
    draw_box(4.8, 3.0, 2.0, 1.5, 'Cross-Attention', 'Q: GCN (21 joints)\nK,V: DINOv2 (49 patches)\n4 heads, 128-dim', C_PURPLE)
    arrow(4.1, 5.0, 4.8, 4.2)  # GCN -> cross-attn
    arrow(4.1, 3.0, 4.8, 3.5)  # DINOv2 -> cross-attn

    # NEW: Gate + Aux (v27)
    draw_box(4.8, 1.0, 2.0, 1.2, 'v27 Fixes', 'Gated Fusion (per-joint)\n+ Aux 2D Keypoint Loss', C_RED)
    arrow(5.8, 3.0, 5.8, 2.2)

    # IEF
    draw_box(7.5, 3.0, 1.8, 1.5, 'IEF ×3', 'Iterative Error\nFeedback\nresidual rotation', C_ACCENT)
    arrow(6.8, 3.75, 7.5, 3.75)

    # Output
    draw_box(7.5, 0.8, 1.8, 1.5, 'Output', '16 × SO(3) rotations\n→ FK → Korean LBS\n→ 778-vertex mesh', C_GREEN)
    arrow(8.4, 3.0, 8.4, 2.3)

    # Feedback arrow for IEF
    ax.annotate('', xy=(7.5, 3.2), xytext=(9.3, 3.2),
                arrowprops=dict(arrowstyle='->', color=C_ACCENT, lw=1.5,
                                connectionstyle='arc3,rad=0.5'))
    ax.text(9.5, 3.8, 'δR\nfeedback', fontsize=8, color=C_ACCENT, ha='center')

    fig.savefig(f'{OUT_DIR}/pres_02_architecture.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('  [2/7] Architecture slide')


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 3: Training Progress — Version History
# ═══════════════════════════════════════════════════════════════════════════
def slide_version_history():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor(C_BG)
    fig.suptitle('Training Progress — Version History', fontsize=22, fontweight='bold', color=C_TEXT, y=0.97)

    # Left: version comparison bar chart
    versions = ['v19\n(baseline)', 'v22\n(+DINO\nunfreeze)', 'v23\n(+DINO\nfixed)', 'v26s\n(+IH\naligned)', 'v27\n(+gate\n+aux2d)']
    rot_best = [13.82, 13.48, 13.5, 14.5, None]  # v27 TBD
    rot_colors = [C_GREEN, C_GREEN, C_GREEN, C_ORANGE, C_MUTED]

    bars = []
    for i, (v, r, c) in enumerate(zip(versions, rot_best, rot_colors)):
        if r is not None:
            b = ax1.bar(i, r, color=c, alpha=0.8, width=0.6, edgecolor=c)
            ax1.text(i, r + 0.15, f'{r}°', ha='center', va='bottom', fontsize=12,
                     fontweight='bold', color=c)
        else:
            ax1.bar(i, 0, color=C_MUTED, alpha=0.3, width=0.6)
            ax1.text(i, 1, 'training...', ha='center', va='bottom', fontsize=10,
                     color=C_MUTED, fontstyle='italic')

    ax1.set_xticks(range(len(versions)))
    ax1.set_xticklabels(versions, fontsize=9)
    ax1.set_ylabel('Best Rotation Error (°)', fontsize=12)
    ax1.set_ylim(0, 16)
    ax1.axhline(y=13.48, color=C_ACCENT, linestyle='--', alpha=0.5, label='v22 best = 13.48°')
    ax1.legend(fontsize=9)
    ax1.set_title('Best Rotation Error by Version', fontsize=14, color=C_TEXT)
    ax1.grid(axis='y', alpha=0.3)

    # Right: What each version added
    changes = [
        ('v19', 'SemGCN + IEF×3 + frozen DINOv2', '13.82°', 'Baseline — DINO contributes 0'),
        ('v22', '+ DINO unfreeze (2 blocks)\n+ vertex loss (λ=0.05)', '13.48°', 'Best rotation so far'),
        ('v23', '+ reinit cross-attn\n+ wd_fusion=0', '13.5°', 'DINO gradients alive'),
        ('v26s', '+ InterHand aligned rotations\n+ 3.2× more rotation data', '14.5°*', 'Phase 1, epoch 2'),
        ('v27', '+ gated fusion\n+ aux 2D keypoint loss\n+ 6 DINO blocks unfrozen', 'TBD', 'Just launched'),
    ]

    ax2.set_xlim(0, 10); ax2.set_ylim(0, len(changes) + 0.5)
    ax2.set_xticks([]); ax2.set_yticks([])
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.set_title('Version Changelog', fontsize=14, color=C_TEXT)

    for i, (ver, desc, rot, note) in enumerate(reversed(changes)):
        y = i + 0.5
        color = C_GREEN if 'Best' in note else (C_ORANGE if '*' in rot else C_ACCENT)
        ax2.text(0.3, y, ver, fontsize=13, fontweight='bold', va='center', color=color)
        ax2.text(2.0, y + 0.1, desc, fontsize=9, va='center', color=C_TEXT)
        ax2.text(7.5, y + 0.1, rot, fontsize=12, fontweight='bold', va='center', color=color)
        ax2.text(7.5, y - 0.2, note, fontsize=8, va='center', color=C_MUTED)
        ax2.axhline(y=y - 0.4, color=C_GRID, alpha=0.5, xmin=0.02, xmax=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(f'{OUT_DIR}/pres_03_version_history.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('  [3/7] Version history slide')


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 4: DINOv2 Problem & Fix
# ═══════════════════════════════════════════════════════════════════════════
def slide_dino_problem():
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor(C_BG)
    fig.text(0.5, 0.94, 'DINOv2 Problem: Image Encoder Hurts Rotation',
             fontsize=22, fontweight='bold', ha='center', color=C_RED)

    # Left: diagnostic results
    ax1 = fig.add_axes([0.06, 0.35, 0.4, 0.50])
    modes = ['No Image\n(best!)', 'Shuffled\nRGB', 'Normal\nRGB', 'Zero\nRGB']
    errors = [13.82, 14.51, 14.66, 30.70]
    colors = [C_GREEN, C_ORANGE, C_RED, C_RED]

    bars = ax1.barh(range(len(modes)), errors, color=colors, alpha=0.8, height=0.6, edgecolor=colors)
    ax1.set_yticks(range(len(modes)))
    ax1.set_yticklabels(modes, fontsize=11)
    ax1.set_xlabel('Rotation Error (°)', fontsize=12)
    ax1.set_title('4-Mode DINOv2 Diagnostic (v19)', fontsize=14, color=C_TEXT)
    ax1.set_xlim(0, 35)
    for i, (e, c) in enumerate(zip(errors, colors)):
        if e < 32:
            ax1.text(e + 0.3, i, f'{e}°', va='center', fontsize=12, fontweight='bold', color=c)

    # Annotation
    ax1.annotate('+0.84° worse\nwith real images!',
                xy=(14.66, 2), xytext=(22, 1.5),
                fontsize=11, color=C_RED, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=C_RED, lw=2))

    # Right: the fix (v27)
    ax2 = fig.add_axes([0.55, 0.10, 0.42, 0.78])
    ax2.set_xlim(0, 10); ax2.set_ylim(0, 10)
    ax2.set_xticks([]); ax2.set_yticks([])
    for spine in ax2.spines.values():
        spine.set_visible(False)

    ax2.text(5, 9.2, 'Root Cause', fontsize=16, fontweight='bold', ha='center', color=C_RED)
    ax2.text(5, 8.3, '• Frozen DINOv2 features = ImageNet textures, not hand pose\n'
                       '• Cross-attention learns spurious correlations\n'
                       '• 128-dim image channel is 22% of MLP input — can\'t ignore\n'
                       '• Weight decay killed projection weights (norms → 0)',
             fontsize=10, ha='center', va='top', color=C_TEXT, linespacing=1.6)

    ax2.text(5, 5.5, 'v27 Fix (3 changes)', fontsize=16, fontweight='bold', ha='center', color=C_GREEN)

    fixes = [
        ('1. Gated Fusion', 'Per-joint learned gate: sigmoid(W·gcn)\nModel shuts off images where they hurt', C_ACCENT),
        ('2. Aux 2D Keypoint Loss', 'Predict 2D landmarks from cross-attn output\nForces DINOv2 to learn hand structure', C_PURPLE),
        ('3. 6 Unfrozen Blocks', 'More ViT layers adapt to hand domain\n(was 2, now 6 of 12 blocks)', C_ORANGE),
    ]
    for i, (title, desc, color) in enumerate(fixes):
        y = 4.2 - i * 1.6
        ax2.text(1.0, y, title, fontsize=12, fontweight='bold', color=color)
        ax2.text(1.0, y - 0.6, desc, fontsize=9, color=C_MUTED, linespacing=1.4)

    # Bottom annotation
    fig.text(0.5, 0.05, 'v27 launched today — training on GPU 1.  v26s (baseline without fix) running on GPU 0 for A/B comparison.',
             fontsize=11, ha='center', color=C_MUTED,
             bbox=dict(boxstyle='round,pad=0.4', facecolor=C_CARD, edgecolor=C_GRID))

    fig.savefig(f'{OUT_DIR}/pres_04_dino_problem.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('  [4/7] DINOv2 problem slide')


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 5: SOTA Comparison
# ═══════════════════════════════════════════════════════════════════════════
def slide_sota():
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor(C_BG)
    fig.text(0.5, 0.94, 'Comparison with State-of-the-Art',
             fontsize=22, fontweight='bold', ha='center', color=C_TEXT)

    # Table
    ax = fig.add_axes([0.08, 0.35, 0.84, 0.52])
    ax.set_xlim(0, 10); ax.set_ylim(0, 9)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Header
    headers = ['Method', 'Venue', 'Input', 'PA-MPJPE (mm)']
    hx = [0.5, 3.5, 5.5, 8.0]
    for h, x in zip(headers, hx):
        ax.text(x, 8.2, h, fontsize=13, fontweight='bold', ha='center', color=C_ACCENT)
    ax.axhline(y=7.8, color=C_ACCENT, lw=1.5, xmin=0.02, xmax=0.98)

    rows = [
        ('I2L-MeshNet', 'ECCV 2020', 'RGB', '7.4', False),
        ('MobRecon', 'CVPR 2022', 'RGB', '5.7', False),
        ('HaMeR', 'CVPR 2024', 'RGB', '6.0', False),
        ('Hamba', 'NeurIPS 2024', 'RGB', '5.5', False),
        ('HandOccNet', 'CVPR 2022', 'RGB', '6.2', False),
        ('Ours (v22 best)', '—', 'GT 2D + RGB', '8.05', True),
        ('Ours (v27, pending)', '—', 'GT 2D + RGB', 'TBD', True),
    ]

    for i, (method, venue, inp, score, ours) in enumerate(rows):
        y = 7.0 - i * 0.9
        color = C_GREEN if ours else C_TEXT
        weight = 'bold' if ours else 'normal'
        alpha = 1.0 if ours else 0.8
        ax.text(hx[0], y, method, fontsize=12, ha='center', color=color, fontweight=weight, alpha=alpha)
        ax.text(hx[1], y, venue, fontsize=10, ha='center', color=C_MUTED, alpha=alpha)
        ax.text(hx[2], y, inp, fontsize=10, ha='center', color=C_ORANGE if 'GT' in inp else C_TEXT, alpha=alpha)
        ax.text(hx[3], y, score, fontsize=13, ha='center', color=color, fontweight=weight, alpha=alpha)
        if i < len(rows) - 1:
            ax.axhline(y=y - 0.45, color=C_GRID, alpha=0.3, xmin=0.02, xmax=0.98)

    # Caveat box
    fig.text(0.5, 0.18, 'Note: Our model uses GT 2D landmarks (not raw RGB).  PA-MPJPE is directly comparable.\n'
                          'Korean MANO mesh metrics (PA-MPVPE, F-scores) are NOT comparable to standard MANO methods.',
             fontsize=11, ha='center', color=C_MUTED, linespacing=1.6,
             bbox=dict(boxstyle='round,pad=0.5', facecolor=C_CARD, edgecolor=C_ORANGE, alpha=0.8))

    # Our contribution box
    fig.text(0.5, 0.06, 'Our contribution is NOT "beat SOTA on FreiHAND" — it\'s the first Korean-specific hand model + lightweight pipeline',
             fontsize=12, ha='center', color=C_ACCENT, fontweight='bold')

    fig.savefig(f'{OUT_DIR}/pres_05_sota.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('  [5/7] SOTA comparison slide')


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 6: Data & Training Setup
# ═══════════════════════════════════════════════════════════════════════════
def slide_data():
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor(C_BG)
    fig.text(0.5, 0.94, 'Training Data & Setup', fontsize=22, fontweight='bold',
             ha='center', color=C_TEXT)

    # Left: data composition pie
    ax1 = fig.add_axes([0.05, 0.25, 0.4, 0.60])
    datasets = ['FreiHAND\n130K', 'InterHand\n286K', 'HO3D\n83K', 'DexYCB\n34K']
    sizes = [130240, 286092, 83325, 33780]
    colors_pie = [C_ACCENT, C_PURPLE, C_ORANGE, C_GREEN]
    explode = (0.02, 0.02, 0.02, 0.02)

    wedges, texts, autotexts = ax1.pie(sizes, labels=datasets, colors=colors_pie,
                                        autopct='%1.0f%%', startangle=90,
                                        explode=explode, textprops={'color': C_TEXT, 'fontsize': 10})
    for at in autotexts:
        at.set_color(C_BG)
        at.set_fontweight('bold')
    ax1.set_title('533K Total Samples', fontsize=14, color=C_TEXT, pad=10)

    # Right: training details
    ax2 = fig.add_axes([0.52, 0.10, 0.45, 0.78])
    ax2.set_xlim(0, 10); ax2.set_ylim(0, 12)
    ax2.set_xticks([]); ax2.set_yticks([])
    for spine in ax2.spines.values():
        spine.set_visible(False)

    details = [
        ('Training Setup', '', C_ACCENT, True),
        ('', 'Optimizer: Adam, batch=64, 300 epochs', C_TEXT, False),
        ('', 'Scheduler: 3-phase (rot→all→polish)', C_TEXT, False),
        ('', 'Grad clip: global=1.0, GCN=200', C_TEXT, False),
        ('', '', C_TEXT, False),
        ('Loss Functions', '', C_ORANGE, True),
        ('', 'Rotation: geodesic + Frobenius (combined)', C_TEXT, False),
        ('', 'Vertex: L1 on FK+LBS mesh (λ=0.05)', C_TEXT, False),
        ('', 'FK consistency: predicted rot → joints (λ=1.0)', C_TEXT, False),
        ('', 'Biomechanical: anatomy constraints (λ=2.0)', C_TEXT, False),
        ('', 'Aux 2D keypoints: L1 from cross-attn (λ=0.5) [NEW]', C_RED, False),
        ('', '', C_TEXT, False),
        ('Data Features', '', C_GREEN, True),
        ('', 'InterHand: axis-aligned rotations (all 15 joints)', C_TEXT, False),
        ('', 'Curl-weighted sampling: fists = 24% of batches', C_TEXT, False),
        ('', '78% of samples have GT rotations + images', C_TEXT, False),
    ]

    y = 11.5
    for title, desc, color, is_header in details:
        if is_header:
            ax2.text(0.5, y, title, fontsize=14, fontweight='bold', color=color)
        elif desc:
            ax2.text(1.0, y, '•  ' + desc, fontsize=10, color=color)
        y -= 0.7

    fig.savefig(f'{OUT_DIR}/pres_06_data.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('  [6/7] Data & training slide')


# ═══════════════════════════════════════════════════════════════════════════
# SLIDE 7: Next Steps & Conference Timeline
# ═══════════════════════════════════════════════════════════════════════════
def slide_next_steps():
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor(C_BG)
    fig.text(0.5, 0.94, 'Next Steps & Conference Targets',
             fontsize=22, fontweight='bold', ha='center', color=C_TEXT)

    # Left: next steps
    ax1 = fig.add_axes([0.05, 0.08, 0.45, 0.78])
    ax1.set_xlim(0, 10); ax1.set_ylim(0, 12)
    ax1.set_xticks([]); ax1.set_yticks([])
    for spine in ax1.spines.values():
        spine.set_visible(False)

    steps = [
        ('This Week', C_ACCENT, [
            'Monitor v27 vs v26s (Phase 2 at epoch 5)',
            'Decision at epoch ~20: does DINOv2 help?',
            'If gate values → 0: DINOv2 fundamentally unhelpful',
        ]),
        ('Next Week', C_ORANGE, [
            'Run full evaluation on best checkpoint',
            'Generate mesh demo gallery (GT vs pred)',
            'End-to-end demo: MediaPipe → model → mesh',
        ]),
        ('Paper Prep', C_GREEN, [
            'Fill ablation tables with v27 results',
            'Visual figure: Korean mesh comparison',
            'Write introduction + related work',
        ]),
        ('If v27 Fails', C_RED, [
            'Accept ~13.5° as rotation ceiling',
            'Focus paper on Korean mesh contribution',
            'Or: upgrade to RGB encoder (ConvNeXt, etc.)',
        ]),
    ]

    y = 11.5
    for section, color, items in steps:
        ax1.text(0.3, y, section, fontsize=14, fontweight='bold', color=color)
        y -= 0.3
        for item in items:
            ax1.text(0.8, y, '→  ' + item, fontsize=9.5, color=C_TEXT)
            y -= 0.6
        y -= 0.3

    # Right: conference targets
    ax2 = fig.add_axes([0.55, 0.08, 0.42, 0.78])
    ax2.set_xlim(0, 10); ax2.set_ylim(0, 12)
    ax2.set_xticks([]); ax2.set_yticks([])
    for spine in ax2.spines.values():
        spine.set_visible(False)

    ax2.text(5, 11.5, 'Target Conferences', fontsize=16, fontweight='bold', ha='center', color=C_ACCENT)

    conferences = [
        ('WACV 2027', 'Jul 2026', 'Winter Conf. on Applications of CV', C_GREEN, 'Recommended — applications focus'),
        ('ACCV 2026', 'Jul 2026', 'Asian Conf. on Computer Vision', C_GREEN, 'Good fit — Asian hand data angle'),
        ('AAAI 2027', 'Aug 2026', 'AAAI Conference on AI', C_ACCENT, 'Broader AI, strong venue'),
        ('3DV 2027', 'Sep 2026', 'Intl. Conf. on 3D Vision', C_ACCENT, 'Perfect topic match'),
        ('CVPR 2027', 'Nov 2026', 'Top-tier CV conference', C_ORANGE, 'Stretch goal — need strong results'),
        ('ECCV 2026', 'Mar 2026', 'European Conf. on CV', C_RED, 'PASSED — deadline was March'),
        ('ICCV 2027', 'Mar 2027', 'Top-tier CV conference', C_PURPLE, 'Long runway — can iterate'),
    ]

    y = 10.2
    for conf, deadline, full_name, color, note in conferences:
        ax2.text(1.0, y, conf, fontsize=13, fontweight='bold', color=color)
        ax2.text(4.0, y, f'Deadline: {deadline}', fontsize=10, color=C_MUTED)
        ax2.text(1.0, y - 0.45, note, fontsize=9, color=C_MUTED, fontstyle='italic')
        ax2.axhline(y=y - 0.7, color=C_GRID, alpha=0.3, xmin=0.05, xmax=0.95)
        y -= 1.3

    fig.savefig(f'{OUT_DIR}/pres_07_next_steps.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('  [7/7] Next steps slide')


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print('Generating presentation slides...')
    slide_title()
    slide_architecture()
    slide_version_history()
    slide_dino_problem()
    slide_sota()
    slide_data()
    slide_next_steps()
    print(f'\nDone! {7} slides saved to {OUT_DIR}/pres_*.png')
    print('Files:')
    for i in range(1, 8):
        fn = f'{OUT_DIR}/pres_{i:02d}_*.png'
        import glob
        for f in sorted(glob.glob(fn)):
            print(f'  {f}')
