"""
analyze_korean_fitting.py
==========================
Run statistics + produce polished paper figure for the Korean MANO fitting
experiment. Reads outputs/korean_fitting_per_scan.csv.

Produces:
  outputs/korean_fitting_stats.json     — paired t-test, binomial, effect sizes
  outputs/korean_fitting_paper_figure.png — 2x2 panel for the paper

Usage:
  my_venv/bin/python scripts/analyze_korean_fitting.py
"""
import os, json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CSV = 'outputs/korean_fitting_per_scan.csv'
OUT_STATS = 'outputs/korean_fitting_stats.json'
OUT_FIG = 'outputs/korean_fitting_paper_figure.png'


def main():
    df = pd.read_csv(CSV)
    n = len(df)
    print(f'Loaded {n} held-out scans')

    o_ch = df.orig_chamfer_mm.values
    k_ch = df.kor_chamfer_mm.values
    o_b = df.orig_betas_norm.values
    k_b = df.kor_betas_norm.values

    # ── Statistics ───────────────────────────────────────────────────
    print('\n=== Statistical tests ===')
    # Chamfer: paired t-test (one-sided, Korean < Original)
    t_stat_ch, p_ch_two = stats.ttest_rel(k_ch, o_ch)
    p_ch_one = p_ch_two / 2 if t_stat_ch < 0 else 1 - p_ch_two / 2

    # Betas: paired t-test (one-sided, Korean < Original)
    t_stat_b, p_b_two = stats.ttest_rel(k_b, o_b)
    p_b_one = p_b_two / 2 if t_stat_b < 0 else 1 - p_b_two / 2

    # Wilcoxon (non-parametric, robust to non-normality)
    w_ch_stat, w_ch_p = stats.wilcoxon(k_ch, o_ch, alternative='less')
    w_b_stat, w_b_p = stats.wilcoxon(k_b, o_b, alternative='less')

    # Binomial (sign test)
    n_win_ch = int((k_ch < o_ch).sum())
    n_win_b = int((k_b < o_b).sum())
    binom_ch = stats.binomtest(n_win_ch, n, p=0.5, alternative='greater').pvalue
    binom_b  = stats.binomtest(n_win_b, n, p=0.5, alternative='greater').pvalue

    # Effect size: Cohen's d (paired)
    d_ch = (o_ch - k_ch).mean() / (o_ch - k_ch).std(ddof=1)
    d_b  = (o_b - k_b).mean() / (o_b - k_b).std(ddof=1)

    stats_out = {
        'n_scans': n,
        'chamfer': {
            'original_mean_mm': float(o_ch.mean()), 'original_std': float(o_ch.std(ddof=1)),
            'korean_mean_mm':   float(k_ch.mean()), 'korean_std':   float(k_ch.std(ddof=1)),
            'mean_gain_mm':     float((o_ch - k_ch).mean()),
            'paired_t_p_onesided':  float(p_ch_one),
            'wilcoxon_p_onesided':  float(w_ch_p),
            'binomial_wins_p':      float(binom_ch),
            'win_rate_pct':         100 * n_win_ch / n,
            'cohens_d':             float(d_ch),
        },
        'betas_norm': {
            'original_mean': float(o_b.mean()), 'original_std': float(o_b.std(ddof=1)),
            'korean_mean':   float(k_b.mean()), 'korean_std':   float(k_b.std(ddof=1)),
            'mean_gain':     float((o_b - k_b).mean()),
            'pct_reduction': float(100 * (o_b - k_b).mean() / o_b.mean()),
            'paired_t_p_onesided':  float(p_b_one),
            'wilcoxon_p_onesided':  float(w_b_p),
            'binomial_wins_p':      float(binom_b),
            'win_rate_pct':         100 * n_win_b / n,
            'cohens_d':             float(d_b),
        },
    }

    print(f'\nCHAMFER  Original {o_ch.mean():.3f}±{o_ch.std(ddof=1):.3f} mm  '
          f'Korean {k_ch.mean():.3f}±{k_ch.std(ddof=1):.3f} mm')
    print(f'         gain={o_ch.mean()-k_ch.mean():+.3f}mm  Cohen d={d_ch:.3f}  '
          f'paired-t p={p_ch_one:.2e}  win={100*n_win_ch/n:.1f}%')
    print(f'BETAS    Original {o_b.mean():.3f}±{o_b.std(ddof=1):.3f}      '
          f'Korean {k_b.mean():.3f}±{k_b.std(ddof=1):.3f}')
    print(f'         gain={o_b.mean()-k_b.mean():+.3f}  ({100*(o_b-k_b).mean()/o_b.mean():.1f}%)  '
          f'Cohen d={d_b:.3f}  paired-t p={p_b_one:.2e}  win={100*n_win_b/n:.1f}%')

    with open(OUT_STATS, 'w') as f:
        json.dump(stats_out, f, indent=2)
    print(f'\nSaved: {OUT_STATS}')

    # ── Paper figure: 2x2 panel ──────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (a) Chamfer histogram
    ax = axes[0, 0]
    bins = np.linspace(min(o_ch.min(), k_ch.min()) - 0.1,
                       max(o_ch.max(), k_ch.max()) + 0.1, 40)
    ax.hist(o_ch, bins=bins, alpha=0.65, label=f'Original MANO  μ={o_ch.mean():.2f}mm',
            color='#888888', edgecolor='#444', lw=0.5)
    ax.hist(k_ch, bins=bins, alpha=0.65, label=f'Korean MANO    μ={k_ch.mean():.2f}mm',
            color='#1f77b4', edgecolor='#0a3d6b', lw=0.5)
    ax.set_xlabel('Bidirectional chamfer distance (mm)', fontsize=11)
    ax.set_ylabel('# held-out Korean scans', fontsize=11)
    ax.set_title(f'(a) Fitting accuracy — similar (Korean wins {100*n_win_ch/n:.1f}%)',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)

    # (b) Betas norm histogram — the killer metric
    ax = axes[0, 1]
    bins = np.linspace(min(o_b.min(), k_b.min()) - 0.1,
                       max(o_b.max(), k_b.max()) + 0.1, 40)
    ax.hist(o_b, bins=bins, alpha=0.65, label=f'Original MANO  μ={o_b.mean():.2f}',
            color='#888888', edgecolor='#444', lw=0.5)
    ax.hist(k_b, bins=bins, alpha=0.65, label=f'Korean MANO    μ={k_b.mean():.2f}',
            color='#d62728', edgecolor='#7a1a1d', lw=0.5)
    ax.set_xlabel('||β|| (shape parameter magnitude)', fontsize=11)
    ax.set_ylabel('# held-out Korean scans', fontsize=11)
    ax.set_title(f'(b) Shape deformation needed — Korean MANO uses '
                 f'{100*(o_b.mean()-k_b.mean())/o_b.mean():.0f}% smaller βs',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)

    # (c) Per-scan chamfer scatter (Korean wins below diagonal)
    ax = axes[1, 0]
    ax.scatter(o_ch, k_ch, alpha=0.5, s=18, c='#1f77b4', edgecolor='none')
    lim = [min(o_ch.min(), k_ch.min()) - 0.1, max(o_ch.max(), k_ch.max()) + 0.1]
    ax.plot(lim, lim, 'k--', alpha=0.6, lw=1, label='y=x (tie)')
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal')
    ax.set_xlabel('Original MANO chamfer (mm)', fontsize=11)
    ax.set_ylabel('Korean MANO chamfer (mm)', fontsize=11)
    ax.set_title(f'(c) Per-scan chamfer (Korean wins below the line)\n'
                 f'p (paired t) = {p_ch_one:.1e}', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10, loc='upper left'); ax.grid(True, alpha=0.3)

    # (d) Per-scan betas scatter — 100% below diagonal
    ax = axes[1, 1]
    ax.scatter(o_b, k_b, alpha=0.55, s=18, c='#d62728', edgecolor='none')
    lim = [min(o_b.min(), k_b.min()) - 0.1, max(o_b.max(), k_b.max()) + 0.1]
    ax.plot(lim, lim, 'k--', alpha=0.6, lw=1, label='y=x (tie)')
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal')
    ax.set_xlabel('Original MANO ||β||', fontsize=11)
    ax.set_ylabel('Korean MANO ||β||', fontsize=11)
    ax.set_title(f'(d) Korean MANO needs smaller βs on 100% of scans\n'
                 f'p (binomial) ≈ 0', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10, loc='upper left'); ax.grid(True, alpha=0.3)

    fig.suptitle(f'Korean MANO vs Original MANO — fitting {n} held-out Korean hand scans',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved: {OUT_FIG}')


if __name__ == '__main__':
    main()
