#!/usr/bin/env python3
"""Fig. 7: runtime vs. RMSE of COBRA's three tuned points and every baseline, one panel per
(GPU, precision, graph), plus the shared legend.

Writes main_<graph>_<fp16|bf16>.pdf (H100), main_<graph>_<prec>_a100.pdf (A100) and
pareto_legend.pdf into --out, under the file names the paper includes.

    fig7_spmm.py --h100 <results> [--a100 <results>] --out <dir>
"""
import argparse, os, warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import seaborn as sns

from common import FIG_GRAPHS, load_spmm

# Marker and tab10 colour per baseline (the first five as in the submitted paper). The
# preprocessed cuSPARSE variants share their algorithm's marker in another colour.
STYLE = [('CuSparse-A3', 'D', 5, 'CuSparse A3'), ('CuSparse-A2', '*', 6, 'CuSparse A2'),
         ('CuSparse-A3-Pre', 'D', 0, 'CuSparse A3 (pre.)'),
         ('CuSparse-A2-Pre', '*', 1, 'CuSparse A2 (pre.)'),
         ('SSpMM', '^', 7, 'SSpMM'), ('FlashSparse', 's', 8, 'FlashSparse'),
         ('SparseTIR', 'p', 9, 'SparseTIR')]
FP16_ONLY = {'SSpMM', 'FlashSparse', 'SparseTIR'}
# Drawn hollow: ALG2 takes the same time with and without preprocessing, so the A2-Pre marker
# lands on the A2 one; hollow, it leaves A2 visible.
HOLLOW = {'CuSparse-A2-Pre'}


def marker_kw(name, marker, color):
    kw = dict(marker=marker, s=200 if marker == '*' else 110)
    if name in HOLLOW:
        return dict(kw, facecolors='none', edgecolors=color, linewidths=1.6)
    return dict(kw, color=color, edgecolors='white', linewidths=0.8)
YLOG = True   # runtime axis in log scale (--ylinear for linear)


def staircase(xs, ys):
    sx, sy = [xs[0]], [ys[0]]
    for i in range(1, len(xs)):
        sx += [xs[i], xs[i]]
        sy += [ys[i - 1], ys[i]]
    return np.array(sx), np.array(sy)


def log_limits(vals, frac=0.15, min_span=0.6):
    """Axis limits (log10) fitted to the data: the data span plus `frac` of it on each side,
    widened symmetrically to at least `min_span` decades."""
    lo, hi = np.log10(np.min(vals)), np.log10(np.max(vals))
    span = hi - lo
    if span < min_span:
        lo, hi, span = lo - (min_span - span) / 2, hi + (min_span - span) / 2, min_span
    return lo - frac * span, hi + frac * span


def log_ticks(lo, hi, n=3):
    """Up to n 'nice' ticks (1, 2, 5 x 10^k; 1-9 x 10^k if those are too few) inside
    [lo, hi] (log10), spread evenly in log space and kept off the edges."""
    inner_lo, inner_hi = lo + 0.12 * (hi - lo), hi - 0.06 * (hi - lo)   # clear of the corner
    for mults in ((1,), (1, 2, 5), tuple(range(1, 10))):
        cand = [m * 10.0 ** k for k in range(int(np.floor(lo)) - 1, int(np.ceil(hi)) + 1)
                for m in mults]
        cand = sorted(c for c in cand if inner_lo <= np.log10(c) <= inner_hi)
        if len(cand) >= 2:
            break
    if len(cand) > n:
        idx = np.round(np.linspace(0, len(cand) - 1, n)).astype(int)
        cand = [cand[i] for i in dict.fromkeys(idx)]
    # The labels are rotated and long: keep ticks at least 30% of the axis apart.
    out = []
    for c in cand:
        if not out or np.log10(c) - np.log10(out[-1]) >= 0.3 * (hi - lo):
            out.append(c)
    return out


def panel(cobra, baselines, path):
    sns.set_theme(style='whitegrid', font_scale=1.1)
    red = sns.color_palette('Set1')[0]
    colors = sns.color_palette('tab10')

    # Every reported point (i)-(iii), by increasing RMSE (and decreasing time at equal RMSE).
    # A point another one dominates is still shown, e.g. Myciel17/bf16 on the H100, where
    # threshold 0's CSR plan (i) has the same RMSE as the faster TC plan of (ii)/(iii).
    pts = sorted({(e, t) for t, e in cobra.values()}, key=lambda q: (q[0], -q[1]))
    xp = np.array([p[0] for p in pts]); yp = np.array([p[1] for p in pts])
    sx, sy = staircase(xp, yp)

    fig, ax = plt.subplots(figsize=(2.5, 2.8))
    ax.plot(sx, sy, color=red, linewidth=2.5, zorder=3)
    ax.scatter(xp, yp, color=red, s=90, zorder=4, edgecolors='white', linewidths=0.8)
    for name, marker, ci, _label, (t, e) in baselines:
        ax.scatter(e, t, zorder=6 if name in HOLLOW else 5, **marker_kw(name, marker, colors[ci]))

    sci = lambda fmt: ticker.FuncFormatter(
        lambda v, _: format(v, fmt).replace('E-0', 'E-').replace('E+0', 'E+'))
    xs = np.concatenate([xp, [b[4][1] for b in baselines]])
    ys = np.concatenate([yp, [b[4][0] for b in baselines]])

    # Both axes are fitted to the points, so they spread over the panel instead of
    # clustering in a corner (whole-decade limits and a linear runtime axis squeezed
    # most panels into a small region next to one slow baseline).
    ax.set_xscale('log', base=10)
    lo, hi = log_limits(xs)
    ax.set_xlim(10 ** lo, 10 ** hi)
    ax.xaxis.set_major_locator(ticker.FixedLocator(log_ticks(lo, hi)))
    ax.xaxis.set_major_formatter(sci('.0E'))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    if YLOG:
        ax.set_yscale('log', base=10)
        lo, hi = log_limits(ys)
        ax.set_ylim(10 ** lo, 10 ** hi)
        ax.yaxis.set_major_locator(ticker.FixedLocator(log_ticks(lo, hi)))
        ax.yaxis.set_major_formatter(sci('.0E'))
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        ax.set_ylabel('Runtime (ms, log)', fontsize=12, labelpad=0)
    else:
        span = max(ys.max() - ys.min(), 0.05 * ys.max())
        ax.set_ylim(ys.min() - 0.15 * span, ys.max() + 0.15 * span)
        ylo, yhi = ax.get_ylim()
        ax.yaxis.set_major_locator(ticker.FixedLocator(
            [t for t in ticker.MaxNLocator(nbins=3).tick_values(ylo, yhi)
             if ylo + 0.06 * (yhi - ylo) <= t <= yhi - 0.06 * (yhi - ylo)]))
        ax.yaxis.set_major_formatter(sci('.1E'))
        ax.set_ylabel('Runtime (ms)', fontsize=12, labelpad=0)
    ax.set_xlabel('RMSE (log-scale)', fontsize=12, labelpad=0)
    ax.tick_params(axis='both', pad=0, labelsize=9, rotation=90)
    ax.tick_params(axis='x', rotation=45)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path, format='pdf', bbox_inches='tight', pad_inches=0)
    plt.close(fig)


def legend(names, path):
    sns.set_theme(style='whitegrid', font_scale=1.1)
    red = sns.color_palette('Set1')[0]
    colors = sns.color_palette('tab10')
    fig, ax = plt.subplots()
    ax.plot([], [], color=red, linewidth=2.5, marker='o', markersize=6, label='COBRA')
    for name, marker, ci, label in STYLE:
        if name in names:
            ax.scatter([], [], label=label, **marker_kw(name, marker, colors[ci]))
    handles, labels = ax.get_legend_handles_labels()
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.axis('off')
    leg = ax.legend(handles, labels, loc='center', framealpha=0.9, fontsize=11, frameon=True,
                    edgecolor='#cccccc', facecolor='white', ncol=len(handles))
    with warnings.catch_warnings():   # the bbox below crops to the legend anyway
        warnings.simplefilter('ignore', UserWarning)
        fig.tight_layout(pad=0.2)
    fig.canvas.draw()
    bbox = leg.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(path, format='pdf', bbox_inches=bbox, pad_inches=0.1)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h100')
    ap.add_argument('--a100')
    ap.add_argument('--out', required=True)
    ap.add_argument('--ylinear', action='store_true', help='linear runtime axis')
    a = ap.parse_args()
    if not (a.h100 or a.a100):
        ap.error('give --h100, --a100 or both')
    os.makedirs(a.out, exist_ok=True)
    global YLOG
    YLOG = not a.ylinear

    seen = set()
    for res, suffix, gpu in [(a.h100, '', 'H100'), (a.a100, '_a100', 'A100')]:
        if not res:
            continue
        d = load_spmm(res, gpu)
        for prec in ('fp16', 'bf16'):
            for g in FIG_GRAPHS:
                cobra = d['cobra'].get((g, prec))
                if cobra is None:
                    print(f"  skip {g} {prec}{suffix}: no COBRA result"); continue
                bl = []
                for name, marker, ci, label in STYLE:
                    if prec == 'bf16' and name in FP16_ONLY:
                        continue
                    v = d['baselines'].get(name, {}).get((g, prec))
                    if v is None:
                        print(f"  {g} {prec}{suffix}: no {name} result"); continue
                    bl.append((name, marker, ci, label, v)); seen.add(name)
                panel(cobra, bl, os.path.join(a.out, f'main_{g}_{prec}{suffix}.pdf'))
    legend(seen, os.path.join(a.out, 'pareto_legend.pdf'))
    print(f"wrote Fig. 7 panels and pareto_legend.pdf to {a.out}")


if __name__ == '__main__':
    main()
