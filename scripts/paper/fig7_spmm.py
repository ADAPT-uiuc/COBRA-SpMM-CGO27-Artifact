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

# Marker per baseline; the colour index follows the paper's figure (tab10, offset 5).
STYLE = [('CuSparse-A3', 'D', 'CuSparse A3'), ('CuSparse-A2', '*', 'CuSparse A2'),
         ('SSpMM', '^', 'SSpMM'), ('FlashSparse', 's', 'FlashSparse'),
         ('SparseTIR', 'p', 'SparseTIR')]
FP16_ONLY = {'SSpMM', 'FlashSparse', 'SparseTIR'}


def pareto_filter(costs, runtimes):
    pts = list(zip(costs, runtimes))
    front = [p for i, p in enumerate(pts)
             if not any(q[0] <= p[0] and q[1] <= p[1] and q != p
                        for j, q in enumerate(pts) if i != j)]
    return sorted(front)


def staircase(xs, ys):
    sx, sy = [xs[0]], [ys[0]]
    for i in range(1, len(xs)):
        sx += [xs[i], xs[i]]
        sy += [ys[i - 1], ys[i]]
    return np.array(sx), np.array(sy)


def auto_log_ticks(all_x, n=3):
    log_min = np.floor(np.log10(all_x.min()))
    log_max = np.ceil(np.log10(all_x.max()))
    while log_max - log_min < n - 1:
        log_min -= 1
    return np.logspace(log_min, log_max, num=n), log_min, log_max


def panel(cobra, baselines, path):
    sns.set_theme(style='whitegrid', font_scale=1.1)
    red = sns.color_palette('Set1')[0]
    colors = sns.color_palette('tab10')

    front = pareto_filter([p[1] for p in cobra.values()], [p[0] for p in cobra.values()])
    xp = np.array([p[0] for p in front]); yp = np.array([p[1] for p in front])
    sx, sy = staircase(xp, yp)

    fig, ax = plt.subplots(figsize=(2.5, 2.8))
    ax.plot(sx, sy, color=red, linewidth=2.5, zorder=3)
    ax.scatter(xp, yp, color=red, s=90, zorder=4, edgecolors='white', linewidths=0.8)
    for i, (name, marker, _label, (t, e)) in enumerate(baselines):
        ax.scatter(e, t, marker=marker, color=colors[i + 5], s=200 if marker == '*' else 110,
                   zorder=5, edgecolors='white', linewidths=0.8)

    ax.set_xscale('log', base=10)
    ticks, lo, hi = auto_log_ticks(np.concatenate([xp, [b[3][1] for b in baselines]]))
    ax.set_xlim(10 ** lo, 10 ** hi)
    ax.set_xticks(ticks)
    sci = lambda fmt: ticker.FuncFormatter(
        lambda v, _: format(v, fmt).replace('E-0', 'E-').replace('E+0', 'E+'))
    ax.xaxis.set_major_formatter(sci('.0E'))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.yaxis.set_major_formatter(sci('.1E'))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    ax.set_xlabel('RMSE (log-scale)', fontsize=12, labelpad=0)
    ax.set_ylabel('Runtime (ms)', fontsize=12, labelpad=0)
    ax.tick_params(axis='both', pad=0, labelsize=9, rotation=90)
    ax.tick_params(axis='x', rotation=45)
    ax.grid(False)
    ax.margins(x=0.1, y=0.1)
    fig.tight_layout()
    fig.savefig(path, format='pdf', bbox_inches='tight', pad_inches=0)
    plt.close(fig)


def legend(names, path):
    sns.set_theme(style='whitegrid', font_scale=1.1)
    red = sns.color_palette('Set1')[0]
    colors = sns.color_palette('tab10')
    fig, ax = plt.subplots()
    ax.plot([], [], color=red, linewidth=2.5, marker='o', markersize=6, label='COBRA')
    for i, (name, marker, label) in enumerate(STYLE):
        if name in names:
            ax.scatter([], [], marker=marker, color=colors[i + 5],
                       s=200 if marker == '*' else 110, edgecolors='white', linewidths=0.8,
                       label=label)
    handles, labels = ax.get_legend_handles_labels()
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.axis('off')
    leg = ax.legend(handles, labels, loc='center', framealpha=0.9, fontsize=11, frameon=True,
                    edgecolor='#cccccc', facecolor='white', ncol=6)
    with warnings.catch_warnings():   # the bbox below crops to the legend anyway
        warnings.simplefilter('ignore', UserWarning)
        fig.tight_layout(pad=0.2)
    fig.canvas.draw()
    bbox = leg.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(path, format='pdf', bbox_inches=bbox, pad_inches=0.1)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h100', required=True)
    ap.add_argument('--a100')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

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
                for name, marker, label in STYLE:
                    if prec == 'bf16' and name in FP16_ONLY:
                        continue
                    v = d['baselines'].get(name, {}).get((g, prec))
                    if v is None:
                        print(f"  {g} {prec}{suffix}: no {name} result"); continue
                    bl.append((name, marker, label, v)); seen.add(name)
                panel(cobra, bl, os.path.join(a.out, f'main_{g}_{prec}{suffix}.pdf'))
    legend(seen, os.path.join(a.out, 'pareto_legend.pdf'))
    print(f"wrote Fig. 7 panels and pareto_legend.pdf to {a.out}")


if __name__ == '__main__':
    main()
