#!/usr/bin/env python3
"""Fig. 8: test accuracy over epochs for the bf16 per-layer budget combinations on Reddit
(run_gnn.sh logs), as 20-epoch means, with the early epochs and the low-accuracy band
squeezed so the converged region is readable.

    fig8_accuracy.py --results <results> --out <dir> [--with-he]
Writes <out>/accuracy_reddit.pdf.
"""
import argparse, os, re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import seaborn as sns

SERIES = [('LE-LE', 'Both LE'), ('HP-HP', 'Both HP'), ('LE-HP', 'L1:LE,L2:HP'),
          ('HP-LE', 'L1:HP,L2:LE')]
HE_SERIES = [('HE-HE', 'Both HE'), ('LE-HE', 'L1:LE,L2:HE'), ('HE-LE', 'L1:HE,L2:LE')]
MEAN_OVER = 20


def test_acc(path):
    pat = re.compile(r'^Epoch (\d+) Loss: \S+ Accuracy: ([0-9.]+)')
    return [float(m.group(2)) for m in map(pat.match, open(path)) if m]


def window_means(xs, n):
    return [sum(xs[i:i + n]) / n for i in range(0, len(xs) - n + 1, n)]


def piecewise_linear(src, dst):
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    lo = (dst[1] - dst[0]) / (src[1] - src[0])
    hi = (dst[-1] - dst[-2]) / (src[-1] - src[-2])

    def f(v):
        v = np.asarray(v, float)
        out = np.interp(v, src, dst)
        out = np.where(v < src[0], dst[0] + (v - src[0]) * lo, out)
        return np.where(v > src[-1], dst[-1] + (v - src[-1]) * hi, out)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--with-he', action='store_true', help='also plot the HE combinations')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    series = []
    for i, (v, lab) in enumerate(SERIES + (HE_SERIES if a.with_he else [])):
        p = os.path.join(a.results, 'gnn', 'cobra', f'Reddit_bf16_{v}.log')
        if not os.path.exists(p):
            print(f"  missing {p}"); continue
        series.append((window_means(test_acc(p), MEAN_OVER), lab, i + 1))
    if not series:
        raise SystemExit('no Reddit bf16 logs (run_gnn.sh)')
    n = min(len(s[0]) for s in series)
    series = [(s[:n], lab, c) for s, lab, c in series]
    epochs = np.arange(n) * MEAN_OVER

    x_break, x_frac, y_frac, x_tick_every = 250, 0.20, 0.12, 25
    x0, x1 = epochs[0], epochs[-1]
    all_y = np.concatenate([np.asarray(s, float) for s, *_ in series])
    late = epochs >= x_break
    late_y = np.concatenate([np.asarray(s, float)[late] for s, *_ in series])
    y_min, y_max = all_y.min(), all_y.max()
    y_max += 0.03 * (y_max - late_y.min())
    y_ticks = ticker.MaxNLocator(nbins=3).tick_values(late_y.min(), y_max)
    y_break = y_ticks[0]
    y_ticks = y_ticks[(y_ticks >= y_break) & (y_ticks <= y_max + 1e-12)]
    fx = piecewise_linear([x0, x_break, x1], [0, x_frac, 1])
    fxi = piecewise_linear([0, x_frac, 1], [x0, x_break, x1])
    if y_break > y_min:
        fy = piecewise_linear([y_min, y_break, y_max], [0, y_frac, 1])
        fyi = piecewise_linear([0, y_frac, 1], [y_min, y_break, y_max])
    else:
        fy = fyi = lambda v: np.asarray(v, float)

    sns.set_theme(style='whitegrid', font_scale=1.1)
    palette = sns.color_palette('Set1')
    fig, ax = plt.subplots(figsize=(6, 2.5))
    for s, lab, c in series:
        ax.plot(epochs, s, color=palette[c % len(palette)], linewidth=2.0, marker='o',
                markersize=1.5, linestyle='--', label=lab)
    ax.set_xscale('function', functions=(fx, fxi))
    ax.set_yscale('function', functions=(fy, fyi))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y_min, y_max)
    sparse = ticker.MaxNLocator(nbins=3).tick_values(x0, x_break)
    sparse = sparse[(sparse >= x0) & (sparse < x_break - 0.5 * (x_break - x0))]
    ax.xaxis.set_major_locator(ticker.FixedLocator(
        np.concatenate([sparse, np.arange(x_break, x1 + 1, x_tick_every)])))
    ax.yaxis.set_major_locator(ticker.FixedLocator(y_ticks))
    step = np.diff(y_ticks).min() if len(y_ticks) > 1 else 0.01
    dec = max(2, int(np.ceil(-np.log10(step))))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(round(v))}"))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.{dec}f}"))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.tick_params(axis='both', pad=2, labelsize=11)
    shade = dict(color='gray', alpha=0.10, lw=0, zorder=0)
    ax.axvspan(x0, x_break, **shade)
    ax.axvline(x_break, color='black', lw=0.9, alpha=0.6)
    if y_break > y_min:
        ax.axhspan(y_min, y_break, **shade)
        ax.axhline(y_break, color='black', lw=0.9, alpha=0.6)
    ax.set_xlabel('Epoch', fontsize=13, labelpad=2)
    ax.set_ylabel('Accuracy', fontsize=13, labelpad=2)
    ax.grid(True, which='major', linestyle='--', linewidth=0.6, color='gray', alpha=0.8)
    ax.set_axisbelow(True)
    ax.margins(x=0, y=0)
    ax.legend(loc='lower center', bbox_to_anchor=(0.42, 1.0), ncol=4, frameon=False,
              fontsize=10.5, handlelength=1.8, columnspacing=1.2, borderaxespad=0.2,
              labelspacing=0.2)
    fig.tight_layout()
    out = os.path.join(a.out, 'accuracy_reddit.pdf')
    fig.savefig(out, format='pdf', bbox_inches='tight', pad_inches=0)
    print(f"wrote {out}")


if __name__ == '__main__':
    main()
