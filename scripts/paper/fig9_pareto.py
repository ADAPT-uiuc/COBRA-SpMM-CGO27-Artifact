#!/usr/bin/env python3
"""Fig. 9 and the Pareto-gap numbers of Sec. 6.5.

Fig. 9: the Pareto frontier (runtime vs. RMSE) of the exhaustive fp16 sweep of Reddit, both
orderings pooled, against the frontier of the points COBRA's tuner emits as its error
threshold is swept (cobra_curve.csv).

Gap: for each of COBRA's three reported fp16 points (most precise, balanced, fastest) on every
graph,
    gap = COBRA time / time of the fastest sweep configuration with RMSE <= COBRA's RMSE,
reported as a ratio. "At least as accurate" is judged at the precision the eval binaries print
RMSE with (6 significant digits, so a relative 5e-6): otherwise a sweep configuration identical
to COBRA's plan can be rejected because COBRA's RMSE was rounded down. A ratio below 1 means
COBRA was faster than every sweep configuration at least as accurate, either because the
tuner's values are off the sweep's ladders or because the two harnesses time the same plan
slightly differently.

The sweep takes days, so the artifact ships the H100 NVL sweep (run_pareto.sh regenerates
it). COBRA's points come from this run, so on another GPU the gap also contains the
difference between that GPU and the H100 NVL the sweep ran on. --label names the sweep in
pareto_gap.md (and, for a rerun, in the figure's legend); make_paper.sh writes the shipped
sweep's outputs without a suffix and a rerun's with --suffix _rerun.

    fig9_pareto.py --results <results> --sweep <sweep dir> --out <dir> [--graph Reddit]
                   [--label TEXT] [--suffix S] [--legend TEXT]
Writes <out>/pareto_eval<S>.pdf (if the sweep has --graph) and <out>/pareto_gap<S>.md.
"""
import argparse, csv, glob, math, os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from common import FIG_GRAPHS, gmean, read_csv

RMSE_PRINT_TOL = 5e-6   # half a unit in the 6th significant digit of the printed RMSE


def sweep_points(d, graph):
    pts = []
    for f in sorted(glob.glob(os.path.join(d, f'{graph}_*.csv'))):
        for r in csv.DictReader(open(f)):
            e, t = float(r['rmse']), float(r['time_ms'])
            if e >= 0:
                pts.append((e, t))
    return pts


def front(pts):
    """Non-dominated points (minimise RMSE and time), by increasing RMSE."""
    out, best = [], math.inf
    for e, t in sorted(pts, key=lambda p: (p[1], p[0])):
        if e < best:
            out.append((e, t)); best = e
    return sorted(out)


def staircase(f):
    xs, ys = [f[0][0]], [f[0][1]]
    for (e0, t0), (e1, t1) in zip(f, f[1:]):
        xs += [e1, e1]; ys += [t0, t1]
    return xs, ys


def plot_fronts(sf, cf, path, front_label='Pareto front'):
    """Linear axes, with the runtime axis broken where the points have a gap.

    The runtimes of both fronts cluster in a narrow band (Reddit: 4.2-4.9 ms) plus a few
    high-precision points far above it (11.5-13.3 ms). One linear or log axis squeezes the
    band into a line; breaking the axis at the largest gap gives the band most of the height
    and still shows every point.
    """
    sns.set_theme(style='whitegrid', font_scale=1.1)
    pal = sns.color_palette('Set1')
    ts = sorted(t for _, t in sf + cf)
    ratios = [b / a for a, b in zip(ts, ts[1:])]
    k = max(range(len(ratios)), key=ratios.__getitem__) if ratios else 0
    broken = bool(ratios) and ratios[k] > 1.5
    if broken:
        fig, (top, bot) = plt.subplots(2, 1, figsize=(6, 1.6), sharex=True,
                                       gridspec_kw=dict(height_ratios=[1, 2.6], hspace=0.08))
        axes = (top, bot)
    else:
        fig, bot = plt.subplots(figsize=(6, 1.6))
        top, axes = bot, (bot,)
    for ax in axes:
        ax.plot(*staircase(sf), color=pal[0], lw=1.8, zorder=3)
        ax.plot(*staircase(cf), color=pal[1], lw=1.8, ls=(0, (4, 2)), zorder=3)
        ax.scatter(*zip(*sf), marker='o', s=26, color=pal[0], edgecolors='white',
                   linewidths=0.6, zorder=4)
        ax.scatter(*zip(*cf), marker='D', s=26, facecolors='white', edgecolors=pal[1],
                   linewidths=1.3, zorder=5)
        ax.tick_params(axis='both', pad=1, labelsize=11)
        ax.yaxis.set_minor_locator(plt.NullLocator())
    es = [e for e, _ in sf + cf]
    pad = 0.03 * (max(es) - min(es))
    bot.set_xlim(min(es) - pad, max(es) + pad)
    if broken:
        def span(vals, pad):
            a, b = min(vals), max(vals)
            d = (b - a) * pad or 0.05 * a
            return a - d, b + d
        top.set_ylim(*span(ts[k + 1:], 0.15))
        bot.set_ylim(*span(ts[:k + 1], 0.08))
        top.yaxis.set_major_locator(plt.FixedLocator([round(sum(top.get_ylim()) / 2)]))  # one tick: the panel is short
        bot.yaxis.set_major_locator(plt.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        top.spines['bottom'].set_visible(False)
        bot.spines['top'].set_visible(False)
        top.tick_params(bottom=False)
        cut = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=8, linestyle='none', color='k',
                   mec='k', mew=1, clip_on=False)
        top.plot([0, 1], [0, 0], transform=top.transAxes, **cut)
        bot.plot([0, 1], [1, 1], transform=bot.transAxes, **cut)
        # One label centred on both panels, placed just left of the widest tick label
        # (fig.supylabel sits at the figure edge, far from short labels such as "13").
        bot.set_ylabel('Runtime (ms)', fontsize=12)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        left = min(t.get_window_extent(r).x0 for ax in axes
                   for t in ax.get_yticklabels() if t.get_text())
        x = bot.transAxes.inverted().transform((left - 4, 0))[0]
        y_mid = bot.transAxes.inverted().transform(
            (0, (top.get_window_extent(r).y1 + bot.get_window_extent(r).y0) / 2))[1]
        bot.yaxis.set_label_coords(x, y_mid)
        bot.yaxis.label.set_va('bottom')
    else:
        bot.set_ylabel('Runtime (ms)', fontsize=12, labelpad=2)
    bot.set_xlabel('RMSE', fontsize=12, labelpad=1)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=pal[0], lw=1.8, marker='o', ms=5, mec='white',
                      label=front_label),
               Line2D([], [], color=pal[1], lw=1.8, ls=(0, (4, 2)), marker='D', ms=5,
                      mfc='white', mec=pal[1], mew=1.3, label='COBRA')]
    # In the top panel (or the upper right of a single panel), clear of the dense band.
    top.legend(handles=handles, loc='upper right', ncol=2, framealpha=0.9, fontsize=10,
               edgecolor='none', borderaxespad=0.2, handlelength=2.4, columnspacing=1.2)
    if not broken:
        fig.tight_layout()
    fig.savefig(path, format='pdf', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--sweep', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--graph', default='Reddit')
    ap.add_argument('--label', default='shipped H100 NVL sweep',
                    help='what the sweep is, for pareto_gap.md')
    ap.add_argument('--suffix', default='', help='appended to the output file names')
    ap.add_argument('--legend', default='Pareto front', help="the sweep's legend entry")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cobra_dir = os.path.join(a.results, 'spmm', 'cobra')

    # --- Fig. 9 ---
    curve = read_csv(os.path.join(cobra_dir, 'cobra_curve', 'cobra_curve.csv')) or []
    cpts = [(float(r['rmse']), float(r['time_ms'])) for r in curve if r['graph'] == a.graph]
    spts = sweep_points(a.sweep, a.graph)
    if not cpts:
        raise SystemExit(f"need the {a.graph} rows of cobra_curve.csv in {cobra_dir}")
    fig = os.path.join(a.out, f'pareto_eval{a.suffix}.pdf')
    if spts:
        sf, cf = front(spts), front(cpts)
        plot_fronts(sf, cf, fig, a.legend)
        about = f"{a.graph} frontier: {len(sf)} of {len(spts)} configurations"
    else:   # a partial rerun: the gaps of the graphs it has, no figure
        print(f"no {a.graph} sweep in {a.sweep}: not drawing {fig}")
        about = f"no {a.graph} sweep, so no figure"

    # --- gap ---
    cfg = read_csv(os.path.join(cobra_dir, 'cobra_eval_tuned_configs.csv')) or []
    md = ['# Sec. 6.5: gap to the Pareto frontier (fp16)', '',
          f"Sweep: {a.label}, `{a.sweep}` ({about}).",
          f"COBRA's points: this run (`{cobra_dir}`: cobra_curve.csv, cobra_eval_tuned_configs.csv).",
          '', '| Graph | Point | COBRA ms | RMSE | Best sweep ms (RMSE <=) | COBRA / best |',
          '|---|---|---|---|---|---|']
    gaps, per_graph, cache = [], {}, {}
    for r in cfg:
        g = r['graph']
        if r['preci'] != 'fp16' or g not in FIG_GRAPHS:
            continue
        pts = cache.setdefault(g, sweep_points(a.sweep, g))
        e, t = float(r['err']), float(r['time'])
        cand = [pt for pe, pt in pts if pe <= e * (1 + RMSE_PRINT_TOL)]
        if not pts:
            md.append(f"| {g} | {r['algo']} | {t:.4f} | {e:.4g} | no sweep data | |"); continue
        if not cand:
            md.append(f"| {g} | {r['algo']} | {t:.4f} | {e:.4g} | none as accurate | |"); continue
        gap = t / min(cand)
        gaps.append(gap); per_graph.setdefault(g, []).append(gap)
        md.append(f"| {g} | {r['algo']} | {t:.4f} | {e:.4g} | {min(cand):.4f} | {gap:.3f}x |")
    if gaps:
        worst_g = max(per_graph, key=lambda g: max(per_graph[g]))
        best_g = min(per_graph, key=lambda g: min(per_graph[g]))
        md += ['', f"- Geo-mean of COBRA / best over {len(gaps)} points: {gmean(gaps):.3f}",
               f"- Largest (COBRA slowest relative to the frontier): {max(gaps):.3f} ({worst_g})",
               f"- Smallest: {min(gaps):.3f} ({best_g})"]
        if a.graph in per_graph:
            md.append(f"- {a.graph}: largest {max(per_graph[a.graph]):.3f}")

    # Every plan on the tuner's curve (what Fig. 9 draws), not only the three reported points:
    # the figures the paper quotes (Sec. 6.5 and the observations).
    md += ['', '## Every point on the tuner curve (what Fig. 9 shows)', '',
           '| Graph | Points | Geo-mean | Largest | at RMSE |', '|---|---|---|---|---|']
    all_gaps, all_worst = [], {}
    for g in FIG_GRAPHS:
        pts = cache.setdefault(g, sweep_points(a.sweep, g))
        gg = []
        for r in curve:
            if r['graph'] != g or not pts:
                continue
            e, t = float(r['rmse']), float(r['time_ms'])
            cand = [pt for pe, pt in pts if pe <= e * (1 + RMSE_PRINT_TOL)]
            if cand:
                gg.append((t / min(cand), e))
        if not gg:
            continue
        w = max(gg)
        all_gaps += [x for x, _ in gg]; all_worst[g] = w[0]
        md.append(f"| {g} | {len(gg)} | {gmean([x for x, _ in gg]):.3f}x | {w[0]:.3f}x | {w[1]:.4g} |")
    if all_gaps:
        wg = max(all_worst, key=all_worst.get)
        md += ['', f"- Geo-mean over all {len(all_gaps)} curve points: {gmean(all_gaps):.3f}",
               f"- Largest: {all_worst[wg]:.3f} ({wg})"]
        if a.graph in all_worst:
            md.append(f"- {a.graph}: largest {all_worst[a.graph]:.3f}")
    with open(os.path.join(a.out, f'pareto_gap{a.suffix}.md'), 'w') as fh:
        fh.write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
