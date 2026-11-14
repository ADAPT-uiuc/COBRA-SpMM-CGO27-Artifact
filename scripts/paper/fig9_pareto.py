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
difference between that GPU and the H100 NVL the sweep ran on.

    fig9_pareto.py --results <results> --sweep <sweep dir> --out <dir> [--graph Reddit]
Writes <out>/pareto_eval.pdf and <out>/pareto_gap.md.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--sweep', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--graph', default='Reddit')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cobra_dir = os.path.join(a.results, 'spmm', 'cobra')

    # --- Fig. 9 ---
    curve = read_csv(os.path.join(cobra_dir, 'cobra_curve', 'cobra_curve.csv')) or []
    cpts = [(float(r['rmse']), float(r['time_ms'])) for r in curve if r['graph'] == a.graph]
    spts = sweep_points(a.sweep, a.graph)
    if not cpts or not spts:
        raise SystemExit(f"need the {a.graph} sweep in {a.sweep} and its cobra_curve.csv rows")
    sf, cf = front(spts), front(cpts)
    sns.set_theme(style='whitegrid', font_scale=1.1)
    pal = sns.color_palette('Set1')
    fig, ax = plt.subplots(figsize=(6, 2))
    ax.plot(*staircase(sf), color=pal[0], linewidth=2.5, label='Pareto front', zorder=3)
    ax.plot(*staircase(cf), color=pal[1], linewidth=2.5, label='COBRA', zorder=3, linestyle='-.')
    ax.scatter(*zip(*sf), color=pal[0], s=30, zorder=4, edgecolors='white', linewidths=0.8)
    ax.scatter(*zip(*cf), color=pal[1], s=30, zorder=4, edgecolors='white', linewidths=0.8)
    ax.set_xlabel('RMSE', fontsize=12, labelpad=0)
    ax.set_ylabel('Runtime (ms)', fontsize=12, labelpad=0)
    ax.tick_params(axis='both', pad=0, labelsize=12)
    ax.grid(False)
    ax.margins(x=0.05, y=0.05)
    ax.legend(loc='upper right', framealpha=0.8, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'pareto_eval.pdf'), format='pdf', bbox_inches='tight',
                pad_inches=0)
    plt.close(fig)

    # --- gap ---
    cfg = read_csv(os.path.join(cobra_dir, 'cobra_eval_tuned_configs.csv')) or []
    md = ['# Sec. 6.5: gap to the Pareto frontier (fp16)', '',
          f"Sweep: `{a.sweep}` ({a.graph} frontier: {len(sf)} of {len(spts)} configurations).",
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
    with open(os.path.join(a.out, 'pareto_gap.md'), 'w') as fh:
        fh.write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
