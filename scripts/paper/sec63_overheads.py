#!/usr/bin/env python3
"""Sec. 6.3 "Overheads": preprocessing cost in SpMM iterations, the tuner's run time, and
SparseTIR's per-input overhead.

Preprocessing of a graph = reordering (if the tuner's plan uses the Louvain ordering) +
formatting (if the plan uses TCs or splits the columns into more than one tile). A step the
plan does not use costs 0. It is divided by one SpMM iteration (our fp16 CSR kernel with fp32
accumulation on the unordered matrix) and summarised over the 8 graphs as a geometric mean
shifted by 1, exp(mean(ln(x + 1))) - 1, so graphs that need no preprocessing count as 0.
The plan is COBRA's fp16 balanced point (--point to change it).

Reads <results>/spmm/cobra/{preprocessing.csv, cobra_eval_tuned_configs.csv,
cobra_curve/cobra_curve.csv} and <results>/spmm/sparsetir/sparsetir.csv.

    sec63_overheads.py --results <results> --out <dir> [--point bal]
Writes <out>/sec63_numbers.md.
"""
import argparse, math, os

from common import FIG_GRAPHS, read_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--point', default='bal', choices=['high', 'bal', 'low'])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    c = os.path.join(a.results, 'spmm', 'cobra')
    pre = {r['graph']: r for r in read_csv(os.path.join(c, 'preprocessing.csv')) or []}
    cfg = read_csv(os.path.join(c, 'cobra_eval_tuned_configs.csv')) or []
    curve = read_csv(os.path.join(c, 'cobra_curve', 'cobra_curve.csv')) or []
    if not pre or not cfg:
        raise SystemExit(f"need {c}/preprocessing.csv (run_preprocessing.sh) and the tuned configs")
    allow_tc = {(r['graph'], r['threshold']): r['allow_tc'] for r in curve}

    md = [f"# Sec. 6.3 overheads (fp16, COBRA's '{a.point}' point)", '',
          '| Graph | Reorder (ms) | Format (ms) | Iteration (ms) | Iterations |',
          '|---|---|---|---|---|']
    its = []
    for g in FIG_GRAPHS:
        p = pre.get(g)
        r = next((r for r in cfg if r['graph'] == g and r['preci'] == 'fp16'
                  and r['algo'] == a.point), None)
        if r is None:   # Myciel17-like collapse: the remaining point is that plan
            r = next((r for r in cfg if r['graph'] == g and r['preci'] == 'fp16'), None)
        if p is None or r is None:
            md.append(f"| {g} | missing | | | |"); continue
        reorder = float(p['reorder_ms']) if r['reorder'] == 'louvain' else 0.0
        tc = allow_tc.get((g, r['threshold']), 'no') == 'yes'
        tiled = int(r['cols_per_tile']) < int(p['rows'])
        fmt = float(r['pre']) * 1e3 if (tc or tiled) else 0.0
        x = (reorder + fmt) / float(p['iter_ms'])
        its.append(x)
        md.append(f"| {g} | {reorder:.2f} | {fmt:.2f} | {float(p['iter_ms']):.4f} | {x:.1f} |")
    if its:
        sg = math.exp(sum(math.log(x + 1) for x in its) / len(its)) - 1
        md += ['', f"- Preprocessing: shifted geo-mean {sg:.1f} iterations "
               f"(arithmetic mean {sum(its) / len(its):.1f}) over {len(its)} graphs"]

    tune = {}
    for r in curve:
        tune.setdefault(r['graph'], []).append(float(r['tune_s']) * 1e3)
    if tune:
        med = {g: sorted(v)[len(v) // 2] for g, v in tune.items()}
        md.append(f"- Tuning (cobra_tune, median over its thresholds): "
                  f"{min(med.values()):.0f}-{max(med.values()):.0f} ms; Reddit "
                  f"{med.get('Reddit', float('nan')):.0f} ms")
    stir = read_csv(os.path.join(a.results, 'spmm', 'sparsetir', 'sparsetir.csv'))
    if stir:
        x = [float(r['pre']) * 1e3 / float(r['time']) for r in stir if r['pre']]
        md.append(f"- SparseTIR compile + preprocessing per input: {min(x):.0f}-{max(x):.0f} "
                  f"iterations (mean {sum(x) / len(x):.0f})")
    with open(os.path.join(a.out, 'sec63_numbers.md'), 'w') as fh:
        fh.write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
