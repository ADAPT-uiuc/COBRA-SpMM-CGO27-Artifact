#!/usr/bin/env python3
"""Build an eval-style CSV from the tuner's own curve instead of eval_bash_cobra*.sh.

eval_bash_cobra_gpu.sh runs a hand-written table of configurations. This script
takes the same kind of output -- one row per (graph, precision, algorithm) with
the measured preprocessing time, error, runtime and std -- but picks the
configurations from `$OUT_DIR/cobra_curve/cobra_curve.csv` (sweep_cobra_curve.py), i.e. from what
cobra_tune actually emits as its error threshold is swept.

Three operating points per graph, named to match the eval CSV's convention:

    high   most precise      the plan cobra_tune emits at error threshold 0
    bal    in between        see --mid (default: by RMSE alone, the same in every run)
    low    most performant   the plan it emits at the unbounded threshold (the largest
                             threshold swept, which saturates every row's budget)

The two extremes are taken at exactly those thresholds, the solution the paper presents,
not as the lowest-RMSE or fastest measured plan: a neighbouring threshold can produce the
same RMSE with a slightly faster measured run, and on Myciel17/bf16 (H100) every threshold
above 0 gives a TC plan with threshold 0's RMSE in a fifth of the time.

--mid logmid (default) puts the middle point at the geometric midpoint of the
error axis -- the point whose log(rmse) is closest to halfway between the two
extremes -- so it is the natural "half the error budget" choice on a log scale.
--mid knee instead takes the point furthest (in normalised log-log space) from
the chord joining the two extremes, i.e. the corner of the trade-off curve.

With logmid, every point of the curve between the two extremes is a candidate and
the choice depends only on the RMSEs, which every run reproduces exactly, so the
middle point (and its RMSE) is the same in every run. (An earlier version took the
candidates from the curve's non-dominated staircase, built with the measured
runtimes; on graphs where many plans run in almost the same time, timing noise then
changed which plan was picked.) Ties in RMSE go to the lowest threshold. --mid knee
uses the measured runtimes, so it can vary between runs. Where the error axis is
degenerate (every point has the precise point's RMSE, e.g. Myciel17/bf16 on the
H100) the middle is the fastest point -- same accuracy, less time; its plan can then
vary between runs, its RMSE cannot.

Output:
    cobra_eval_tuned.csv          graph,preci,algo,pre,err,time,std  (eval schema)
    cobra_eval_tuned_configs.csv  the same rows plus the configuration and the
                                  threshold that selected it, so every number is
                                  traceable back to a cobra_tune invocation
"""
import argparse, csv, math, os

import paths
from collections import defaultdict

CURVE = os.path.join(paths.OUT_DIR, 'cobra_curve', 'cobra_curve.csv')
CURVE_BF16 = os.path.join(paths.OUT_DIR, 'cobra_curve', 'cobra_curve_bf16.csv')
OUT = os.path.join(paths.OUT_DIR, 'cobra_eval_tuned.csv')
OUT_CFG = os.path.join(paths.OUT_DIR, 'cobra_eval_tuned_configs.csv')

# graph order as eval_bash_cobra_gpu.sh emits it
ORDER = ['Pubmed', 'Reddit', 'Arxiv', 'Products', 'Myciel17', 'Amazon',
         'Packing', 'LiveJournal']

EVAL_FIELDS = ['graph', 'preci', 'algo', 'pre', 'err', 'time', 'std']
CFG_FIELDS = EVAL_FIELDS + ['threshold', 'exe', 'matrix_dir', 'reorder',
                            'cols_per_tile', 'degree_threshold',
                            'block_density', 'block_skip', 'tc_acc']


def staircase(pts):
    """Non-dominated points of the tuner's own curve (increasing rmse, falling time)."""
    out, best = [], float('inf')
    for r in sorted(pts, key=lambda r: (float(r['time_ms']), float(r['rmse']))):
        if float(r['rmse']) < best:
            out.append(r)
            best = float(r['rmse'])
    return sorted(out, key=lambda r: float(r['rmse']))


def pick_mid(cands, lo, hi, how):
    """Choose the in-between point from `cands` given the two extremes."""
    e_lo, e_hi = float(lo['rmse']), float(hi['rmse'])
    if not cands:
        return None
    if e_hi <= e_lo * (1 + 1e-9):       # degenerate error axis
        return min(cands, key=lambda r: float(r['time_ms']))
    if how == 'logmid':
        target = 0.5 * (math.log(e_lo) + math.log(e_hi))
        return min(cands, key=lambda r: abs(math.log(float(r['rmse'])) - target))
    # knee: furthest from the chord between the extremes in normalised log-log space
    t_lo, t_hi = math.log(float(lo['time_ms'])), math.log(float(hi['time_ms']))
    le_lo, le_hi = math.log(e_lo), math.log(e_hi)
    de, dt = le_hi - le_lo, t_hi - t_lo
    norm = math.hypot(de, dt) or 1.0

    def dist(r):
        x = math.log(float(r['rmse'])) - le_lo
        y = math.log(float(r['time_ms'])) - t_lo
        return abs(de * y - dt * x) / norm

    return max(cands, key=dist)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--curve', nargs='+', default=[CURVE, CURVE_BF16],
                   help='curve CSV(s); one per precision (default: fp16 then bf16)')
    p.add_argument('--out', default=OUT)
    p.add_argument('--mid', choices=['logmid', 'knee'], default='logmid')
    args = p.parse_args()

    # {(graph, preci): [rows]} -- precision comes from the executable name, so a
    # curve file never has to carry it.
    rows = defaultdict(list)
    seen_prec = []
    for path in args.curve:
        if not os.path.exists(path):
            print(f"  skipping missing {path}")
            continue
        with open(path) as fh:
            for r in csv.DictReader(fh):
                preci = 'bf16' if 'BF16' in r['exe'] else 'fp16'
                if preci not in seen_prec:
                    seen_prec.append(preci)
                rows[(r['graph'], preci)].append(r)

    graphs = ORDER + [g for (g, _p) in rows if g not in ORDER]
    eval_rows, cfg_rows = [], []
    for g in dict.fromkeys(graphs):
      for preci in seen_prec:
        if (g, preci) not in rows:
            continue
        pts = rows[(g, preci)]
        front = staircase(pts)
        thr = lambda r: float(r['threshold'])          # 'inf' parses to infinity
        precise = min(pts, key=thr)                     # threshold 0
        fastest = max(pts, key=thr)                     # unbounded threshold
        chosen = {id(precise), id(fastest)}
        # logmid: chosen by RMSE alone, from every point (deterministic); knee: from
        # the measured staircase.
        cands = front if args.mid == 'knee' else sorted(pts, key=thr)
        mid = pick_mid([r for r in cands if id(r) not in chosen],
                       precise, fastest, args.mid)

        # If the curve has a single row, the two extremes are the same plan; emitting it
        # twice under two names would imply a trade-off that does not exist. (Where all
        # rows share one RMSE, e.g. Myciel17/bf16 on the H100 -- threshold 0's CSR plan
        # and every other threshold's TC plan -- the extremes stay distinct and 'bal' is
        # the fastest remaining point of the staircase.)
        points = (('high', precise), ('bal', mid), ('low', fastest))
        if precise is fastest:
            print(f"  {g}/{preci}: curve collapses to a single point -- "
                  f"emitting 'high' only")
            points = (('high', precise),)
        for algo, r in points:
            if r is None:
                print(f"  {g}/{preci}: no distinct middle point -- 'bal' omitted")
                continue
            row = {'graph': g, 'preci': preci, 'algo': algo, 'pre': r['pre'],
                   'err': r['rmse'], 'time': r['time_ms'], 'std': r['std_ms']}
            eval_rows.append(row)
            cfg_rows.append({**row, 'threshold': r['threshold'], 'exe': r['exe'],
                             'matrix_dir': r['matrix_dir'], 'reorder': r['reorder'],
                             'cols_per_tile': r['cols_per_tile'],
                             'degree_threshold': r['degree_threshold'],
                             'block_density': r['block_density'],
                             'block_skip': r['block_skip'], 'tc_acc': r['tc_acc']})

    with open(args.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=EVAL_FIELDS)
        w.writeheader()
        w.writerows(eval_rows)
    cfg_path = args.out.replace('.csv', '_configs.csv')
    with open(cfg_path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=CFG_FIELDS)
        w.writeheader()
        w.writerows(cfg_rows)
    print(f"wrote {args.out} ({len(eval_rows)} rows) and {cfg_path}")


if __name__ == '__main__':
    main()
