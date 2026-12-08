#!/usr/bin/env python3
"""Compare a run of run_spmm.sh against expected/.

1. The tuner's curve (cobra_curve{,_bf16}.csv), row by row on (graph, threshold). This is
   the reproducible part, and it decides PASS/FAIL:
     * the plan must match: executable, ordering, TCs, tile, degree threshold, block
       density, block skip and TC accumulator;
     * RMSE must match to a relative 1e-3 (the dense input and the orderings are fixed);
     * time is reported as a ratio and flagged above --time-tol (GPUs and clocks differ).
2. The three reported points (cobra_eval_tuned_configs.csv: high, bal, low), for
   information. They are picked from the curve: (i) and (iii) at thresholds 0 and inf, and
   (ii) by RMSE alone (make_cobra_eval_tuned.py), so when the curve matches, their RMSEs
   match too. Their times vary like the curve's. Where every plan of a curve has the same
   RMSE (Myciel17 bf16 on the H100), (ii) is the fastest of them, so another plan with the
   same RMSE can be picked.

The check FAILs if a curve file is missing, if an RMSE or time is not a finite number, or if
a graph in the run lacks any of its expected thresholds (a partial run). Only the graphs in the
run are checked, so a run on a subset of the graphs (as the smoke test does) can PASS.

Usage: check_tuned.py <run_dir> <expected_dir> [--time-tol 0.15]
"""
import argparse, csv, math, os, sys

PLAN = ['exe', 'reorder', 'allow_tc', 'cols_per_tile', 'degree_threshold',
        'block_density', 'block_skip', 'tc_acc']


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def load(path, key):
    return {key(r): r for r in csv.DictReader(open(path))} if os.path.exists(path) else None


ap = argparse.ArgumentParser()
ap.add_argument('run_dir'); ap.add_argument('expected_dir')
ap.add_argument('--time-tol', type=float, default=0.15)
a = ap.parse_args()

bad = 0
for name in ('cobra_curve.csv', 'cobra_curve_bf16.csv'):
    run = load(os.path.join(a.run_dir, 'cobra_curve', name), lambda r: (r['graph'], r['threshold']))
    exp = load(os.path.join(a.expected_dir, name), lambda r: (r['graph'], r['threshold']))
    if not run:
        print(f"  {name}: missing or empty in {os.path.join(a.run_dir, 'cobra_curve')}"); bad += 1; continue
    if exp is None:
        print(f"  {name}: no expected file in {a.expected_dir}"); bad += 1; continue
    rows = plan_bad = rmse_bad = slow = 0
    worst = 0.0
    graphs = {g for g, _ in run}
    missing = sorted(k for k in exp if k[0] in graphs and k not in run)
    for k in missing:
        print(f"  {name}: {k[0]} threshold {k[1]}: missing from the run")
    bad += len(missing)
    for k, r in run.items():
        e = exp.get(k)
        if e is None:
            print(f"  {name}: {k} not in expected"); bad += 1; continue
        rows += 1
        diff = [f"{c} {r[c]} vs {e[c]}" for c in PLAN if r[c] != e[c]]
        if diff:
            plan_bad += 1; print(f"  {name}: {k[0]} threshold {k[1]}: plan differs: {', '.join(diff)}")
        rmse, t = num(r['rmse']), num(r['time_ms'])
        if not (math.isfinite(rmse) and math.isfinite(t) and t > 0):
            rmse_bad += 1; print(f"  {name}: {k[0]} threshold {k[1]}: RMSE {r['rmse']}, time {r['time_ms']} ms")
            continue
        if abs(rmse - float(e['rmse'])) > 1e-3 * abs(float(e['rmse'])):
            rmse_bad += 1; print(f"  {name}: {k[0]} threshold {k[1]}: RMSE {r['rmse']} vs {e['rmse']}")
        dev = t / float(e['time_ms']) - 1
        worst = max(worst, abs(dev)); slow += abs(dev) > a.time_tol
    bad += plan_bad + rmse_bad
    print(f"{name}: {rows} tuner plans ({len(missing)} missing); plan mismatches {plan_bad}; "
          f"RMSE mismatches {rmse_bad}; "
          f"largest time deviation {100 * worst:.1f}% ({slow} beyond {100 * a.time_tol:.0f}%)")

run = load(os.path.join(a.run_dir, 'cobra_eval_tuned_configs.csv'),
           lambda r: (r['graph'], r['preci'], r['algo']))
exp = load(os.path.join(a.expected_dir, 'cobra_eval_tuned_configs.csv'),
           lambda r: (r['graph'], r['preci'], r['algo']))
if run and exp is None:
    print(f"\nno cobra_eval_tuned_configs.csv in {a.expected_dir}")
elif run:
    print(f"\nReported points (informational)\n{'graph':<12}{'prec':<6}{'point':<6}{'plan':<6}"
          f"{'rmse':>12}{'expected':>12}{'time ms':>10}{'expected':>10}{'ratio':>7}")
    for k, r in run.items():
        e = exp.get(k)
        if e is None:
            print(f"{k[0]:<12}{k[1]:<6}{k[2]:<6} not in expected"); continue
        same = all(r[c] == e[c] for c in PLAN if c in r)
        note = '' if same else '  other plan: ' + ', '.join(
            f"{c} {r[c]} vs {e[c]}" for c in PLAN if c in r and r[c] != e[c])
        print(f"{k[0]:<12}{k[1]:<6}{k[2]:<6}{'same' if same else 'other':<6}"
              f"{float(r['err']):>12.6g}{float(e['err']):>12.6g}{float(r['time']):>10.4f}"
              f"{float(e['time']):>10.4f}{float(r['time']) / float(e['time']):>7.3f}{note}")

print('\nPASS' if not bad else f'\nFAIL ({bad} problems in the tuner curve, listed above)')
sys.exit(1 if bad else 0)
