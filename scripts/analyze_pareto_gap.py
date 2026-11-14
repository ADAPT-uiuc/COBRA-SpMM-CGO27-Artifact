#!/usr/bin/env python3
"""Near-Pareto-optimality of the tuner's selections.

For every fp16 point in the tuner's configs (cobra_eval_tuned_configs.csv), reports
    gap = COBRA_time / (fastest sweep config with rmse <= COBRA_rmse)
over all configs of the full sweep (both orderings pooled). COBRA's error and time come
from the tuner's own run, so the configs do not need to be sweep rungs. A gap below 1
means the tuner's point is faster than every sweep config at least as accurate, which
can happen because the sweep's ladders are coarser than the tuner's values.

Usage: analyze_pareto_gap.py [--configs CSV] [--sweep DIR]
"""
import argparse, collections, csv, glob, math, os

import paths


def load_sweep(d, graph):
    pts = []
    for f in sorted(glob.glob(os.path.join(d, graph + "_*.csv"))):
        for r in csv.DictReader(open(f)):
            e, t = float(r["rmse"]), float(r["time_ms"])
            if e >= 0:
                pts.append((e, t))
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=os.path.join(paths.OUT_DIR, "cobra_eval_tuned_configs.csv"))
    ap.add_argument("--sweep", default=os.path.join(paths.OUT_DIR, "pareto"))
    a = ap.parse_args()

    print(f"{'graph':<12}{'point':>6}{'configs':>9}{'COBRA ms':>10}{'rmse':>11}{'best ms':>9}{'gap':>8}")
    print("-" * 65)
    gaps = collections.defaultdict(list)
    cache = {}
    for r in csv.DictReader(open(a.configs)):
        if r["preci"] != "fp16":
            continue
        g = r["graph"]
        pts = cache.setdefault(g, load_sweep(a.sweep, g))
        if not pts:
            print(f"{g:<12}{r['algo']:>6}   <no sweep files>")
            continue
        e, t = float(r["err"]), float(r["time"])
        cand = [pt for pe, pt in pts if pe <= e]
        if not cand:
            print(f"{g:<12}{r['algo']:>6}{len(pts):>9}{t:>10.4f}{e:>11.5g}   <more accurate than every sweep config>")
            continue
        best = min(cand)
        gaps[r["algo"]].append(t / best)
        print(f"{g:<12}{r['algo']:>6}{len(pts):>9}{t:>10.4f}{e:>11.5g}{best:>9.4f}{t / best:>7.3f}x")
    print("-" * 65)
    all_gaps = [x for v in gaps.values() for x in v]
    for name, v in list(gaps.items()) + ([("all", all_gaps)] if all_gaps else []):
        geo = math.exp(sum(math.log(x) for x in v) / len(v))
        print(f"{name:>5}: n={len(v)}  geo-mean gap {geo:.3f}x ({100 * (geo - 1):+.1f}%)  worst {max(v):.3f}x")


if __name__ == "__main__":
    main()
