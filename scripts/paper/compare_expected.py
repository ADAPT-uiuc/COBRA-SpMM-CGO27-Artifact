#!/usr/bin/env python3
"""The SpMM rows of a run (Fig. 7, Table 6) next to the rows from our testbed in expected/<gpu>/.

expected/h100nvl/ holds the rows behind the paper's H100 NVL results and expected/a100/ those
of the A100 80GB PCIe: COBRA's three points (cobra_eval_tuned.csv) and every baseline
(cusparse_eval.csv, sspmm.csv, flashsparse.csv, sparsetir.csv), for all 8 graphs. A run on
a subset of the graphs (run_all.sh --subset) is compared on the graphs it has.

Runtimes depend on the GPU model, driver, clocks and host. On another GPU model they will
differ, and the speedups (ratios of times from the same run) are what can be compared.
COBRA's plans and RMSE are deterministic and checked exactly by check_tuned.py.

    compare_expected.py --results <results> --expected <expected/gpu> --gpu H100|A100 --out <dir>
Writes <out>/expected_rows.md.
"""
import argparse, os

from common import EXPECTED, FIG_GRAPHS, TARGETS, load_spmm

TESTBED = {'H100': 'H100 NVL (94 GB)', 'A100': 'A100 80GB PCIe'}


def f(x, spec='#.4g'):
    return format(x, spec) if x is not None else '-'


def ratio(a, b):
    return f"{a / b:.2f}" if a is not None and b else '-'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--expected', required=True)
    ap.add_argument('--gpu', choices=['H100', 'A100'], required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    run = load_spmm(a.results, a.gpu)
    exp = load_spmm(a.expected, a.gpu, EXPECTED)

    keys = sorted(run['cobra'], key=lambda k: (FIG_GRAPHS.index(k[0]) if k[0] in FIG_GRAPHS
                                               else len(FIG_GRAPHS), k[0], k[1] != 'fp16'))
    names = list(exp['baselines']) + [n for n in run['baselines'] if n not in exp['baselines']]
    graphs = list(dict.fromkeys(g for g, _ in keys))

    md = [f"# SpMM rows of this run and of our {TESTBED[a.gpu]} testbed", '',
          f"Graphs: {', '.join(graphs)}. Ours: `expected/{os.path.basename(os.path.normpath(a.expected))}/`, "
          f"the rows behind the paper's "
          f"Fig. 7 and Table 6.", '',
          "Runtimes depend on the GPU model, driver, clocks and host, so on a different GPU "
          "they will differ from ours; compare the speedups (second table), which are ratios "
          "of times from the same run. COBRA's plans and RMSE are checked exactly by "
          "`check_tuned.py`. Points the paper omits (A100 cuSPARSE ALG2 bf16 on Reddit and "
          "Myciel17) are left out here too.", '',
          '## Rows', '',
          '| Graph | Prec | System | Time ms | Ours | Ratio | RMSE | Ours | Ratio |',
          '|---|---|---|---|---|---|---|---|---|']
    for g, p in keys:
        rows = [(f"COBRA ({t})", run['cobra'][(g, p)].get(al),
                 exp['cobra'].get((g, p), {}).get(al)) for t, al in TARGETS]
        rows += [(n, run['baselines'].get(n, {}).get((g, p)),
                  exp['baselines'].get(n, {}).get((g, p))) for n in names]
        for name, r, e in rows:
            if r is None and e is None:
                continue
            rt, rr = r if r else (None, None)
            et, er = e if e else (None, None)
            md.append(f"| {g} | {p} | {name} | {f(rt)} | {f(et)} | {ratio(rt, et)} "
                      f"| {f(rr)} | {f(er)} | {ratio(rr, er)} |")

    md += ['', "## COBRA's speedup over each baseline (Table 6's ratios), this run / ours", '',
           '| Graph | Prec | Baseline | ' + ' | '.join(f'({t})' for t, _ in TARGETS) + ' |',
           '|---|---|---|' + '---|' * len(TARGETS)]
    for g, p in keys:
        for n in names:
            b, be = run['baselines'].get(n, {}).get((g, p)), exp['baselines'].get(n, {}).get((g, p))
            if b is None and be is None:
                continue
            cells = []
            for _, al in TARGETS:
                c, ce = run['cobra'][(g, p)].get(al), exp['cobra'].get((g, p), {}).get(al)
                s = f"{b[0] / c[0]:.2f}x" if b and c else '-'
                se = f"{be[0] / ce[0]:.2f}x" if be and ce else '-'
                cells.append(f"{s} / {se}")
            md.append(f"| {g} | {p} | {n} | " + ' | '.join(cells) + ' |')

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'expected_rows.md'), 'w') as fh:
        fh.write('\n'.join(md) + '\n')
    print(f"wrote {a.out}/expected_rows.md ({len(keys)} graph/precision pairs)")


if __name__ == '__main__':
    main()
