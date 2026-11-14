#!/usr/bin/env python3
"""Sec. 6.6 and the appendix: Eq. 2 checks, CSR vs COO/ELL (appendix table), and the memory
of each optimisation on Reddit (appendix figure).

Reads, under <results>/spmm/cobra/:
    cobra_curve/cobra_curve.csv      run_spmm.sh: the configurations the tuner emits as its
                                     error threshold is raised (fp16)
    ablations/eq2/<graph>.csv        run_ablations.sh eq2
    ablations/formats_<graph>.log    run_ablations.sh formats
    ablations/memory.csv             run_ablations.sh memory
Writes <out>/sec66_numbers.md, <out>/tableA_formats.tex and <out>/breakdown-rd.pdf.

    sec66_appendix.py --results <results> --out <dir>
"""
import argparse, csv, glob, math, os, re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import FIG_GRAPHS, read_csv

U = 2.0 ** -11                          # fp16 unit roundoff in Eq. 2
TABLE_GRAPHS = [('PM', 'Pubmed'), ('CA', 'Amazon'), ('RD', 'Reddit')]


def eq2_monotonic(curve):
    md, inc, dec = [], 0, 0
    by = {}
    for r in curve:
        by.setdefault(r['graph'], []).append((float(r['threshold']), float(r['rmse'])))
    for g in FIG_GRAPHS:
        pts = sorted(by.get(g, []))
        i = sum(b[1] > a[1] for a, b in zip(pts, pts[1:]))
        d = sum(b[1] < a[1] for a, b in zip(pts, pts[1:]))
        inc += i; dec += d
        md.append(f"| {g} | {len(pts)} | {i} | {len(pts) - 1 - i - d} | {d} |")
    return md, inc, dec


def eq2_bound(d):
    md, total, worst = [], {'rows': 0, 'viol': 0}, math.inf
    for g in FIG_GRAPHS:
        rows = read_csv(os.path.join(d, f'{g}.csv'))
        if not rows:
            continue
        tmax = max(int(r['threshold']) for r in rows)
        n = v = 0; head = math.inf
        for r in rows:
            deg = int(r['degree'])
            if int(r['threshold']) != tmax or deg < 2:
                continue
            err, flo, sab = float(r['err_rms']), float(r['floor_rms']), float(r['sum_abs'])
            acc = math.sqrt(max(err * err - flo * flo, 0.0))
            n += 1
            if acc > 0 and sab > 0:
                rel = acc / sab
                v += rel > (deg - 1) * U
                head = min(head, (deg - 1) * U / rel)
        total['rows'] += n; total['viol'] += v; worst = min(worst, head)
        md.append(f"| {g} | {n:,} | {v} | {head:.2f}x |")
    return md, total, worst


def formats(d):
    out = {}
    for f in glob.glob(os.path.join(d, 'formats_*.log')):
        g = os.path.basename(f)[8:-4]
        t = {}
        for line in open(f):
            m = re.match(r'^(CSR|COO|ELL|ELLpad|ELLrm)\s+\S+\s+\S+\s+([0-9.]+)\s', line)
            if m:
                t[m.group(1)] = float(m.group(2))
        ell = [t[k] for k in ('ELL', 'ELLpad', 'ELLrm') if k in t]
        out[g] = (t.get('CSR'), t.get('COO'), min(ell) if ell else None)
    return out


def memory_fig(rows, path):
    lab = [f"({r['config']})" for r in rows]
    t = [float(r['time_ms']) for r in rows]
    m = [float(r['mem_bytes']) / 1e9 for r in rows]
    x = np.arange(len(rows)); w = 0.35
    fig, ax1 = plt.subplots(figsize=(8, 1.7))
    ax1.bar(x - w / 2, t, width=w, color='dodgerblue', label='Time(ms)', edgecolor='black')
    ax1.set_ylabel('Runtime(ms)', color='dodgerblue')
    ax1.set_xticks(x); ax1.set_xticklabels(lab)
    ax2 = ax1.twinx()
    ax2.bar(x + w / 2, m, width=w, color='green', hatch='//', label='Memory')
    ax2.set_ylabel('GPU Memory(GB)', color='green', y=0.4)
    ax1.yaxis.grid(False); ax2.yaxis.grid(False)
    fig.legend(bbox_to_anchor=(0.63, 1), bbox_transform=ax1.transAxes, fontsize=14,
               labelspacing=0.1, handletextpad=0.1, handleheight=1.1, handlelength=2)
    fig.savefig(path, format='pdf', bbox_inches='tight', pad_inches=0)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    c = os.path.join(a.results, 'spmm', 'cobra')
    abl = os.path.join(c, 'ablations')
    md = ['# Sec. 6.6 and appendix numbers', '']

    curve = read_csv(os.path.join(c, 'cobra_curve', 'cobra_curve.csv'))
    if curve:
        rows, inc, dec = eq2_monotonic(curve)
        md += ['## Eq. 2: does raising the threshold raise the selected plan\'s RMSE? (fp16)', '',
               '| Graph | Tuner points | RMSE up | RMSE unchanged | RMSE down |',
               '|---|---|---|---|---|']
        steps = sum(int(r.split('|')[2]) - 1 for r in rows)
        md += rows + ['', f"- {steps} threshold increases: RMSE rose in {inc}, was unchanged in "
                      f"{steps - inc - dec} (the plans compute identically, e.g. degree thresholds "
                      f"below every row's degree) and fell in {dec}", '']

    if os.path.isdir(os.path.join(abl, 'eq2')):
        rows, tot, worst = eq2_bound(os.path.join(abl, 'eq2'))
        md += ['## Eq. 2 bound, per row (every row accumulated in fp16)', '',
               '| Graph | Rows | Bound violations | Smallest headroom |', '|---|---|---|---|']
        md += rows + ['', f"- {tot['viol']} violations in {tot['rows']:,} rows; smallest "
                      f"headroom {worst:.2f}x", '']

    fm = formats(abl)
    if fm:
        md += ['## CSR vs COO/ELL (ms; speedup of each format relative to CSR)', '',
               '| Graph | CSR | COO | best ELL |', '|---|---|---|---|']
        sp = []
        for g in FIG_GRAPHS:
            if g not in fm:
                continue
            csr, coo, ell = fm[g]
            cells = []
            for v in (coo, ell):
                if v and csr:
                    sp.append(csr / v); cells.append(f"{v:.3f} ({csr / v:.2f}x)")
                else:
                    cells.append('not run (ELL padding over 40 GB)' if v is None else '-')
            md.append(f"| {g} | {csr:.3f} | {cells[0]} | {cells[1]} |")
        if sp:
            md += ['', f"- Other formats run at {min(sp):.3f}x-{max(sp):.2f}x CSR's speed", '']
        tex = ['% Appendix table (table:eval-compressed-formats), generated by sec66_appendix.py',
               '% columns: ' + ' & '.join(l for l, _ in TABLE_GRAPHS)]
        for i, name in enumerate(('CSR', 'COO', 'ELL')):
            cells = []
            for _, g in TABLE_GRAPHS:
                csr, coo, ell = fm.get(g, (None, None, None))
                v = (csr, coo, ell)[i]
                if v is None:
                    cells.append('--')
                elif i == 0:
                    cells.append(f"${v:.3f}$" if v < 1 else f"${v:.2f}$")
                else:
                    num = f"{v:.3f}" if v < 1 else f"{v:.2f}"
                    cells.append(f"${num}({csr / v:.2g}\\times)$")
            tex.append(f"{name} & " + ' & '.join(cells) + ' \\\\')
        with open(os.path.join(a.out, 'tableA_formats.tex'), 'w') as fh:
            fh.write('\n'.join(tex) + '\n')

    mem = read_csv(os.path.join(abl, 'memory.csv'))
    if mem:
        memory_fig(mem, os.path.join(a.out, 'breakdown-rd.pdf'))
        R = {r['config']: (float(r['time_ms']), float(r['mem_bytes']) / 1e9) for r in mem}
        md += ['## Memory of each optimisation (Reddit)', '',
               '| Config | Description | Time (ms) | Memory (GB) |', '|---|---|---|---|']
        md += [f"| {r['config']} | {r['description']} | {float(r['time_ms']):.2f} | "
               f"{float(r['mem_bytes']) / 1e9:.2f} |" for r in mem]
        if all(k in R for k in ('O0', 'O1', 'O2', 'O3', 'O4')):
            md += ['',
                   f"- fp16 inputs (O1 vs O0): {100 * (1 - R['O1'][1] / R['O0'][1]):.0f}% less "
                   f"memory, {R['O0'][0] / R['O1'][0]:.2f}x faster",
                   f"- O2 vs O1: {R['O1'][0] / R['O2'][0]:.2f}x faster, memory "
                   f"{R['O2'][1] / R['O1'][1]:.2f}x",
                   f"- TCs (O3 vs O2): memory {R['O3'][1] / R['O2'][1]:.2f}x",
                   f"- Row/column skip (O4 vs O3): {100 * (1 - R['O4'][1] / R['O3'][1]):.0f}% "
                   f"less memory, {R['O3'][0] / R['O4'][0]:.2f}x faster"]
    with open(os.path.join(a.out, 'sec66_numbers.md'), 'w') as fh:
        fh.write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
