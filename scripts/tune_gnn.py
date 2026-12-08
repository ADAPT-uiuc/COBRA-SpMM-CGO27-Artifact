#!/usr/bin/env python3
"""Tunes the GCN's high-performance (HP) plan on this GPU (run_all.sh --tune-gnn).

run_gnn.sh runs HP with the plan COBRA's tuner picked on our H100 NVL (Reddit: TCs, 64x64
blocks, block density 64, skip 64, 98,304-column tiles; Products: CSR only, full width). On
another GPU the tuner can pick another plan. This runs cobra_tune at error threshold inf (the
HP point, (iii) in Table 6) for Reddit and Products in fp16 and bf16, with this image's
calibration (configs/$GPU_TAG/), and writes the plans for run_gnn.sh (GNN_PLANS=<csv>):

    <OUT_DIR>/gnn_plans.csv: graph,preci,order,args,exe,cols_per_tile,block_density,
                             block_skip,allow_tc,tc_acc
      order  louvain or original: which copy of the graph the GCN reads
      args   the GCN binary's plan arguments: <cols_per_tile> and either
             --tc-block 64|128 --block-density D --block-skip S, or --no-tc

The degree threshold is not taken from the plan: HP's budget saturates it, as at threshold inf.
The TC accumulator follows the tuner's rule inside the GCN binary (--tc-acc auto).
Runs in the cobra image; needs the GPU.
"""
import csv, os, sys

import paths
from sweep_cobra_curve import log, run_tuner

GCN_GRAPHS = [('Reddit', 'RedditDataset'), ('Products', 'ogbn-products')]
FIELDS = ['graph', 'preci', 'order', 'args', 'exe', 'cols_per_tile', 'block_density',
          'block_skip', 'allow_tc', 'tc_acc']


def gcn_args(cfg):
    if cfg['allow_tc'] in ('yes', 'true', '1'):
        block = 64 if cfg['exe'].endswith('_B64') else 128
        return (f"{cfg['cols_per_tile']} --tc-block {block} --block-density "
                f"{cfg['block_density']} --block-skip {cfg['block_skip']}")
    return f"{cfg['cols_per_tile']} --no-tc"


def main():
    out = os.path.join(paths.OUT_DIR, 'gnn_plans.csv')
    rows = []
    for label, d in GCN_GRAPHS:
        for prec in ('fp16', 'bf16'):
            log(f"{label} {prec}: cobra_tune at threshold inf")
            cfg = run_tuner(paths.orig_dir(d), paths.reord_dir(d), 'inf', prec)
            if cfg is None:
                sys.exit(f"cobra_tune failed for {label} {prec}")
            order = 'original' if cfg['reorder'] in ('none', 'no', 'original') else 'louvain'
            row = {'graph': label, 'preci': prec, 'order': order, 'args': gcn_args(cfg),
                   **{k: cfg[k] for k in FIELDS[4:]}}
            log(f"  {order}, {row['args']}  ({cfg['exe']}, tc_acc {cfg['tc_acc']})")
            rows.append(row)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader(); w.writerows(rows)
    log(f"wrote {out}")


if __name__ == '__main__':
    main()
