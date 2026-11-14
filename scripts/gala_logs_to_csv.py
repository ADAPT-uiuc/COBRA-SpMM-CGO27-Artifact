#!/usr/bin/env python3
"""Summarise run_gnn.sh's GALA logs in the shared end-to-end schema
graph,system,preci,variant,epoch_ms,spmm_ms,test_acc.

epoch_ms is the binary's "Total:" line (mean forward + training step per epoch, in seconds,
over epochs 5 onward; the eval forward is excluded) times 1000. test_acc is the final epoch's
test accuracy ("Final accuracy:"), the protocol used for every system in Table 7.

    gala_logs_to_csv.py <dir with <graph>_<prec>_<variant>.log>
"""
import glob, os, re, sys

DSET = {'Reddit': 'RedditDataset', 'Products': 'ogbn-products'}

print('graph,system,preci,variant,epoch_ms,spmm_ms,test_acc')
for path in sorted(glob.glob(os.path.join(sys.argv[1], '*.log'))):
    g, prec, *variant = os.path.basename(path)[:-4].split('_')
    text = open(path).read()
    total = re.search(r'^Total: ([0-9.eE+-]+)', text, re.M)
    acc = re.search(r'^Final accuracy: ([0-9.]+)', text, re.M)
    if not total or not acc:
        print(f"warning: {path} is incomplete", file=sys.stderr)
        continue
    system = 'GALA' if prec == 'fp32' else 'COBRA'
    print(f"{DSET.get(g, g)},{system},{prec},{'_'.join(variant) or 'baseline'},"
          f"{float(total.group(1)) * 1000:.3f},,{float(acc.group(1)):.4f}")
