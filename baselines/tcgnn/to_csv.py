#!/usr/bin/env python3
"""Collect TC-GNN end-to-end results from <out>/<graph>_{train,ablate}.log into one CSV.

Rows per graph:
  stock    epoch_ms = mean timed training epoch (main_tcgnn_npy.py "Train (ms)"),
           test_acc = test accuracy after the last epoch
  ablated  epoch_ms = mean training epoch with the ablated SpMM kernel swapped in,
           spmm_ms  = the four SpMM calls of one epoch alone (2 layers x fwd/bwd)
           (bench_epoch_ablate.py; no accuracy, the ablated kernel's output is wrong)
The stock row's spmm_ms comes from the same bench_epoch_ablate.py run.
"""
import os
import re
import sys

out, graphs = sys.argv[1], sys.argv[2:]
print("graph,system,preci,variant,epoch_ms,spmm_ms,test_acc")
for g in graphs:
    train = open(os.path.join(out, g + "_train.log")).read()
    epoch_ms = float(re.search(r"^Train \(ms\):\s*([\d.]+)", train, re.M).group(1))
    accs = re.findall(r"acc train/val/test [\d.]+ / [\d.]+ / ([\d.]+)", train)
    test_acc = float(accs[-1]) * 100 if accs else float("nan")

    abl = open(os.path.join(out, g + "_ablate.log")).read()
    spmm = re.search(r"SpMM total\s+stock\s+([\d.]+)\s+ablated\s+([\d.]+)", abl)
    ep = re.search(r"EPOCH\s+stock\s+([\d.]+)\s+ablated\s+([\d.]+)", abl)
    print("{},TC-GNN,fp32,stock,{:.3f},{},{:.2f}".format(g, epoch_ms, spmm.group(1), test_acc))
    print("{},TC-GNN,fp32,ablated,{},{},".format(g, ep.group(2), spmm.group(2)))
