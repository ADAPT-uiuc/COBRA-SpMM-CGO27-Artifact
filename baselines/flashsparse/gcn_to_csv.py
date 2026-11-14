#!/usr/bin/env python3
"""Summarise a gcn_model_file.py run in the end-to-end schema shared with TC-GNN.

epoch_ms is the steady-state training epoch (forward + backward + optimizer, epoch 1
excluded; evaluation is timed separately and not included). test_acc is the test accuracy
after the last epoch. FlashSparse's SpMM time is not separated, so spmm_ms is empty.
"""
import csv
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
rows = list(csv.DictReader(open(out)))
timing = json.load(open(out.with_name(out.stem + "_timing.json")))
print("graph,system,preci,variant,epoch_ms,spmm_ms,test_acc")
print("RedditDataset,FlashSparse,fp16,seed{},{:.3f},,{:.2f}".format(
    rows[-1]["seed"], timing["training"]["avg_epoch_train_s_steady"] * 1e3,
    float(rows[-1]["test_accuracy"]) * 100))
