#!/usr/bin/env python3
"""Turn the harness log into the shared schema: graph,preci,algo,pre,err,time,std.
Each "RMSE: x" line precedes the "<N>-<dataset>tcu_<kernel>-<ms>" line it belongs to."""
import re, sys

LABEL = {"PubmedGraphDataset": "Pubmed", "com-Amazon": "Amazon", "ogbn-arxiv": "Arxiv",
         "mycielskian17": "Myciel17", "com-LiveJournal": "LiveJournal",
         "ogbn-products": "Products", "packing-500x100x100-b050": "Packing",
         "RedditDataset": "Reddit"}
print("graph,preci,algo,pre,err,time,std")
rmse = None
for line in open(sys.argv[1]):
    m = re.match(r"RMSE:\s*(\S+)", line)
    if m:
        rmse = m.group(1)
        continue
    m = re.match(r"\d+-(\S+?)tcu_(\w+)-([\d.eE+-]+)\s*$", line)
    if m and rmse is not None:
        print(f"{LABEL.get(m.group(1), m.group(1))},fp16,fs_{m.group(2)},,{rmse},{m.group(3)},")
        rmse = None
