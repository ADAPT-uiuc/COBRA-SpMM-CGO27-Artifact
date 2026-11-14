#!/usr/bin/env python3
"""Turn run_eval.sh output into the shared schema: graph,preci,algo,pre,err,time,std.

SSpMM prints only an average runtime, so `std` is empty; preprocessing is not part of
the comparison, so `pre` is empty too.
"""
import re, sys

LABEL = {"PubmedGraphDataset": "Pubmed", "com-Amazon": "Amazon", "ogbn-arxiv": "Arxiv",
         "mycielskian17": "Myciel17", "com-LiveJournal": "LiveJournal",
         "ogbn-products": "Products", "packing-500x100x100-b050": "Packing",
         "RedditDataset": "Reddit"}
print("graph,preci,algo,pre,err,time,std")
kern = name = ms = None
for line in open(sys.argv[1]):
    m = re.match(r"=== (\w+) (\S+) ===", line)
    if m:
        kern, name, ms = m.group(1), m.group(2), None
        continue
    m = re.search(r"Average runtime\s*=\s*([\d.eE+-]+)", line)
    if m:
        ms = float(m.group(1))
        continue
    m = re.match(r"(\S+): RMSE=([\d.eE+-]+|nan)", line)
    if m and kern and ms is not None:
        print(f"{LABEL.get(name, name)},fp16,{kern},,{m.group(2)},{ms},")
        kern = name = ms = None
