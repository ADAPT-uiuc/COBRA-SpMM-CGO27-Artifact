#!/usr/bin/env python3
"""sparsetir_raw.csv -> shared schema graph,preci,algo,pre,err,time,std (pre in seconds)."""
import csv, sys

LABEL = {"PubmedGraphDataset": "Pubmed", "com-Amazon": "Amazon", "ogbn-arxiv": "Arxiv",
         "mycielskian17": "Myciel17", "com-LiveJournal": "LiveJournal",
         "ogbn-products": "Products", "packing-500x100x100-b050": "Packing",
         "RedditDataset": "Reddit"}
print("graph,preci,algo,pre,err,time,std")
for r in csv.DictReader(open(sys.argv[1])):
    if not r["time_ms"]:
        continue
    print(f"{LABEL.get(r['matrix'], r['matrix'])},fp16,sparsetir,{float(r['pre_ms']) / 1000},"
          f"{r['rmse']},{r['time_ms']},{r['std_ms']}")
