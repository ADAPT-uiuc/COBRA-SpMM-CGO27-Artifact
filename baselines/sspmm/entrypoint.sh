#!/bin/bash
# Prepares SSpMM inputs (cached in /results/sspmm_data), runs both kernels, and writes
# /results/sspmm.csv in the shared schema. Mount the matrices read-only at /data.
#   docker run --rm --gpus all -v <gala_npy>:/data:ro -v <out>:/results cobra-sspmm [matrix ...]
set -euo pipefail
DATA=/data; OUT=/results; CACHE=$OUT/sspmm_data
MATRICES=${*:-"PubmedGraphDataset com-Amazon ogbn-arxiv mycielskian17 com-LiveJournal ogbn-products packing-500x100x100-b050 RedditDataset"}
cd /opt/SSpMM/SSpMM
todo=""
for m in $MATRICES; do [ -s "$CACHE/dense/${m}_hB.bin" ] || todo="$todo $m"; done
[ -z "$todo" ] || python3 /opt/cobra/prepare_inputs.py "$DATA" /opt/SSpMM "$CACHE" $todo
MATRICES="$MATRICES" bash /opt/cobra/run_eval.sh "$CACHE" "$DATA" "$ARCH" 2>&1 | tee "$OUT/sspmm_eval.log"
python3 /opt/cobra/to_csv.py "$OUT/sspmm_eval.log" > "$OUT/sspmm.csv"
cat "$OUT/sspmm.csv"
