#!/bin/bash
# Runs SparseTIR's TC SpMM on each matrix and writes /results/sparsetir.csv.
#   docker run --rm --gpus all -v <gala_npy>:/data:ro -v <out>:/results cobra-sparsetir [matrix ...]
set -uo pipefail
MATRICES=${*:-"PubmedGraphDataset RedditDataset ogbn-arxiv ogbn-products mycielskian17 com-Amazon packing-500x100x100-b050 com-LiveJournal"}
RAW=/results/sparsetir_raw.csv
echo "matrix,pre_ms,time_ms,rmse,std_ms" > $RAW
cd /opt/cobra
for m in $MATRICES; do
    line=$(python spmm_tc_correct.py --data-dir /data/$m/ --feat-size 256 --num-iters 100 \
           --mma-shape m16n16k16 2>/results/sparsetir_$m.err | tail -1)
    echo "$m,$line" | tee -a $RAW
done
python /opt/cobra/to_csv.py $RAW > /results/sparsetir.csv
cat /results/sparsetir.csv
