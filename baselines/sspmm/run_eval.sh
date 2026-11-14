#!/bin/bash
# Run tspmm (vectorSparse baseline) and sspmm on every matrix, then compute RMSE vs hC.
# usage (from SSpMM/SSpMM): bash run_eval.sh <data_dir> <gala_npy_dir> <arch: hopper|ampere>
DATA=$1; GALA=$2; ARCH=$3
HERE=$(cd "$(dirname "$0")" && pwd)
matrices=${MATRICES:-"PubmedGraphDataset com-Amazon ogbn-arxiv mycielskian17 com-LiveJournal ogbn-products packing-500x100x100-b050 RedditDataset"}

# the binaries prepend a hardcoded base dir to every path in the paths file
mkdir -p ../benchmark/dlmc ../benchmark/dataset-v8 data
ln -sfn "$DATA/smtx_v8" ../benchmark/dlmc/eval        # tspmm_test (rowmerge=0)
ln -sfn "$DATA/smtx_v8" ../benchmark/dataset-v8/eval  # sspmm_test (rowmerge=1)

#        [N] [v] [kernel] [sort] [verify] [mixed=0: fp32 out] [record] [rowmerge] [arch]
for kern in tspmm sspmm; do
    [ $kern = tspmm ] && rm=0 || rm=1
    for name in $matrices; do
        echo "=== $kern $name ==="
        echo "eval/${name}.smtx" > eval_single.txt
        DENSE_INPUT=$DATA/dense/${name}_hB.bin VALUES_INPUT=$DATA/values_v8/${name}_values.bin \
            ./out/${kern}_test eval_single.txt 256 8 0 0 0 0 1 $rm $ARCH
        python "$HERE/compute_rmse.py" "$GALA" $name
    done
done
