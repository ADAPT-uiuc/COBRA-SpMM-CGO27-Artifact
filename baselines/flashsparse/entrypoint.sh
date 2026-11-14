#!/bin/bash
# FlashSparse baseline. Mount the npy matrices read-only at /data and an output dir at /results.
#
# SpMM (default): prepares inputs (cached in /results/flashsparse_data), runs the four SpMM
# kernels, and writes /results/flashsparse.csv in the shared schema.
#   docker run --rm --gpus all -v <gala_npy>:/data:ro -v <out>:/results cobra-flashsparse [matrix ...]
#
# GCN (Section 6.4): FlashSparse's own fp16 2-layer GCN on Reddit (hidden 256, part_size 1e6),
# per-epoch CSV plus /results/flashsparse_e2e.csv. EPOCHS (default 400) and SEED (default 42).
#   docker run --rm --gpus all -v <gala_npy>:/data:ro -v <out>:/results cobra-flashsparse gcn
set -euo pipefail
export DATA_DIR=/data RESULTS=/results FS_DATASET=/results/flashsparse_data

if [ "${1:-}" = "gcn" ]; then
    EPOCHS=${EPOCHS:-400}; SEED=${SEED:-42}
    out=$RESULTS/reddit_fp16_s${SEED}.csv
    python /opt/cobra/gnn/gcn_model_file.py --data-dir "$DATA_DIR/RedditDataset" \
        --epochs "$EPOCHS" --seed "$SEED" --precision fp16 --output "$out" \
        2>&1 | tee "$RESULTS/flashsparse_gcn_s${SEED}.log"
    python /opt/cobra/gcn_to_csv.py "$out" > "$RESULTS/flashsparse_e2e.csv"
    cat "$RESULTS/flashsparse_e2e.csv"
    exit 0
fi

export MATRICES=${*:-"PubmedGraphDataset packing-500x100x100-b050 com-LiveJournal com-Amazon RedditDataset mycielskian17 ogbn-arxiv ogbn-products"}
python /opt/cobra/prepare_npz.py "$DATA_DIR" "$FS_DATASET" $MATRICES
cd /opt/cobra/spmm
python spmm_fp16_test_args.py 256 2>&1 | tee "$RESULTS/flashsparse_spmm.log"
python /opt/cobra/to_csv.py "$RESULTS/flashsparse_spmm.log" > "$RESULTS/flashsparse.csv"
cat "$RESULTS/flashsparse.csv"
