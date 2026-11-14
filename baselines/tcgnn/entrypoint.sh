#!/bin/bash
# Trains TC-GNN's 2-layer GCN (hidden 256, symmetric normalisation) on each graph, then times
# the stock and ablated SpMM kernels, and writes /results/tcgnn_e2e.csv.
# Mount the npy datasets read-only at /data.
#   docker run --rm --gpus all -v <gala_npy>:/data:ro -v <out>:/results cobra-tcgnn [graph ...]
# EPOCHS     timed training epochs after 9 untimed warm-up epochs (default 400)
# EVAL_EVERY evaluate every N epochs; evaluation is outside the timed region (default EPOCHS)
set -euo pipefail
DATA=/data; OUT=/results
GRAPHS=${*:-"RedditDataset ogbn-products"}
EPOCHS=${EPOCHS:-400}
EVAL_EVERY=${EVAL_EVERY:-$EPOCHS}

# torch 1.10.2+cu111 and the sm_80+PTX extensions are JIT-compiled for the H100 on first use.
# Keep the driver's cache on the results volume so that cost is paid once, not per container.
export CUDA_CACHE_PATH=$OUT/.nv_cache
export CUDA_CACHE_MAXSIZE=8589934592
mkdir -p "$CUDA_CACHE_PATH"

for g in $GRAPHS; do
    echo "[$(date '+%F %T')] train $g (epochs=$EPOCHS)"
    python -u main_tcgnn_npy.py --data_dir "$DATA/$g/" --model gcn --hidden 256 --num_layers 2 \
        --epochs "$EPOCHS" --warmup 9 --eval_every "$EVAL_EVERY" --normalize \
        --csv "$OUT/${g}_curve.csv" > "$OUT/${g}_train.log" 2>&1
    tail -2 "$OUT/${g}_train.log"
    echo "[$(date '+%F %T')] stock vs ablated kernel $g"
    python -u bench_epoch_ablate.py --data_dir "$DATA/$g/" > "$OUT/${g}_ablate.log" 2>&1
    cat "$OUT/${g}_ablate.log"
done
python3 /opt/cobra/to_csv.py "$OUT" $GRAPHS > "$OUT/tcgnn_e2e.csv"
cat "$OUT/tcgnn_e2e.csv"
