#!/bin/bash
# Full Pareto-frontier sweep over the 8 paper graphs, ordered + GPU-reordered.
#
# One `pareto_sweep` process per (graph, ordering); it covers both TC block
# sizes and both TC accumulator types internally and hoists the graph load,
# the CPU fp32 reference and the two preprocessing stages out of the inner
# loops (see pareto_sweep.cu).
#
# cols_per_tile is per-matrix: 13 log-spaced rungs from 16,384 columns (the L2
# floor -- 50MB L2 / (256 cols * 2B) ~ 98k columns) up to n, whose top rung
# means "no partitioning". Tiles below the floor were never useful. 13 rungs
# gives 99,840 configs/graph, slightly above the original eval_bash_pareto.sh
# space (92,160) while sampling the partition axis where it actually matters --
# the old ladder's 12 absolute values collapsed to 3 distinct segment counts on
# Pubmed while staying fully distinct on Packing/Products/LiveJournal.
#
# Usage: run_pareto.sh [graph ...]     (default: all 8)

set -u
source "$(dirname "$0")/env.sh"
ORD_BASE=$DATA_DIR
REORD_BASE=$REORD_DIR
OUTDIR=${OUTDIR:-$OUT_DIR/pareto}
ITERS=${ITERS:-10}

DEGTS="0,4,16,64,128,256,512,1024,2048,4000"
DENSS="1,2,4,8,16,32,64,128"
SKIPS="0,1,2,4,8,16,32,64,128,256,512,1024"

# label:dataset-dir:cols_per_tile ladder
GRAPHS=(
  "Pubmed:PubmedGraphDataset:16384,16639,16898,17160,17427,17698,17973,18253,18537,18825,19118,19415,19717"
  "Myciel17:mycielskian17:16384,19022,22086,25642,29772,34566,40132,46595,54098,62810,72925,84668,98303"
  "Arxiv:ogbn-arxiv:16384,19904,24181,29377,35689,43358,52674,63992,77741,94445,114739,139392,169343"
  "Reddit:RedditDataset:16384,20441,25501,31815,39693,49520,61781,77078,96161,119970,149674,186732,232965"
  "Amazon:com-Amazon:16384,21068,27091,34836,44796,57602,74070,95246,122476,157491,202516,260413,334863"
  "Packing:packing-500x100x100-b050:16384,24595,36922,55426,83204,124905,187504,281476,422545,634315,952218,1429447,2145852"
  "Products:ogbn-products:16384,24868,37744,57288,86952,131975,200312,304033,461462,700407,1063078,1613539,2449029"
  "LiveJournal:com-LiveJournal:16384,25904,40957,64755,102383,161874,255935,404651,639783,1011542,1599321,2528641,3997962"
)

mkdir -p "$OUTDIR"
WANT="${*:-}"

for entry in "${GRAPHS[@]}"; do
    IFS=: read -r label dset cparts <<< "$entry"
    if [ -n "$WANT" ] && [[ " $WANT " != *" $label "* ]]; then continue; fi

    for ord in ord reord; do
        if [ "$ord" = ord ]; then path="$ORD_BASE/$dset/"; else path="$REORD_BASE/$dset/"; fi
        out="$OUTDIR/${label}_${ord}.csv"
        if [ -s "$out" ]; then echo "SKIP $label/$ord (exists)"; continue; fi
        if [ ! -d "$path" ]; then echo "MISSING $path -- skipping"; continue; fi

        echo "=== $label / $ord  ($(date '+%F %T')) ==="
        /usr/bin/time -f "wall=%es maxrss=%MkB" \
            "$BUILD_DIR/pareto_sweep" "$path" "$label" "$ord" "$ITERS" "$out" \
            "$cparts" "$DEGTS" "$DENSS" "$SKIPS" \
            2>> "$OUTDIR/${label}_${ord}.log"
        tail -2 "$OUTDIR/${label}_${ord}.log"
    done
done

echo "=== done $(date '+%F %T') ==="
wc -l "$OUTDIR"/*.csv 2>/dev/null | tail -20
