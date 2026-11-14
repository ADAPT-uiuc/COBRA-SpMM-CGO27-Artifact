#!/bin/bash
# Table 8: per-layer sensitivity at fixed weights (Sec. 6.4). Runs in the cobra-gala image.
#
# Trains the 2-layer GCN for $EPOCHS epochs entirely in fp32 (Reddit, Louvain ordering, the
# same model as run_gnn.sh), freezes it, then replaces ONE layer's SpMM at a time with the
# bf16 COBRA SpMM and reports the logit RMSE against the fp32 forward (--mode layersens).
# Everything else, including the other layer's SpMM, stays fp32.
#   LE  budgets 0,0          full-width CSR, fp32 accumulation, no TCs (tuner threshold 0)
#   HP  budgets 2^30,2^30    the tuned plan: TCs + 98,304-column tiles (threshold inf)
#   HE  budgets 2^30,2^30    in a --no-tc, full-width process: CSR only, 16-bit accumulation
# HP and HE need two processes because the tuned plan is fixed for a process. Both train the
# same fp32 weights (same seed, warmup at the full-width plan), so the LE rows of the two
# CSVs must be identical; table8_sensitivity.py checks that.
#
# Outputs: $OUT_DIR/gnn/sensitivity/layersens_{hp,he}.{csv,log}
#   columns: mode,prec,layers16,budgets,plans,rmse_vs_fp32,max_abs,kl,top1_agree_pct,
#            test_acc_pct,nonfinite   (layers16: 1, 2 or 12 = both)
set -euo pipefail
: "${DATA_DIR:=/data}" "${REORD_DIR:=$DATA_DIR/louvain}" "${OUT_DIR:=/results}"
: "${GALA_BUILD_DIR:=/opt/cobra/gala/build}" "${EPOCHS:=400}" "${SEED:=42}"
OUT=$OUT_DIR/gnn/sensitivity; mkdir -p "$OUT"; rm -f "$OUT"/layersens_*.csv
D=$REORD_DIR/RedditDataset/
HP=1073741824
F="--eval-after-step --no-bias --init fs --dropout 0.5 --seed $SEED"
for p in "hp 98304 --tc-block 64 --block-density 64 --block-skip 64" "he 232965 --no-tc"; do
    set -- $p; name=$1 cols=$2; shift 2
    echo "[$(date '+%F %T')] layersens $name"
    "$GALA_BUILD_DIR/gala_cobra_gcn" "$D" 1 "$cols" "$@" --mode layersens \
        --warmup-epochs "$EPOCHS" --sweep "0,0;$HP,$HP" $F \
        --csv "$OUT/layersens_$name.csv" > "$OUT/layersens_$name.log" 2>&1
    cat "$OUT/layersens_$name.csv"
done
