#!/bin/bash
# End-to-end 2-layer GCN with GALA (Sec. 6.4): Table 7 and Fig. 8, plus the Products epoch
# times quoted in the text. Runs in the cobra-gala image.
#
# Model ("configuration F" + FlashSparse's dropout, so every system trains the same model):
#   hidden 256, no bias, FlashSparse's weight init, dropout 0.5 after the first ReLU,
#   accuracy from an eval-mode forward after each step, seed 42, $EPOCHS epochs (400).
# Per-layer error budgets (--budgets L1,L2):
#   LE  0           cobra_tune at error threshold 0: CSR only, no TCs, full width, fp32 accumulation
#   HP  1073741824  cobra_tune at threshold inf: the tuned plan with every budget saturated
#   HE  1073741824  in a process started with --no-tc at full width: CSR only, 16-bit
#                   accumulation over whole rows (bf16 only; the paper's high-error setting)
# The tuned plans are the tuner's (expected/h100nvl/cobra_eval_tuned_configs.csv):
#   Reddit    TCs, 64x64 blocks, block density 64, skip 64, 98,304-column tiles
#   Products  no TCs, full width (the tuner never enables TCs on Products)
# Both graphs use COBRA's Louvain ordering ($REORD_DIR), node files permuted with it.
#
# Outputs, in $OUT_DIR/gnn/cobra/: one log per run (<graph>_<prec>_<L1>-<L2>.log, per-epoch
# loss and accuracy, then "Total: <s per epoch>" and "Final accuracy: <%>") and cobra_e2e.csv.
#   run_gnn.sh [reddit] [products]      (default: both)
set -euo pipefail
HERE=$(dirname "$0")
: "${DATA_DIR:=/data}" "${REORD_DIR:=$DATA_DIR/louvain}" "${OUT_DIR:=/results}"
: "${GALA_BUILD_DIR:=/opt/cobra/gala/build}" "${EPOCHS:=400}" "${SEED:=42}"
OUT=$OUT_DIR/gnn/cobra; mkdir -p "$OUT"
F="--eval-after-step --no-bias --init fs --dropout 0.5 --seed $SEED"
TC_PLAN="--tc-block 64 --block-density 64 --block-skip 64"
LE=0; HP=1073741824
WHAT=${*:-reddit products}

run() {   # run <log name> <binary> <args...>
    local name=$1 bin=$2; shift 2
    echo "[$(date '+%F %T')] $name"
    "$GALA_BUILD_DIR/$bin" "$@" > "$OUT/$name.log" 2>&1
    grep -E '^(Total|Final accuracy):' "$OUT/$name.log" | tr '\n' ' '; echo
}
budgets() { case $1 in LE) echo $LE;; HP|HE) echo $HP;; esac; }

combos() {   # combos <graph label> <dir> <cols> <prec> <bin> <plan args> <names...>
    local g=$1 dir=$2 cols=$3 prec=$4 bin=$5 plan=$6; shift 6
    for c in "$@"; do
        local l1=${c%-*} l2=${c#*-}
        run "${g}_${prec}_${c}" "$bin" "$dir" "$EPOCHS" "$cols" $plan \
            --budgets "$(budgets "$l1"),$(budgets "$l2")" $F
    done
}

if [[ " $WHAT " == *" reddit "* ]]; then
    D=$REORD_DIR/RedditDataset/
    run Reddit_fp32 gala_tile_tir_op_sync "$D" "$EPOCHS" 98304 $F
    combos Reddit "$D" 98304 fp16 gala_cobra_gcn_fp16 "$TC_PLAN" HP-HP LE-HP HP-LE LE-LE
    combos Reddit "$D" 98304 bf16 gala_cobra_gcn "$TC_PLAN" HP-HP LE-HP HP-LE LE-LE
    combos Reddit "$D" 232965 bf16 gala_cobra_gcn "--no-tc" HE-HE LE-HE HE-LE
fi
if [[ " $WHAT " == *" products "* ]]; then
    D=$REORD_DIR/ogbn-products/
    run Products_fp32 gala_tile_tir_op_sync "$D" "$EPOCHS" 2449029 $F
    combos Products "$D" 2449029 fp16 gala_cobra_gcn_fp16 "--no-tc" HP-HP LE-HP HP-LE LE-LE
    combos Products "$D" 2449029 bf16 gala_cobra_gcn "--no-tc" HP-HP LE-HP HP-LE LE-LE
fi
python3 "$HERE/gala_logs_to_csv.py" "$OUT" > "$OUT/cobra_e2e.csv"
cat "$OUT/cobra_e2e.csv"
