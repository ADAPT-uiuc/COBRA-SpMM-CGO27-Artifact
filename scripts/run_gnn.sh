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
# HP's plan is the one COBRA's tuner picked on our H100 NVL at threshold inf
# (expected/h100nvl/cobra_eval_tuned_configs.csv, point (iii)):
#   Reddit    TCs, 64x64 blocks, block density 64, skip 64, 98,304-column tiles
#   Products  no TCs, full width (the tuner never enables TCs on Products)
# Both graphs use COBRA's Louvain ordering ($REORD_DIR), node files permuted with it.
# On another GPU the tuner can pick another plan: with GNN_PLANS=<csv> (written by
# tune_gnn.py; run_all.sh --tune-gnn), HP uses the plan tuned on this GPU for each graph and
# precision instead, and LE runs in the same process (budget 0 overrides the plan). The fp32
# GALA baseline and HE keep their fixed tiling.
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

# hp_plan <graph label> <prec> <dataset> <cols> <plan args...>: prints "<dir> <cols> <plan
# args>" for HP: the given plan (ours) on the Louvain ordering, or this GPU's from $GNN_PLANS.
hp_plan() {
    local g=$1 prec=$2 dset=$3; shift 3
    if [ -z "${GNN_PLANS:-}" ]; then
        echo "[$(date '+%F %T')] $g $prec HP plan (our H100 NVL): louvain, $*" >&2
        echo "$REORD_DIR/$dset/ $*"; return
    fi
    local row order args
    row=$(awk -F, -v g="$g" -v p="$prec" '$1 == g && $2 == p {print $3 "," $4}' "$GNN_PLANS")
    [ -n "$row" ] || { echo "no $g $prec plan in $GNN_PLANS" >&2; return 1; }
    order=${row%%,*}; args=${row#*,}
    echo "[$(date '+%F %T')] $g $prec HP plan (tuned on this GPU): $order, $args" >&2
    if [ "$order" = original ]; then echo "$DATA_DIR/$dset/ $args"; else echo "$REORD_DIR/$dset/ $args"; fi
}

combos() {   # combos <graph label> <prec> <bin> "<dir> <cols> <plan args>" <names...>
    local g=$1 prec=$2 bin=$3; local -a plan=($4); shift 4
    for c in "$@"; do
        local l1=${c%-*} l2=${c#*-}
        run "${g}_${prec}_${c}" "$bin" "${plan[0]}" "$EPOCHS" "${plan[@]:1}" \
            --budgets "$(budgets "$l1"),$(budgets "$l2")" $F
    done
}

if [[ " $WHAT " == *" reddit "* ]]; then
    D=$REORD_DIR/RedditDataset/
    P16=$(hp_plan Reddit fp16 RedditDataset 98304 $TC_PLAN)
    P32=$(hp_plan Reddit bf16 RedditDataset 98304 $TC_PLAN)
    run Reddit_fp32 gala_tile_tir_op_sync "$D" "$EPOCHS" 98304 $F
    combos Reddit fp16 gala_cobra_gcn_fp16 "$P16" HP-HP LE-HP HP-LE LE-LE
    combos Reddit bf16 gala_cobra_gcn "$P32" HP-HP LE-HP HP-LE LE-LE
    combos Reddit bf16 gala_cobra_gcn "$D 232965 --no-tc" HE-HE LE-HE HE-LE
fi
if [[ " $WHAT " == *" products "* ]]; then
    D=$REORD_DIR/ogbn-products/
    P16=$(hp_plan Products fp16 ogbn-products 2449029 --no-tc)
    P32=$(hp_plan Products bf16 ogbn-products 2449029 --no-tc)
    run Products_fp32 gala_tile_tir_op_sync "$D" "$EPOCHS" 2449029 $F
    combos Products fp16 gala_cobra_gcn_fp16 "$P16" HP-HP LE-HP HP-LE LE-LE
    combos Products bf16 gala_cobra_gcn "$P32" HP-HP LE-HP HP-LE LE-LE
fi
python3 "$HERE/gala_logs_to_csv.py" "$OUT" > "$OUT/cobra_e2e.csv"
cat "$OUT/cobra_e2e.csv"
