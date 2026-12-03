#!/bin/bash
# cuSPARSE CSR SpMM (ALG2 and ALG3, fp16 and bf16) on the original graphs, N = 256, each run
# twice back to back: on the CSR as is (algo a2, a3), and after cusparseSpMM_preprocess
# (a2_pre, a3_pre; the preprocessing is outside the timed loop, and its time goes in the pre
# column, in seconds as for the other systems). Writes $OUT_DIR/cusparse_eval.csv in the shared schema.
#   run_cusparse.sh [graph ...]       (labels, default: COBRA_GRAPHS or the paper's 8)
set -euo pipefail
HERE=$(dirname "$0"); source "$HERE/env.sh"
ITERS=${ITERS:-100}
mkdir -p "$OUT_DIR"; out="$OUT_DIR/cusparse_eval.csv"
echo "graph,preci,algo,pre,err,time,std" > "$out"
python3 -c "import sys; sys.path.insert(0, '$HERE'); import paths; [print(l, d) for l, d in paths.GRAPHS]" |
while read -r label dset; do
    if [ $# -gt 0 ] && [[ " $* " != *" $label "* ]]; then continue; fi
    for prec in FP16 BF16; do
        for alg in a2 a3; do
            exe="$BUILD_DIR/e_cusparse_${alg}_${prec}"
            res=$("$exe" "$DATA_DIR/$dset/" "$ITERS" | tail -1)
            echo "$label,${prec,,},$alg,0,$res" | tee -a "$out"
            log=$(mktemp)
            res=$("$exe" "$DATA_DIR/$dset/" "$ITERS" pre 2> "$log" | tail -1)
            pre=$(awk -F= '/^cusparse_preprocess_ms=/ {printf "%.9g", $2 / 1000}' "$log")
            cat "$log" >&2; rm -f "$log"
            echo "$label,${prec,,},${alg}_pre,${pre:-0},$res" | tee -a "$out"
        done
    done
done
