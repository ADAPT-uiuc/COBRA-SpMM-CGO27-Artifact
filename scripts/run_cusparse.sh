#!/bin/bash
# cuSPARSE CSR SpMM (ALG2 and ALG3, fp16 and bf16) on the original graphs, N = 256.
# Writes $OUT_DIR/cusparse_eval.csv in the shared schema (pre = 0: cuSPARSE takes the CSR as is).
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
            res=$("$BUILD_DIR/e_cusparse_${alg}_${prec}" "$DATA_DIR/$dset/" "$ITERS" | tail -1)
            echo "$label,${prec,,},$alg,0,$res" | tee -a "$out"
        done
    done
done
