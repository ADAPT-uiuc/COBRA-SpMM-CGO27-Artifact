#!/bin/bash
# Preprocessing cost (Sec. 6.3, "Overheads"). Runs in the cobra image, after run_spmm.sh.
#
# For each graph, measures what the cost is expressed in, and the reordering cost:
#   iter_ms     one SpMM iteration: our fp16 CSR kernel with fp32 accumulation on the ORIGINAL
#               (unordered) matrix at full width, i.e. the tuner's threshold-0 plan
#               (e_cobra_FP16 <dir> 100 <rows> 1 1 <max degree + 1>)
#   reorder_ms  approximate native Louvain on the GPU (reorder_native --time-only), median of
#               $REPS runs; the matrix is already on the GPU, file I/O and copies excluded
# The formatting cost comes from run_spmm.sh (the "pre" column of the tuned configs).
# paper/sec63_overheads.py combines them with the tuner's selections.
#
# Output: $OUT_DIR/preprocessing.csv  graph,rows,max_degree,iter_ms,reorder_ms
#   run_preprocessing.sh [graph ...]       (labels, default: COBRA_GRAPHS or the paper's 8)
set -euo pipefail
HERE=$(dirname "$0"); source "$HERE/env.sh"
REPS=${REPS:-3}
out="$OUT_DIR/preprocessing.csv"; mkdir -p "$OUT_DIR"
echo "graph,rows,max_degree,iter_ms,reorder_ms" > "$out"
python3 -c "import sys; sys.path.insert(0, '$HERE'); import paths; [print(l, d) for l, d in paths.GRAPHS]" |
while read -r label dset; do
    if [ $# -gt 0 ] && [[ " $* " != *" $label "* ]]; then continue; fi
    d="$DATA_DIR/$dset/"
    read -r rows maxdeg < <(python3 - "$d" <<'EOF'
import sys, numpy as np
d = sys.argv[1]
src = np.load(d + 'Adj_src.npy', mmap_mode='r'); dst = np.load(d + 'Adj_dst.npy', mmap_mode='r')
n = int(src[0])
deg = max(int(np.bincount(np.asarray(src[2:]), minlength=n).max()),
          int(np.bincount(np.asarray(dst), minlength=n).max()))
print(n, deg)
EOF
)
    # e_cobra prints pre,rmse,time_ms,std_ms
    iter_ms=$("$BUILD_DIR/e_cobra_FP16" "$d" 100 "$rows" 1 1 $((maxdeg + 1)) | tail -1 | cut -d, -f3)
    times=()
    for _ in $(seq "$REPS"); do
        times+=("$("$BUILD_DIR/reorder_native" "$d" /tmp/unused --calib "$COBRA_CALIB" --time-only |
                    sed -n 's/.*total_ms=\([0-9.]*\).*/\1/p')")
    done
    reorder_ms=$(printf '%s\n' "${times[@]}" | sort -g | sed -n "$(( (REPS + 1) / 2 ))p")
    echo "$label,$rows,$maxdeg,$iter_ms,$reorder_ms" | tee -a "$out"
done
