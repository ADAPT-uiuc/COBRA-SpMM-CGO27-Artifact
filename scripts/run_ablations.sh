#!/bin/bash
# Sec. 6.6 and the appendix: memory of each optimisation (Reddit), CSR vs COO/ELL, and the
# per-row check of Eq. 2. Runs in the cobra image, after run_spmm.sh (it reads the tuner's
# orderings from $OUT_DIR/cobra_eval_tuned_configs.csv).
#
# Outputs in $OUT_DIR/ablations/:
#   memory.csv          config,description,rmse,time_ms,mem_bytes   (Reddit, O0-O4)
#   formats_<graph>.log e_csr_formats: CSR, COO and ELL variants on the tuner's ordering
#   eq2/<graph>.csv     eq2_perrow: per-row error vs degree, every row 16-bit at the last
#                       threshold, on the original order (row degrees do not depend on it)
#   run_ablations.sh [memory] [formats] [eq2]      (default: all three)
set -euo pipefail
HERE=$(dirname "$0"); source "$HERE/env.sh"
ITERS=${ITERS:-100}
OUT=$OUT_DIR/ablations; mkdir -p "$OUT/eq2"
WHAT=${*:-memory formats eq2}
TUNED=$OUT_DIR/cobra_eval_tuned_configs.csv

graphs() { python3 -c "import sys; sys.path.insert(0, '$HERE'); import paths; [print(l, d) for l, d in paths.GRAPHS]"; }
shape() {   # rows and max row degree of a matrix directory
    python3 - "$1" <<'EOF'
import sys, numpy as np
d = sys.argv[1]
src = np.load(d + 'Adj_src.npy', mmap_mode='r'); dst = np.load(d + 'Adj_dst.npy', mmap_mode='r')
n = int(src[0])
print(n, max(int(np.bincount(np.asarray(src[2:]), minlength=n).max()),
             int(np.bincount(np.asarray(dst), minlength=n).max())))
EOF
}
tuned_dir() {   # the matrix the tuner's fp16 most-precise plan runs on, else the original
    local label=$1 dset=$2
    if [ -f "$TUNED" ]; then
        python3 - "$TUNED" "$label" "$DATA_DIR" "$REORD_DIR" <<'EOF'
import csv, sys
path, g, data, reord = sys.argv[1:]
for r in csv.DictReader(open(path)):
    if r['graph'] == g and r['preci'] == 'fp16' and r['algo'] == 'high':
        print(r['matrix_dir'].replace('/data/louvain/', reord + '/').replace('/data/', data + '/'))
        break
EOF
    else
        echo "$DATA_DIR/$dset/"
    fi
}

if [[ " $WHAT " == *" memory "* ]]; then
    # O0 fp32 inputs; O1 fp16 inputs; O2 O1 + Louvain + fp16 accumulation (vector loads are
    # always on in COBRA's CSR kernel); O3 O2 + TCs at the tuner's tile and density, no
    # row/column skip; O4 O3 + the tuner's skip (64), i.e. the tuner's TC plan.
    orig=$DATA_DIR/RedditDataset/; reord=$REORD_DIR/RedditDataset/
    read -r rows maxdeg < <(shape "$orig")
    all=$((maxdeg + 1))
    echo "config,description,rmse,time_ms,mem_bytes" > "$OUT/memory.csv"
    mem() {   # mem <config> <description> <binary> <args...>
        local c=$1 desc=$2 bin=$3; shift 3
        local res; res=$(COBRA_REPORT_MEM=1 "$BUILD_DIR/$bin" "$@" 2> "$OUT/mem_$c.err" | tail -1)
        local bytes; bytes=$(sed -n 's/^mem_bytes=//p' "$OUT/mem_$c.err")
        # csr_f32_graph prints rmse,time,std; e_cobra prints pre,rmse,time,std
        [ "$bin" = csr_f32_graph ] && res="0,$res"
        echo "$c,$desc,$(echo "$res" | cut -d, -f2,3),$bytes" | tee -a "$OUT/memory.csv"
    }
    mem O0 "fp32 inputs"            csr_f32_graph    "$orig" "$ITERS"
    mem O1 "fp16 inputs"            e_cobra_FP16     "$orig"  "$ITERS" "$rows" 1 1 "$all"
    mem O2 "O1+reorder+fp16 acc"    e_cobra_FP16     "$reord" "$ITERS" "$rows" "$all" 1 "$all"
    mem O3 "O2+TCs"                 e_cobra_FP16_B64 "$reord" "$ITERS" 98304 "$all" 64 0
    mem O4 "O3+skip rows/cols"      e_cobra_FP16_B64 "$reord" "$ITERS" 98304 "$all" 64 64
fi

if [[ " $WHAT " == *" formats "* ]]; then
    graphs | while read -r label dset; do
        d=$(tuned_dir "$label" "$dset")
        echo "[$(date '+%F %T')] formats $label ($d)"
        "$BUILD_DIR/e_csr_formats" "$d" "$ITERS" 256 > "$OUT/formats_$label.log" 2>&1
    done
fi

if [[ " $WHAT " == *" eq2 "* ]]; then
    graphs | while read -r label dset; do
        d=$DATA_DIR/$dset/
        read -r rows _ < <(shape "$d")
        stride=$(( rows / 30000 > 1 ? rows / 30000 : 1 ))   # about 30,000 sampled rows
        echo "[$(date '+%F %T')] eq2 $label (row stride $stride)"
        "$BUILD_DIR/eq2_perrow" "$d" "$OUT/eq2/$label.csv" "$stride" > "$OUT/eq2/$label.log" 2>&1
    done
fi
