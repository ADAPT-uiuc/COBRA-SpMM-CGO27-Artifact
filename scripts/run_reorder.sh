#!/bin/bash
# Louvain reordering with COBRA's approximate GPU Louvain (reorder_native), of the graphs in
# COBRA_GRAPHS (default: the paper's 8).
# Writes $OUT_DIR/louvain/<graph>/ (adjacency, perm.npy and the permuted node files), checks
# each against the original with verify_reorder.py, and compares the adjacency with the
# shipped ordering in $REORD_DIR (reorder_native is deterministic, so they should match).
#   run_reorder.sh [dataset_dir_name ...]
set -euo pipefail
HERE=$(dirname "$0"); source "$HERE/env.sh"
SETS=${*:-$(python3 -c "import sys; sys.path.insert(0, '$HERE'); import paths; print(' '.join(d for _, d in paths.GRAPHS))")}
for d in $SETS; do
    out="$OUT_DIR/louvain/$d/"; mkdir -p "$out"
    echo "=== $d ($(date '+%F %T')) ==="
    "$BUILD_DIR/reorder_native" "$DATA_DIR/$d/" "$out" --calib "$COBRA_CALIB"
    python3 "$HERE/apply_perm.py" "$DATA_DIR/$d/" "$out"
    if [ -d "$REORD_DIR/$d" ]; then
        python3 "$HERE/verify_reorder.py" "$DATA_DIR/$d/" "$out" --same-adj-as "$REORD_DIR/$d/"
    else
        python3 "$HERE/verify_reorder.py" "$DATA_DIR/$d/" "$out"
    fi
done
