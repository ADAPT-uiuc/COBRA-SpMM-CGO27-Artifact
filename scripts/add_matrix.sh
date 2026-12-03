#!/bin/bash
# Prepares a new matrix for the scripted runs. Runs in the cobra image with the dataset mounted
# read-write at /data, after the matrix is placed in /data/<name>/ (Adj_src.npy, Adj_dst.npy):
#   1. checks the two files (uint32, header, index range, square, sorted by row then column)
#   2. writes the dense input and fp32 reference, /data/<name>/hB.npy and hC.npy (export_dense)
#   3. writes COBRA's Louvain ordering to /data/louvain/<name>/ (reorder_native) and checks it
#   add_matrix.sh <name> [<name> ...]
set -euo pipefail
HERE=$(dirname "$0"); source "$HERE/env.sh"
[ $# -gt 0 ] || { echo "usage: add_matrix.sh <name> [<name> ...]"; exit 2; }
for d in "$@"; do
    in="$DATA_DIR/$d/"; out="$REORD_DIR/$d/"
    echo "=== $d"
    python3 - "$in" <<'EOF'
import sys, numpy as np
d = sys.argv[1]
src = np.load(d + 'Adj_src.npy', mmap_mode='r'); dst = np.load(d + 'Adj_dst.npy', mmap_mode='r')
def fail(m): sys.exit(f"{d}: {m}")
if src.dtype != np.uint32 or dst.dtype != np.uint32:
    fail(f"Adj_src.npy and Adj_dst.npy must be uint32 (got {src.dtype}, {dst.dtype})")
rows, cols = int(src[0]), int(src[1])
r, c = np.asarray(src[2:]), np.asarray(dst)
if len(r) != len(c):
    fail(f"Adj_src.npy has {len(r)} row indices after its header, Adj_dst.npy {len(c)} column indices")
if rows != cols:
    fail(f"the matrix must be square ({rows} x {cols})")
if len(r) and (r.max() >= rows or c.max() >= cols):
    fail("an index is outside the size given in the header")
key = r.astype(np.int64) * cols + c
if len(key) > 1 and not (np.diff(key) >= 0).all():
    fail("non-zeros must be sorted by row, then by column")
loops = int((r == c).sum())
print(f"{d}: {rows} rows, {len(r)} non-zeros ({loops} on the diagonal)")
EOF
    if [ -f "$in/hB.npy" ] && [ -f "$in/hC.npy" ]; then
        echo "hB.npy and hC.npy exist; keeping them"
    else
        "$BUILD_DIR/export_dense" "$in"
    fi
    mkdir -p "$out"
    "$BUILD_DIR/reorder_native" "$in" "$out" --calib "$COBRA_CALIB"
    python3 "$HERE/apply_perm.py" "$in" "$out"
    python3 "$HERE/verify_reorder.py" "$in" "$out"
done
