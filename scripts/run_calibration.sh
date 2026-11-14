#!/bin/bash
# Calibration (Sec. 4.2.2): measures gamma (TC break-even work), the L2 column tile tau and the
# reuse cutoff rho on this GPU, and writes $OUT_DIR/cobra_calib.conf.
# delta, alpha and beta are set from full-matrix runs (H100: delta = 1/64, alpha = 450.59), as
# the paper describes, so they are passed as overrides rather than measured.
#   run_calibration.sh [extra cobra_calib flags]
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$OUT_DIR"
CALIB_DELTA=${CALIB_DELTA:-0.015625}
CALIB_ALPHA=${CALIB_ALPHA:-450.59}
CALIB_BETA=${CALIB_BETA:-2}
start=$(date +%s)
"$BUILD_DIR/cobra_calib" "$OUT_DIR/cobra_calib.conf" \
    --delta "$CALIB_DELTA" --alpha "$CALIB_ALPHA" --beta "$CALIB_BETA" "$@" \
    2>&1 | tee "$OUT_DIR/cobra_calib.log"
echo "calibration wall time: $(( $(date +%s) - start )) s" | tee -a "$OUT_DIR/cobra_calib.log"
cat "$OUT_DIR/cobra_calib.conf"
