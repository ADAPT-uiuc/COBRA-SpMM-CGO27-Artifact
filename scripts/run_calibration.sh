#!/bin/bash
# Calibration (Sec. 4.2.2): measures gamma (TC break-even work), the L2 column tile tau and the
# reuse cutoff rho on this GPU, and writes $OUT_DIR/cobra_calib.conf.
# delta, alpha and beta are set from full-matrix runs, as the paper describes, so they are
# passed as overrides rather than measured. Per GPU ($GPU_TAG):
#   h100nvl  delta = 1/64, alpha = 450.59, beta = 2
#   a100     delta = 1/4: the lowest TC block density at which TCs are not slower than CSR on
#            either TC graph (expected/a100/delta_density_sweep.csv: Reddit gains down to 1/8,
#            Myciel17 loses at 1/8). The synthetic sweep alone gives 1/2.
#            alpha = 443.689, beta = 8: cobra_calib --datasets on the 8 graphs
#            (expected/a100/alpha_beta_real.txt; Reddit is the only beneficiary).
#   run_calibration.sh [extra cobra_calib flags]
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$OUT_DIR"
case $GPU_TAG in
    a100) d_delta=0.25;     d_alpha=443.689; d_beta=8;;
    *)    d_delta=0.015625; d_alpha=450.59;  d_beta=2;;
esac
CALIB_DELTA=${CALIB_DELTA:-$d_delta}
CALIB_ALPHA=${CALIB_ALPHA:-$d_alpha}
CALIB_BETA=${CALIB_BETA:-$d_beta}
start=$(date +%s)
"$BUILD_DIR/cobra_calib" "$OUT_DIR/cobra_calib.conf" \
    --delta "$CALIB_DELTA" --alpha "$CALIB_ALPHA" --beta "$CALIB_BETA" "$@" \
    2>&1 | tee "$OUT_DIR/cobra_calib.log"
echo "calibration wall time: $(( $(date +%s) - start )) s" | tee -a "$OUT_DIR/cobra_calib.log"
cat "$OUT_DIR/cobra_calib.conf"
