#!/bin/bash
# COBRA kernel evaluation (Table 6, Fig. 7): sweeps the tuner's error threshold over each
# graph's range, runs every plan it emits (sweep_cobra_curve.py), then picks the most precise
# (high), balanced (bal) and fastest (low) points (make_cobra_eval_tuned.py).
# Outputs: $OUT_DIR/cobra_curve/cobra_curve{,_bf16}.csv, $OUT_DIR/cobra_eval_tuned{,_configs}.csv
#   run_spmm.sh [graph ...]       (labels, default: COBRA_GRAPHS or the paper's 8)
set -euo pipefail
HERE=$(dirname "$0"); source "$HERE/env.sh"
python3 "$HERE/sweep_cobra_curve.py" --prec fp16 "$@"
python3 "$HERE/sweep_cobra_curve.py" --prec bf16 "$@"
python3 "$HERE/make_cobra_eval_tuned.py"
