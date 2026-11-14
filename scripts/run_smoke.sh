#!/bin/bash
# Smoke test (about 2 minutes on an H100): tunes and runs COBRA on Pubmed and Arxiv in fp16 and bf16,
# runs cuSPARSE on the same graphs, and checks COBRA's plans and RMSE against expected/.
set -euo pipefail
HERE=$(dirname "$0"); source "$HERE/env.sh"
export OUT_DIR=$OUT_DIR/smoke; mkdir -p "$OUT_DIR"
EXPECTED=${EXPECTED:-$HERE/../expected/$GPU_TAG}
bash "$HERE/run_spmm.sh" Pubmed Arxiv
bash "$HERE/run_cusparse.sh" Pubmed Arxiv
python3 "$HERE/check_tuned.py" "$OUT_DIR" "$EXPECTED"
