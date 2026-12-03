#!/bin/bash
# Reproduces every evaluation result of the paper (Sec. 6 and the appendix) on this GPU, then
# generates the figures, tables and quoted numbers. Runs on the host and starts one container
# per experiment, so it needs Docker with the NVIDIA Container Toolkit.
#
#   scripts/run_all.sh [options]
#     --data DIR      the dataset (original matrices in DIR/<graph>/, COBRA's Louvain orderings
#                     in DIR/louvain/<graph>/, the shipped Pareto sweep in DIR/pareto/h100nvl/)
#                     default: $DATA or ./data
#     --results DIR   where results go (default: ./results/<gpu>)
#     --a100 DIR      A100 results to merge into Fig. 7 and Table 6 (from a run on an A100)
#     --only STEPS    comma-separated subset of: build,calibration,spmm,baselines,gnn,ablations,paper
#                     (default: all but calibration on an H100; build,spmm,baselines on an A100)
#     --pareto        also rerun the exhaustive Pareto sweep (days; the H100 sweep ships)
#     --graphs LIST   run the SpMM steps on these graphs instead of the paper's 8 (space-separated;
#                     each a paper label such as Reddit, or the directory name of a matrix in DIR).
#                     Prepare a new matrix with scripts/add_matrix.sh first (README Sec. 7).
#                     Default steps then: build,spmm,baselines.
#
# The GPU is detected with nvidia-smi. An H100 builds COBRA for sm_90a with
# configs/h100nvl/, an A100 for sm_80 with configs/a100/. The A100 runs only the SpMM part of
# the paper (Fig. 7 (17)-(32) and the A100 rows of Table 6); everything else is H100-only.
# `calibration` reruns the calibration into <results>/calib/ (the shipped configs/<gpu>/ file
# is what the other steps use).
#
# Each step writes a marker when it completes, so rerunning resumes where it stopped.
# Delete <results>/.done/<step> to redo a step.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA=${DATA:-$ROOT/data}; RESULTS=""; A100=""; ONLY=""; ONLY_SET=""
PARETO=0; GRAPHS=""
while [ $# -gt 0 ]; do
    case $1 in
        --data) DATA=$2; shift 2;;
        --results) RESULTS=$2; shift 2;;
        --a100) A100=$2; shift 2;;
        --only) ONLY=$2; ONLY_SET=$2; shift 2;;
        --pareto) PARETO=1; shift;;
        --graphs) GRAPHS=$2; shift 2;;
        *) echo "unknown option $1"; exit 2;;
    esac
done
DATA=$(cd "$DATA" && pwd)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case $GPU in
    *H100*) TAG=h100nvl; COBRA_ARCH=90a; SSPMM_ARCH=hopper
            ONLY=${ONLY:-build,spmm,baselines,gnn,ablations,paper};;
    *A100*) TAG=a100; COBRA_ARCH=80; SSPMM_ARCH=ampere
            ONLY=${ONLY:-build,spmm,baselines};;
    *) echo "unsupported GPU: $GPU (the artifact targets the H100 and the A100)"; exit 1;;
esac
if [ "$TAG" = a100 ] && [[ ",$ONLY," == *,gnn,* || ",$ONLY," == *,ablations,* || "$PARETO" = 1 ]]; then
    echo "gnn, ablations and the Pareto sweep are H100-only in the paper; not run on the A100"; exit 2
fi
if [ -n "$GRAPHS" ]; then
    ONLY=${ONLY_SET:-build,spmm,baselines}
    if [[ ",$ONLY," == *,gnn,* || ",$ONLY," == *,ablations,* || "$PARETO" = 1 ]]; then
        echo "--graphs applies to the SpMM steps; gnn, ablations and the Pareto sweep use the paper's graphs"; exit 2
    fi
fi
# DSETS: the dataset directory of each graph (paper labels map to the shipped directories).
declare -A PAPER_DIR=([Pubmed]=PubmedGraphDataset [Myciel17]=mycielskian17 [Arxiv]=ogbn-arxiv
    [Reddit]=RedditDataset [Amazon]=com-Amazon [Packing]=packing-500x100x100-b050
    [Products]=ogbn-products [LiveJournal]=com-LiveJournal)
DSETS=()
for g in ${GRAPHS:-Pubmed Myciel17 Arxiv Reddit Amazon Packing Products LiveJournal}; do
    if [ -n "${PAPER_DIR[$g]:-}" ]; then DSETS+=("${PAPER_DIR[$g]}")
    else DSETS+=("$g"); fi
done
R=${RESULTS:-$ROOT/results/$TAG}
mkdir -p "$R/.done" "$R/spmm/cobra" "$R/spmm/sspmm" "$R/spmm/flashsparse" "$R/spmm/sparsetir" \
         "$R/gnn/flashsparse" "$R/gnn/tcgnn"
R=$(cd "$R" && pwd)
echo "GPU: $GPU    data: $DATA    results: $R"
{   # testbed record for Sec. 6.2 (GPU, driver, CPU, RAM, Docker)
    echo "date: $(date '+%F %T %Z')"; echo "host kernel: $(uname -r)"
    nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm,clocks.max.mem --format=csv
    echo; lscpu | grep -E '^(Model name|Socket|Core|Thread|CPU\(s\))'
    echo; free -g | head -2; echo; docker version --format 'docker {{.Server.Version}}'
    echo; nvidia-smi -q
} > "$R/env.txt" 2>&1 || true

want() { [[ ",$ONLY," == *",$1,"* ]]; }
step() {   # step <name> <command...>
    local name=$1; shift
    if [ -f "$R/.done/$name" ]; then echo "--- $name (done)"; return; fi
    echo "=== $name  ($(date '+%F %T'))"
    local t0=$SECONDS
    "$@" 2>&1 | tee "$R/.done/$name.log" | grep -E '^\[|PASS|FAIL|error|Error' || true
    if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "$name failed; see $R/.done/$name.log"; exit 1; fi
    echo "$((SECONDS - t0)) s" > "$R/.done/$name"
    echo "    $name: $((SECONDS - t0)) s"
}
# HOME=/tmp: with --user, HOME is / and tools that write under it (DGL's ~/.dgl) fail.
DOCKER=(docker run --rm --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$DATA:/data:ro")
BASE_ARGS=""   # the baseline images take the dataset directories (default: the paper's 8)
if [ -n "$GRAPHS" ]; then DOCKER+=(-e "COBRA_GRAPHS=$GRAPHS"); BASE_ARGS="${DSETS[*]}"; fi
# need_rows <csv> <n>: fail a step whose result CSV has fewer than n data rows (the baseline
# images exit 0 even when every graph fails).
need_rows() {
    local n; n=$(($(wc -l < "$1" 2>/dev/null || echo 1) - 1))
    if [ "$n" -lt "$2" ]; then echo "error: $1 has $n of $2 rows"; return 1; fi
}
cobra()   { "${DOCKER[@]}" -v "$R/spmm/cobra:/results" cobra "$@"; }
calib()   { "${DOCKER[@]}" -v "$R/calib:/results" cobra "$@"; }
gala()    { "${DOCKER[@]}" -v "$R:/results" cobra-gala "$@"; }

if want build; then
    h100_only=""
    [ "$TAG" = h100nvl ] && h100_only="&&
        docker build -f '$ROOT/docker/cobra-gala.Dockerfile' -t cobra-gala '$ROOT' &&
        docker build -t cobra-tcgnn '$ROOT/baselines/tcgnn'"
    step build bash -c "
        docker build -f '$ROOT/docker/cobra.Dockerfile' -t cobra \
            --build-arg COBRA_ARCH=$COBRA_ARCH --build-arg GPU_TAG=$TAG '$ROOT' &&
        docker build --build-arg ARCH=$SSPMM_ARCH -t cobra-sspmm '$ROOT/baselines/sspmm' &&
        docker build -t cobra-flashsparse '$ROOT/baselines/flashsparse' &&
        docker build -t cobra-sparsetir '$ROOT/baselines/sparsetir' $h100_only"
fi
# The cobra image is built for one GPU; refuse to run it on the other.
if want calibration || want spmm || want ablations; then
    img_tag=$(docker image inspect cobra --format '{{range .Config.Env}}{{println .}}{{end}}' \
              2>/dev/null | sed -n 's/^GPU_TAG=//p')
    if [ "$img_tag" != "$TAG" ]; then
        echo "the cobra image was built for '${img_tag:-?}', this GPU needs '$TAG'; rerun with --only build"; exit 1
    fi
fi
if want calibration; then   # Sec. 4.2.2
    mkdir -p "$R/calib"
    step calibration calib bash scripts/run_calibration.sh
fi
if want spmm; then   # Fig. 7, Table 6, Sec. 6.3
    if [ ! -f "$ROOT/configs/$TAG/cobra_calib.conf" ]; then
        echo "configs/$TAG/cobra_calib.conf is missing: run --only build,calibration, copy"
        echo "$R/calib/cobra_calib.conf there, then rerun --only build"; exit 1
    fi
    for d in "${DSETS[@]}"; do
        if [ ! -d "$DATA/louvain/$d" ]; then
            echo "$DATA/louvain/$d is missing (COBRA's Louvain ordering; for a new matrix run"
            echo "scripts/add_matrix.sh, README Sec. 7)"; exit 1
        fi
    done
    step cusparse      cobra bash scripts/run_cusparse.sh
    step cobra_spmm    cobra bash scripts/run_spmm.sh
    if [ "$TAG" = h100nvl ]; then   # Sec. 6.3 preprocessing cost: H100-only
        step preprocessing cobra bash scripts/run_preprocessing.sh
    fi
fi
if want baselines; then
    step sspmm       bash -c "$(printf '%q ' "${DOCKER[@]}") -v '$R/spmm/sspmm:/results' cobra-sspmm $BASE_ARGS &&
        $(declare -f need_rows); need_rows '$R/spmm/sspmm/sspmm.csv' ${#DSETS[@]}"
    step flashsparse bash -c "$(printf '%q ' "${DOCKER[@]}") -v '$R/spmm/flashsparse:/results' cobra-flashsparse $BASE_ARGS &&
        $(declare -f need_rows); need_rows '$R/spmm/flashsparse/flashsparse.csv' ${#DSETS[@]}"
    step sparsetir   bash -c "$(printf '%q ' "${DOCKER[@]}") -v '$R/spmm/sparsetir:/results' cobra-sparsetir $BASE_ARGS &&
        $(declare -f need_rows); need_rows '$R/spmm/sparsetir/sparsetir.csv' ${#DSETS[@]}"
fi
if want gnn; then    # Table 7, Fig. 8, Table 8
    step gnn_cobra       gala bash scripts/run_gnn.sh
    step gnn_sensitivity gala bash scripts/run_layer_sensitivity.sh
    step gnn_flashsparse "${DOCKER[@]}" -v "$R/gnn/flashsparse:/results" cobra-flashsparse gcn
    step gnn_tcgnn       "${DOCKER[@]}" -v "$R/gnn/tcgnn:/results" cobra-tcgnn
fi
if want ablations; then   # Sec. 6.6, appendix
    step ablations cobra bash scripts/run_ablations.sh
fi
if [ "$PARETO" = 1 ]; then
    mkdir -p "$R/pareto"
    step pareto "${DOCKER[@]}" -v "$R/pareto:/results" -e OUTDIR=/results cobra bash scripts/run_pareto.sh
fi
if want paper; then
    SWEEP=/data/pareto/h100nvl; [ "$PARETO" = 1 ] && SWEEP=/results/pareto
    extra=(); [ -n "$A100" ] && extra=(-v "$(cd "$A100" && pwd):/a100:ro")
    rm -f "$R/.done/paper"
    step paper docker run --rm --user "$(id -u):$(id -g)" -v "$DATA:/data:ro" -v "$R:/results" \
        "${extra[@]}" cobra bash scripts/make_paper.sh /results --sweep "$SWEEP" --data /data \
        $([ -n "$A100" ] && echo --a100 /a100)
    echo "figures, tables and numbers: $R/paper/"
fi
