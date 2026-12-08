#!/bin/bash
# Turns the result CSVs into the paper's evaluation figures, tables and quoted numbers
# (Sec. 6 and the appendix). Runs in the cobra image (or anywhere with python3, numpy,
# matplotlib and seaborn); it reads files only and needs no GPU.
#
#   make_paper.sh <results> [--a100 <results>] [--sweep <dir>] [--data <dir>] [--spmm-only]
#                 [--rerun-sweep <dir>]
#     <results>   one GPU's results (run_all.sh's layout: spmm/<system>/, gnn/<system>/)
#     --a100      the A100's results, for the A100 half of Fig. 7 and Table 6
#     --sweep     the shipped Pareto sweep (default: the H100 NVL sweep in the dataset)
#     --data      the matrices, for Table 5 (default: $DATA_DIR)
#     --rerun-sweep a rerun of the sweep (run_pareto.sh): Fig. 9 and the gap are also drawn
#                 from it, as pareto_eval_rerun.pdf and pareto_gap_rerun.md
#     --spmm-only only Fig. 7, Table 6 and numbers/expected_rows.md (this run's SpMM rows next
#                 to our testbed's in expected/$GPU_TAG/), for a run on some of the graphs
#
# Writes <results>/paper/: figures/ (PDFs under the paper's file names), tables/ (LaTeX rows),
# and numbers/*.md (every value the text quotes, with what it was computed from).
# Fig. 9 and the Sec. 6.5 gap use the shipped sweep (pareto_eval.pdf, pareto_gap.md), and a
# rerun only when --rerun-sweep is given.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
R=$1; shift
A100=""; SWEEP=${PARETO_DIR:-${DATA_DIR:-/data}/pareto/h100nvl}; DATA=${DATA_DIR:-/data}
SPMM_ONLY=0; RERUN=""
while [ $# -gt 0 ]; do
    case $1 in
        --rerun-sweep) RERUN=$2; shift 2;;
        --spmm-only) SPMM_ONLY=1; shift;;
        --a100) A100=$2; shift 2;;
        --sweep) SWEEP=$2; shift 2;;
        --data) DATA=$2; shift 2;;
        *) echo "unknown option $1"; exit 2;;
    esac
done
P=$R/paper; F=$P/figures; T=$P/tables; N=$P/numbers
mkdir -p "$F" "$T" "$N"
cd "$HERE/paper"
fail=0
step() {   # step <name> <command...>: run one generator; a missing input skips it, not the rest
    local name=$1; shift
    echo "=== $name"
    if ! "$@" > "$N/.$name.log" 2>&1; then
        echo "    FAILED (see $N/.$name.log)"; tail -3 "$N/.$name.log" | sed 's/^/    /'; fail=1
    fi
}
a100=(); [ -n "$A100" ] && a100=(--a100 "$A100")

if [ "$SPMM_ONLY" = 1 ]; then   # a run on some of the graphs, on this GPU
    case ${GPU_TAG:-h100nvl} in a100) gpu=A100;; *) gpu=H100;; esac
    step fig7     python3 fig7_spmm.py "--${gpu,,}" "$R" --out "$F"
    step table6   python3 table6_summary.py "--${gpu,,}" "$R" --out "$T"
    step expected python3 compare_expected.py --results "$R" --gpu $gpu \
        --expected "$HERE/../expected/${GPU_TAG:-h100nvl}" --out "$N"
    mv -f "$T"/*_numbers.md "$N"/ 2>/dev/null
    echo; echo "figures: $(ls "$F" | tr '\n' ' ')"; echo "tables:  $(ls "$T" | tr '\n' ' ')"
    echo "numbers: $(ls "$N" | tr '\n' ' ')"
    exit $fail
fi

step table5  python3 table5_datasets.py --data "$DATA" --out "$T"
step fig7    python3 fig7_spmm.py --h100 "$R" "${a100[@]}" --out "$F"
step table6  python3 table6_summary.py --h100 "$R" "${a100[@]}" --out "$T"
step sec63   python3 sec63_overheads.py --results "$R" --out "$N"
step table7  python3 table7_gnn.py --results "$R" --out "$T"
step fig8    python3 fig8_accuracy.py --results "$R" --out "$F"
step table8  python3 table8_sensitivity.py --results "$R" --out "$T"
step fig9    python3 fig9_pareto.py --results "$R" --sweep "$SWEEP" --out "$F" \
    --label "shipped sweep (our H100 NVL)"
if [ -n "$RERUN" ]; then
    step fig9_rerun python3 fig9_pareto.py --results "$R" --sweep "$RERUN" --out "$F" \
        --label "rerun on this machine (run_all.sh --pareto)" --suffix _rerun \
        --legend "Pareto front (rerun)"
fi
step sec66   python3 sec66_appendix.py --results "$R" --out "$F"

# Keep the tables' and figures' companion notes together with the other numbers.
mv -f "$T"/*_numbers.md "$F"/*_numbers.md "$F"/pareto_gap*.md "$N"/ 2>/dev/null
mv -f "$F"/tableA_formats.tex "$T"/ 2>/dev/null
echo
echo "figures: $(ls "$F" | tr '\n' ' ')"
echo "tables:  $(ls "$T" | tr '\n' ' ')"
echo "numbers: $(ls "$N" | tr '\n' ' ')"
exit $fail
