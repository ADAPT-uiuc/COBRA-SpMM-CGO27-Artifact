#!/bin/bash
# Turns the result CSVs into the paper's evaluation figures, tables and quoted numbers
# (Sec. 6 and the appendix). Runs in the cobra image (or anywhere with python3, numpy,
# matplotlib and seaborn); it reads files only and needs no GPU.
#
#   make_paper.sh <results> [--a100 <results>] [--sweep <dir>] [--data <dir>]
#     <results>  one GPU's results (run_all.sh's layout: spmm/<system>/, gnn/<system>/)
#     --a100     the A100's results, for the A100 half of Fig. 7 and Table 6
#     --sweep    the Pareto sweep (default: the H100 NVL sweep shipped with the artifact)
#     --data     the matrices, for Table 5 (default: $DATA_DIR)
#
# Writes <results>/paper/: figures/ (PDFs under the paper's file names), tables/ (LaTeX rows),
# and numbers/*.md (every value the text quotes, with what it was computed from).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
R=$1; shift
A100=""; SWEEP=${PARETO_DIR:-${DATA_DIR:-/data}/pareto/h100nvl}; DATA=${DATA_DIR:-/data}
while [ $# -gt 0 ]; do
    case $1 in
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

step table5  python3 table5_datasets.py --data "$DATA" --out "$T"
step fig7    python3 fig7_spmm.py --h100 "$R" "${a100[@]}" --out "$F"
step table6  python3 table6_summary.py --h100 "$R" "${a100[@]}" --out "$T"
step sec63   python3 sec63_overheads.py --results "$R" --out "$N"
step table7  python3 table7_gnn.py --results "$R" --out "$T"
step fig8    python3 fig8_accuracy.py --results "$R" --out "$F"
step table8  python3 table8_sensitivity.py --results "$R" --out "$T"
step fig9    python3 fig9_pareto.py --results "$R" --sweep "$SWEEP" --out "$F"
step sec66   python3 sec66_appendix.py --results "$R" --out "$F"

# Keep the tables' and figures' companion notes together with the other numbers.
mv -f "$T"/*_numbers.md "$F"/*_numbers.md "$F"/pareto_gap.md "$N"/ 2>/dev/null
mv -f "$F"/tableA_formats.tex "$T"/ 2>/dev/null
echo
echo "figures: $(ls "$F" | tr '\n' ' ')"
echo "tables:  $(ls "$T" | tr '\n' ' ')"
echo "numbers: $(ls "$N" | tr '\n' ' ')"
exit $fail
