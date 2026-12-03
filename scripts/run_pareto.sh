#!/bin/bash
# Exhaustive Pareto-frontier sweep (Fig. 9, Sec. 6.5).
#
# Every configuration of the fp16 tuning space is run as its own COBRA process, the same
# binaries and arguments the tuner's plans use:
#   13 column-partition sizes x 10 degree thresholds x 8 TC block densities x 12 skips
#   x 2 orderings (original, Louvain) x 2 TC block sizes (128x64, 64x64)
#   x 2 TC accumulators (fp32, fp16)                           = 99,840 configurations
# per matrix. The column-partition sizes are 13 log-spaced steps from 16,384 columns to the
# full width, per matrix, as in the shipped sweep (data/pareto/h100nvl/). Each process loads
# the matrix, computes the fp32 CPU reference for the RMSE, formats the input and times ITERS
# SpMM iterations.
#
# Usage: run_pareto.sh [graph ...]     (default: all 8)
# Writes $OUTDIR/<graph>_{ord,reord}.csv. An interrupted run resumes: configurations
# already in <graph>_<ord>.csv.partial are not run again.

set -u
source "$(dirname "$0")/env.sh"
ORD_BASE=$DATA_DIR
REORD_BASE=$REORD_DIR
OUTDIR=${OUTDIR:-$OUT_DIR/pareto}
ITERS=${ITERS:-10}

DEGTS=(0 4 16 64 128 256 512 1024 2048 4000)
DENSS=(1 2 4 8 16 32 64 128)
SKIPS=(0 1 2 4 8 16 32 64 128 256 512 1024)
# binary:TC block rows:TC accumulator bits
VARIANTS=(e_cobra_FP16:128:32 e_cobra_A16_FP16:128:16 e_cobra_FP16_B64:64:32 e_cobra_A16_FP16_B64:64:16)

# label:dataset:column-partition sizes
GRAPHS=(
  "Pubmed:PubmedGraphDataset:16384,16639,16898,17160,17427,17698,17973,18253,18537,18825,19118,19415,19717"
  "Myciel17:mycielskian17:16384,19022,22086,25642,29772,34566,40132,46595,54098,62810,72925,84668,98303"
  "Arxiv:ogbn-arxiv:16384,19904,24181,29377,35689,43358,52674,63992,77741,94445,114739,139392,169343"
  "Reddit:RedditDataset:16384,20441,25501,31815,39693,49520,61781,77078,96161,119970,149674,186732,232965"
  "Amazon:com-Amazon:16384,21068,27091,34836,44796,57602,74070,95246,122476,157491,202516,260413,334863"
  "Packing:packing-500x100x100-b050:16384,24595,36922,55426,83204,124905,187504,281476,422545,634315,952218,1429447,2145852"
  "Products:ogbn-products:16384,24868,37744,57288,86952,131975,200312,304033,461462,700407,1063078,1613539,2449029"
  "LiveJournal:com-LiveJournal:16384,25904,40957,64755,102383,161874,255935,404651,639783,1011542,1599321,2528641,3997962"
)
HEADER=graph,ordering,bm,acc,block_density,block_skip,cols_per_tile,degree_threshold,rmse,time_ms,std_ms

mkdir -p "$OUTDIR"
WANT="${*:-}"

for entry in "${GRAPHS[@]}"; do
    IFS=: read -r label dset ladder <<< "$entry"
    IFS=, read -r -a CPARTS <<< "$ladder"
    if [ -n "$WANT" ] && [[ " $WANT " != *" $label "* ]]; then continue; fi

    for ord in ord reord; do
        if [ "$ord" = ord ]; then path="$ORD_BASE/$dset/"; else path="$REORD_BASE/$dset/"; fi
        out="$OUTDIR/${label}_${ord}.csv"; part="$out.partial"; log="$OUTDIR/${label}_${ord}.log"
        if [ -s "$out" ]; then echo "SKIP $label/$ord (exists)"; continue; fi
        if [ ! -d "$path" ]; then echo "MISSING $path -- skipping"; continue; fi

        declare -A done_cfg=()
        if [ -s "$part" ]; then
            while IFS=, read -r _ _ bm acc dens skp cpart degt _; do
                done_cfg["$bm,$acc,$dens,$skp,$cpart,$degt"]=1
            done < <(tail -n +2 "$part")
        else
            echo "$HEADER" > "$part"
        fi
        echo "=== $label / $ord  ($(date '+%F %T'), ${#done_cfg[@]} configurations already done) ==="

        for cpart in "${CPARTS[@]}"; do
          for degt in "${DEGTS[@]}"; do
            for dens in "${DENSS[@]}"; do
              for skp in "${SKIPS[@]}"; do
                for v in "${VARIANTS[@]}"; do
                    IFS=: read -r bin bm acc <<< "$v"
                    [ -n "${done_cfg["$bm,$acc,$dens,$skp,$cpart,$degt"]:-}" ] && continue
                    # stdout: <preprocessing s>,<rmse>,<time ms>,<std ms>
                    res=$("$BUILD_DIR/$bin" "$path" "$ITERS" "$cpart" "$degt" "$dens" "$skp" \
                          2>> "$log" | tail -1)
                    IFS=, read -r _ rmse t sd <<< "$res"
                    if [[ ! "$t" =~ ^[0-9.eE+-]+$ ]]; then
                        echo "FAILED $bin $path $cpart $degt $dens $skp: $res" >> "$log"
                        rmse=-1; t=-1; sd=-1
                    fi
                    echo "$label,$ord,$bm,$acc,$dens,$skp,$cpart,$degt,$rmse,$t,$sd" >> "$part"
                done
              done
            done
          done
        done
        unset done_cfg
        mv "$part" "$out"
        failed=$(grep -c '^FAILED' "$log" 2>/dev/null) || true
        echo "    done $(date '+%F %T'): $(($(wc -l < "$out") - 1)) rows, ${failed:-0} failed"
    done
done

echo "=== done $(date '+%F %T') ==="
wc -l "$OUTDIR"/*.csv 2>/dev/null | tail -20
