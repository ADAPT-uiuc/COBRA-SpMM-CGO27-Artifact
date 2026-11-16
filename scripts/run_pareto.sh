#!/bin/bash
# Exhaustive Pareto-frontier sweep (Table 1's tuning space, Fig. 9, Sec. 6.5).
#
# Every configuration of the fp16 tuning space is run as its own COBRA process, the same
# binaries and arguments the tuner's plans use:
#   12 column-partition sizes x 10 degree thresholds x 8 TC block densities x 12 skips
#   x 2 orderings (original, Louvain) x 2 TC block sizes (128x64, 64x64)
#   x 2 TC accumulators (fp32, fp16)                           = 92,160 configurations
# per matrix. Each process loads the matrix, computes the fp32 CPU reference for the RMSE,
# formats the input and times ITERS SpMM iterations.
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

CPARTS=(8000 16000 24000 32000 48000 64000 72000 96000 128000 162000 196000 256000)
DEGTS=(0 4 16 64 128 256 512 1024 2048 4000)
DENSS=(1 2 4 8 16 32 64 128)
SKIPS=(0 1 2 4 8 16 32 64 128 256 512 1024)
# binary:TC block rows:TC accumulator bits
VARIANTS=(e_cobra_FP16:128:32 e_cobra_A16_FP16:128:16 e_cobra_FP16_B64:64:32 e_cobra_A16_FP16_B64:64:16)

GRAPHS=(Pubmed:PubmedGraphDataset Myciel17:mycielskian17 Arxiv:ogbn-arxiv Reddit:RedditDataset
        Amazon:com-Amazon Packing:packing-500x100x100-b050 Products:ogbn-products
        LiveJournal:com-LiveJournal)
HEADER=graph,ordering,bm,acc,block_density,block_skip,cols_per_tile,degree_threshold,rmse,time_ms,std_ms

mkdir -p "$OUTDIR"
WANT="${*:-}"

for entry in "${GRAPHS[@]}"; do
    IFS=: read -r label dset <<< "$entry"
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
