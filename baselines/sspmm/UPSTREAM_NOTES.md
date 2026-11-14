# SSpMM Installation (Nov 2026)

This file contains installation and run instructions for the SSpMM baseline (FP16 in, FP32 accumulate/out, N=256, vec_length=8). Learn more about SSpMM [here](https://ieeexplore.ieee.org/document/11189050) / [repo](https://github.com/xuezy-mmi/SSpMM).
Two kernels are measured: `tspmm_test` (their vectorSparse baseline, "TSpMM" in the sheet) and `sspmm_test` (SSpMM).

## Build from source

```bash
cd COBRA-SpMM/baselines/SSpMM
module load cuda-toolkit/12.8      # also needed when running (provides libcublas)
conda create -n SSpMM-env python=3.10 numpy scipy -y
conda activate SSpMM-env
git clone https://github.com/xuezy-mmi/SSpMM.git
cd SSpMM && git checkout 6b7fec5
# upstream uses random dense input + random sparse values, prints only GFlops and keeps the output
# on the GPU, so it can't give RMSE. The patch reads the inputs from $DENSE_INPUT / $VALUES_INPUT,
# prints the average runtime, and writes the output to ./data/output_<name>.smtx.bin.
git apply ../sspmm_eval.patch
cd SSpMM && mkdir -p bin out data

# H100 (no hopper Makefile upstream, derive one from ada)
cp Makefile_ada Makefile_hopper
sed -i "s|^NVCC = .*|NVCC = $(which nvcc)|; s|sm_89|sm_90|; s|ada|hopper|g" Makefile_hopper
make -f Makefile_hopper tspmm_test sspmm_test

# A100 (use this instead of the above)
sed -i "s|^NVCC = .*|NVCC = $(which nvcc)|" Makefile_ampere
make -f Makefile_ampere tspmm_test sspmm_test
```

Sputnik/glog/the DLMC download from the upstream README are not needed.

## Prepare inputs (CPU only)

Matrices come from `$DATA_DIR` (`Adj_src/Adj_dst.npy`, which include self-loops, plus `hB.npy`/`hC.npy`). Don't use the SuiteSparse `.mtx` files, they lack self-loops and give RMSE ~2.0. SSpMM's CVSE format groups every 8 rows and stores the union of their columns. The script therefore also writes a 0/1 values mask (1 only where that row really has the nonzero). Without the mask, every row in a group would sum the neighbours of all 8 rows.

```bash
# still in SSpMM/SSpMM; ~20 GB output, large matrices take 10-30 min each
python ../../prepare_inputs.py $DATA_DIR .. $CACHE_DIR
```

## Run

Check that the GPU is idle first (`nvidia-smi`). Sharing it with another job makes runtimes ~15-35% slower.

```bash
# use ampere instead of hopper on A100
CUDA_VISIBLE_DEVICES=0 bash ../../run_eval.sh $CACHE_DIR $DATA_DIR hopper 2>&1 | tee eval.log
grep -E "===|Average runtime|RMSE" eval.log
# quick sanity check on one matrix:
# MATRICES=PubmedGraphDataset bash ../../run_eval.sh $CACHE_DIR $DATA_DIR hopper
```

Each matrix prints `Average runtime = ... ms` and `RMSE=..., NaN=...%`. Compare these with the `SSpMM` / `A100 SSpMM` sheets of `Tensor Core SpMM Baselines.xlsx`. RMSE should match to ~3 digits (e.g. ogbn-arxiv 0.001165, Reddit 0.009167). tspmm leaves a small % of NaN in the output, and these are excluded from the RMSE. Compare the two kernels by runtime, not GFlops: tspmm counts the padded zeros in its GFlops.
