# Baselines

Each baseline has its own directory: a Dockerfile pinned to the upstream commit, input
preparation, a run script, and `to_csv.py`, which writes the shared schema
`graph,preci,algo,pre,err,time,std`. The matrices are mounted read-only at `/data`, and
outputs go to `/results`.

All SpMM baselines use the same dense input as COBRA (`hB.npy`: `std::mt19937(42)`,
normal(0, 2), checked against the generator) and compute RMSE against the fp32 reference
`hC.npy`.

| Baseline | Used for | Source | Status |
|---|---|---|---|
| SSpMM (`sspmm/`) | SpMM, fp16 | xuezy-mmi/SSpMM @ 6b7fec5 + `sspmm_eval.patch` (Nikhil branch) | Done. RMSE identical to the notebook on all 8 graphs. Times are 8-9% slower than the notebook (Amazon +22%), the same inside and outside Docker. |
| FlashSparse (`flashsparse/`) | SpMM fp16, GCN fp16 | ParCIS/FlashSparse @ 1687646 + Nikhil-branch harness | SpMM done. The notebook uses `8x1_map`; 7 of 8 graphs are within 1-4% of it. RMSE is 0.2-9% lower (fp32 reference). GCN done (`gcn` mode): `gnn/gcn_model_file.py`, the script behind the paper's row; loss and test accuracy are bit-identical to the host run at all 400 epochs (seed 42, 94.68%), and the steady epoch is 57.67 ms against 55.83 ms in September. |
| cuSPARSE ALG2/ALG3 | SpMM, fp16 and bf16 | `eval_cusparse_param_*` in this repo | Builds with the COBRA image. |
| TC-GNN (`tcgnn/`) | GCN end-to-end, fp32 (TF32 TCs), stock and ablated kernel | YukeWang96/TC-GNN_ATC23 @ 0ff60b2 + `setup_O3.patch` and `ablate_kernel.patch`; harness from `baselines/tc-gnn/main_tcgnn_dgl.py` with an npy loader | Done. Reddit test accuracy 93.02% (paper 93.02%); ablated SpMM 129.90 ms (paper 128.73, +0.9%); Products stock epoch 344.89 ms (paper 344.5). Reddit stock epoch 9347.8 ms is 4.5% above the paper's 8943.69, in line with the machine drift below. Python 3.6.15, torch 1.10.2+cu111, numpy 1.19.5, nvcc 11.1, sm_80 cubin + PTX (JIT on the H100). |
| SparseTIR (`sparsetir/`) | SpMM, fp16 | uwsampl/SparseTIR @ 9b3f8436d (identical src/include/python to the tla copy) + the tla copy's `environment.yml`, LLVM 13, harness from COBRA commit fbd4e67; kernels compiled with CUDA 12.4 nvcc | Done. RMSE identical to the notebook on all 8 graphs; times within -2.3% to +0.2%. |

FlashSparse harness fixes, relative to the Nikhil branch:

- RMSE is computed against the fp32 `hC.npy`. The branch rounded the reference to fp16
  first, which adds error of its own on graphs with large outputs.
- Times are reported unrounded. The branch rounded to 0.01 ms, which on Pubmed is a
  ~17% step.

Both change FlashSparse's numbers relative to the earlier sheet, so its table entries need
regenerating.

Timing drift: cuSPARSE (the same binary) is 4-7% slower now than in April (Pubmed +4.8%,
Amazon +4.0%, Arxiv +4.4%, Reddit +6.8%), so part of SSpMM's gap is this machine, not the
container. Regenerating every system on the same machine keeps the comparisons consistent.

SparseTIR notes: CUDA 11.6 (the env's) cannot target sm_90, and CUDA >= 12.8 headers define
`htanh`, which TVM 0.9's generated code also defines. CUDA 12.4 compiles and reproduces the
numbers. The kernel compile takes minutes per graph.

TC-GNN notes:

- The paper's runs loaded Reddit through `dgl.data.RedditDataset` and ogbn-products through
  OGB, then applied `dgl.add_self_loop(dgl.remove_self_loop(g))`. The npy directories hold
  exactly that graph: the edge set, features, labels, and all three masks are equal element by
  element (checked on both graphs). So the image reads the same files as GALA and FlashSparse
  and needs neither DGL nor OGB. The model, preprocessing, and timing loop are unchanged.
- The GCN is the one behind the paper numbers: hidden 256, 2 layers, symmetric normalisation
  (`--normalize`) applied by row scaling around TC-GNN's unweighted SpMM, dims padded to 16,
  Adam with lr 0.01, seed 0, 9 untimed warm-up epochs. The artifact runs 400 timed epochs.
- `bench_epoch_ablate.py` times a full training epoch with the stock kernel and with the
  ablated one swapped in, plus the four SpMM calls of an epoch alone. The paper's 128.73 ms is
  that SpMM-only figure; the ablated epoch in the same run was 154.59 ms
  (`artifact/PAPER_TODO.md` 5.3).
- torch 1.10.2+cu111 ships no sm_90 code, so the first CUDA call JIT-compiles libtorch for
  the H100 (about 30 minutes, single-threaded). `entrypoint.sh` keeps the driver cache in
  `/results/.nv_cache`, so later runs skip it.

FlashSparse GCN notes:

- The Nikhil-branch copy (`reddit_gcn_accuracy.py`) defaulted to `--part-size 32`, where
  FlashSparse's split row partitions race (Reddit RMSE about 61 instead of 0.157). The image
  ships the script the paper run used, which defaults to 1,000,000 (no splitting).
- The time is 3.0% above September's: the host env (torch 2.4.0+cu118) now measures 56.81 ms,
  +1.8% from machine drift, and the image (torch 2.6.0+cu124) adds 1.3%.
