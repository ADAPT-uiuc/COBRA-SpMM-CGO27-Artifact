# Baselines

Each baseline has its own directory: a Dockerfile pinned to the upstream commit, input
preparation, a run script, and `to_csv.py`, which writes the shared schema
`graph,preci,algo,pre,err,time,std`. The matrices are mounted read-only at `/data`, and
outputs go to `/results`.

All SpMM baselines use the same dense input as COBRA (`hB.npy`: `std::mt19937(42)`,
normal(0, 2)) and compute RMSE against the fp32 reference `hC.npy`.

| Baseline | Used for | Source and our changes |
|---|---|---|
| SSpMM (`sspmm/`) | SpMM, fp16 | xuezy-mmi/SSpMM @ 6b7fec5 + `sspmm_eval.patch`: reads `hB.npy`, computes RMSE against `hC.npy`, and times the timed calls back to back, averaged over those calls. The Dockerfile derives a Hopper Makefile from upstream's Ada one. |
| FlashSparse (`flashsparse/`) | SpMM fp16, GCN fp16 | ParCIS/FlashSparse @ 1687646. The SpMM harness (`harness/`, from upstream's `eva/kernel/spmm`) uses `hB.npy` as the dense input and sparse values of 1, computes RMSE against `hC.npy`, and reports unrounded times. The GCN (`gnn/gcn_model_file.py`) runs without row-window splitting (`--part-size 1000000`). |
| cuSPARSE ALG2/ALG3 | SpMM, fp16 and bf16 | `cobra/eval_cusparse_param_*`, built in the `cobra` image. Each runs on the CSR as is, and with the argument `pre` after `cusparseSpMM_preprocess` (outside the timed loop). |
| TC-GNN (`tcgnn/`) | GCN end-to-end, fp32 (TF32 TCs), stock and ablated kernel | YukeWang96/TC-GNN_ATC23 @ 0ff60b2 + `setup_O3.patch` and `ablate_kernel.patch`. `harness/main_tcgnn_npy.py` reads the graph from the `.npy` files (the same graph, features, labels and masks as the DGL and OGB loaders after `dgl.add_self_loop(dgl.remove_self_loop(g))`); the model, preprocessing and timing loop are upstream's. `harness/bench_epoch_ablate.py` times a full training epoch with the stock and the ablated kernel. Toolchain: Python 3.6.15, torch 1.10.2+cu111, nvcc 11.1. |
| SparseTIR (`sparsetir/`) | SpMM, fp16 | uwsampl/SparseTIR @ 9b3f8436d with `environment.yml` (LLVM 13); kernels compiled with CUDA 12.4 nvcc. Each time sample is the mean of 10 back-to-back calls. |

TC-GNN's GCN: hidden 256, 2 layers, symmetric normalisation (`--normalize`) applied by row
scaling around TC-GNN's unweighted SpMM, dimensions padded to 16, Adam with learning rate
0.01, 9 untimed warm-up epochs, then 400 timed epochs.
