# COBRA-SpMM: Artifact for CGO 2027

This artifact reproduces the evaluation of the paper *Automatically Exploring the Performance-Precision Tradeoff in 16-bit
Floating-point Sparse Matrix-Matrix Multiplication in GPUs* (CGO 2027): every
figure, table and quoted number of Section 6 and of the appendix. The introduction and the
observation results (Tables 1-4, Figures 2, 3 and 5) are out of scope.

COBRA is a low-precision (fp16 and bf16) sparse matrix-dense matrix multiplication (SpMM) for
NVIDIA GPUs. A user sets an error threshold. COBRA then tunes the non-zero reordering, the
block size, whether Tensor Cores (TCs) are used, the column partitioning and the accumulation
type for that sparse matrix, without running any SpMM while tuning. The thresholds the tuner
compares against come from a one-time calibration of the GPU.

One script runs every experiment in its own Docker container and then generates the figures,
tables and numbers. A smoke test checks the installation in about two minutes.

## Contents

1. [Requirements](#1-requirements)
2. [Getting started](#2-getting-started)
3. [Reproducing the evaluation](#3-reproducing-the-evaluation)
4. [Where each result comes from](#4-where-each-result-comes-from)
5. [Checking the results](#5-checking-the-results)
6. [Running single experiments](#6-running-single-experiments)
7. [Using COBRA on a new sparse matrix](#7-using-cobra-on-a-new-sparse-matrix)
8. [Repository structure](#8-repository-structure)
9. [Known differences and limitations](#9-known-differences-and-limitations)
10. [License](#10-license)

## 1. Requirements

| | |
|---|---|
| GPU | NVIDIA H100 (we use an H100 NVL, 94 GB) for every result; NVIDIA A100 (we use an A100 80GB PCIe) for the A100 half of Fig. 7 and Table 6 (Section 3.1). |
| Driver | One that supports CUDA 13.0 (the `cobra` and `cobra-gala` images use CUDA 13.0.1). |
| Software | Docker and the NVIDIA Container Toolkit (`docker run --gpus all` must work). Python 3 on the host is not needed. |
| Host memory | Our machine has 377 GB. The optional Pareto sweep needs about 236 GB for Products. |
| Disk | About 30 GB for the dataset, plus space for the Docker images and results. |
| Exclusive GPU | The memory ablation reads device-wide free memory, and every timing assumes an idle GPU. |

## 2. Getting started

### 2.1 Get the artifact and the dataset

```bash
git clone https://github.com/ADAPT-uiuc/COBRA-SpMM-CGO27-Artifact.git
cd COBRA-SpMM-CGO27-Artifact
# Dataset: <ZENODO-DOI>. Unpack it into ./data (or anywhere, then pass --data DIR).
```

The dataset holds the 8 sparse matrices of Table 5 as `.npy` files, COBRA's Louvain
orderings of them, and our Pareto sweep on the H100 NVL:

```
data/
  <graph>/              original matrix: Adj_src.npy, Adj_dst.npy; GNN inputs: Feat.npy, Lab.npy,
                        TnMsk.npy, VlMsk.npy, TsMsk.npy; dense input hB.npy and fp32 result hC.npy
  louvain/<graph>/      the same graph after COBRA's Louvain reordering, plus perm.npy
  pareto/h100nvl/       the exhaustive sweep behind Fig. 9 (<graph>_{ord,reord}.csv)
```

The 8 graphs are `PubmedGraphDataset`, `RedditDataset`, `ogbn-arxiv`, `ogbn-products`,
`mycielskian17`, `com-Amazon`, `packing-500x100x100-b050` and `com-LiveJournal` (PM, RD, OA,
OP, MC, CA, PA and CL in the figures).

### 2.2 Build the images and run the smoke test

```bash
scripts/run_all.sh --only build                   # builds the six images (Section 8)
docker run --rm --gpus all -v "$PWD/data:/data:ro" -v "$PWD/results/smoke:/results" \
    cobra bash scripts/run_smoke.sh
```

The smoke test tunes and runs COBRA on Pubmed and Arxiv in fp16 and bf16, runs cuSPARSE on
the same matrices, and compares COBRA's plans and RMSE with `expected/<gpu>/` (`h100nvl` or
`a100`, whichever the image was built for). It prints `PASS` and takes about 100 s on our
H100 NVL and on our A100.

## 3. Reproducing the evaluation

```bash
scripts/run_all.sh [--data DIR] [--results DIR]
```

`run_all.sh` runs on the host. It builds the images, runs every experiment below in its own
container, and then runs `scripts/make_paper.sh`, which writes the figures, tables and numbers
to `results/<gpu>/paper/`. Each step writes a marker to `results/<gpu>/.done/` when it
completes, so rerunning the script resumes where it stopped. Delete a marker to redo that step.
`--only build,spmm,baselines,gnn,ablations,paper` runs a subset.

| Step | What it runs | Image | Time (H100 NVL) |
|---|---|---|---|
| `build` | the six Docker images | | not yet measured |
| `cusparse` | cuSPARSE CSR SpMM, ALG2 and ALG3, fp16 and bf16, 8 graphs | `cobra` | 5 min |
| `cobra_spmm` | COBRA's tuner swept over its error-threshold range, every emitted plan run, fp16 and bf16 | `cobra` | 75 min |
| `preprocessing` | Louvain reordering time and one SpMM iteration per graph (Sec. 6.3) | `cobra` | 2 min |
| `sspmm`, `flashsparse`, `sparsetir` | the SpMM baselines on the 8 graphs | one each | not yet measured |
| `gnn_cobra` | the 2-layer GCN in GALA: fp32 baseline and COBRA's LE, HP and HE budgets, Reddit and Products, 400 epochs | `cobra-gala` | 15 min |
| `gnn_sensitivity` | per-layer sensitivity at fixed weights (Table 8) | `cobra-gala` | 1 min |
| `gnn_flashsparse`, `gnn_tcgnn` | the GCN baselines | one each | not yet measured; TC-GNN compiles libtorch for the H100 on first use (about 30 min, cached in the results directory) |
| `ablations` | memory of each optimisation, CSR vs COO/ELL, the per-row Eq. 2 check | `cobra` | 8 min |
| `paper` | `make_paper.sh`: reads the CSVs, needs no GPU | `cobra` | under 1 min |

The times are from separate runs of each step on our machine. A complete run from clean
images has not been timed yet.

**The Pareto sweep is not rerun by default.** It runs about 100,000 configurations per graph
and takes days, so Fig. 9 and the Sec. 6.5 gap use the sweep shipped in `data/pareto/h100nvl/`.
`run_all.sh --pareto` reruns it (`scripts/run_pareto.sh`) and uses the new sweep instead.

### 3.1 On an A100

The A100 half of Fig. 7 ((17)-(32)) and the A100 rows of Table 6 come from a second machine.
The same tree builds for both GPUs: on an A100, `run_all.sh` builds COBRA for sm_80 with the
wmma TC kernel (`cobra/src/tc_wmma.cuh`) and uses `configs/a100/cobra_calib.conf`.

```bash
# On the A100 machine (same clone, same dataset):
scripts/run_all.sh                                # build, spmm and baselines; about 2.7 h
# Copy results/a100/ to the H100 machine, then there:
scripts/run_all.sh --only paper --a100 path/to/results/a100
```

On an A100, `run_all.sh` runs `build,spmm,baselines` by default and refuses the GNN,
ablation and Pareto steps, which the paper runs only on the H100. Our A100 run took 17 min
for `build`, 13 min for `cusparse` (most of it the bf16 ALG2 runs on Reddit and Myciel17, see
Section 9), 93 min for `cobra_spmm`, and 29, 6 and 4 min for `sspmm`, `flashsparse` and
`sparsetir`. The smoke test in Section 2.2 works the same way on the A100.

To recalibrate instead of using the shipped file, run `--only build,calibration`, copy
`results/a100/calib/cobra_calib.conf` to `configs/a100/`, and rerun `--only build`.
`scripts/run_calibration.sh` documents how delta, alpha and beta were set on the A100
(`expected/a100/delta_density_sweep.csv` and `alpha_beta_real.txt` hold the evidence).

## 4. Where each result comes from

Paths are under `results/<gpu>/paper/`. Every file in `numbers/` lists the values the paper
quotes, together with the rows they were computed from.

| Paper item | Output | Generator (`scripts/paper/`) | Data step |
|---|---|---|---|
| Table 5 (datasets) | `tables/table5.tex`, `numbers/table5_numbers.md` | `table5_datasets.py` | none (reads `data/`) |
| Fig. 7 (1)-(16), H100; (17)-(32), A100 with `--a100` | `figures/main_<graph>_<fp16\|bf16>.pdf`, `figures/pareto_legend.pdf` | `fig7_spmm.py` | `cusparse`, `cobra_spmm`, SpMM baselines |
| Table 6 (speedups and relative RMSE) | `tables/table6.tex`, `numbers/table6_numbers.md` | `table6_summary.py` | same as Fig. 7 |
| Sec. 6.3 overheads (preprocessing in SpMM iterations, tuning time, SparseTIR's overhead) | `numbers/sec63_numbers.md` | `sec63_overheads.py` | `preprocessing`, `cobra_spmm`, `sparsetir` |
| Table 7, and the Products epoch times in the text | `tables/table7.tex`, `numbers/table7_numbers.md` | `table7_gnn.py` | `gnn_*` |
| Fig. 8 (Reddit test accuracy per epoch) | `figures/accuracy_reddit.pdf` | `fig8_accuracy.py` | `gnn_cobra` |
| Table 8 (per-layer sensitivity) | `tables/table8.tex`, `numbers/table8_numbers.md` | `table8_sensitivity.py` | `gnn_sensitivity` |
| Fig. 9 (Reddit, COBRA vs the Pareto front) | `figures/pareto_eval.pdf` | `fig9_pareto.py` | `cobra_spmm` + the sweep |
| Sec. 6.5 gap to the Pareto front | `numbers/pareto_gap.md` | `fig9_pareto.py` | same as Fig. 9 |
| Sec. 6.6 Eq. 2 (RMSE never decreases as the threshold rises; per-row bound) | `numbers/sec66_numbers.md` | `sec66_appendix.py` | `cobra_spmm`, `ablations` |
| Appendix: memory of each optimisation (Reddit) | `figures/breakdown-rd.pdf`, `numbers/sec66_numbers.md` | `sec66_appendix.py` | `ablations` |
| Appendix: CSR vs COO and ELL | `tables/tableA_formats.tex`, `numbers/sec66_numbers.md` | `sec66_appendix.py` | `ablations` |

The raw results stay next to the paper outputs: `results/<gpu>/spmm/<system>/` and
`results/<gpu>/gnn/<system>/`. All SpMM results share one schema,
`graph,preci,algo,pre,err,time,std` (time and its sample standard deviation `std` in ms, `err` = RMSE
against the fp32 result; SSpMM and FlashSparse leave `std` empty), and
all systems use the same dense input (`hB.npy`, `std::mt19937(42)`, normal(0, 2), N = 256).

## 5. Checking the results

What should match exactly, and what should not:

- **COBRA's plans and RMSE are deterministic.** The orderings ship with the dataset and the
  dense input is fixed, so every plan the tuner emits and its RMSE should equal
  `expected/h100nvl/` on an H100 and `expected/a100/` on an A100.
  `scripts/check_tuned.py <run> expected/<gpu>` compares them row by row and fails on any
  difference in a plan or an RMSE above a relative 1e-3.
- **Runtimes vary by GPU and machine.** `check_tuned.py` reports time as a ratio and flags
  ratios above 15%. Speedups are ratios of times measured in the same run, so they move less
  than the times do.
- **COBRA's balanced point can change between runs.** The three reported points (most
  precise, balanced, fastest) are picked from the tuner's curve by measured time. Where plans
  tie on RMSE or lie within timing noise, another plan can be picked. This is why
  `check_tuned.py` checks the whole curve.
- **GNN accuracy is single-seed** (seed 42) and is reported at the last of 400 epochs.

## 6. Running single experiments

Every step of `run_all.sh` is one `docker run`. All images read the matrices from `/data` and
write to `/results`. Mounting the same layout as `run_all.sh` (`spmm/<system>/`, `gnn/`) lets
`make_paper.sh` pick the results up:

```bash
D="docker run --rm --gpus all --user $(id -u):$(id -g) -v $PWD/data:/data:ro"
$D -v $PWD/out/spmm/cobra:/results cobra bash scripts/run_spmm.sh Reddit    # one graph
$D -v $PWD/out/spmm/cobra:/results cobra bash scripts/run_ablations.sh memory
$D -v $PWD/out/spmm/sspmm:/results cobra-sspmm RedditDataset                # a baseline
$D -v $PWD/out:/results cobra-gala bash scripts/run_gnn.sh reddit
$D -v $PWD/out:/results cobra bash scripts/make_paper.sh /results
```

Further scripts in the `cobra` image:

- `scripts/run_calibration.sh` measures gamma, the L2 column tile tau and the reuse cutoff rho
  on this GPU and writes `cobra_calib.conf`. The shipped file is
  `configs/h100nvl/cobra_calib.conf`.
- `scripts/run_reorder.sh` recomputes the Louvain orderings and checks them against the
  shipped ones. Our GPU Louvain is deterministic, so the adjacency should match byte for byte.
- `scripts/run_pareto.sh [graph ...]` reruns the exhaustive sweep for some graphs.

`baselines/README.md` documents each baseline: its upstream commit, our patches and harness,
and how its numbers compare with the runs in the paper.

## 7. Using COBRA on a new sparse matrix

A matrix is a directory with two `uint32` `.npy` files: `Adj_src.npy` holds the number of rows
and of columns, then the row index of every non-zero; `Adj_dst.npy` holds the column indices.
COBRA treats the matrix as unweighted (every value is 1). Inside the `cobra` image, the
executables are in `$BUILD_DIR`:

```bash
# 1. Calibrate once per GPU (writes $OUT_DIR/cobra_calib.conf).
bash scripts/run_calibration.sh
CALIB=$OUT_DIR/cobra_calib.conf

# 2. Compute the Louvain ordering (the tuner decides whether to use it).
$BUILD_DIR/reorder_native my_matrix/ my_matrix_louvain/ --calib $CALIB

# 3. Tune for an error threshold: 0 is the most precise, inf the fastest.
$BUILD_DIR/cobra_tune my_matrix/ 0.01 --reordered my_matrix_louvain/ --calib $CALIB --prec fp16

# 4. Run the command the tuner prints under "Run command:", for example
#    ./e_cobra_FP16_B64 <matrix_dir> 100 <cols_per_tile> <degree_threshold> <block_density> <block_skip>
#    It prints: preprocessing time (s), RMSE, time per SpMM (ms), standard deviation (ms).
```

`cobra_tune` runs no SpMM. It prints its decision for each tunable factor (ordering, TCs,
block size, skip threshold, column partition, accumulation types) and the time it took.
`$BUILD_DIR/cobra_tune` without arguments lists its options.

## 8. Repository structure

```
cobra/               COBRA: kernels, tuner (cobra_tune.cu), calibration
                     (cobra_calibration.cu), GPU Louvain (reorder_native.cu), evaluation
                     harnesses, cuSPARSE harnesses, the Pareto sweep and the ablation binaries.
                     One source tree for both GPUs: COBRA_ARCH=90a (H100) builds the wgmma/TMA
                     TC kernel, COBRA_ARCH=80 (A100) the wmma kernel in src/tc_wmma.cuh
gala/                the subset of GALA used for Section 6.4, with COBRA's kernels
baselines/           SSpMM, FlashSparse, SparseTIR and TC-GNN: Dockerfile pinned to an
                     upstream commit, patches, harness, conversion to the shared schema
docker/              cobra.Dockerfile, cobra-gala.Dockerfile
configs/<gpu>/       the calibration file each GPU's results use (h100nvl, a100)
expected/<gpu>/      reference tuner curves and tuned points from our H100 NVL and A100
scripts/             run_*.sh (one per experiment), run_all.sh, make_paper.sh, helpers
scripts/paper/       one generator per figure or table
```

| Image | Base | Used for |
|---|---|---|
| `cobra` | CUDA 13.0.1 | COBRA, its tuner, calibration and reordering; cuSPARSE; ablations; `make_paper.sh` |
| `cobra-gala` | CUDA 13.0.1, libtorch 2.11.0+cu130 | GALA fp32 baseline and COBRA in the GCN |
| `cobra-sspmm` | CUDA 12.8.1 | SSpMM |
| `cobra-flashsparse` | CUDA 12.4.1, torch 2.6.0 | FlashSparse SpMM and GCN |
| `cobra-sparsetir` | Ubuntu 22.04, CUDA 12.4 nvcc | SparseTIR |
| `cobra-tcgnn` | CUDA 11.1.1, torch 1.10.2 | TC-GNN, stock and with the ablated kernel |

## 9. Known differences and limitations

- **A100.** The paper's A100 numbers came from an earlier A100 port of COBRA, calibrated by
  hand. This artifact's A100 build uses the same tuner and plans as the H100 with a wmma TC
  kernel and a measured calibration (delta 1/4, as in Sec. 4.2.2). Most results match the
  paper's A100 data closely: cuSPARSE, SSpMM, FlashSparse and SparseTIR are within about 3% of
  its times, with the same RMSE, and COBRA's most precise point is 0.81-1.09x the paper's time
  with the H100's RMSE. Both GPUs use the shipped (H100) orderings. With the A100's gamma
  (56.6, against 48.2 on the H100), `reorder_native` would order Products differently: that
  ordering makes COBRA 7-9% faster on Products on the A100, at the same RMSE, but it is not
  shipped. Myciel17 gets CSR-only plans on the A100, so its balanced and
  fastest points have a higher RMSE than on the H100.
- **WACO.** The WACO overhead numbers in Section 6.3 are not reproduced.
- **cuSPARSE ALG2 with bf16 on the A100.** On Reddit and Myciel17 every ALG2 bf16 call takes
  1.1-2 s (about 100x ALG3), and padding the rows or preprocessing does not help. As in the
  paper, `fig7_spmm.py` and `table6_summary.py` omit these two points and print a note; the
  bf16 CuSparse-A2 column of Table 6 is a geo-mean over the other six graphs.
- **Louvain ordering.** The orderings ship with the dataset, so all results use the same
  ones. `run_reorder.sh` regenerates them. Which Louvain settings are used depends on gamma, so
  a calibration with a different gamma can give a different ordering.
- **Timings drift.** On our machine, the same cuSPARSE binary runs 4-7% slower than it did in
  April 2026. Comparisons are only meaningful within one run.
- **Memory ablation.** It measures device-wide free memory, so other processes on the GPU
  distort it.

## 10. License

The artifact is released under the Apache License 2.0 (`LICENSE`). Third-party code keeps
its own license: libnpy (`*/src/third_party/libnpy/`, MIT), the SparseTIR harness files
(Apache 2.0), and code derived from the baselines' upstream repositories in `baselines/`,
which stays under the license of each upstream project.
