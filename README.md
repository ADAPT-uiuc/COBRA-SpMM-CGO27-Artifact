# COBRA-SpMM: Artifact for CGO 2027

This artifact reproduces the evaluation of *Automatically Exploring the Performance-Precision
Tradeoff in 16-bit Floating-point Sparse Matrix-Matrix Multiplication in GPUs* (CGO 2027).

COBRA is a low-precision (fp16 and bf16) SpMM for NVIDIA GPUs. Given an error threshold, it
tunes the non-zero reordering, the block size, the use of Tensor Cores (TCs), the column
partitioning and the accumulation type for a sparse matrix, using thresholds from a one-time
calibration of the GPU.

## 1. Requirements

| | |
|---|---|
| GPU | NVIDIA H100 (we use an H100 NVL, 94 GB). The A100 results need an NVIDIA A100 (we use an A100 80GB PCIe). |
| Software | Docker, the NVIDIA Container Toolkit, and a driver that supports CUDA 13.0 |
| Disk | About 180 GB: 29 GB of data, about 120 GB of Docker images, and the results |

Timings and the memory ablation assume nothing else runs on the GPU.

## 2. Getting started

The code and the dataset are archived on Zenodo as one file:
[10.5281/zenodo.24980498](https://doi.org/10.5281/zenodo.24980498).

```bash
tar xzf COBRA-SpMM-CGO27-Artifact-*.tar.gz
cd COBRA-SpMM-CGO27-Artifact
scripts/run_all.sh --only build                   # builds the six Docker images (~15 min)
docker run --rm --gpus all -v "$PWD/data:/data:ro" -v "$PWD/results/smoke:/results" \
    cobra bash scripts/run_smoke.sh               # prints PASS (~2 min)
```

The smoke test tunes and runs COBRA on Pubmed and Arxiv in fp16 and bf16, runs cuSPARSE on
the same matrices, and checks COBRA's plans and RMSE against `expected/<gpu>/`.

The dataset in `data/` holds the 8 matrices of Table 5, COBRA's Louvain orderings and our
H100 Pareto sweep:

```
data/
  <graph>/              Adj_src.npy, Adj_dst.npy; GNN inputs Feat.npy, Lab.npy and the masks;
                        dense input hB.npy and fp32 result hC.npy
  louvain/<graph>/      the reordered graph and its permutation perm.npy
  pareto/h100nvl/       the exhaustive sweep behind Fig. 9
```

## 3. Reproducing the evaluation

```bash
scripts/run_all.sh [--data DIR] [--results DIR]
```

`run_all.sh` runs each experiment in its own container, then writes the figures, tables and
numbers to `results/<gpu>/paper/`. A completed step leaves a marker in `results/<gpu>/.done/`,
so a rerun resumes where it stopped; delete a marker to redo a step. `--only` selects steps
(`build,spmm,baselines,gnn,ablations,paper`).

| Step | What it runs | Time (H100 NVL) |
|---|---|---|
| `build` | the six Docker images | 15 min |
| `cusparse` | cuSPARSE ALG2 and ALG3, fp16 and bf16, each on the CSR as is and after `cusparseSpMM_preprocess` | 10 min |
| `cobra_spmm` | COBRA's tuner over its error-threshold range, running every plan it emits | 75 min |
| `preprocessing` | reordering time and SpMM time per graph (Sec. 6.3) | 2 min |
| `sspmm`, `flashsparse`, `sparsetir` | the SpMM baselines | 23, 3 and 23 min |
| `gnn_cobra` | the 2-layer GCN in GALA: fp32 baseline and COBRA's LE, HP and HE budgets | 15 min |
| `gnn_sensitivity` | per-layer sensitivity (Table 8) | 1 min |
| `gnn_flashsparse`, `gnn_tcgnn` | the GCN baselines; TC-GNN compiles libtorch for the H100 on first use (~30 min, cached) | |
| `ablations` | memory of each optimization, CSR vs COO/ELL, the per-row Eq. 2 check | 8 min |
| `paper` | the figures, tables and numbers (no GPU) | 1 min |

The GCN's high-performance (HP) setting uses the plan COBRA's tuner picked on our H100 NVL
(Reddit: TCs, 64x64 blocks, 98,304-column tiles), which may not be the fastest on another GPU.
`run_all.sh --tune-gnn` tunes it on the GPU in use first (about a minute) and writes the
plans to `results/<gpu>/gnn/cobra/gnn_plans.csv`.

Fig. 9 and the Sec. 6.5 gap use the shipped sweep in `data/pareto/h100nvl/`, from our H100
NVL. Rerunning it (99,840 configurations per graph) takes days; `run_all.sh --pareto` does so,
into `results/<gpu>/pareto/`. Fig. 9 and the gap still come from the shipped sweep, and the
rerun's are written next to them as `pareto_eval_rerun.pdf` and `pareto_gap_rerun.md`, labelled
as the rerun. `run_all.sh --only paper --pareto` draws a rerun from the graphs it has finished,
without running more. Each `pareto_gap*.md` names the sweep it used.

### 3.1 A100

The A100 half of Fig. 7 and Table 6 comes from a second run on an A100, from the same archive.
There, `run_all.sh` builds COBRA for sm_80 and runs only the SpMM experiments (about 3 h).
Copy its results to the H100 machine and add them to the figures:

```bash
scripts/run_all.sh                                          # on the A100
scripts/run_all.sh --only paper --a100 path/to/results/a100 # on the H100
```

### 3.2 A short run of Fig. 7 and Table 6

```bash
scripts/run_all.sh --subset        # Pubmed, Arxiv and Reddit (about 40 min on an H100 NVL)
```

`--subset` runs cuSPARSE, COBRA, SSpMM, FlashSparse and SparseTIR on three of the eight graphs,
then writes their Fig. 7 panels and Table 6 over those graphs to `results/<gpu>_subset/paper/`.
`numbers/expected_rows.md` lists every row next to the row from our testbed (`expected/<gpu>/`,
the rows behind the paper's Fig. 7 and Table 6) and compares COBRA's speedups over each
baseline. On a GPU other than ours, the runtimes and the speedups will differ;
`--graphs "<labels>"` runs any other subset the same way.

## 4. Where each result comes from

All paths are under `results/<gpu>/paper/`. Each file in `numbers/` lists the values the paper
quotes and the rows they come from.

| Paper item | Output | Generator (`scripts/paper/`) |
|---|---|---|
| Table 5 | `tables/table5.tex` | `table5_datasets.py` |
| Fig. 7 | `figures/main_<graph>_<prec>[_a100].pdf`, `figures/pareto_legend.pdf` | `fig7_spmm.py` |
| Table 6 | `tables/table6.tex`, `numbers/table6_numbers.md` | `table6_summary.py` |
| Sec. 6.3 overheads | `numbers/sec63_numbers.md` | `sec63_overheads.py` |
| Table 7 | `tables/table7.tex`, `numbers/table7_numbers.md` | `table7_gnn.py` |
| Fig. 8 | `figures/accuracy_reddit.pdf` | `fig8_accuracy.py` |
| Table 8 | `tables/table8.tex`, `numbers/table8_numbers.md` | `table8_sensitivity.py` |
| Fig. 9, Sec. 6.5 gap | `figures/pareto_eval.pdf`, `numbers/pareto_gap.md` (with `--pareto`, also `*_rerun`) | `fig9_pareto.py` |
| Sec. 6.6, appendix | `numbers/sec66_numbers.md`, `figures/breakdown-rd.pdf`, `tables/tableA_formats.tex` | `sec66_appendix.py` |

The raw results are in `results/<gpu>/spmm/<system>/` and `results/<gpu>/gnn/<system>/`.
Every SpMM result uses the schema `graph,preci,algo,pre,err,time,std` (times in ms, `pre` in
seconds, `err` is the RMSE against the fp32 result), and every system uses the same dense input
`hB.npy`. In `cusparse_eval.csv`, `a2_pre` and `a3_pre` are ALG2 and ALG3 after
`cusparseSpMM_preprocess` (CuSparse-A2-Pre and -A3-Pre in Fig. 7 and Table 6); their
preprocessing is not part of the time, like the formatting of every other system.

## 5. Checking the results

- **COBRA's plans and RMSE are deterministic.** They should match `expected/<gpu>/`;
  `scripts/check_tuned.py <run> expected/<gpu>` compares them row by row.
- **Runtimes vary** with the GPU and the machine. Speedups are ratios of times from the same
  run, and the relative trends should hold on other H100 and A100 variants. `expected/<gpu>/`
  holds our testbed's SpMM rows for all 8 graphs (`cusparse_eval.csv`, `sspmm.csv`,
  `flashsparse.csv`, `sparsetir.csv`, `cobra_eval_tuned.csv`), and a run with `--subset` or
  `--graphs` compares against them (Sec. 3.2).
- **COBRA's three points** are picked from the tuner's curve: (i) and (iii) at error
  thresholds 0 and inf, and the balanced point (ii) as the point whose RMSE is closest to the
  middle of the two on a log scale. They depend only on the RMSEs, so their RMSEs are the same
  in every run.
- **GNN accuracy** is from a single seed (42), after 400 epochs.

## 6. Running single experiments

Each step of `run_all.sh` is one `docker run`. The images read the matrices from `/data` and
write to `/results`:

```bash
D="docker run --rm --gpus all --user $(id -u):$(id -g) -v $PWD/data:/data:ro"
$D -v $PWD/out/spmm/cobra:/results cobra bash scripts/run_spmm.sh Reddit
$D -v $PWD/out/spmm/sspmm:/results cobra-sspmm RedditDataset
$D -v $PWD/out:/results cobra-gala bash scripts/run_gnn.sh reddit
$D -v $PWD/out:/results cobra bash scripts/make_paper.sh /results
```

`scripts/run_calibration.sh` recalibrates COBRA on the current GPU, `scripts/run_reorder.sh`
recomputes the Louvain orderings, and `baselines/README.md` describes each baseline.

## 7. Adding a new sparse matrix

A matrix is a directory under `data/` holding two NumPy files of type `uint32`:

- `Adj_src.npy`: the number of rows, the number of columns, then the row index of each non-zero
- `Adj_dst.npy`: the column index of each non-zero, in the same order

For example, from a SciPy matrix `A`:

```python
import numpy as np, scipy.sparse as sp
A = sp.csr_matrix(A); A.sort_indices(); A = A.tocoo()
n = A.shape[0]
np.save('data/my_matrix/Adj_src.npy', np.concatenate([[n, n], A.row]).astype(np.uint32))
np.save('data/my_matrix/Adj_dst.npy', A.col.astype(np.uint32))
```

`add_matrix.sh` then writes the dense input and fp32 result that every system uses, and COBRA's
Louvain ordering. `--graphs` runs the SpMM steps on any list of matrices, and the results are in
`results/my_run/spmm/`, with Fig. 7's panels and Table 6 for them in `results/my_run/paper/`:

```bash
docker run --rm --gpus all --user $(id -u):$(id -g) -v $PWD/data:/data \
    cobra bash scripts/add_matrix.sh my_matrix
scripts/run_all.sh --graphs "my_matrix Reddit" --results results/my_run
```

## 8. Repository structure

```
cobra/            COBRA: kernels, tuner, calibration, GPU Louvain, evaluation harnesses
gala/             the part of GALA used for Section 6.4, with COBRA's kernels
baselines/        SSpMM, FlashSparse, SparseTIR and TC-GNN, each pinned to an upstream commit
docker/           the cobra and cobra-gala images
configs/<gpu>/    the calibration of each GPU
expected/<gpu>/   our H100 NVL and A100 results: the tuner's outputs and the SpMM rows of Fig. 7
scripts/          run_all.sh, one script per experiment, and scripts/paper/ for the outputs
```

## 9. License

Apache License 2.0 (`LICENSE`). Third-party code (libnpy, and code from the baselines'
upstream repositories) keeps its own license.
