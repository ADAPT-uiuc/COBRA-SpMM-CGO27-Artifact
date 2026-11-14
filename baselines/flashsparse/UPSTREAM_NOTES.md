# FlashSparse Installation (Nov 2026)

This file contains installation and run instructions for the FlashSparse FP16 SpMM baseline (N=256). Learn more about FlashSparse [here](https://github.com/ParCIS/FlashSparse).
Four kernels are measured: `16x1`, `8x1`, `8x1_balance` and `8x1_map`.

## Build from source with Conda

```bash
module load cuda-toolkit/12.8 cmake/3.29.3
conda create -n FlashSparse-env python=3.9 -y
conda activate FlashSparse-env
pip install torch==2.6.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install numpy==2.0.2 scipy==1.13.1 pandas==2.3.3
git clone --recursive https://github.com/ParCIS/FlashSparse.git
cd FlashSparse && git checkout 1687646
cd FlashSparse
# the extensions compile for the GPU on the build node; to build one install for both H100 and A100:
export TORCH_CUDA_ARCH_LIST="8.0;9.0"
bash compile.sh
# torch's libs must be on the path to import the extensions
export LD_LIBRARY_PATH=$(python -c "import torch,os;print(os.path.join(os.path.dirname(torch.__file__),'lib'))"):$LD_LIBRARY_PATH
python -c "import FS_SpMM, FS_Block_gpu; print('ok')"
```

## Prepare inputs (CPU only)

The harness is `COBRA-SpMM/baselines/FlashSparse/eval/kernel/spmm`, a modified copy of upstream's `eva/kernel/spmm`. Don't use upstream's harness. It times on random dense inputs (`torch.randn`) with random sparse values and never checks accuracy, so it can't reproduce the RMSE columns. This copy changes three things:
- `fs_fp16/mdataset2.py` loads the dense input from `hB.npy`, sets the sparse values (`degrees`) to 1, and zero-pads `hB` to the matrix width.
- `fs_fp16/test_fs.py` computes the RMSE of each kernel's output against `hC.npy`.
- `spmm_fp16_test_args.py` runs the 8 paper datasets instead of upstream's `data_filter.csv` list.

The harness reads graphs from `../dataset/<name>.npz`, and reads `hB.npy`/`hC.npy` from `$DATA_DIR/<name>/` (path hardcoded in `spmm_fp16_test_args.py`).

```bash
cd COBRA-SpMM/baselines/FlashSparse
mkdir -p dataset result/FlashSparse/spmm
# ~7 GB
python - <<'EOF'
import numpy as np
from scipy.sparse import coo_matrix
g = '$DATA_DIR/'
for name in ['PubmedGraphDataset', 'com-Amazon', 'ogbn-arxiv', 'mycielskian17',
             'com-LiveJournal', 'ogbn-products', 'packing-500x100x100-b050', 'RedditDataset']:
    src, dst = np.load(g + name + '/Adj_src.npy'), np.load(g + name + '/Adj_dst.npy')
    row, col = src[2:], dst            # Adj_src has 2 metadata entries; includes self-loops
    n = max(int(src[0]) + 1, int(row.max()) + 1, int(col.max()) + 1)
    a = coo_matrix((np.ones(len(row)), (row, col)), shape=(n, n)).tocsr().tocoo()
    np.savez('dataset/' + name + '.npz', num_nodes_src=n, num_nodes_dst=n, num_edges=a.nnz,
             src_li=a.row.astype(np.int64), dst_li=a.col.astype(np.int64))
    print(name, n, a.nnz)
EOF
```

## Run

Check that the GPU is idle first (`nvidia-smi`). Sharing it with another job slows the runtimes.

```bash
cd eval/kernel/spmm
CUDA_VISIBLE_DEVICES=0 python spmm_fp16_test_args.py 256 2>&1 | tee flashsparse_spmm_fp16_256.log
grep -E "^RMSE|^256-" flashsparse_spmm_fp16_256.log    # RMSE line precedes each "256-<dataset><kernel>-<ms>" line
cat ../../../result/FlashSparse/spmm/spmm_fp16_256.csv  # runtimes (ms): 16_1, 8_1, 8_1_balance, 8_1_map
```

The settings used for the sheet: partsize 32, 10 timed iterations, window 16 (16x1) or 8 (others), and `degrees` (the sparse values) = 1. A full run takes ~1 min. Compare the output with the `FlashSparse` (H100) / `A100 FlashSparse` sheets of `Tensor Core SpMM Baselines.xlsx`. For example, Reddit on H100 gives 25.07 / 16.64 / 10.23 / 10.87 ms, with RMSE 0.169 for 16x1 and 0.157 for 8x1.

**Known issue:** the `8x1_balance` RMSE (the `??` column) is wrong on most graphs (e.g. Reddit 482.9, com-Amazon 1.84). This is a bug in FlashSparse's GPU preprocessor (`FlashSparse/Block_gpu/block_kernel.cu:695`). When a row window's vector count is an exact multiple of `part*blockSize_w`, the code sizes the last partition `num_vector % (part*blockSize_w)`, which gives 0. It should be `((num_vector - 1) % (part*blockSize_w)) + 1`. The kernel itself is fine and the timings are still meaningful. We report upstream behaviour unchanged.
