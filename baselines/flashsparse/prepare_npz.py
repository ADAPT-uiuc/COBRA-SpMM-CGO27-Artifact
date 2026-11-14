#!/usr/bin/env python3
"""Convert the matrices to FlashSparse's .npz input (self-loops included).
Usage: prepare_npz.py <data_dir> <out_dir> [matrix ...]"""
import os, sys
import numpy as np
from scipy.sparse import coo_matrix

data, out = sys.argv[1], sys.argv[2]
names = sys.argv[3:] or ['PubmedGraphDataset', 'com-Amazon', 'ogbn-arxiv', 'mycielskian17',
                         'com-LiveJournal', 'ogbn-products', 'packing-500x100x100-b050', 'RedditDataset']
os.makedirs(out, exist_ok=True)
for name in names:
    dst_file = os.path.join(out, name + '.npz')
    if os.path.exists(dst_file):
        continue
    src = np.load(os.path.join(data, name, 'Adj_src.npy'))
    dst = np.load(os.path.join(data, name, 'Adj_dst.npy'))
    row, col = src[2:], dst            # Adj_src has 2 metadata entries; includes self-loops
    n = max(int(src[0]) + 1, int(row.max()) + 1, int(col.max()) + 1)
    a = coo_matrix((np.ones(len(row)), (row, col)), shape=(n, n)).tocsr().tocoo()
    np.savez(dst_file, num_nodes_src=n, num_nodes_dst=n, num_edges=a.nnz,
             src_li=a.row.astype(np.int64), dst_li=a.col.astype(np.int64))
    print(name, n, a.nnz, flush=True)
