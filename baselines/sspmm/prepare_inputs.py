# Build SSpMM inputs from gala_npy: CVSE (v=8) .smtx, 0/1 values mask, FP16 hB.
# usage: python prepare_inputs.py <gala_npy_dir> <SSpMM_repo_dir> <out_dir> [dataset ...]
import os, sys
import numpy as np
from scipy.sparse import coo_matrix

gala, repo, out = sys.argv[1], sys.argv[2], sys.argv[3]
datasets = sys.argv[4:] or ["PubmedGraphDataset", "com-Amazon", "ogbn-arxiv", "mycielskian17",
                            "com-LiveJournal", "ogbn-products", "packing-500x100x100-b050", "RedditDataset"]
sys.path.insert(0, os.path.join(repo, "RowMerge"))
import sparse_matrix_format

VEC_LEN, N = 8, 256
for d in ["smtx", "smtx_v8", "values_v8", "dense"]:
    os.makedirs(os.path.join(out, d), exist_ok=True)

for name in datasets:
    print(f"{name}...", flush=True)
    # 1. COO from npy (Adj_src has 2 metadata entries, the first is num_nodes - 1); includes self-loops
    src = np.load(os.path.join(gala, name, "Adj_src.npy"))
    dst = np.load(os.path.join(gala, name, "Adj_dst.npy"))
    row, col = src[2:], dst
    n = max(int(src[0]) + 1, int(row.max()) + 1, int(col.max()) + 1)
    mat = coo_matrix((np.ones(len(row), dtype=np.float32), (row, col)), shape=(n, n)).tocsr()

    # 2. raw CSR .smtx
    raw = os.path.join(out, "smtx", f"{name}.smtx")
    with open(raw, "w") as f:
        f.write(f"{n}, {n}, {mat.nnz}\n")
        f.write(" ".join(str(x) for x in mat.indptr) + "\n")
        f.write(" ".join(str(x) for x in mat.indices) + "\n")

    # 3. CVSE .smtx + values mask (1 where the original sub-row has the column, 0 for CVSE padding)
    m0 = sparse_matrix_format.sparse_matrix(raw)
    M = m0.M
    row_cols = [set(int(c) for c in m0.colInd[m0.rowPtr[r]:m0.rowPtr[r + 1]]) for r in range(M)]
    m1 = sparse_matrix_format.CVSE(M, m0.N, m0.nnz, m0.colInd_list_array(), VEC_LEN)
    m1.CVSE_out(os.path.join(out, "smtx_v8", f"{name}.smtx"))
    values = np.zeros(m1.num_vec * VEC_LEN, dtype=np.float16)
    for vi in range(m1.num_vec_row):
        for j in range(m1.vec_row_ptr[vi], m1.vec_row_ptr[vi + 1]):
            c = m1.vec_colInd_list[j]
            for v in range(VEC_LEN):
                r = vi * VEC_LEN + v
                if r < M and c in row_cols[r]:
                    values[j * VEC_LEN + v] = 1.0
    values.tofile(os.path.join(out, "values_v8", f"{name}_values.bin"))

    # 4. dense hB -> FP16, zero-padded to the K in the CVSE header
    with open(os.path.join(out, "smtx_v8", f"{name}.smtx")) as f:
        K = int(f.readline().split(",")[1])
    hB = np.load(os.path.join(gala, name, "hB.npy")).reshape(-1, N).astype(np.float16)
    if hB.shape[0] < K:
        hB = np.vstack([hB, np.zeros((K - hB.shape[0], N), dtype=np.float16)])
    hB.tofile(os.path.join(out, "dense", f"{name}_hB.bin"))
    print(f"  {n}x{n}, nnz={mat.nnz}, num_vec={m1.num_vec}", flush=True)
