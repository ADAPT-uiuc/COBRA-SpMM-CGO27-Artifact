// Reorders a matrix with the approximate native Louvain and writes the result in
// the format readSM_npy32 reads: Adj_src.npy (uint32 [n, n, src...]), Adj_dst.npy,
// and perm.npy (new position -> old vertex). Node-indexed files are permuted
// separately by apply_perm.py.
// Usage: reorder_native <in_dir> <out_dir> [--calib cobra_calib.conf] [--time-only]
//   --time-only  print the timing line and stop; nothing is written (for run_preprocessing.sh)
#include "src/utils/cuda_utils.h"
#include "src/utils/generate.h"
#include "src/utils/time_utils.h"
#include <thrust/copy.h>
#include <thrust/reduce.h>
#include "src/utils/louvain_gpu.cuh"
#include <fstream>
#include <iostream>
#include <sstream>
#include <sys/stat.h>

typedef int ind1_t;
typedef int ind2_t;
typedef float val_t;
typedef CSRCMatrix<ind1_t, ind2_t, val_t> SM;

static double gammaFrom(const std::string &path) {
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line))
        if (line.rfind("gamma=", 0) == 0) return std::stod(line.substr(6));
    std::cerr << "no gamma in " << path << "\n";
    std::exit(2);
}

int main(int argc, char **argv) {
    if (argc < 3) { std::cerr << "usage: see the file header\n"; return 2; }
    std::string in = argv[1], out = argv[2], calib = "cobra_calib.conf";
    bool timeOnly = false;
    for (int i = 3; i < argc; ++i) {
        if (std::string(argv[i]) == "--calib" && i + 1 < argc) calib = argv[++i];
        else if (std::string(argv[i]) == "--time-only") timeOnly = true;
    }
    const double gamma = gammaFrom(calib);

    SM adj;
    readSM_npy32<SM>(in, &adj);
    const int n = adj.nrows();
    const long long nnz = adj.nvals();
    lgpu::Options opt = lgpu::presetFor(n, nnz, gamma);

    int *dOff, *dIds;
    LG_CHECK(cudaMalloc(&dOff, (n + 1) * sizeof(int)));
    LG_CHECK(cudaMalloc(&dIds, nnz * sizeof(int)));
    LG_CHECK(cudaMemcpy(dOff, adj.offset_ptr(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    LG_CHECK(cudaMemcpy(dIds, adj.ids_ptr(), nnz * sizeof(int), cudaMemcpyHostToDevice));

    lgpu::Stats st;
    lgpu::Result r = lgpu::reorder(dOff, dIds, n, nnz, opt, st);
    std::printf("%s n=%d nnz=%lld preset=%s total_ms=%.2f levels=%d iters=%d communities=%d\n",
                in.c_str(), n, nnz, opt.sampleCap ? "csr-only" : "tc", st.total * 1e3, st.levels,
                st.iters, st.communities);
    if (timeOnly) return 0;

    mkdir(out.c_str(), 0775);
    std::vector<int> order(n), off(n + 1), col(nnz);
    LG_CHECK(cudaMemcpy(order.data(), r.order, n * sizeof(int), cudaMemcpyDeviceToHost));
    LG_CHECK(cudaMemcpy(off.data(), r.offsets, (n + 1) * sizeof(int), cudaMemcpyDeviceToHost));
    LG_CHECK(cudaMemcpy(col.data(), r.columns, nnz * sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<long long> perm(order.begin(), order.end());
    std::vector<unsigned> src(nnz + 2);
    src[0] = n; src[1] = n;
#pragma omp parallel for schedule(static)
    for (int v = 0; v < n; v++)
        for (int e = off[v]; e < off[v + 1]; e++) src[e + 2] = v;
    lgpu::saveNpy(out + "/perm.npy", "<i8", perm.data(), perm.size());
    lgpu::saveNpy(out + "/Adj_src.npy", "<u4", src.data(), src.size());
    lgpu::saveNpy(out + "/Adj_dst.npy", "<u4", (unsigned *)col.data(), col.size());
    return 0;
}
