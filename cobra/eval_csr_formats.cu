// Comparison of CUDA-core (non-Tensor-Core) SpMM across sparse formats:
//   CSR (COBRA's residue format)  vs  COO  vs  ELL.
// Same dense-side implementation (fp16, N=256, warp-per-work-item, __half2
// vectorized loads) so any runtime difference is due to the sparse format.
// Reports, per format: memory footprint, format-build (preprocessing) time,
// kernel runtime (avg over `iters`, ms), std, and RMSE vs a CPU fp32 reference.
//
// Usage: ./eval_csr_formats <matrix_dir/> [num_iters=100] [N=256]
//
// This is the empirical backing for the paper's A-Q1 argument (CSR is the
// strongest format for the sparse, long-tailed residue COBRA sends to CUDA
// cores; ELL suffers padding blowup, COO forces atomic reductions).

#include "src/utils/cuda_utils.h"
#include "src/utils/generate.h"
#include "src/utils/time_utils.h"
#include "src/utils/verify.h"
#include "src/kernels.cu"
#include "src/kernels_coo_ell.cuh"
#include "src/kernels_bcsr.cuh"

#include <vector>
#include <string>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <utility>
#include <type_traits>

typedef int   ind1_t;
typedef int   ind2_t;
typedef long  lab_t;
typedef float val_t;
typedef __half floatX;
typedef CSRCMatrix<ind1_t, ind2_t, val_t> SM;

// RMSE of a device fp16 result against the host fp32 reference.
static double rmse_vs_ref(const __half *dC, const float *hCref, int M, int N,
                          std::vector<__half> &hbuf) {
    cudaMemcpy(hbuf.data(), dC, (size_t)M * N * sizeof(__half),
               cudaMemcpyDeviceToHost);
    double sq = 0.0;
    for (long long e = 0; e < (long long)M * N; e++) {
        double diff = (double)__half2float(hbuf[e]) - (double)hCref[e];
        sq += diff * diff;
    }
    return std::sqrt(sq / ((double)M * N));
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <matrix_dir/> [iters=100] [N=256]\n", argv[0]);
        return 1;
    }
    std::string dir = argv[1];
    int iters = (argc > 2) ? std::atoi(argv[2]) : 100;
    int N     = (argc > 3) ? std::atoi(argv[3]) : 256;
    int skip  = 5;
    if (N % 256 != 0) { std::fprintf(stderr, "N must be a multiple of 256\n"); return 1; }

    SM adj;
    readSM_npy32<SM>(dir, &adj);
    const int M = adj.nrows(), K = adj.nrows();
    const long long nnz = adj.nvals();
    const int *off = adj.offset_ptr();
    const int *ids = adj.ids_ptr();
    std::printf("matrix: %s\n  rows=%d  nnz=%lld  N=%d  iters=%d\n",
                dir.c_str(), M, nnz, N, iters);

    // -------- dense B (fp32 -> fp16), CPU fp32 reference --------
    std::vector<float> hB((size_t)K * N), hCref((size_t)M * N, 0.0f);
    std::mt19937 gen(42);
    std::normal_distribution<float> dist(0, 2);
    for (auto &x : hB) x = dist(gen);

    gSpMM(&adj, N, hB.data(), hCref.data());  // fp32 CPU reference

    float *dB32; __half *dB;
    cudaCheck(cudaMalloc(&dB32, (size_t)K * N * sizeof(float)));
    cudaCheck(cudaMalloc(&dB,   (size_t)K * N * sizeof(__half)));
    cudaMemcpy(dB32, hB.data(), (size_t)K * N * sizeof(float), cudaMemcpyHostToDevice);
    f32_to_fp16_kernel<<<((size_t)K * N + 255) / 256, 256>>>(dB32, dB, K * N);

    // -------- CSR device arrays --------
    float *dA32; __half *dA; int *dCols, *dOffsets;
    cudaCheck(cudaMalloc(&dA32, nnz * sizeof(float)));
    cudaCheck(cudaMalloc(&dA,   nnz * sizeof(__half)));
    cudaCheck(cudaMalloc(&dCols, nnz * sizeof(int)));
    cudaCheck(cudaMalloc(&dOffsets, (M + 1) * sizeof(int)));
    cudaMemcpy(dA32, adj.vals_ptr(), nnz * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dCols, ids, nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dOffsets, off, (M + 1) * sizeof(int), cudaMemcpyHostToDevice);
    f32_to_fp16_kernel<<<(nnz + 255) / 256, 256>>>(dA32, dA, nnz);

    __half *dC; cudaCheck(cudaMalloc(&dC, (size_t)M * N * sizeof(__half)));
    std::vector<__half> hbuf((size_t)M * N);

    // max row length (= max node degree) drives ELL padding.
    int maxrl = 0;
    for (int r = 0; r < M; r++) maxrl = std::max(maxrl, off[r + 1] - off[r]);

    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    auto zeroC = [&]() { cudaMemset(dC, 0, (size_t)M * N * sizeof(__half)); };
    dim3 blk(32, 8);

    std::printf("\n%-6s %10s %12s %12s %12s %14s\n",
                "fmt", "mem(GB)", "preproc(ms)", "time(ms)", "std", "RMSE");

    auto report = [&](const char *name, double memGB, double preMs,
                      std::vector<float> &t, double rmse) {
        std::printf("%-6s %10.3f %12.2f %12.4f %12.4f %14.6g\n",
                    name, memGB, preMs, calc_mean(t), calc_std(t), rmse);
    };

    // ============================ CSR ============================
    {
        double memGB = (nnz * (sizeof(int) + sizeof(__half)) +
                        (double)(M + 1) * sizeof(int)) / 1e9;
        std::vector<float> t;
        double rmse = 0; bool first = true;
        for (int i = 0; i < iters + skip; i++) {
            if (first) zeroC();
            cudaEventRecord(s);
            dim3 grid(((M - 1) / 8) + 1, N / 256);
            default_function_kernel256_fp16_vld<<<grid, blk>>>(
                dC, dOffsets, dA, dB, dCols, M, N);
            cudaEventRecord(e); cudaEventSynchronize(e);
            float ms; cudaEventElapsedTime(&ms, s, e);
            if (i >= skip) t.push_back(ms);
            if (first) { rmse = rmse_vs_ref(dC, hCref.data(), M, N, hbuf); first = false; }
        }
        report("CSR", memGB, 0.0, t, rmse);
    }

    // ============================ COO ============================
    // Reuses CSR values (dA) and column ids (dCols); only a row-index array is
    // new. Build + copy time is the format-conversion (preprocessing) cost.
    {
        double t0 = get_time();
        std::vector<int> hRows(nnz);
        for (int r = 0; r < M; r++)
            for (int k = off[r]; k < off[r + 1]; k++) hRows[k] = r;
        int *dRows; cudaCheck(cudaMalloc(&dRows, nnz * sizeof(int)));
        cudaMemcpy(dRows, hRows.data(), nnz * sizeof(int), cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        double preMs = (get_time() - t0) * 1e3;

        double memGB = (nnz * (2.0 * sizeof(int) + sizeof(__half))) / 1e9;
        std::vector<float> t;
        double rmse = 0; bool first = true;
        for (int i = 0; i < iters + skip; i++) {
            zeroC();  // COO atomics accumulate into C
            cudaEventRecord(s);
            dim3 grid((unsigned)(((nnz - 1) / 8) + 1), N / 256);
            coo_kernel256_fp16_vld<<<grid, blk>>>(
                dC, dRows, dCols, dA, dB, nnz, N);
            cudaEventRecord(e); cudaEventSynchronize(e);
            float ms; cudaEventElapsedTime(&ms, s, e);
            if (i >= skip) t.push_back(ms);
            if (first) { rmse = rmse_vs_ref(dC, hCref.data(), M, N, hbuf); first = false; }
        }
        report("COO", memGB, preMs, t, rmse);
        cudaFree(dRows);
    }

    // ============================ ELL ============================
    // Column-major, zero-padded to maxrl. Guard against padding blowup.
    {
        double ellBytes = (double)maxrl * M * (sizeof(int) + sizeof(__half));
        double memGB = ellBytes / 1e9;
        const double budgetGB = 40.0;
        std::printf("ELL    maxrl(max degree)=%d  ->  %.3f GB padded storage\n",
                    maxrl, memGB);
        if (memGB > budgetGB) {
            std::printf("%-6s %10.3f %12s %12s %12s %14s\n", "ELL", memGB,
                        "SKIPPED", "SKIPPED", "-",
                        "(padding blowup > 40GB budget)");
        } else {
            double t0 = get_time();
            // Padding: col = -1 sentinel, val = 0. The optimized kernel breaks
            // on col<0 (uniform per warp -> no divergence); the naive kernel
            // clamps -1->0 and runs the full maxrl loop.
            std::vector<int>    hEllC((size_t)maxrl * M, -1);
            std::vector<__half> hEllV((size_t)maxrl * M, __float2half(0.0f));
            const float *vals = adj.vals_ptr();
            for (int r = 0; r < M; r++) {
                int len = off[r + 1] - off[r];
                for (int k = 0; k < len; k++) {
                    size_t slot = (size_t)k * M + r;           // column-major
                    hEllC[slot] = ids[off[r] + k];
                    hEllV[slot] = __float2half(vals[off[r] + k]);
                }
            }
            int *dEllC; __half *dEllV;
            cudaCheck(cudaMalloc(&dEllC, (size_t)maxrl * M * sizeof(int)));
            cudaCheck(cudaMalloc(&dEllV, (size_t)maxrl * M * sizeof(__half)));
            cudaMemcpy(dEllC, hEllC.data(), (size_t)maxrl * M * sizeof(int),
                       cudaMemcpyHostToDevice);
            cudaMemcpy(dEllV, hEllV.data(), (size_t)maxrl * M * sizeof(__half),
                       cudaMemcpyHostToDevice);
            cudaDeviceSynchronize();
            double preMs = (get_time() - t0) * 1e3;
            dim3 grid(((M - 1) / 8) + 1, N / 256);

            // optimized ELL (early exit)
            {
                std::vector<float> t;
                double rmse = 0; bool first = true;
                for (int i = 0; i < iters + skip; i++) {
                    if (first) zeroC();
                    cudaEventRecord(s);
                    ell_kernel256_fp16_vld<<<grid, blk>>>(
                        dC, dEllC, dEllV, dB, M, maxrl, N);
                    cudaEventRecord(e); cudaEventSynchronize(e);
                    float ms; cudaEventElapsedTime(&ms, s, e);
                    if (i >= skip) t.push_back(ms);
                    if (first) { rmse = rmse_vs_ref(dC, hCref.data(), M, N, hbuf); first = false; }
                }
                report("ELL", memGB, preMs, t, rmse);
            }
            // naive ELL (full maxrl padding loop) -- worst-case reference
            {
                std::vector<float> t;
                double rmse = 0; bool first = true;
                for (int i = 0; i < iters + skip; i++) {
                    if (first) zeroC();
                    cudaEventRecord(s);
                    ell_kernel256_fp16_vld_pad<<<grid, blk>>>(
                        dC, dEllC, dEllV, dB, M, maxrl, N);
                    cudaEventRecord(e); cudaEventSynchronize(e);
                    float ms; cudaEventElapsedTime(&ms, s, e);
                    if (i >= skip) t.push_back(ms);
                    if (first) { rmse = rmse_vs_ref(dC, hCref.data(), M, N, hbuf); first = false; }
                }
                report("ELLpad", memGB, preMs, t, rmse);
            }
            // row-major ELL (early exit) -- reuse the SAME device buffers,
            // just repacked row-major so per-row col/val reads are contiguous.
            {
                double tr0 = get_time();
                std::vector<int>    hC2((size_t)maxrl * M, -1);
                std::vector<__half> hV2((size_t)maxrl * M, __float2half(0.0f));
                for (int r = 0; r < M; r++) {
                    int len = off[r + 1] - off[r];
                    for (int k = 0; k < len; k++) {
                        size_t slot = (size_t)r * maxrl + k;   // row-major
                        hC2[slot] = ids[off[r] + k];
                        hV2[slot] = __float2half(vals[off[r] + k]);
                    }
                }
                cudaMemcpy(dEllC, hC2.data(), (size_t)maxrl * M * sizeof(int), cudaMemcpyHostToDevice);
                cudaMemcpy(dEllV, hV2.data(), (size_t)maxrl * M * sizeof(__half), cudaMemcpyHostToDevice);
                cudaDeviceSynchronize();
                double preRm = (get_time() - tr0) * 1e3;
                std::vector<float> t;
                double rmse = 0; bool first = true;
                for (int i = 0; i < iters + skip; i++) {
                    if (first) zeroC();
                    cudaEventRecord(s);
                    ell_kernel256_fp16_vld_rm<<<grid, blk>>>(
                        dC, dEllC, dEllV, dB, M, maxrl, N);
                    cudaEventRecord(e); cudaEventSynchronize(e);
                    float ms; cudaEventElapsedTime(&ms, s, e);
                    if (i >= skip) t.push_back(ms);
                    if (first) { rmse = rmse_vs_ref(dC, hCref.data(), M, N, hbuf); first = false; }
                }
                report("ELLrm", memGB, preRm, t, rmse);
            }
            cudaFree(dEllC); cudaFree(dEllV);
        }
    }

    // ============================ BCSR ============================
    // Block-CSR ("Block-Sparse"): R x C dense tiles, materialised whenever the
    // tile holds >= 1 non-zero. Reviewer A-Q1 names this alongside ELL and COO.
    // The quantity that decides it is the FILL RATIO: stored entries / real
    // nnz. For power-law graphs with scattered column indices a tile is nearly
    // empty, so fill (and therefore work and traffic) grows ~linearly in C.
    {
        auto run_bcsr = [&](auto Rt, auto Ct) {
            constexpr int R = decltype(Rt)::value;
            constexpr int Cb = decltype(Ct)::value;
            char name[16];
            std::snprintf(name, sizeof(name), "BCSR%dx%d", R, Cb);

            double t0 = get_time();
            const int nbrows = (M + R - 1) / R;
            // Per block row, collect the distinct block-columns it touches.
            std::vector<int> hOffs(nbrows + 1, 0);
            std::vector<int> hCols;
            std::vector<std::pair<long long, int>> flat;  // (blockIdx, slot)
            std::vector<int> bc;
            for (int br = 0; br < nbrows; br++) {
                bc.clear();
                const int r0 = br * R, r1 = std::min(M, r0 + R);
                for (int r = r0; r < r1; r++)
                    for (int k = off[r]; k < off[r + 1]; k++) bc.push_back(ids[k] / Cb);
                std::sort(bc.begin(), bc.end());
                bc.erase(std::unique(bc.begin(), bc.end()), bc.end());
                hOffs[br + 1] = hOffs[br] + (int)bc.size();
                for (int v : bc) hCols.push_back(v * Cb);
            }
            const long long nblocks = hOffs[nbrows];
            const long long cells = nblocks * (long long)R * Cb;
            const double memGB = (double)(cells * sizeof(__half) +
                                          nblocks * sizeof(int) +
                                          (nbrows + 1) * sizeof(int)) / 1e9;
            const double fill = (double)cells / (double)nnz;
            std::printf("%-8s blocks=%lld  cells=%lld  fill=%.1fx real nnz  ->  %.3f GB\n",
                        name, nblocks, cells, fill, memGB);
            const double budgetGB = 40.0;
            if (memGB > budgetGB) {
                std::printf("%-6s %10.3f %12s %12s %12s %14s\n", name, memGB,
                            "SKIPPED", "SKIPPED", "-", "(fill blowup > 40GB)");
                return;
            }
            // Scatter the values into their tiles.
            std::vector<__half> hVals((size_t)cells, __float2half(0.0f));
            const float *vals = adj.vals_ptr();
            for (int br = 0; br < nbrows; br++) {
                const int r0 = br * R, r1 = std::min(M, r0 + R);
                for (int r = r0; r < r1; r++) {
                    for (int k = off[r]; k < off[r + 1]; k++) {
                        const int bcol = (ids[k] / Cb) * Cb;
                        // binary search this block row's column list
                        const int lo = hOffs[br], hi = hOffs[br + 1];
                        const int pos = (int)(std::lower_bound(hCols.begin() + lo,
                                                               hCols.begin() + hi,
                                                               bcol) - hCols.begin());
                        const long long base = (long long)pos * R * Cb +
                                               (long long)(r - r0) * Cb +
                                               (ids[k] - bcol);
                        hVals[base] = __float2half(vals[k]);
                    }
                }
            }
            int *dBO, *dBC; __half *dBV;
            cudaCheck(cudaMalloc(&dBO, (nbrows + 1) * sizeof(int)));
            cudaCheck(cudaMalloc(&dBC, nblocks * sizeof(int)));
            cudaCheck(cudaMalloc(&dBV, cells * sizeof(__half)));
            cudaMemcpy(dBO, hOffs.data(), (nbrows + 1) * sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(dBC, hCols.data(), nblocks * sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(dBV, hVals.data(), cells * sizeof(__half), cudaMemcpyHostToDevice);
            cudaDeviceSynchronize();
            const double preMs = (get_time() - t0) * 1000.0;

            dim3 grd(((M - 1) / 8) + 1, N / 256);
            std::vector<float> t; double rmse = 0; bool first = true;
            for (int i = 0; i < iters; i++) {
                zeroC();
                cudaEventRecord(s);
                bcsr_kernel256_fp16_vld<R, Cb><<<grd, blk>>>(dC, dBO, dBC, dBV, dB, M, N);
                cudaEventRecord(e); cudaEventSynchronize(e);
                float ms; cudaEventElapsedTime(&ms, s, e);
                if (i >= skip) t.push_back(ms);
                if (first) { rmse = rmse_vs_ref(dC, hCref.data(), M, N, hbuf); first = false; }
            }
            report(name, memGB, preMs, t, rmse);
            cudaFree(dBO); cudaFree(dBC); cudaFree(dBV);
        };
        run_bcsr(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
        run_bcsr(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
        run_bcsr(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{});
    }

    cudaCheck(cudaGetLastError());
    return 0;
}
