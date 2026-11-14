// fp32 CSR SpMM (our default_function_kernel64_loc, as in cuda_csr_32.cu) on a graph.
// Usage: csr_f32_graph <matrix_dir> <iters>. Prints rmse_vs_cpu,mean_ms,std_ms.
#include "src/utils/cuda_utils.h"
#include "src/utils/generate.h"
#include "src/utils/time_utils.h"
#include "src/utils/verify.h"
#include "src/kernels.cu"
#include <random>
typedef int ind1_t; typedef int ind2_t; typedef float val_t;
typedef CSRCMatrix<ind1_t, ind2_t, val_t> SM;
int main(int argc, char **argv) {
    SM adj; readSM_npy32<SM>(argv[1], &adj);
    // COBRA_REPORT_MEM=1: report the device memory this run holds (appendix memory figure).
    size_t memFree0 = 0, memTotal = 0;
    if (getenv("COBRA_REPORT_MEM")) { cudaFree(0); cudaMemGetInfo(&memFree0, &memTotal); }
    const int iters = std::stoi(argv[2]), skip = 3, N = 256;
    const int M = adj.nrows(); const long long nnz = adj.nvals();
    std::vector<float> hB((size_t)M * N), hC((size_t)M * N, 0.f);
    std::mt19937 gen(42); std::normal_distribution<float> dist(0, 2);
    for (auto &x : hB) x = dist(gen);
    float *dA, *dB, *dC; int *dCols, *dOff;
    cudaCheck(cudaMalloc(&dA, nnz * sizeof(float))); cudaCheck(cudaMalloc(&dCols, nnz * sizeof(int)));
    cudaCheck(cudaMalloc(&dOff, (M + 1) * sizeof(int)));
    cudaCheck(cudaMalloc(&dB, (size_t)M * N * sizeof(float))); cudaCheck(cudaMalloc(&dC, (size_t)M * N * sizeof(float)));
    cudaMemcpy(dA, adj.vals_ptr(), nnz * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dCols, adj.ids_ptr(), nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dOff, adj.offset_ptr(), (M + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB.data(), (size_t)M * N * sizeof(float), cudaMemcpyHostToDevice);
    std::vector<float> t;
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < iters + skip; i++) {
        cudaMemset(dC, 0, (size_t)M * N * sizeof(float));
        cudaStream_t s1;
        cudaEventRecord(a);
        cudaStreamCreate(&s1);          // inside the timed region, as in cuda_csr_32.cu and e_cobra_*
        dim3 g(((M - 1) / 8) + 1, N / 64), blk(32, 8);
        default_function_kernel64_loc<<<g, blk, 0, s1>>>(dC, dOff, dA, dB, dCols, M, N);
        cudaEventRecord(b); cudaEventSynchronize(b);
        cudaCheck(cudaDeviceSynchronize()); cudaStreamDestroy(s1);
        float ms; cudaEventElapsedTime(&ms, a, b);
        if (i >= skip) t.push_back(ms);
    }
    cudaMemcpy(hC.data(), dC, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost);
    double se = 0; const int *off = adj.offset_ptr(), *ids = adj.ids_ptr(); const float *v = adj.vals_ptr();
#pragma omp parallel for reduction(+:se)
    for (int r = 0; r < M; r++) {
        std::vector<double> acc(N, 0.0);
        for (int e = off[r]; e < off[r + 1]; e++) for (int j = 0; j < N; j++) acc[j] += (double)v[e] * hB[(size_t)ids[e] * N + j];
        for (int j = 0; j < N; j++) { double d = acc[j] - hC[(size_t)r * N + j]; se += d * d; }
    }
    double m = 0, sd = 0; for (float x : t) m += x; m /= t.size(); for (float x : t) sd += (x - m) * (x - m);
    if (getenv("COBRA_REPORT_MEM")) {
        size_t memFree1 = 0; cudaDeviceSynchronize(); cudaMemGetInfo(&memFree1, &memTotal);
        fprintf(stderr, "mem_bytes=%zu\n", memFree0 - memFree1);
    }
    printf("%g,%g,%g\n", std::sqrt(se / ((double)M * N)), m, std::sqrt(sd / t.size()));
}
