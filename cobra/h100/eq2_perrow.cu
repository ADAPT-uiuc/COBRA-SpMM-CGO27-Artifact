// Per-row validation of Eq. 2.
//
// Eq. 2 bounds the error of accumulating n values in 16 bits by
//     eps(n) = (n - 1) * u,   u = 2^-11 for fp16,
// and COBRA's tuner inverts it to pick degree_threshold. Aggregate RMSE sweeps
// cannot test that statement directly: degree_threshold is a threshold on the
// *degree distribution*, so raising it both makes more rows lossy and raises the
// worst affected row's degree, and whole-matrix RMSE mixes the two. This binary
// measures the quantity the bound is actually about -- the error of ONE row,
// against THAT row's degree.
//
// Setup: no Tensor Cores, one full-width segment, so every non-zero goes through
// the CSR kernel whose colLim is exactly Eq. 2's knob. A values are all 1, and
// B ~ N(0, 2) i.i.d. with seed 42, matching pareto_sweep.cu. For each threshold
// t the CSR kernel accumulates rows with degree < t in 16 bits and the rest in
// fp32, so t = 1 is the floor (fp16 inputs, fp32 accumulation everywhere) and
// t > max degree makes every row lossy.
//
// Per row i it reports the RMS error over that row's 256 outputs, the RMS of the
// fp32 reference row, and sum_k |b_k| for the row (from a second reference SpMM
// against |B|), which is the denominator the (n-1)u bound is derived against.
//
//   ./eq2_perrow <matrix_dir> <out.csv> [sample_stride]
//
#include "src/utils/cuda_utils.h"
#include "src/utils/generate.h"
#include "src/utils/time_utils.h"
#include "src/utils/tiling.h"
#include "src/utils/verify.h"
#include "src/kernels.cu"

#define PFLOAT16;
typedef __half floatX;

typedef int ind1_t;
typedef int ind2_t;
typedef long lab_t;
typedef float val_t;
typedef int mask_load_t;
typedef bool mask_t;
typedef DenseMatrix<ind1_t, ind2_t, val_t> DM;
typedef DenseMatrix<ind1_t, ind2_t, lab_t> DL;
typedef DenseMatrix<ind1_t, ind2_t, mask_load_t> DBL;
typedef DenseMatrix<ind1_t, ind2_t, mask_t> DB;
typedef CSRCMatrix<ind1_t, ind2_t, val_t> SM;

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s <matrix_dir> <out.csv> [sample_stride]\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[1], outpath = argv[2];
    const int stride = (argc > 3) ? std::stoi(argv[3]) : 16;

    SM adj;
    readSM_npy32<SM>(dir, &adj);
    adj.set_all(1);                       // unit A values: sum|terms| == sum|b|

    const int M = adj.nrows(), N = 256, K = adj.nrows();
    const int *off = adj.offset_ptr();
    printf("graph %s: nrows %d nnz %d\n", dir.c_str(), M, adj.nvals());

    // ---- one full-width CSR segment, no TC -------------------------------
    const int segments = 1;
    int noffsets = M + 1, nsvals = adj.nvals();
    int *total_offsets = (int *)aligned_alloc(64, noffsets * sizeof(int));
    int *total_cols = (int *)aligned_alloc(64, (size_t)nsvals * sizeof(int));
    float *total_vals = (float *)aligned_alloc(64, (size_t)nsvals * sizeof(float));
    int *total_bounds = (int *)aligned_alloc(64, 2 * segments * sizeof(int));
    ord_col_tiling_torch_eq(M, total_offsets, total_cols, total_vals, total_bounds, &adj);

    // ---- operands and fp32 references ------------------------------------
    float *hB = (float *)malloc((size_t)K * N * sizeof(float));
    float *hBabs = (float *)malloc((size_t)K * N * sizeof(float));
    float *hCref = (float *)malloc((size_t)M * N * sizeof(float));
    float *hSabs = (float *)malloc((size_t)M * N * sizeof(float));
    floatX *hCres = (floatX *)malloc((size_t)M * N * sizeof(floatX));

    std::mt19937 gen(42);
    std::normal_distribution<float> distribution(0, 2);
    for (long i = 0; i < (long)K * N; i++) { hB[i] = distribution(gen); hBabs[i] = std::fabs(hB[i]); }

    double t0 = get_time();
    gSpMM(&adj, N, hB, hCref);            // C   = A B    (fp32 reference)
    gSpMM(&adj, N, hBabs, hSabs);         // S   = A |B|  (bound denominator)
    printf("references computed in %.2f s\n", get_time() - t0);

    // ---- device buffers ---------------------------------------------------
    floatX *dA, *dB, *dC;
    int *dCols, *dOffsets;
    cudaCheck(cudaMalloc((void **)&dA, (size_t)nsvals * sizeof(floatX)));
    cudaCheck(cudaMalloc((void **)&dCols, (size_t)nsvals * sizeof(int)));
    cudaCheck(cudaMalloc((void **)&dOffsets, (size_t)noffsets * sizeof(int)));
    cudaCheck(cudaMalloc((void **)&dB, (size_t)K * N * sizeof(floatX)));
    cudaCheck(cudaMalloc((void **)&dC, (size_t)M * N * sizeof(floatX)));

    {   // stage fp32 -> fp16 on the device, as the eval binaries do
        float *tmp;
        cudaCheck(cudaMalloc((void **)&tmp, (size_t)std::max((long)nsvals, (long)K * N) * sizeof(float)));
        // f32_to_fp16_kernel has no grid-stride loop: one thread converts one
        // element, so the grid must cover n or the tail is left uninitialised.
        auto grid = [](long long n) { return (int)((n + 255) / 256); };
        cudaCheck(cudaMemcpy(tmp, total_vals, (size_t)nsvals * sizeof(float), cudaMemcpyHostToDevice));
        f32_to_fp16_kernel<<<grid(nsvals), 256>>>(tmp, dA, (long long)nsvals);
        cudaCheck(cudaMemcpy(tmp, hB, (size_t)K * N * sizeof(float), cudaMemcpyHostToDevice));
        f32_to_fp16_kernel<<<grid((long long)K * N), 256>>>(tmp, dB, (long long)K * N);
        cudaCheck(cudaGetLastError());
        cudaCheck(cudaFree(tmp));
    }
    cudaCheck(cudaMemcpy(dCols, total_cols, (size_t)nsvals * sizeof(int), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(dOffsets, total_offsets, (size_t)noffsets * sizeof(int), cudaMemcpyHostToDevice));
    cudaCheck(cudaDeviceSynchronize());

    int maxdeg = 0;
    for (int v = 0; v < M; v++) maxdeg = std::max(maxdeg, off[v + 1] - off[v]);
    printf("max row degree %d\n", maxdeg);
    printf("sanity: A vals[0..3] = %g %g %g %g | bounds[0]=%d | Cref[0..2] = %g %g %g\n",
           total_vals[0], total_vals[1], total_vals[2], total_vals[3],
           total_bounds[0], hCref[0], hCref[1], hCref[2]);

    std::vector<int> thresholds = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
    while (!thresholds.empty() && thresholds.back() > 2 * maxdeg) thresholds.pop_back();
    thresholds.push_back(maxdeg + 1);     // every row lossy

    // floor: threshold 1 leaves every row on the fp32 accumulator, so whatever
    // error remains is fp16 input/product rounding, not accumulation.
    std::vector<double> floorErr((size_t)M, 0.0);

    FILE *out = fopen(outpath.c_str(), "w");
    fprintf(out, "threshold,row,degree,lossy,err_rms,ref_rms,sum_abs,floor_rms\n");

    for (size_t ti = 0; ti < thresholds.size(); ti++) {
        const int t = thresholds[ti];
        cudaCheck(cudaMemset(dC, 0, (size_t)M * N * sizeof(floatX)));
        dim3 g(((M - 1) / 8) + 1, N / 256), b(32, 8);
        default_function_kernel256_fp16_vld_dyn<<<g, b>>>(dC, dOffsets, dA, dB,
                                                          dCols, M, N, t);
        cudaCheck(cudaGetLastError());          // a silently failed launch would
        cudaCheck(cudaDeviceSynchronize());     // leave C at zero and look like
                                                // "error == reference magnitude"
        cudaCheck(cudaMemcpy(hCres, dC, (size_t)M * N * sizeof(floatX), cudaMemcpyDeviceToHost));

        double agg = 0.0;
        long lossy_rows = 0;
        // Per-row stats are collected in parallel and written serially below:
        // fprintf from inside the parallel region interleaves rows.
        std::vector<double> rowErr((size_t)M), rowRef((size_t)M), rowAbs((size_t)M);
#pragma omp parallel for schedule(static) reduction(+ : agg, lossy_rows)
        for (int v = 0; v < M; v++) {
            const int d = off[v + 1] - off[v];
            double se = 0.0, sr = 0.0, sa = 0.0;
            for (int j = 0; j < N; j++) {
                const long e = (long)v * N + j;
                const double diff = (double)hCref[e] - (double)__half2float(hCres[e]);
                se += diff * diff;
                sr += (double)hCref[e] * (double)hCref[e];
                sa += (double)hSabs[e];
            }
            const double err = std::sqrt(se / N);
            if (ti == 0) floorErr[v] = err;
            rowErr[v] = err; rowRef[v] = std::sqrt(sr / N); rowAbs[v] = sa / N;
            agg += se;
            if (d < t) lossy_rows++;
        }
        for (int v = 0; v < M; v += stride) {
            const int d = off[v + 1] - off[v];
            fprintf(out, "%d,%d,%d,%d,%.8g,%.8g,%.8g,%.8g\n", t, v, d, d < t ? 1 : 0,
                    rowErr[v], rowRef[v], rowAbs[v], floorErr[v]);
        }
        printf("threshold %7d: lossy rows %9ld / %d, whole-matrix RMSE %.6g\n",
               t, lossy_rows, M, std::sqrt(agg / ((double)M * N)));
        fflush(stdout);
    }
    fclose(out);
    printf("wrote %s\n", outpath.c_str());
    return 0;
}
