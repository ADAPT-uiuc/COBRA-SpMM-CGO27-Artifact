// ---------------------------------------------------------------------------
// pareto_sweep -- exhaustive performance/error Pareto sweep for one graph.
//
// Replaces the eval_bash_pareto*.sh scheme of launching one process per config.
// The four tuning axes form a strict dependency hierarchy:
//
//   load + fp32 reference        -> depends on (graph, ordering)          ONCE
//   createBlocksStripPar         -> depends on (BM, block_density, skip)  STAGE A
//   ord_col_tiling + H2D + TMA   -> depends on STAGE A + cols_per_tile    STAGE B
//   timed kernel launch          -> depends on STAGE B + degree_threshold + accum
//
// The old script nested these exactly inverted, so every point re-paid the NFS
// load and the CPU fp32 reference. Here they are hoisted, and both TC block
// sizes (BM=128/64) and both TC accumulator types (f32/f16) are covered by one
// process -- the accumulator only changes the wgmma PTX, so it shares Stage A
// and Stage B bit-for-bit with its sibling.
//
// Usage:
//   pareto_sweep <dir/> <label> <ord|reord> <iters> <out.csv>
//                <cparts> <degts> <denss> <skips>      (comma-separated lists)
//   env COBRA_NO_DEDUP=1  disables the no-TC dedup (for validating it)
// ---------------------------------------------------------------------------
#include "src/utils/cuda_utils.h"
#include "src/utils/generate.h"
#include "src/utils/time_utils.h"
#include "src/utils/tiling.h"
#include "src/utils/verify.h"
#include "src/kernels.cu"
#include "src/tc_merge_f32.cuh"
#include "src/utils/preprocessing.h"

#include <map>
#include <tuple>
#include <vector>
#include <string>
#include <sstream>
#include <random>

#define PFLOAT16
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

// Shared kernel region: the extern "C" CSR residue kernels, the warpgroup/TMA
// helpers, SMem, the f32-accumulator wgmma and tc<>, and the tensor-map
// builders. Must stay at global scope -- the CSR kernels have C linkage and so
// cannot be namespaced.
#include "src/pareto_kernels_acc32.cuh"
// Only the f16-accumulator pieces differ: the wgmma overload (distinguished by
// uint32_t d[16][4] vs float d[16][8]) and the tc kernel, renamed tc_a16.
#include "src/pareto_kernels_acc16.cuh"

// ---------------------------------------------------------------------------
// GPU RMSE. The single-config binaries copy C back to the host and reduce with
// a *serial* loop over M*N (its OpenMP pragma is commented out) -- 627M elements
// on Products. At sweep scale that alone dominates the run, so reduce on device
// against a reference uploaded once per graph.
// ---------------------------------------------------------------------------
__global__ void rmse_kernel(const floatX* c, const float* ref, double* out, long n) {
    __shared__ double s[256];
    double acc = 0.0;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n;
         i += (long)gridDim.x * blockDim.x) {
        double d = (double)__half2float(c[i]) - (double)ref[i];
        acc += d * d;
    }
    s[threadIdx.x] = acc;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) s[threadIdx.x] += s[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out, s[0]);
}

static std::vector<int> parse_list(const std::string& s) {
    std::vector<int> v; std::stringstream ss(s); std::string t;
    while (std::getline(ss, t, ',')) if (!t.empty()) v.push_back(std::stoi(t));
    return v;
}

// Launch the TC kernel for a given block size and accumulator type.
template <int BM, int NT>
static void launch_tc(int acc, int groups, CUtensorMap* mA, CUtensorMap* mB,
                      float* dCT32, floatX* dCT, int compRowsPad, int N,
                      int compCols, int* x, int* y, int* off, cudaStream_t st) {
    constexpr int BN = 256, BK = 64, WM = 64, WN = 256, WK = 16;
    constexpr size_t sm = sizeof(SMem<BM, BN, BK>);
    // The fp32-accumulator kernel writes an fp32 partial (dCT32) so the wgmma
    // accumulator is not rounded to 16 bits on the way out; tc_a16 accumulates
    // in 16 bits already, so it keeps the 16-bit buffer -- widening it there
    // changes no digit of the result and costs bandwidth. See src/tc_merge_f32.cuh.
    if (acc == 32)
        tc<BM, BN, BK, WM, WN, WK, NT><<<groups, NT, sm, st>>>(
            dCT32, mA, mB, compRowsPad, N, compCols, x, y, off);
    else
        tc_a16<BM, BN, BK, WM, WN, WK, NT><<<groups, NT, sm, st>>>(
            dCT, mA, mB, compRowsPad, N, compCols, x, y, off);
}

template <int BM, int NT>
static void set_tc_smem_attr() {
    constexpr int BN = 256, BK = 64, WM = 64, WN = 256, WK = 16;
    cudaCheck(cudaFuncSetAttribute(tc<BM, BN, BK, WM, WN, WK, NT>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(SMem<BM, BN, BK>)));
    cudaCheck(cudaFuncSetAttribute(tc_a16<BM, BN, BK, WM, WN, WK, NT>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(SMem<BM, BN, BK>)));
}

struct Result { double rmse; double time_ms; double std_ms; };

// Everything the sweep needs that is invariant across all four axes.
struct GraphCtx {
    SM*    adj;
    int    M, N;
    float* hB;
    floatX* dB;      // fp16 B, invariant
    float* dCref;    // fp32 reference result, invariant
    floatX* dC;      // output accumulator, re-zeroed per config
    double* dErr;
    int    iters;
};

int main(int argc, char** argv) {
    if (argc < 10) {
        std::cerr << "usage: pareto_sweep <dir/> <label> <ord|reord> <iters> <out.csv>"
                     " <cparts> <degts> <denss> <skips>\n";
        return 1;
    }
    const std::string dir = argv[1], label = argv[2], ordering = argv[3];
    const int iters = std::stoi(argv[4]);
    const std::string outpath = argv[5];
    const std::vector<int> cparts = parse_list(argv[6]);
    const std::vector<int> degts  = parse_list(argv[7]);
    const std::vector<int> denss  = parse_list(argv[8]);
    const std::vector<int> skips  = parse_list(argv[9]);
    const bool no_dedup = getenv("COBRA_NO_DEDUP") != nullptr;
    const int skip_iterations = 3;

    double t_sweep0 = get_time();

    SM adj;
    double t0 = get_time();
    readSM_npy32<SM>(dir, &adj);
    const double t_load = get_time() - t0;

    const int M = adj.nrows(), N = 256, K = adj.nrows();
    const long nC = (long)M * N;

    // ---- invariants: B, fp32 reference, device-side reference --------------
    float* hB = (float*)malloc((size_t)K * N * sizeof(float));
    std::mt19937 gen(42);
    std::normal_distribution<float> distribution(0, 2);
    for (long i = 0; i < (long)K * N; i++) hB[i] = distribution(gen);

    float* hCref = (float*)malloc((size_t)M * N * sizeof(float));
    t0 = get_time();
    gSpMM(&adj, N, hB, hCref);                      // ONCE, not per config
    const double t_ref = get_time() - t0;

    float*  dB32  = nullptr; floatX* dB = nullptr;
    float*  dCref = nullptr; floatX* dC = nullptr; double* dErr = nullptr;
    cudaCheck(cudaMalloc(&dB32,  (size_t)K * N * sizeof(float)));
    cudaCheck(cudaMalloc(&dB,    (size_t)K * N * sizeof(floatX)));
    cudaCheck(cudaMalloc(&dCref, (size_t)M * N * sizeof(float)));
    cudaCheck(cudaMalloc(&dC,    (size_t)M * N * sizeof(floatX)));
    cudaCheck(cudaMalloc(&dErr,  sizeof(double)));
    cudaCheck(cudaMemcpy(dB32, hB, (size_t)K * N * sizeof(float), cudaMemcpyHostToDevice));
    f32_to_fp16_kernel<<<(int)((K * (long)N + 255) / 256), 256>>>(dB32, dB, K * N);
    cudaCheck(cudaMemcpy(dCref, hCref, (size_t)M * N * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaDeviceSynchronize());
    cudaCheck(cudaFree(dB32));
    free(hCref);

    set_tc_smem_attr<128, 256>();
    set_tc_smem_attr<64, 128>();

    FILE* out = fopen(outpath.c_str(), "w");
    fprintf(out, "graph,ordering,bm,acc,block_density,block_skip,cols_per_tile,segments,"
                 "degree_threshold,dense_blocks,residue_nnz,stage_a_s,stage_b_s,"
                 "rmse,time_ms,std_ms,dedup\n");
    fflush(out);

    // no-TC dedup cache: when no TC block is allocated the TC kernel never runs,
    // the residue is the whole matrix, and the result depends only on
    // (cols_per_tile, degree_threshold) -- collapsing block_density x skip x
    // accum x BM (384 combinations) onto one measurement.
    std::map<std::pair<int, int>, Result> noTC;

    double t_stage_a_tot = 0, t_stage_b_tot = 0;
    long rows_run = 0, rows_dedup = 0;

    const int BKc = 64;
    const int bms[2] = {128, 64};

    for (int bi = 0; bi < 2; bi++) {
      const int BM = bms[bi];
      for (int dens : denss) {
        for (int skp : skips) {
          // ---------------- STAGE A ----------------
          TCGroup* blocksDense = nullptr;
          SM blocksSparse;                       // scoped: ~CSRCMatrix -> clear()
          std::vector<int> mapRows, mapCols;
          const float blockT = 1.0f / dens;

          t0 = get_time();
          createBlocksStripPar(BM, BKc, &adj, blocksDense, &blocksSparse,
                               mapRows, mapCols, blockT, skp);
          const double t_a = get_time() - t0;
          t_stage_a_tot += t_a;

          const int compRows = mapRows.size(), compCols = mapCols.size();
          const int compRowsPad = (((compRows - 1 + BM) / BM) * BM);
          const int NUMK4BL = (((compCols - 1 + BKc) / BKc) * BKc);
          const int numDenseBlocks = blocksDense->nblocks();
          const int numDenseGroups = blocksDense->ngroups();
          const long residue_nnz = blocksSparse.nvals();

          // Stage-A device state (independent of cols_per_tile).
          floatX *dATC = nullptr, *dBT = nullptr, *dCT = nullptr;
          float*  dATC32 = nullptr;
          float*  dCT32 = nullptr;   // fp32 TC partial (acc32 path)
          int *mapRowsD = nullptr, *mapColsD = nullptr;
          int *xCoords = nullptr, *yCoords = nullptr, *tcOffsets = nullptr;
          CUtensorMap *mapA = nullptr, *mapB = nullptr;

          if (numDenseBlocks > 0) {
              int* mapRowsH = (int*)aligned_alloc(64, compRows * sizeof(int));
              std::copy(mapRows.begin(), mapRows.end(), mapRowsH);
              int* mapColsH = (int*)aligned_alloc(64, compCols * sizeof(int));
              std::copy(mapCols.begin(), mapCols.end(), mapColsH);

              cudaCheck(cudaMalloc(&dATC32, blocksDense->dataSize() * sizeof(float)));
              cudaCheck(cudaMalloc(&dATC,   blocksDense->dataSize() * sizeof(floatX)));
              cudaCheck(cudaMalloc(&dBT,    (size_t)NUMK4BL * N * sizeof(floatX)));
              cudaCheck(cudaMalloc(&dCT,    (size_t)compRowsPad * N * sizeof(floatX)));
              cudaCheck(cudaMalloc(&dCT32,  (size_t)compRowsPad * N * sizeof(float)));
              cudaCheck(cudaMalloc(&mapRowsD, compRows * sizeof(int)));
              cudaCheck(cudaMalloc(&mapColsD, compCols * sizeof(int)));
              cudaCheck(cudaMalloc(&xCoords,   numDenseGroups * sizeof(int)));
              cudaCheck(cudaMalloc(&yCoords,   numDenseBlocks * sizeof(int)));
              cudaCheck(cudaMalloc(&tcOffsets, (numDenseGroups + 1) * sizeof(int)));

              cudaCheck(cudaMemcpy(dATC32, blocksDense->data(),
                  blocksDense->dataSize() * sizeof(float), cudaMemcpyHostToDevice));
              cudaCheck(cudaMemcpy(mapRowsD, mapRowsH, compRows * sizeof(int), cudaMemcpyHostToDevice));
              cudaCheck(cudaMemcpy(mapColsD, mapColsH, compCols * sizeof(int), cudaMemcpyHostToDevice));
              cudaCheck(cudaMemcpy(xCoords, blocksDense->x_ptr(), numDenseGroups * sizeof(int), cudaMemcpyHostToDevice));
              cudaCheck(cudaMemcpy(yCoords, blocksDense->y_ptr(), numDenseBlocks * sizeof(int), cudaMemcpyHostToDevice));
              cudaCheck(cudaMemcpy(tcOffsets, blocksDense->offset_ptr(),
                  (numDenseGroups + 1) * sizeof(int), cudaMemcpyHostToDevice));
              f32_to_fp16_kernel<<<(int)((blocksDense->dataSize() + 255) / 256), 256>>>(
                  dATC32, dATC, blocksDense->dataSize());

              // dBT padding rows are never written by transpose_map but are pulled
              // into shared memory by the TMA, and 0 * NaN = NaN -- zero it all.
              cudaCheck(cudaMemset(dBT, 0, (size_t)NUMK4BL * N * sizeof(floatX)));
              cudaCheck(cudaMemset(dCT, 0, (size_t)compRowsPad * N * sizeof(floatX)));
              cudaCheck(cudaMemset(dCT32, 0, (size_t)compRowsPad * N * sizeof(float)));
              transpose_map<<<compCols, 256>>>(dB, dBT, compCols, N, NUMK4BL, mapColsD);
              cudaCheck(cudaDeviceSynchronize());

              // Tensor maps depend only on Stage A; build once here. Both
              // accumulator kernels take them as arguments, so one copy serves.
              if (BM == 128) mapA = allocate_tensorMap<128, 64>(dATC, numDenseBlocks, 1);
              else           mapA = allocate_tensorMap<64, 64>(dATC, numDenseBlocks, 1);
              mapB = allocate_tensorMap<256, 64>(dBT, N / 256, NUMK4BL / 64);
              cudaCheck(cudaDeviceSynchronize());
              free(mapRowsH); free(mapColsH);
          }

          for (int cpart : cparts) {
            // ---------------- STAGE B ----------------
            const int segments = (M - 1 + cpart) / cpart;
            const long noffsets = (long)(blocksSparse.nrows() + 1) * segments;
            const long nsvals = blocksSparse.nvals();

            // If this Stage A produced no TC blocks and we have already measured
            // this (cpart, degt), replay the cached row instead of re-running.
            const bool cacheable = (numDenseBlocks == 0) && !no_dedup;
            bool all_cached = cacheable;
            if (cacheable)
                for (int dt : degts)
                    if (!noTC.count({cpart, dt})) { all_cached = false; break; }

            if (all_cached) {
                for (int dt : degts) {
                    const Result& r = noTC[{cpart, dt}];
                    for (int acc : {32, 16}) {
                        fprintf(out, "%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%ld,%.6f,%.6f,%.8g,%.6f,%.6f,1\n",
                                label.c_str(), ordering.c_str(), BM, acc, dens, skp, cpart,
                                segments, dt, 0, residue_nnz, t_a, 0.0,
                                r.rmse, r.time_ms, r.std_ms);
                        rows_dedup++;
                    }
                }
                fflush(out);
                continue;
            }

            t0 = get_time();
            int*   total_offsets = (int*)aligned_alloc(64, noffsets * sizeof(int));
            int*   total_cols    = (int*)aligned_alloc(64, std::max(1L, nsvals) * sizeof(int));
            float* total_vals    = (float*)aligned_alloc(64, std::max(1L, nsvals) * sizeof(float));
            int*   total_bounds  = (int*)aligned_alloc(64, 2 * segments * sizeof(int));
            ord_col_tiling_torch_eq(cpart, total_offsets, total_cols, total_vals,
                                    total_bounds, &blocksSparse);

            float*  dA32 = nullptr; floatX* dA = nullptr;
            int *dCols = nullptr, *dOffsets = nullptr;
            cudaCheck(cudaMalloc(&dA32,     std::max(1L, nsvals) * sizeof(float)));
            cudaCheck(cudaMalloc(&dA,       std::max(1L, nsvals) * sizeof(floatX)));
            cudaCheck(cudaMalloc(&dCols,    std::max(1L, nsvals) * sizeof(int)));
            cudaCheck(cudaMalloc(&dOffsets, noffsets * sizeof(int)));
            cudaCheck(cudaMemcpy(dA32,  total_vals, nsvals * sizeof(float), cudaMemcpyHostToDevice));
            cudaCheck(cudaMemcpy(dCols, total_cols, nsvals * sizeof(int), cudaMemcpyHostToDevice));
            cudaCheck(cudaMemcpy(dOffsets, total_offsets, noffsets * sizeof(int), cudaMemcpyHostToDevice));
            if (nsvals > 0)
                f32_to_fp16_kernel<<<(int)((nsvals + 255) / 256), 256>>>(dA32, dA, nsvals);
            cudaCheck(cudaDeviceSynchronize());
            const double t_b = get_time() - t0;
            t_stage_b_tot += t_b;

            const int nrows = M;

            // ---------------- STAGE C: free axes ----------------
            for (int acc : {32, 16}) {
              // With no TC block the accumulator type is unreachable, so acc16
              // is bit-identical to acc32 -- replay it rather than re-measure.
              const bool replay_acc = (numDenseBlocks == 0 && acc == 16 && !no_dedup);
              for (int dt : degts) {
                if (replay_acc) {
                    const Result& r = noTC[{cpart, dt}];
                    fprintf(out, "%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%ld,%.6f,%.6f,%.8g,%.6f,%.6f,1\n",
                            label.c_str(), ordering.c_str(), BM, acc, dens, skp, cpart,
                            segments, dt, 0, residue_nnz, t_a, t_b, r.rmse, r.time_ms, r.std_ms);
                    rows_dedup++;
                    continue;
                }
                cudaEvent_t ev0, ev1;
                cudaCheck(cudaEventCreate(&ev0));
                cudaCheck(cudaEventCreate(&ev1));
                std::vector<float> times;
                double rmse = -1.0;

                cudaCheck(cudaMemset(dC, 0, (size_t)M * N * sizeof(floatX)));

                for (int i = 0; i < iters + skip_iterations; i++) {
                    cudaEventRecord(ev0);
                    cudaStream_t s1, s2;
                    if (numDenseBlocks > 0) {
                        cudaStreamCreate(&s2);
                        if (BM == 128)
                            launch_tc<128, 256>(acc, numDenseGroups, mapA, mapB, dCT32, dCT,
                                compRowsPad, N, compCols, xCoords, yCoords, tcOffsets, s2);
                        else
                            launch_tc<64, 128>(acc, numDenseGroups, mapA, mapB, dCT32, dCT,
                                compRowsPad, N, compCols, xCoords, yCoords, tcOffsets, s2);
                    }
                    cudaStreamCreate(&s1);
                    for (int sgi = 0; sgi < segments; sgi++) {
                        const int sv = total_bounds[sgi * 2];
                        dim3 g(((int)(nrows - 1) / 8) + 1, (int)N / 256), b(32, 8);
                        if (dt > 2048)
                            default_function_kernel256_fp16_vld_local<<<g, b, 0, s1>>>(
                                dC, &dOffsets[(long)sgi * (nrows + 1)], &dA[sv], dB,
                                &dCols[sv], nrows, N);
                        else
                            default_function_kernel256_fp16_vld_dyn<<<g, b, 0, s1>>>(
                                dC, &dOffsets[(long)sgi * (nrows + 1)], &dA[sv], dB,
                                &dCols[sv], nrows, N, dt);
                    }
                    cudaStreamSynchronize(s1);
                    if (numDenseBlocks > 0) {
                        cudaStreamSynchronize(s2);
                        dim3 ga(compRows), ba(256);
                        if (acc == 32)
                            inplace_addT_map_f32<<<ga, ba>>>(dC, dCT32, M, compRowsPad, mapRowsD);
                        else
                            inplace_addT_map<<<ga, ba>>>(dC, dCT, M, compRowsPad, mapRowsD);
                    }
                    cudaEventRecord(ev1);
                    cudaEventSynchronize(ev1);
                    cudaCheck(cudaDeviceSynchronize());
                    cudaCheck(cudaGetLastError());

                    float ms = 0.f;
                    cudaEventElapsedTime(&ms, ev0, ev1);
                    if (i > skip_iterations) times.push_back(ms);

                    // Streams are created inside the timed region (they are part
                    // of the dual-stream overhead the single-config binaries
                    // measure) but must be destroyed here -- 13 per config would
                    // otherwise leak ~800k handles over a full sweep.
                    cudaStreamDestroy(s1);
                    if (numDenseBlocks > 0) cudaStreamDestroy(s2);

                    if (i == 0) {   // RMSE from the first iteration, as upstream
                        double zero = 0.0;
                        cudaCheck(cudaMemcpy(dErr, &zero, sizeof(double), cudaMemcpyHostToDevice));
                        rmse_kernel<<<1024, 256>>>(dC, dCref, dErr, nC);
                        double se = 0.0;
                        cudaCheck(cudaMemcpy(&se, dErr, sizeof(double), cudaMemcpyDeviceToHost));
                        rmse = std::sqrt(se / (double)nC);
                    }
                }
                cudaEventDestroy(ev0); cudaEventDestroy(ev1);

                const double mean = calc_mean(times), sd = calc_std(times);
                fprintf(out, "%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%ld,%.6f,%.6f,%.8g,%.6f,%.6f,0\n",
                        label.c_str(), ordering.c_str(), BM, acc, dens, skp, cpart,
                        segments, dt, numDenseBlocks, residue_nnz, t_a, t_b, rmse, mean, sd);
                rows_run++;
                if (numDenseBlocks == 0 && !noTC.count({cpart, dt}))
                    noTC[{cpart, dt}] = Result{rmse, mean, sd};
              }
            }
            fflush(out);

            cudaCheck(cudaFree(dA32)); cudaCheck(cudaFree(dA));
            cudaCheck(cudaFree(dCols)); cudaCheck(cudaFree(dOffsets));
            free(total_offsets); free(total_cols); free(total_vals); free(total_bounds);
          }

          if (numDenseBlocks > 0) {
              cudaCheck(cudaFree(dATC32)); cudaCheck(cudaFree(dATC));
              cudaCheck(cudaFree(dBT));    cudaCheck(cudaFree(dCT));
              if (dCT32) cudaCheck(cudaFree(dCT32));
              cudaCheck(cudaFree(mapRowsD)); cudaCheck(cudaFree(mapColsD));
              cudaCheck(cudaFree(xCoords)); cudaCheck(cudaFree(yCoords));
              cudaCheck(cudaFree(tcOffsets));
              cudaCheck(cudaFree(mapA)); cudaCheck(cudaFree(mapB));
          }
          // TCGroup has no destructor and its four arrays come from aligned_alloc.
          free(blocksDense->x_ptr()); free(blocksDense->y_ptr());
          free(blocksDense->offset_ptr()); free(blocksDense->data());
          delete blocksDense;
        }
      }
    }

    fclose(out);
    const double t_total = get_time() - t_sweep0;
    fprintf(stderr, "[sweep] %s %s: load=%.2fs ref=%.2fs stageA=%.2fs stageB=%.2fs "
                    "total=%.2fs rows_run=%ld rows_dedup=%ld\n",
            label.c_str(), ordering.c_str(), t_load, t_ref,
            t_stage_a_tot, t_stage_b_tot, t_total, rows_run, rows_dedup);
    return 0;
}
