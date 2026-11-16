// cobra_tune.cu
// ---------------------------------------------------------------------------
// COBRA-SpMM parameter selection.
//
// Implements the two decision algorithms from the COBRA-SpMM paper
// (SpTC_Error_cp.pdf):
//
//   * Algorithm 1 - Performance Tuning  (Section 4.2)
//       Selects the non-zero reordering (x_z1), the row/column skip threshold
//       (x_c3), the block size (x_c1), whether Tensor Cores are profitable
//       (a_TC), and the column partition size (x_z2 / bstPt).
//
//   * Algorithm 2 - Error Tuning        (Section 4.3)
//       Selects the CUDA-core accumulation division (x_k2 / cudaAcc) via a
//       binary search over an analytic error model, and the TC accumulator
//       data type (x_k1 / tcAcc, fp32 vs 16-bit).
//
// As stated in the paper, COBRA "does not need to run any SpMM operation
// during tuning". This program therefore performs *no* GPU work: it only
// counts TC-allocatable non-zeros (without materialising any formatted data
// structure, mirroring the counting phase of createBlocksStripPar in
// src/utils/preprocessing.h) and evaluates the closed-form error model.
//
// The hardware-dependent thresholds alpha/beta/gamma/delta are produced once
// by cobra_calibration.cu and read here from a calibration config file.
//
// The output is the exact parameter set consumed by the parameterised
// executables (eval_cuda_param_{FP16,BF16,A16_FP16}.cu), i.e.
//     <matrix_dir> <num_iters> <cols_per_tile> <degree_threshold>
//     <block_density> <block_skip>
// plus the recommended executable (which encodes the TC accumulator type and
// whether TCs are used at all).
// ---------------------------------------------------------------------------

#include "src/utils/generate.h"      // readSM_npy32, CSR matrix type
#include "src/utils/time_utils.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <map>
#include <memory>

typedef int ind1_t;
typedef int ind2_t;
typedef float val_t;
typedef CSRCMatrix<ind1_t, ind2_t, val_t> SM;

// ---------------------------------------------------------------------------
// Calibration parameters (alpha, beta, gamma, delta) -- see Section 4.2.2 and
// cobra_calibration.cu. Defaults match the H100 numbers reported in the paper
// (delta = 1/64) so the tool still runs if no calibration file is supplied.
// ---------------------------------------------------------------------------
struct CalibParams {
    // delta: minimum fraction of a block that must be non-zero for the block
    // to be worth computing on a Tensor Core (TC/CUDA-core parity density,
    // Figure 5). H100+TMA ~ 1/64, A100 ~ 1/4.
    double delta = 1.0 / 64.0;
    // gamma: minimum average number of TC-allocatable non-zeros *per row* for
    // the dual-stream TC path to amortise its overhead (Alg. 1 line 15).
    double gamma = 8.0;
    // alpha: average-degree (nE/nM) threshold above which column partitioning
    // is profitable (Alg. 1 line 17).
    double alpha = 32.0;
    // beta: legacy column-partition divisor (partition size = nK / beta). Kept
    // for config back-compat but superseded by partition_tile below.
    double beta = 2.0;
    // partition_tile: absolute column-tile width used when partitioning is
    // enabled (partition = min(nK, partition_tile)). Set to L2_bytes/(N*dtype)
    // so each segment's dense-B slice (tile*N*dtype) fits the L2 cache -- the
    // property that actually governs partition benefit. A fixed divisor (beta)
    // instead lands on data-dependent runtime bumps (e.g. nK/2 for Reddit); the
    // L2-fit width is both principled and measured-best for Reddit and Myciel.
    // Default = 0.8 * H100-NVL 60MB L2 / (256*2 bytes fp16).
    double partitionTile = 98304.0;
    // reuse_cutoff (rho): when no ordering can enable TCs, keep the original order
    // if at least this fraction of non-zeros reuse a dense-input row still held
    // in L2 (see reorderPreCheck). cobra_calib measures it; this default is used
    // only when the calibration file has no value.
    double reuseCutoff = 0.6;
    // omega (Alg. 1): the device memory limit, in bytes. A plan is rejected if its TC
    // blocks need omega or more (see tcPlanBytes). cobra_calib writes the device's total
    // memory; 0 = not in the file, so main() queries the device instead.
    double omega = 0.0;
    std::string device = "unknown";
};

// Alg. 1's mem: the device memory a plan's TC blocks take, nB * bl.x * bl.y cells. At its
// peak, formatting holds each cell twice, as fp32 (written by formatOnGpu) and as the 16-bit
// copy the TC kernel reads, so 6 bytes per cell.
static double tcPlanBytes(long long nBlocks, double cellsPerBlock) {
    return (double)nBlocks * cellsPerBlock * (double)(sizeof(float) + 2);
}

static bool loadCalib(const std::string &path, CalibParams &c) {
    std::ifstream in(path);
    if (!in.is_open()) return false;
    std::string line;
    while (std::getline(in, line)) {
        // strip comments / whitespace
        auto hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        std::stringstream ss(line);
        std::string key;
        if (!std::getline(ss, key, '=')) continue;
        std::string val;
        if (!std::getline(ss, val)) continue;
        auto trim = [](std::string &s) {
            size_t a = s.find_first_not_of(" \t\r\n");
            size_t b = s.find_last_not_of(" \t\r\n");
            s = (a == std::string::npos) ? "" : s.substr(a, b - a + 1);
        };
        trim(key);
        trim(val);
        if (key == "delta") c.delta = std::stod(val);
        else if (key == "gamma") c.gamma = std::stod(val);
        else if (key == "alpha") c.alpha = std::stod(val);
        else if (key == "beta") c.beta = std::stod(val);
        else if (key == "partition_tile") c.partitionTile = std::stod(val);
        else if (key == "reuse_cutoff") c.reuseCutoff = std::stod(val);
        else if (key == "omega") c.omega = std::stod(val);
        else if (key == "device") c.device = val;
    }
    return true;
}

// ---------------------------------------------------------------------------
// countNNZs(delta, sp, (blockRows, blockColumns), skip)
//
// Counts the number of TC-allocatable non-zeros for a given block size and
// skip threshold WITHOUT materialising any output (the "separate counting
// function that does not format the underlying data structure", Alg. 1 l.12).
//
// This mirrors the active-row / compacted-column logic of
// createBlocksStripPar() in src/utils/preprocessing.h:
//   1. A row is "active" if its degree >= skip; inactive rows (and edges that
//      point at inactive columns) are destined for the CUDA cores.
//   2. Active rows/columns are compacted into a dense index space.
//   3. Within each row-block, a column-block whose non-zero count is at least
//      delta * blockRows * blockColumns is a dense TC block; its non-zeros are
//      counted as TC-allocatable.
// ---------------------------------------------------------------------------
static long long countTCNNZs(const SM &A, int blockRows, int blockColumns,
                             double delta, int skip,
                             long long *outBlocks = nullptr) {
    const int nrows = A.nrows();
    const int *off = A.offset_ptr();
    const int *ids = A.ids_ptr();

    const int nnzThresh =
        (int)std::ceil((double)blockRows * (double)blockColumns * delta);

    // Phase 0: active rows (degree >= skip) + compaction map (1-based prefix).
    std::vector<char> isActive(nrows);
    std::vector<int> mapComp(nrows);
#pragma omp parallel for schedule(static)
    for (int v = 0; v < nrows; v++)
        isActive[v] = (off[v + 1] - off[v]) >= skip ? 1 : 0;

    int nActive = 0;
    for (int v = 0; v < nrows; v++) {
        nActive += isActive[v] ? 1 : 0;
        mapComp[v] = nActive;
    }
    if (nActive == 0) return 0;

    std::vector<int> revMapRows(nActive);
    for (int v = 0; v < nrows; v++)
        if (isActive[v]) revMapRows[mapComp[v] - 1] = v;

    const int block_segments = (nActive + blockColumns - 1) / blockColumns;
    const int nRowBlocks = (nActive + blockRows - 1) / blockRows;

    long long tcNNZ = 0;
    long long tcBlocks = 0;
#pragma omp parallel for schedule(dynamic) reduction(+ : tcNNZ, tcBlocks)
    for (int rb = 0; rb < nRowBlocks; rb++) {
        const int vB = rb * blockRows;
        const int vBend = std::min(vB + blockRows, nActive);

        std::vector<int> tempArr(block_segments, 0);
        for (int vi = vB; vi < vBend; vi++) {
            const int v = revMapRows[vi];
            for (int e = off[v]; e < off[v + 1]; e++) {
                const int ui = ids[e];
                if (ui >= 0 && ui < nrows && isActive[ui]) {
                    const int u = mapComp[ui] - 1;
                    tempArr[u / blockColumns]++;
                }
            }
        }
        for (int b = 0; b < block_segments; b++)
            if (tempArr[b] >= nnzThresh) { tcNNZ += tempArr[b]; tcBlocks++; }
    }
    if (outBlocks) *outBlocks = tcBlocks;
    return tcNNZ;
}

// ---------------------------------------------------------------------------
// Error model for the binary search of Algorithm 2.
//   fp16: eps_max(n) = (n-1) * 2^-11   (10-bit mantissa, Eq. (2))
//   bf16: eps_max(n) = (n-1) * 2^-8    ( 7-bit mantissa unit roundoff)
// ---------------------------------------------------------------------------
enum class Prec { FP16, BF16 };

static double calculateError(long long n, Prec p) {
    const double eps = (p == Prec::FP16) ? std::ldexp(1.0, -11)   // 2^-11
                                         : std::ldexp(1.0, -8);   // 2^-8
    return (double)(n - 1) * eps;
}

// getMaximumAggrs: maximum number of accumulations per output row = the
// maximum row degree of the sparse matrix (the max node degree for a graph).
static long long getMaximumAggrs(const SM &A) {
    const int nrows = A.nrows();
    const int *off = A.offset_ptr();
    long long mx = 0;
#pragma omp parallel for reduction(max : mx) schedule(static)
    for (int v = 0; v < nrows; v++) {
        long long d = off[v + 1] - off[v];
        if (d > mx) mx = d;
    }
    return mx;
}

struct BlockSize {
    int rows, cols;
};

// GPU-accelerated counting (identical results to countTCNNZs). Included after
// BlockSize since GpuCounter::init takes a std::vector<BlockSize>.
#include "cobra_tune_gpu.cuh"

// Per-matrix GPU upload cache. Must be cleared (via clearGpuCache) before main
// returns -- otherwise its thrust device_vectors are freed during static
// destruction, after the CUDA runtime has torn down (cudaErrorCudartUnloading).
static std::map<const SM *, std::shared_ptr<GpuCounter>> gpuCache;
static void clearGpuCache() { gpuCache.clear(); }

// Where the Algorithm-1 time actually goes. `upload` is the one-off H2D of the
// CSR (GpuCounter::init); `count` is the counting itself -- the part that is
// comparable between the CPU and GPU implementations. `cudaInit` (measured in
// main) is CUDA context creation + module load, paid once per process before
// any GPU work and unrelated to matrix size.
struct TuneTimings { double upload = 0.0, count = 0.0, cudaInit = 0.0; long long memRejected = 0; };

// Fraction of non-zeros whose column was accessed within the previous `window`
// non-zeros in CSR order. CPU version of gpuColumnReuse.
static double cpuColumnReuse(const int *ids, long long nnz, int ncols, long long window) {
    if (nnz <= 0) return 0.0;
    std::vector<long long> last(ncols, -1);
    long long hits = 0;
    for (long long e = 0; e < nnz; e++) {
        const int c = ids[e];
        if (last[c] >= 0 && e - last[c] <= window) hits++;
        last[c] = e;
    }
    return (double)hits / (double)nnz;
}

// Decided before any reordering, from the original matrix alone.
enum class OrderDecision { Search, KeepOriginal, Reorder };

struct PreCheck {
    OrderDecision decision = OrderDecision::Search;
    double reuse = -1.0;    // -1 when not computed
    double seconds = 0.0;   // the check itself, on data already on the device
    double h2dSeconds = 0.0;
};

struct PerfResult {
    std::string reorder;   // "none" | "louvain"
    std::string matrixDir; // directory to feed to the executable
    BlockSize block;
    int skip;
    long long tcNNZ;
    bool allowTC;
    int partition;         // cols_per_tile (== nK when partitioning disabled)
};

struct ErrResult {
    long long cudaAcc;     // degree_threshold for the CUDA-core kernel (x_k2)
    std::string tcAcc;     // "F32" | "F16" (x_k1)
    long long maxAggrs;
};

// Column partitioning heuristic (Alg. 1 lines 17-20). Partition only for high
// average-degree inputs (avgDeg > alpha), and then to an absolute tile width so
// each segment's dense-B slice fits L2 (partition_tile). Using min(nK,
// partition_tile) makes narrow matrices fall through to a single segment.
static int choosePartition(long long nM, long long nK, long long nE,
                           const CalibParams &cal) {
    double avgDeg = (nM > 0) ? (double)nE / (double)nM : 0.0;
    if (avgDeg > cal.alpha)
        return (int)std::max<long long>(1, std::min<long long>(nK, (long long)cal.partitionTile));
    return (int)nK;  // == full width: partitioning disabled
}

// Algorithm 1 - Performance Tuning.
// useGpu: run the counting on the GPU (GpuCounter). checkGpu: run BOTH the CPU
// and GPU counters and report any mismatch (validation that decisions are
// unchanged). Both default off.
static PerfResult tunePerformance(const std::vector<std::pair<std::string, SM *>> &reorders,
                                  const std::vector<BlockSize> &blocks,
                                  const std::vector<int> &skips,
                                  const CalibParams &cal,
                                  bool useGpu = false, bool checkGpu = false,
                                  TuneTimings *tm = nullptr) {
    PerfResult best;
    best.tcNNZ = -1;
    best.block = {128, 64};
    best.skip = 0;
    best.allowTC = true;

    // The number of rows/cols/nnz comes from the original (un-reordered) matrix
    // (reordering only permutes, it does not change these counts).
    SM *sp0 = reorders.front().second;
    const long long nM = sp0->nrows();
    const long long nK = sp0->ncols();
    const long long nE = sp0->nvals();

    // Select (reorder, block, skip) with a delta cost model rather than by raw
    // TC-NNZ. The two execution streams cost roughly
    //     c_TC * TC_cells      (TC processes whole dense BMxBK tiles), and
    //     c_CSR * CSR_NNZ      (the remaining non-zeros).
    // delta is by definition the density at which a TC cell matches a CSR
    // non-zero (c_TC = c_CSR * delta), so total cost ~ c_CSR * (delta*TC_cells +
    // (nnz - TC_NNZ)). Minimising that == maximising  TC_NNZ - delta*TC_cells,
    // the *net* benefit of TC allocation. This automatically discards marginal
    // low-density blocks (which inflate TC_cells without adding NNZ) -- e.g. it
    // moves Reddit from skip=64 (max TC-NNZ, slow) to skip=256, and prefers the
    // 64x64 block where it packs more NNZ per cell -- matching measured runtime.
    double bestScore = -1e300;
    for (const auto &r : reorders) {
        GpuCounter *gc = nullptr;
        if (useGpu || checkGpu) {
            auto it = gpuCache.find(r.second);
            if (it == gpuCache.end()) {
                auto p = std::make_shared<GpuCounter>();
                double tu = get_time();
                p->init(r.second->offset_ptr(), r.second->ids_ptr(),
                        r.second->nrows(), r.second->nvals(), blocks);
                if (tm) tm->upload += get_time() - tu;
                gpuCache[r.second] = p;
                gc = p.get();
            } else gc = it->second.get();
        }
        for (const auto &bl : blocks) {
            const double cells = (double)bl.rows * bl.cols;
            for (int sk : skips) {
                long long nb = 0;
                long long nZ;
                double tc0 = get_time();
                if (useGpu || checkGpu) {
                    long long nbG = 0;
                    long long nZG = gc->count(bl.rows, bl.cols, cal.delta, sk, &nbG);
                    if (checkGpu) {
                        long long nbC = 0;
                        long long nZC = countTCNNZs(*r.second, bl.rows, bl.cols,
                                                    cal.delta, sk, &nbC);
                        if (nZG != nZC || nbG != nbC)
                            std::fprintf(stderr,
                                "[check-gpu] MISMATCH %s %dx%d skip=%d: "
                                "cpu(nnz=%lld,bl=%lld) gpu(nnz=%lld,bl=%lld)\n",
                                r.first.c_str(), bl.rows, bl.cols, sk,
                                nZC, nbC, nZG, nbG);
                    }
                    nZ = nZG; nb = nbG;
                } else {
                    nZ = countTCNNZs(*r.second, bl.rows, bl.cols, cal.delta, sk, &nb);
                }
                if (tm) tm->count += get_time() - tc0;
                // Alg. 1 line 14: only plans whose TC blocks fit in device memory.
                if (tcPlanBytes(nb, cells) >= cal.omega) {
                    if (tm) tm->memRejected++;
                    continue;
                }
                double score = (double)nZ - cal.delta * (double)nb * cells;
                if (score > bestScore) {
                    bestScore = score;
                    best.tcNNZ = nZ;
                    best.reorder = r.first;
                    best.block = bl;
                    best.skip = sk;
                }
            }
        }
    }

    // Allow TCs only if there are enough TC-allocatable non-zeros to amortise
    // the dual-stream overhead (Alg. 1 lines 15-16).
    best.allowTC = (best.tcNNZ >= (long long)((double)nM * cal.gamma));

    // Pick the matrix directory matching the chosen reordering.
    for (const auto &r : reorders)
        if (r.first == best.reorder) {
            // matrixDir filled by caller (stored alongside); see main().
        }

    best.partition = choosePartition(nM, nK, nE, cal);
    return best;
}

// Before any reordering: if the matrix has too few non-zeros for TCs under ANY
// ordering, the TC search can only reject TCs, so the only open question is
// whether reordering helps the CUDA-core path. That is estimated from how often
// the original order already reuses a dense-input row still held in L2.
//   nE < floor(nM * gamma)  ->  TC_NNZ <= nE < the Alg. 1 line 16 gate.
// Uses the same integer form as that gate, so the result cannot differ from it.
static PreCheck reorderPreCheck(const SM &orig, const CalibParams &cal,
                                bool useGpu, bool checkGpu) {
    PreCheck pc;
    const long long nM = orig.nrows(), nE = orig.nvals();
    if (nE >= (long long)((double)nM * cal.gamma)) return pc;  // TCs are possible

    const long long window = (long long)cal.partitionTile;
    SM &A = const_cast<SM &>(orig);
    if (useGpu || checkGpu) {
        pc.reuse = gpuColumnReuse(A.ids_ptr(), nE, window, &pc.h2dSeconds, &pc.seconds);
        if (checkGpu) {
            double c = cpuColumnReuse(A.ids_ptr(), nE, A.ncols(), window);
            if (std::fabs(c - pc.reuse) > 1e-12)
                std::fprintf(stderr, "[check-gpu] reuse MISMATCH cpu=%.9f gpu=%.9f\n",
                             c, pc.reuse);
        }
    } else {
        double t0 = get_time();
        pc.reuse = cpuColumnReuse(A.ids_ptr(), nE, A.ncols(), window);
        pc.seconds = get_time() - t0;
    }
    pc.decision = (pc.reuse >= cal.reuseCutoff) ? OrderDecision::KeepOriginal
                                                : OrderDecision::Reorder;
    return pc;
}

// Algorithm 1's result when reorderPreCheck has already settled it: no TC search.
static PerfResult decidedPerformance(const std::string &reorder, const SM &orig,
                                     const CalibParams &cal) {
    PerfResult r;
    r.reorder = reorder;
    r.block = {128, 64};
    r.skip = 0;
    r.tcNNZ = 0;
    r.allowTC = false;
    r.partition = choosePartition(orig.nrows(), orig.ncols(), orig.nvals(), cal);
    return r;
}

// Algorithm 2 - Error Tuning.
static ErrResult tuneError(const SM &sp, double errThreshold, Prec prec) {
    ErrResult res;
    res.maxAggrs = getMaximumAggrs(sp);

    long long nMin = 1;
    long long nMax = std::max<long long>(1, res.maxAggrs);

    // Binary search for the largest n in [nMin, nMax] with error(n) <= threshold.
    // The midpoint is rounded up so the search converges to nMax when the budget
    // is never exceeded (e.g. threshold == inf -> cudaAcc == maxAggrs -> F16).
    while (nMin < nMax) {
        long long mid = (nMin + nMax + 1) / 2;  // ceiling
        if (calculateError(mid, prec) <= errThreshold)
            nMin = mid;
        else
            nMax = mid - 1;
    }
    res.cudaAcc = nMin;

    // TC accumulator type (Alg. 1 lines 14-17): if the safe fp16 accumulation
    // count is below the matrix's maximum degree, some TC blocks would exceed
    // the error budget under 16-bit accumulation, so use fp32; otherwise 16-bit.
    res.tcAcc = (res.cudaAcc < res.maxAggrs) ? "F32" : "F16";
    return res;
}

// ---------------------------------------------------------------------------
// The executable and its arguments for one error threshold.
//
// Algorithm 1's result is threshold-independent; only Algorithm 2 and the
// threshold-0 override below depend on the threshold. `perf` is taken BY VALUE
// because that override rewrites allowTC and the partition -- sweeping several
// thresholds from one Algorithm 1 result must not let threshold 0 switch TCs
// off for the thresholds that follow it.
// ---------------------------------------------------------------------------
struct Emission {
    std::string exe;
    int cols;
    long long degt;
    int dens;
    int skip;
    bool allowTC;
    bool useB64;
    bool mostPrecise;
};

static Emission emitFor(PerfResult perf, const ErrResult &err, double errThreshold,
                        Prec prec, const CalibParams &cal, long long nK) {
    // block_density passed to the executable: blockT = 1/block_density is the
    // density threshold a block must reach to be assigned to Tensor Cores
    // (== delta). When TCs are profitable we round so 1/block_density ~ delta
    // (delta=1/64 -> block_density=64). When they are NOT profitable we emit
    // block_density = 1 (blockT = 1.0), so no block ever qualifies and the
    // executable runs the pure CUDA-core (CSR) path -- exactly as the paper's
    // evaluation does for its sparse matrices.
    // Error threshold 0 asks for the most precise result, so run the CUDA-core
    // path at full width. Both halves matter, measured on Reddit at degt=1:
    //   fp16  TC  partitioned 0.0145187   TC  full width 0.0135913
    //         CSR partitioned 0.0173030   CSR full width 0.0129917  <- best
    //   bf16  TC  partitioned 0.116217    TC  full width 0.108780
    //         CSR partitioned 0.138437    CSR full width 0.103980   <- best
    // Column partitioning is the larger error source: each segment's partial sum
    // is stored in 16 bits before the segments are combined, the same extra
    // rounding the fp32 TC merge removed. At equal width the TC path is also
    // never more accurate than CSR (Reddit +4.6%, Myciel17 +0.006% fp16 / equal
    // bf16). Full-width CSR is what reaches the exhaustive sweep's error floor
    // (0.012997); the price is speed (Reddit 5.50 -> 9.86 ms, Myciel17 3.14 ->
    // 15.07 ms), which is the trade a threshold of 0 explicitly asks for.
    const bool mostPrecise = std::isfinite(errThreshold) && errThreshold == 0.0;
    if (mostPrecise) {
        perf.allowTC = false;
        perf.partition = (int)nK;
    }

    int blockDensity;
    int blockSkip;
    if (perf.allowTC) {
        blockDensity = (int)std::llround(1.0 / cal.delta);
        if (blockDensity < 1) blockDensity = 1;
        blockSkip = perf.skip;
    } else {
        // TC disabled -> CSR-only. block_density=1 alone is not enough: it only
        // rejects blocks that are less than 100% dense, and Reddit still forms
        // 92-98 fully dense blocks that way. A skip above the maximum row degree
        // leaves no active rows, so no block can form on any input.
        blockDensity = 1;
        blockSkip = (int)std::min<long long>(err.maxAggrs + 1,
                                             std::numeric_limits<int>::max());
    }

    // degree_threshold for the CUDA kernel == cudaAcc. The executables treat a
    // value > 2048 as "all rows use 16-bit accumulation"; clamp huge values so
    // the intent (everything fits 16-bit) is preserved without overflow noise.
    long long degreeThreshold = err.cudaAcc;
    if (!std::isfinite(errThreshold) && degreeThreshold >= err.maxAggrs)
        degreeThreshold = std::max<long long>(degreeThreshold, 4096);

    int colsPerTile = perf.partition;

    // Pick the executable, which encodes three tuned choices:
    //   * input precision (fp16 / bf16),
    //   * TC accumulator type  (x_k1): F16 -> "A16" build, F32 -> plain build,
    //   * TC block size        (x_c1): 64x64 -> "_B64" build, else 128x64.
    // The 64x64 build only differs on the Tensor-Core path, so it is only chosen
    // when TCs are actually used; for the CSR-only case block size is irrelevant
    // and we keep the 128x64 build. This applies to bf16 as well: e_cobra_BF16_B64
    // exists, and forcing bf16 onto 128x64 cost Myciel17 3.3x (10.17 ms vs 3.11 ms
    // for the same tuner decision under fp16), since Alg.1 picks 64x64 there.
    bool useB64 = perf.allowTC && perf.block.rows == 64;
    std::string exe;
    if (prec == Prec::FP16) {
        std::string acc = (err.tcAcc == "F16") ? "e_cobra_A16_FP16" : "e_cobra_FP16";
        exe = useB64 ? acc + "_B64" : acc;
    } else {
        // bf16 uses the fp32 TC accumulation path, so there is no A16 variant.
        exe = useB64 ? "e_cobra_BF16_B64" : "e_cobra_BF16";
    }

    return Emission{exe, colsPerTile, degreeThreshold, blockDensity, blockSkip,
                    perf.allowTC, useB64, mostPrecise};
}

// ---------------------------------------------------------------------------
static void usage(const char *prog) {
    std::cerr
        << "Usage: " << prog << " <matrix_dir> <error_threshold> [options]\n"
        << "  <matrix_dir>        directory with Adj_src.npy / Adj_dst.npy "
           "(the un-reordered matrix)\n"
        << "  <error_threshold>   RMSE/relative-error budget; use 'inf' for "
           "most-performant, '0' for most-precise\n"
        << "Options:\n"
        << "  --reordered <dir>   directory of the Louvain-reordered matrix "
           "(enables the 'louvain' choice)\n"
        << "  --calib <file>      calibration config from cobra_calibration "
           "(default: cobra_calib.conf if present)\n"
        << "  --prec fp16|bf16    input precision (default: fp16)\n"
        << "  --iters <n>         num_iters to emit in the run command "
           "(default: 100)\n"
        << "  --blocks RxC,...    candidate block sizes (default: 128x64,64x64; "
           "64x64 uses the _B64 executables)\n"
        << "  --skips a,b,...     candidate skip thresholds (default: 0,4,16,32,64,256,512)\n"
        << "  --cpu               run the Alg.1 counting on the CPU (OpenMP); "
           "the GPU counter is the default and is 7-160x faster\n"
        << "  --gpu               force the GPU counter (already the default)\n"
        << "  --check-gpu         run both counters and report any mismatch\n"
        << "  --no-reorder-check  skip the pre-reordering check and run the full search\n";
}

static std::vector<BlockSize> parseBlocks(const std::string &s) {
    std::vector<BlockSize> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        auto x = tok.find('x');
        if (x == std::string::npos) continue;
        out.push_back({std::stoi(tok.substr(0, x)), std::stoi(tok.substr(x + 1))});
    }
    return out;
}

static std::vector<int> parseInts(const std::string &s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) out.push_back(std::stoi(tok));
    return out;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        usage(argv[0]);
        return 1;
    }

    std::string origDir = argv[1];
    // <error_threshold> may be a comma-separated list. With more than one value
    // the tuner runs in sweep mode: matrices are loaded once, the CUDA context is
    // created once, Algorithm 1 runs once, and only Algorithm 2 runs per threshold.
    std::string thrStr = argv[2];
    std::vector<std::string> thrStrs;
    std::vector<double> thrs;
    {
        std::stringstream ss(thrStr);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (tok.empty()) continue;
            thrStrs.push_back(tok);
            thrs.push_back((tok == "inf" || tok == "INF" || tok == "-1")
                               ? std::numeric_limits<double>::infinity()
                               : std::stod(tok));
        }
    }
    if (thrs.empty()) { usage(argv[0]); return 1; }
    double errThreshold = thrs[0];
    if (thrs.size() == 1) thrStr = thrStrs[0];

    std::string reordDir;
    std::string calibPath = "cobra_calib.conf";
    Prec prec = Prec::FP16;
    int numIters = 100;
    std::vector<BlockSize> blocks = {{128, 64}, {64, 64}};
    std::vector<int> skips = {0, 4, 16, 32, 64, 256, 512};
    bool gridDump = false;
    int repeat = 1;  // --repeat N: run Alg.1+Alg.2 N times, report average time
    double deltaOverride = -1.0;  // --delta D: override calibrated block-density threshold
    // The Alg.1 counting runs on the GPU by DEFAULT: it is 7-160x faster than
    // the OpenMP CPU counter on the eval graphs (LiveJournal 0.484 s -> 0.033 s,
    // Products 0.388 -> 0.043, Arxiv 0.155 -> 0.0009), and the one-off H2D upload
    // costs <= 27 ms. The only GPU-side cost that is large is CUDA context
    // creation (~2.5 s), which is a fixed process-startup charge unrelated to the
    // matrix and already paid in any process that goes on to run SpMM. The GPU
    // figures above INCLUDE the H2D upload, which is never the limiting factor.
    // --cpu
    // forces the OpenMP path; it is also selected automatically when no CUDA
    // device is visible.
    bool useGpu = true;           // --cpu: use the OpenMP counter instead
    bool checkGpu = false;        // --check-gpu: run CPU+GPU and report mismatches
    bool reorderCheck = true;     // --no-reorder-check: always run the full search

    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&](const char *name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                exit(1);
            }
            return argv[++i];
        };
        if (a == "--reordered") reordDir = next("--reordered");
        else if (a == "--calib") calibPath = next("--calib");
        else if (a == "--prec") {
            std::string p = next("--prec");
            prec = (p == "bf16" || p == "BF16") ? Prec::BF16 : Prec::FP16;
        } else if (a == "--iters") numIters = std::stoi(next("--iters"));
        else if (a == "--blocks") blocks = parseBlocks(next("--blocks"));
        else if (a == "--skips") skips = parseInts(next("--skips"));
        else if (a == "--grid") gridDump = true;
        else if (a == "--repeat") repeat = std::stoi(next("--repeat"));
        else if (a == "--delta") deltaOverride = std::stod(next("--delta"));
        else if (a == "--gpu") useGpu = true;
        else if (a == "--cpu") useGpu = false;
        else if (a == "--check-gpu") checkGpu = true;
        else if (a == "--no-reorder-check") reorderCheck = false;
        else {
            std::cerr << "Unknown option: " << a << "\n";
            usage(argv[0]);
            return 1;
        }
    }

    // Fall back to the CPU counter when there is no usable GPU. cudaGetDeviceCount
    // is itself the first CUDA call, so it pays part of the driver initialisation;
    // charge it to cudaInitTime so that cost is reported in full rather than being
    // hidden ahead of the timing region.
    double cudaInitTime = 0.0;
    if (useGpu && !checkGpu) {
        double tci0 = get_time();
        int nDev = 0;
        cudaError_t st = cudaGetDeviceCount(&nDev);
        cudaInitTime += get_time() - tci0;
        if (st != cudaSuccess || nDev == 0) {
            std::cerr << "[cobra_tune] no CUDA device visible; using the CPU "
                         "counter\n";
            useGpu = false;
            cudaGetLastError();   // clear the sticky error
        }
    }

    CalibParams cal;
    if (loadCalib(calibPath, cal))
        std::cerr << "[cobra_tune] loaded calibration from " << calibPath
                  << " (device=" << cal.device << ")\n";
    else
        std::cerr << "[cobra_tune] no calibration file at " << calibPath
                  << "; using built-in H100 defaults\n";
    if (cal.omega <= 0.0) {
        // No omega in the calibration file: use this device's memory, or no limit if
        // there is no device (the CPU counter).
        double tq0 = get_time();
        int nDev = 0;
        cudaDeviceProp prop;
        if (cudaGetDeviceCount(&nDev) == cudaSuccess && nDev > 0 &&
            cudaGetDeviceProperties(&prop, 0) == cudaSuccess)
            cal.omega = (double)prop.totalGlobalMem;
        else
            cal.omega = 1e300;
        cudaGetLastError();
        cudaInitTime += get_time() - tq0;
    }
    if (deltaOverride > 0.0) {
        cal.delta = deltaOverride;
        std::cerr << "[cobra_tune] delta overridden to " << cal.delta
                  << " (1/" << (1.0 / cal.delta) << ")\n";
    }

    // Load the matrices ("reorderAndStore" -- the Louvain reordering itself is
    // performed offline in Python per Section 5; here we just load the
    // pre-stored variants).
    SM orig;
    double tLoad0 = get_time();
    readSM_npy32<SM>(origDir, &orig);
    const double tLoadOrig = get_time() - tLoad0;

    std::vector<std::pair<std::string, SM *>> reorders;
    reorders.push_back({"none", &orig});

    // Settle the ordering from the original matrix when TCs are impossible, so a
    // reordering is neither computed nor loaded unless it will be used. The CUDA
    // context is created first so that its fixed startup cost is not charged here.
    PreCheck preCheck;
    if (reorderCheck && !gridDump) {
        if (useGpu || checkGpu) {
            double tci = get_time();
            cudaFree(0);
            cudaInitTime += get_time() - tci;
        }
        preCheck = reorderPreCheck(orig, cal, useGpu, checkGpu);
        if (preCheck.decision == OrderDecision::Reorder && reordDir.empty()) {
            std::cerr << "[cobra_tune] reordering is recommended (reuse "
                      << preCheck.reuse << "), but --reordered was not given\n";
            preCheck.decision = OrderDecision::KeepOriginal;
        }
    }
    const bool decided = preCheck.decision != OrderDecision::Search;
    const std::string decidedOrder =
        (preCheck.decision == OrderDecision::Reorder) ? "louvain" : "none";

    SM reord;
    double tLoadReord = 0.0;
    if (!reordDir.empty() && preCheck.decision != OrderDecision::KeepOriginal) {
        double tLoadR0 = get_time();
        readSM_npy32<SM>(reordDir, &reord);
        tLoadReord = get_time() - tLoadR0;
        reorders.push_back({"louvain", &reord});
    }

    // --grid: dump the (reorder, block, skip) -> TC-NNZ / TC-blocks / density
    // grid as CSV and exit. Used to design/validate the block+skip heuristic.
    if (gridDump) {
        std::printf("reorder,block,skip,tc_nnz,tc_blocks,tc_cells,density,net_delta\n");
        for (const auto &r : reorders) {
            for (const auto &bl : blocks) {
                for (int sk : skips) {
                    long long nb = 0;
                    long long nz = countTCNNZs(*r.second, bl.rows, bl.cols,
                                               cal.delta, sk, &nb);
                    long long cells = nb * (long long)bl.rows * bl.cols;
                    double dens = cells ? (double)nz / (double)cells : 0.0;
                    double net = (double)nz - cal.delta * (double)cells;
                    std::printf("%s,%dx%d,%d,%lld,%lld,%lld,%.5f,%.1f\n",
                                r.first.c_str(), bl.rows, bl.cols, sk, nz, nb,
                                cells, dens, net);
                }
            }
        }
        return 0;
    }

    if (repeat < 1) repeat = 1;
    double perfTimeSum = 0.0, errTimeSum = 0.0;
    PerfResult perf;
    ErrResult err;
    TuneTimings tm;
    // Create the CUDA context up front so it is not charged to the counting.
    // It is a fixed ~2.4 s process-startup cost (driver context + module load),
    // independent of the matrix, and would otherwise hide the actual GPU
    // counting time inside the first repetition.
    if (useGpu || checkGpu) {
        double tci = get_time();
        cudaFree(0);
        cudaInitTime += get_time() - tci;
    }
    tm.cudaInit = cudaInitTime;

    if (thrs.size() > 1) {
        // One machine-readable line per threshold, so a sweep is one process:
        // load and CUDA context creation are paid once instead of per point.
        // Measured on Reddit fp16 per process: load 3.82 s + ctx 2.47 s + exit
        // 0.64 s around a 0.078 s tuning decision, i.e. 99% overhead.
        double tA1 = get_time();
        PerfResult perf1 = decided
            ? decidedPerformance(decidedOrder, orig, cal)
            : tunePerformance(reorders, blocks, skips, cal, useGpu, checkGpu, &tm);
        double tAlg1 = get_time() - tA1 - tm.upload + preCheck.seconds;  // upload excluded
        if (tm.memRejected > 0)
            std::fprintf(stderr, "[cobra_tune] %lld candidate plans exceed omega = %.3g GB\n",
                         tm.memRejected, cal.omega / 1e9);
        perf1.matrixDir = (perf1.reorder == "louvain") ? reordDir : origDir;
        SM *chosen = (perf1.reorder == "louvain") ? &reord : &orig;

        std::printf("SWEEP_HEADER n=%zu load_orig_s=%.6f load_reord_s=%.6f cuda_ctx_s=%.6f "
                    "alg1_s=%.6f alg1_count_s=%.6f alg1_h2d_s=%.6f reorder=%s "
                    "reuse=%.6f reuse_s=%.6f reuse_h2d_s=%.6f\n",
                    thrs.size(), tLoadOrig, tLoadReord, tm.cudaInit, tAlg1, tm.count,
                    tm.upload, perf1.reorder.c_str(), preCheck.reuse, preCheck.seconds,
                    preCheck.h2dSeconds);
        double alg2Total = 0.0;
        for (size_t i = 0; i < thrs.size(); i++) {
            double tA2 = get_time();
            ErrResult e = tuneError(*chosen, thrs[i], prec);
            double tAlg2 = get_time() - tA2;
            alg2Total += tAlg2;
            Emission em = emitFor(perf1, e, thrs[i], prec, cal, orig.ncols());
            std::printf("SWEEP thr=%s exe=%s dir=%s iters=%d cols=%d degt=%lld dens=%d skip=%d "
                        "allow_tc=%s tc_acc=%s reorder=%s max_aggrs=%lld alg2_s=%.6f\n",
                        thrStrs[i].c_str(), em.exe.c_str(), perf1.matrixDir.c_str(), numIters,
                        em.cols, em.degt, em.dens, em.skip, em.allowTC ? "yes" : "no",
                        e.tcAcc.c_str(), perf1.reorder.c_str(), e.maxAggrs, tAlg2);
        }
        std::printf("SWEEP_FOOTER alg2_total_s=%.6f tuning_total_s=%.6f\n",
                    alg2Total, tAlg1 + alg2Total);
        clearGpuCache();
        return 0;
    }
    // Run the tuning decision process (Alg.1 + Alg.2) `repeat` times on the
    // already-loaded matrices and average the timings. No matrix (re)loading is
    // included -- this measures only the runtime decision cost.
    for (int rep = 0; rep < repeat; rep++) {
        double t0 = get_time();
        perf = decided ? decidedPerformance(decidedOrder, orig, cal)
                       : tunePerformance(reorders, blocks, skips, cal, useGpu, checkGpu, &tm);
        double tPerf = get_time();
        // Error tuning operates on the chosen (reordered) matrix.
        SM *chosen = (perf.reorder == "louvain") ? &reord : &orig;
        err = tuneError(*chosen, errThreshold, prec);
        double t1 = get_time();
        perfTimeSum += (tPerf - t0);
        errTimeSum += (t1 - tPerf);
    }
    // The tuning time assumes the matrices are already on the GPU, as in the preprocessing
    // cost of Sec. 6.3: the one-off CSR upload for the GPU counter (tm.upload) is reported
    // on its own line and excluded, like the reuse check's upload (preCheck.h2dSeconds).
    double perfTime = (perfTimeSum - tm.upload) / repeat + preCheck.seconds;  // check runs once
    double errTime = errTimeSum / repeat;
    double totalTime = perfTime + errTime;
    // resolve the matrix directory for the winning reordering
    perf.matrixDir = (perf.reorder == "louvain") ? reordDir : origDir;

    Emission em = emitFor(perf, err, errThreshold, prec, cal, orig.ncols());
    const bool mostPrecise = em.mostPrecise;
    if (mostPrecise) {                       // keep the report consistent
        perf.allowTC = false;
        perf.partition = (int)orig.ncols();
    }
    int blockDensity = em.dens;
    int blockSkip = em.skip;
    long long degreeThreshold = em.degt;
    int colsPerTile = em.cols;
    bool useB64 = em.useB64;
    std::string exe = em.exe;

    // -------------------- Report --------------------
    std::cout << "==================== COBRA-SpMM tuning result "
                 "====================\n";
    std::cout << "matrix dir          : " << origDir << "\n";
    std::cout << "tuning time (s)     : " << totalTime
              << "  (avg of " << repeat << " runs; matrices on the GPU, uploads excluded)\n";
    std::cout << "  perf tuning (s)   : " << perfTime << "\n";
    std::cout << "    counting (s)    : " << (tm.count / repeat)
              << (useGpu ? "  [gpu]" : "  [cpu]") << "\n";
    if (useGpu || checkGpu) {
        std::cout << "    H2D upload (s)  : " << (tm.upload / repeat)
                  << "  (one-off CSR upload, excluded from the tuning time)\n";
        std::cout << "    count+H2D (s)   : " << ((tm.count + tm.upload) / repeat)
                  << "  (the GPU figure comparable to CPU counting)\n";
        std::cout << "  cuda ctx init (s) : " << tm.cudaInit
                  << "  (excluded from the tuning time above)\n";
    }
    if (tm.memRejected > 0)
        std::cout << "    memory limit    : " << (tm.memRejected / repeat)
                  << " candidate plans exceed omega = " << cal.omega / 1e9 << " GB\n";
    if (preCheck.reuse >= 0.0)
        std::cout << "    reorder check   : reuse " << preCheck.reuse << " (cutoff "
                  << cal.reuseCutoff << "), " << preCheck.seconds << " s, H2D "
                  << preCheck.h2dSeconds << " s\n";
    std::cout << "  error tuning (s)  : " << errTime << "\n";
    std::cout << "matrix load (s)     : " << (tLoadOrig + tLoadReord)
              << "  (orig " << tLoadOrig << ", reordered " << tLoadReord
              << "; excluded from the tuning time above)\n";
    std::cout << "--- Performance (Alg. 1) ---\n";
    std::cout << "reordering (x_z1)   : " << perf.reorder << "\n";
    if (perf.allowTC)
        std::cout << "block size (x_c1)   : " << perf.block.rows << "x"
                  << perf.block.cols << (useB64 ? " (_B64 build)" : "") << "\n";
    else
        std::cout << "block size (x_c1)   : 128x64 (CSR-only; TC block size N/A)\n";
    std::cout << "skip thresh (x_c3)  : " << perf.skip << "\n";
    std::cout << "TC-alloc NNZs       : " << perf.tcNNZ << " / " << orig.nvals()
              << " (" << (orig.nvals() ? 100.0 * perf.tcNNZ / orig.nvals() : 0.0)
              << "%)\n";
    std::cout << "allow TCs (a_TC)    : " << (perf.allowTC ? "yes" : "no")
              << "\n";
    std::cout << "partition (x_z2)    : " << colsPerTile
              << (colsPerTile == orig.ncols() ? " (disabled / full width)" : "")
              << "\n";
    std::cout << "--- Error (Alg. 2) ---\n";
    std::cout << "max aggregations    : " << err.maxAggrs << "\n";
    std::cout << "error threshold     : "
              << (std::isfinite(errThreshold) ? thrStr : std::string("inf"))
              << "\n";
    std::cout << "cudaAcc (x_k2)      : " << err.cudaAcc << "\n";
    std::cout << "TC acc type (x_k1)  : " << err.tcAcc << "\n";
    std::cout << "------------------------------------------------------------"
                 "------\n";

    if (mostPrecise) {
        std::cout << "NOTE: error threshold 0 -- running the CUDA-core path at full "
                     "width (no TCs, no\n";
        std::cout << "      column partitioning), the most precise configuration.\n";
    } else if (!perf.allowTC) {
        std::cout << "NOTE: TCs not profitable for this input -- emitting "
                     "block_density=1 so the executable\n";
        std::cout << "      runs the CUDA-core (CSR) path only.\n";
    }

    // Emit the ready-to-run command for the parameterised executable.
    std::cout << "\nRun command:\n";
    std::cout << "  ./" << exe << " \\\n"
              << "      " << perf.matrixDir << " \\\n"
              << "      " << numIters << " \\\n"
              << "      " << colsPerTile << " \\\n"
              << "      " << degreeThreshold << " \\\n"
              << "      " << blockDensity << " \\\n"
              << "      " << blockSkip << "\n";
    std::cout << "  # args: <matrix_dir> <num_iters> <cols_per_tile> "
                 "<degree_threshold> <block_density> <block_skip>\n";

    clearGpuCache();  // free GPU buffers while the CUDA context is still alive
    return 0;
}
