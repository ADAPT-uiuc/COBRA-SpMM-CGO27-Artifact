#pragma once
// GPU version of COBRA's input formatting: createBlocksStripPar() followed by
// ord_col_tiling_torch_eq(). The matrix stays on the device, and every output is
// written there, so no host round trip is needed before the SpMM.
//
// The outputs match the CPU path element for element. Order within a row is
// preserved (stable), because it fixes the accumulation order and so the rounding.
//
// Steps:
//   1. isActive = deg >= skip; mapComp = inclusive scan; revMap = active rows.
//   2. Atomic histogram of (row-block, column-block) over active row/col pairs.
//   3. Cells with count >= thresh are TC blocks; an exclusive scan numbers them
//      in row-major order, which is the order the CPU path emits.
//   4. Scatter TC non-zeros into the dense tiles; tag the rest with their segment.
//   5. Count spilled non-zeros per (segment, row) and scan to get the offsets.
//   6. One warp per row places the spilled non-zeros, stably, with ballots.
//
// Limit: the histogram is dense, nRowBlocks * block_segments ints. That fits
// every plan where the tuner enables TCs, but not skip=0 on a 4M-row graph.

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/copy.h>
#include <thrust/scan.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define FMT_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "[format_gpu] %s at %s:%d\n", cudaGetErrorString(e_), \
                 __FILE__, __LINE__); std::abort(); } } while (0)

// Optional per-stage timing: build with -DFMT_PROFILE. Each mark synchronizes the
// device, so a profiled run is slightly slower than an unprofiled one.
#ifdef FMT_PROFILE
#include <chrono>
static const char *const kFmtStageNames[] = {
    "active_map", "row_of_nnz+rev_map", "histogram", "block_numbering",
    "tc_alloc+metadata", "scatter", "segment_offsets", "placement"};
static constexpr int kFmtStages = 8;
static double gFmtStage[kFmtStages];
static std::chrono::steady_clock::time_point gFmtLast;
#define FMT_START() do { cudaDeviceSynchronize(); gFmtLast = std::chrono::steady_clock::now(); } while (0)
#define FMT_MARK(i) do { cudaDeviceSynchronize(); auto n_ = std::chrono::steady_clock::now(); \
    gFmtStage[i] = std::chrono::duration<double>(n_ - gFmtLast).count(); gFmtLast = n_; } while (0)
#else
#define FMT_START() do {} while (0)
#define FMT_MARK(i) do {} while (0)
#endif

static constexpr int kFmtWarps = 8;
// Column segments are tagged per non-zero in 16 bits (0 = TC), and fmt_place keeps one
// running base per (warp, segment) in shared memory: 48 KB / (8 warps * 4 B) segments.
static constexpr int kFmtMaxSeg = 1536;
typedef unsigned short fmt_seg_t;

struct GpuFormat {
    // TC side (TCGroup)
    int nblocks = 0, ngroups = 0;
    int *x = nullptr;          // ngroups: first row of each non-empty row-block
    int *y = nullptr;          // nblocks: first column of each block
    int *tcOffsets = nullptr;  // ngroups + 1
    float *tcVals = nullptr;   // nblocks * BM * BK
    // Compaction map (same for rows and columns)
    int nActive = 0;
    int *revMap = nullptr;
    // CUDA-core side, laid out as ord_col_tiling_torch_eq emits it
    int segments = 0;
    long long nsvals = 0;
    int *offsets = nullptr;    // segments * (nrows + 1), restarting at 0 per segment
    int *cols = nullptr;       // nsvals
    float *vals = nullptr;     // nsvals
    std::vector<int> bounds;   // 2 * segments (host)
    bool csrIsInput = false;   // offsets/cols/vals alias the input CSR

    void release() {
        cudaFree(x); cudaFree(y); cudaFree(tcOffsets); cudaFree(tcVals); cudaFree(revMap);
        if (!csrIsInput) { cudaFree(offsets); cudaFree(cols); cudaFree(vals); }
        *this = GpuFormat();
    }
};

__global__ void fmt_active(const int *off, int n, int skip, int *act) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) act[v] = (off[v + 1] - off[v]) >= skip;
}

__global__ void fmt_row_of_nnz(const int *off, int n, int *row) {
    int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= n) return;
    for (int e = off[w] + lane; e < off[w + 1]; e += 32) row[e] = w;
}

__global__ void fmt_rev_map(const int *act, const int *mapComp, int n, int *rev) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n && act[v]) rev[mapComp[v] - 1] = v;
}

__global__ void fmt_hist(const int *ids, const int *row, const int *act,
                         const int *mapComp, long long nnz, int BM, int BK,
                         int nseg, int *hist) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nnz) return;
    int v = row[e], u = ids[e];
    if (!act[v] || !act[u]) return;
    long long cell = (long long)((mapComp[v] - 1) / BM) * nseg + (mapComp[u] - 1) / BK;
    atomicAdd(&hist[cell], 1);
}

struct FmtIsTC {
    const int *hist; int thresh;
    __host__ __device__ int operator()(long long c) const { return hist[c] >= thresh; }
};

__global__ void fmt_block_cols(const int *hist, const int *blockId, long long cells,
                               int nseg, int thresh, int BK, int *y) {
    long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c < cells && hist[c] >= thresh) y[blockId[c]] = (int)(c % nseg) * BK;
}

// Row-blocks that own at least one TC block become groups.
__global__ void fmt_groups(const int *blockId, const int *rbList, int ngroups, int nseg,
                           int nblocks, int nRB, int BM, int *x, int *tcOff) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;
    int rb = rbList[g];
    x[g] = rb * BM;
    tcOff[g] = blockId[(long long)rb * nseg];
    if (g == ngroups - 1) tcOff[ngroups] = nblocks;
}

struct FmtHasTC {
    const int *blockId; int nseg, nRB, nblocks;
    __host__ __device__ bool operator()(int rb) const {
        int a = blockId[(long long)rb * nseg];
        int b = (rb + 1 < nRB) ? blockId[(long long)(rb + 1) * nseg] : nblocks;
        return b > a;
    }
};

// seg[e] = 0 for a TC non-zero, otherwise 1 + its column segment.
__global__ void fmt_scatter(const int *ids, const float *vals, const int *row,
                            const int *act, const int *mapComp, const int *hist,
                            const int *blockId, long long nnz, int n, int BM, int BK,
                            int nseg, int thresh, int tile, float *tc,
                            fmt_seg_t *seg, int *cnt) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nnz) return;
    int v = row[e], u = ids[e];
    if (act[v] && act[u]) {
        int vi = mapComp[v] - 1, ui = mapComp[u] - 1;
        long long cell = (long long)(vi / BM) * nseg + ui / BK;
        if (hist[cell] >= thresh) {
            size_t idx = (size_t)blockId[cell] * BM * BK + (size_t)BK * (vi % BM) + ui % BK;
            tc[idx] = vals[e];
            seg[e] = 0;
            return;
        }
    }
    int s = u / tile;
    seg[e] = (fmt_seg_t)(s + 1);
    atomicAdd(&cnt[(size_t)s * (n + 1) + v + 1], 1);
}

__global__ void fmt_place(const int *off, const int *ids, const float *vals,
                          const fmt_seg_t *seg, const int *segOff, const int *cnt,
                          int n, int segments, int *cols, float *outv) {
    extern __shared__ int fmt_base[];   // kFmtWarps x segments
    int wib = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int *base = fmt_base + wib * segments;
    int v = blockIdx.x * kFmtWarps + wib;
    if (v >= n) return;
    for (int s = lane; s < segments; s += 32)
        base[s] = segOff[s] + cnt[(size_t)s * (n + 1) + v];
    __syncwarp();
    const unsigned lt = (1u << lane) - 1;
    for (int b = off[v]; b < off[v + 1]; b += 32) {
        int e = b + lane;
        int mine = (e < off[v + 1]) ? seg[e] : 0;
        for (int s = 0; s < segments; s++) {
            unsigned m = __ballot_sync(0xffffffffu, mine == s + 1);
            if (mine == s + 1) {
                int p = base[s] + __popc(m & lt);
                cols[p] = ids[e];
                outv[p] = vals[e];
            }
            __syncwarp();
            if (lane == 0) base[s] += __popc(m);
            __syncwarp();
        }
    }
}

// dOff/dIds/dVals: the CSR, already on the device. thresh is the integer
// nnzThresh that createBlocksStripPar derives from its nnzPercen argument.
static GpuFormat formatOnGpu(const int *dOff, const int *dIds, const float *dVals,
                             int n, long long nnz, int BM, int BK, int thresh,
                             int skip, int tile) {
    GpuFormat f;
    const int T = 256;
    auto grid = [&](long long c) { return (unsigned)((c + T - 1) / T); };
    f.segments = (n - 1 + tile) / tile;
    if (f.segments > kFmtMaxSeg) {
        std::fprintf(stderr, "[format_gpu] %d segments exceeds %d\n", f.segments, kFmtMaxSeg);
        std::abort();
    }

    FMT_START();
    int *act, *mapComp, *row;
    FMT_CHECK(cudaMalloc(&act, n * sizeof(int)));
    FMT_CHECK(cudaMalloc(&mapComp, n * sizeof(int)));
    fmt_active<<<grid(n), T>>>(dOff, n, skip, act);
    thrust::inclusive_scan(thrust::device, act, act + n, mapComp);
    FMT_CHECK(cudaMemcpy(&f.nActive, mapComp + n - 1, sizeof(int), cudaMemcpyDeviceToHost));
    // No TC candidates and one segment: the input CSR is already the output.
    if (f.nActive == 0 && f.segments == 1) {
        f.csrIsInput = true;
        f.offsets = const_cast<int *>(dOff);
        f.cols = const_cast<int *>(dIds);
        f.vals = const_cast<float *>(dVals);
        f.nsvals = nnz;
        f.bounds = {0, (int)nnz};
        FMT_CHECK(cudaMalloc(&f.revMap, sizeof(int)));
        FMT_CHECK(cudaMalloc(&f.x, sizeof(int)));
        FMT_CHECK(cudaMalloc(&f.y, sizeof(int)));
        FMT_CHECK(cudaMalloc(&f.tcVals, sizeof(float)));
        FMT_CHECK(cudaMalloc(&f.tcOffsets, sizeof(int)));
        FMT_CHECK(cudaMemset(f.tcOffsets, 0, sizeof(int)));
        cudaFree(act); cudaFree(mapComp);
        return f;
    }
    FMT_CHECK(cudaMalloc(&row, nnz * sizeof(int)));
    FMT_MARK(0);
    fmt_row_of_nnz<<<grid((long long)n * 32), T>>>(dOff, n, row);
    FMT_CHECK(cudaMalloc(&f.revMap, (size_t)(f.nActive > 0 ? f.nActive : 1) * sizeof(int)));
    fmt_rev_map<<<grid(n), T>>>(act, mapComp, n, f.revMap);

    FMT_MARK(1);
    const int nseg = (f.nActive + BK - 1) / BK, nRB = (f.nActive + BM - 1) / BM;
    const long long cells = (long long)nRB * nseg;
    int *hist = nullptr, *blockId = nullptr;
    if (cells > 0) {
        FMT_CHECK(cudaMalloc(&hist, cells * sizeof(int)));
        FMT_CHECK(cudaMalloc(&blockId, cells * sizeof(int)));
        FMT_CHECK(cudaMemset(hist, 0, cells * sizeof(int)));
        fmt_hist<<<grid(nnz), T>>>(dIds, row, act, mapComp, nnz, BM, BK, nseg, hist);
        FMT_MARK(2);
        auto flag = thrust::make_transform_iterator(
            thrust::counting_iterator<long long>(0), FmtIsTC{hist, thresh});
        thrust::exclusive_scan(thrust::device, flag, flag + cells, blockId);
        int lastId, lastHist;
        FMT_CHECK(cudaMemcpy(&lastId, blockId + cells - 1, sizeof(int), cudaMemcpyDeviceToHost));
        FMT_CHECK(cudaMemcpy(&lastHist, hist + cells - 1, sizeof(int), cudaMemcpyDeviceToHost));
        f.nblocks = lastId + (lastHist >= thresh);
    }

    FMT_MARK(3);
    const size_t tcElems = (size_t)f.nblocks * BM * BK;
    FMT_CHECK(cudaMalloc(&f.tcVals, (tcElems ? tcElems : 1) * sizeof(float)));
    FMT_CHECK(cudaMemset(f.tcVals, 0, (tcElems ? tcElems : 1) * sizeof(float)));
    FMT_CHECK(cudaMalloc(&f.y, (size_t)(f.nblocks ? f.nblocks : 1) * sizeof(int)));
    FMT_CHECK(cudaMalloc(&f.x, (size_t)(nRB ? nRB : 1) * sizeof(int)));
    FMT_CHECK(cudaMalloc(&f.tcOffsets, (size_t)(nRB + 1) * sizeof(int)));
    FMT_CHECK(cudaMemset(f.tcOffsets, 0, sizeof(int)));
    if (f.nblocks > 0) {
        fmt_block_cols<<<grid(cells), T>>>(hist, blockId, cells, nseg, thresh, BK, f.y);
        int *rbList;
        FMT_CHECK(cudaMalloc(&rbList, (size_t)nRB * sizeof(int)));
        int *end = thrust::copy_if(thrust::device, thrust::counting_iterator<int>(0),
                                   thrust::counting_iterator<int>(nRB), rbList,
                                   FmtHasTC{blockId, nseg, nRB, f.nblocks});
        f.ngroups = (int)(end - rbList);
        fmt_groups<<<grid(f.ngroups), T>>>(blockId, rbList, f.ngroups, nseg, f.nblocks,
                                           nRB, BM, f.x, f.tcOffsets);
        FMT_CHECK(cudaFree(rbList));
    }

    FMT_MARK(4);
    const size_t noff = (size_t)f.segments * (n + 1);
    fmt_seg_t *seg;
    FMT_CHECK(cudaMalloc(&seg, nnz * sizeof(fmt_seg_t)));
    FMT_CHECK(cudaMalloc(&f.offsets, noff * sizeof(int)));
    FMT_CHECK(cudaMemset(f.offsets, 0, noff * sizeof(int)));
    fmt_scatter<<<grid(nnz), T>>>(dIds, dVals, row, act, mapComp, hist, blockId, nnz, n, BM,
                                  BK, nseg, thresh, tile, f.tcVals, seg, f.offsets);

    FMT_MARK(5);
    std::vector<int> segOff(f.segments + 1, 0);
    f.bounds.resize(2 * f.segments);
    for (int s = 0; s < f.segments; s++) {
        int *o = f.offsets + (size_t)s * (n + 1);
        thrust::inclusive_scan(thrust::device, o, o + n + 1, o);
        int total;
        FMT_CHECK(cudaMemcpy(&total, o + n, sizeof(int), cudaMemcpyDeviceToHost));
        segOff[s + 1] = segOff[s] + total;
        f.bounds[2 * s] = segOff[s];
        f.bounds[2 * s + 1] = segOff[s + 1];
    }
    f.nsvals = segOff[f.segments];

    FMT_MARK(6);
    FMT_CHECK(cudaMalloc(&f.cols, (size_t)(f.nsvals ? f.nsvals : 1) * sizeof(int)));
    FMT_CHECK(cudaMalloc(&f.vals, (size_t)(f.nsvals ? f.nsvals : 1) * sizeof(float)));
    int *dSegOff;
    FMT_CHECK(cudaMalloc(&dSegOff, f.segments * sizeof(int)));
    FMT_CHECK(cudaMemcpy(dSegOff, segOff.data(), f.segments * sizeof(int), cudaMemcpyHostToDevice));
    fmt_place<<<(n + kFmtWarps - 1) / kFmtWarps, kFmtWarps * 32,
                kFmtWarps * f.segments * sizeof(int)>>>(
        dOff, dIds, dVals, seg, dSegOff, f.offsets, n, f.segments, f.cols, f.vals);
    FMT_CHECK(cudaGetLastError());
    FMT_CHECK(cudaDeviceSynchronize());
    FMT_MARK(7);

    cudaFree(dSegOff); cudaFree(seg); cudaFree(hist); cudaFree(blockId);
    cudaFree(row); cudaFree(mapComp); cudaFree(act);
    return f;
}
