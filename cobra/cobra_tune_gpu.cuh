#pragma once
// GPU acceleration of COBRA's Algorithm-1 counting (countTCNNZs).
//
// This reproduces src/utils/preprocessing.h's counting phase EXACTLY, so the
// tuning decisions are unchanged -- it only makes the counting faster:
//   * isActive[v] = (deg(v) >= skip)
//   * mapComp     = inclusive prefix count of active rows (1-based)
//   * for every nnz whose row AND column are both active, bump the histogram
//     bin  (compactedRow/blockRows)*block_segments + (compactedCol/blockColumns)
//   * a block is TC-allocatable iff its bin count >= ceil(blockRows*blockColumns*delta)
//   * tcNNZ = sum of counts over qualifying blocks; tcBlocks = #qualifying blocks
//
// Method: a dense per-block atomic histogram (a block holds <= blockRows*
// blockColumns <= 8192 nnz, so int bins never overflow), then a threshold
// reduction. No sorting; O(nnz) atomics + O(#blocks) reduction. The matrix is
// uploaded once per (reordered) variant and reused across all (block,skip).

#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <thrust/transform_reduce.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <cstdio>
#include <cmath>
#include <algorithm>

#ifndef COBRA_GPU_CUDA_CHECK
#define COBRA_GPU_CUDA_CHECK(x) do { cudaError_t e_=(x); if(e_!=cudaSuccess){ \
    std::fprintf(stderr,"[cobra_tune_gpu] CUDA error %s at %s:%d\n", \
    cudaGetErrorString(e_),__FILE__,__LINE__); std::abort(); } } while(0)
#endif

// deg(v) >= skip  ->  isActive (as int 0/1, so it doubles as the scan input)
__global__ void ctg_isActive(const int *__restrict__ off, int nrows, int skip,
                             int *__restrict__ isActive) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < nrows) isActive[v] = ((off[v + 1] - off[v]) >= skip) ? 1 : 0;
}

// rowOfNnz[e] = v for e in [off[v], off[v+1])  (built once per matrix)
__global__ void ctg_rowOfNnz(const int *__restrict__ off, int nrows,
                             int *__restrict__ rowOfNnz) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < nrows)
        for (int e = off[v]; e < off[v + 1]; e++) rowOfNnz[e] = v;
}

// Histogram: one bump per qualifying nnz, with WARP-AGGREGATED atomics.
// thread-per-nnz walks the sorted CSR, so a warp usually covers one row's
// clustered neighbours -> the same (row-block,col-seg) bin. __match_any_sync
// groups the lanes sharing a bin and a single leader does one atomicAdd(count),
// collapsing up to 32 contended atomics (from reordering's dense blocks) into 1.
__global__ void ctg_histogram(const int *__restrict__ ids,
                              const int *__restrict__ rowOfNnz,
                              const int *__restrict__ isActive,
                              const int *__restrict__ mapComp,
                              long long nnz, int nrows,
                              int blockRows, int blockColumns,
                              int block_segments,
                              int *__restrict__ hist) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long bin = -1;                     // -1 = this lane has no valid nnz
    if (e < nnz) {
        int v = rowOfNnz[e];
        if (isActive[v]) {
            int ui = ids[e];
            if (ui >= 0 && ui < nrows && isActive[ui]) {
                long long rb = (long long)(mapComp[v] - 1) / blockRows;
                long long cs = (long long)(mapComp[ui] - 1) / blockColumns;
                bin = rb * (long long)block_segments + cs;
            }
        }
    }
    // Aggregate within the warp: lanes sharing a bin elect one leader to atomic.
    unsigned activeMask = __activemask();
    // match on the 64-bit bin in two 32-bit halves (a bin matches iff both halves do).
    unsigned lo = (unsigned)(bin & 0xffffffffu);
    unsigned hi = (unsigned)((unsigned long long)bin >> 32);
    unsigned same = __match_any_sync(activeMask, lo) & __match_any_sync(activeMask, hi);
    int leader = __ffs(same) - 1;
    if (bin >= 0 && (threadIdx.x & 31) == leader)
        atomicAdd(&hist[bin], __popc(same));
}

// revMap[compactedRow] = originalRow  (for the CTA-per-row-block path)
__global__ void ctg_revMap(const int *__restrict__ isActive,
                           const int *__restrict__ mapComp, int nrows,
                           int *__restrict__ revMap) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < nrows && isActive[v]) revMap[mapComp[v] - 1] = v;
}

// Privatized histogram: one CTA per row-block, per-block column histogram held
// in shared memory so the hot-bin atomics (from reordering's dense clusters)
// hit shared memory instead of contending on global memory. Only usable when
// block_segments*sizeof(int) fits shared memory (few-row matrices); wide
// matrices fall back to the global-atomic path (which has little contention).
// g_out[0] += tcNNZ, g_out[1] += tcBlocks.
__global__ void ctg_hist_shared(const int *__restrict__ off,
                                const int *__restrict__ ids,
                                const int *__restrict__ revMap,
                                const int *__restrict__ isActive,
                                const int *__restrict__ mapComp,
                                int nActive, int nrows, int blockRows,
                                int blockColumns, int block_segments, int thresh,
                                unsigned long long *__restrict__ g_out) {
    extern __shared__ int sh[];
    __shared__ unsigned long long s_nnz, s_blk;
    const int tid = threadIdx.x, bd = blockDim.x;
    for (int i = tid; i < block_segments; i += bd) sh[i] = 0;
    if (tid == 0) { s_nnz = 0; s_blk = 0; }
    __syncthreads();

    const int vB = blockIdx.x * blockRows;
    const int vBend = min(vB + blockRows, nActive);
    for (int vi = vB + tid; vi < vBend; vi += bd) {
        const int v = revMap[vi];
        for (int e = off[v]; e < off[v + 1]; e++) {
            const int ui = ids[e];
            if (ui >= 0 && ui < nrows && isActive[ui]) {
                const int cs = (mapComp[ui] - 1) / blockColumns;
                atomicAdd(&sh[cs], 1);              // shared-memory atomic
            }
        }
    }
    __syncthreads();

    unsigned long long ln = 0, lb = 0;
    for (int i = tid; i < block_segments; i += bd) {
        int h = sh[i];
        if (h >= thresh) { ln += (unsigned long long)h; lb++; }
    }
    atomicAdd(&s_nnz, ln);
    atomicAdd(&s_blk, lb);
    __syncthreads();
    if (tid == 0) { atomicAdd(&g_out[0], s_nnz); atomicAdd(&g_out[1], s_blk); }
}

// (tcNNZ, tcBlocks) accumulator for the threshold reduction.
struct CtgAcc { long long nnz; long long blocks; };
struct CtgThresh {
    int thresh;
    __host__ __device__ CtgAcc operator()(int h) const {
        return (h >= thresh) ? CtgAcc{(long long)h, 1LL} : CtgAcc{0LL, 0LL};
    }
};
struct CtgPlus {
    __host__ __device__ CtgAcc operator()(const CtgAcc &a, const CtgAcc &b) const {
        return CtgAcc{a.nnz + b.nnz, a.blocks + b.blocks};
    }
};

// Per-matrix GPU counting context: uploads the CSR once, reuses scratch.
struct GpuCounter {
    int nrows = 0;
    long long nnz = 0;
    thrust::device_vector<int> d_off, d_ids, d_rowOfNnz, d_isActive, d_mapComp, d_hist, d_revMap;
    thrust::device_vector<unsigned long long> d_counters;  // [0]=tcNNZ, [1]=tcBlocks
    // Shared-memory privatized histogram (CTA per row-block) is DISABLED
    // (cap=0). It was tried to cut global-atomic contention on reordering's
    // dense clusters, but it was SLOWER on the graphs that matter (Reddit 0.72x,
    // Myciel 0.30x vs the global path): thread-per-row inside a CTA is badly
    // load-imbalanced on dense rows (Myciel ~1000 nnz/row leaves most of the CTA
    // idle), costing more than the atomic contention it removes. The global
    // thread-per-nnz kernel below is perfectly load-balanced and wins. The
    // shared kernels are kept for reference; re-enable only with per-nnz (not
    // per-row) work distribution inside the CTA.
    static constexpr int kSharedSegCap = 0;

    void init(const int *off, const int *ids, int nrows_, long long nnz_,
              const std::vector<BlockSize> &blocks) {
        nrows = nrows_; nnz = nnz_;
        d_off.assign(off, off + nrows + 1);
        d_ids.assign(ids, ids + nnz);
        d_rowOfNnz.resize(nnz);
        d_isActive.resize(nrows);
        d_mapComp.resize(nrows);
        d_revMap.resize(nrows);
        d_counters.resize(2);
        // Largest histogram over the candidate blocks is at skip=0 (nActive=nrows).
        long long maxEntries = 1;
        for (const auto &b : blocks) {
            long long seg = ((long long)nrows + b.cols - 1) / b.cols;
            long long rbs = ((long long)nrows + b.rows - 1) / b.rows;
            maxEntries = std::max(maxEntries, seg * rbs);
        }
        d_hist.resize(maxEntries);
        int t = 256, g = (int)((nrows + t - 1) / t);
        ctg_rowOfNnz<<<g, t>>>(thrust::raw_pointer_cast(d_off.data()), nrows,
                               thrust::raw_pointer_cast(d_rowOfNnz.data()));
        COBRA_GPU_CUDA_CHECK(cudaGetLastError());
        COBRA_GPU_CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Same signature/semantics as the CPU countTCNNZs.
    long long count(int blockRows, int blockColumns, double delta, int skip,
                    long long *outBlocks) {
        const int nnzThresh =
            (int)std::ceil((double)blockRows * (double)blockColumns * delta);
        int *pOff = thrust::raw_pointer_cast(d_off.data());
        int *pIds = thrust::raw_pointer_cast(d_ids.data());
        int *pRow = thrust::raw_pointer_cast(d_rowOfNnz.data());
        int *pAct = thrust::raw_pointer_cast(d_isActive.data());
        int *pMap = thrust::raw_pointer_cast(d_mapComp.data());
        int *pHist = thrust::raw_pointer_cast(d_hist.data());

        int t = 256, g = (int)((nrows + t - 1) / t);
        ctg_isActive<<<g, t>>>(pOff, nrows, skip, pAct);
        COBRA_GPU_CUDA_CHECK(cudaGetLastError());

        // mapComp = inclusive scan of isActive; nActive = last element.
        thrust::inclusive_scan(thrust::device, d_isActive.begin(),
                               d_isActive.end(), d_mapComp.begin());
        int nActive = d_mapComp[nrows - 1];
        if (nActive == 0) { if (outBlocks) *outBlocks = 0; return 0; }

        int block_segments = (nActive + blockColumns - 1) / blockColumns;
        int nRowBlocks = (nActive + blockRows - 1) / blockRows;

        // Fast path: privatized shared-memory histogram (CTA per row-block).
        // Avoids global-atomic contention from reordering's dense clusters.
        if (block_segments <= kSharedSegCap) {
            int *pRev = thrust::raw_pointer_cast(d_revMap.data());
            unsigned long long *pCnt = thrust::raw_pointer_cast(d_counters.data());
            ctg_revMap<<<g, t>>>(pAct, pMap, nrows, pRev);
            COBRA_GPU_CUDA_CHECK(cudaMemset(pCnt, 0, 2 * sizeof(unsigned long long)));
            size_t shmem = (size_t)block_segments * sizeof(int);
            ctg_hist_shared<<<nRowBlocks, 256, shmem>>>(
                pOff, pIds, pRev, pAct, pMap, nActive, nrows, blockRows,
                blockColumns, block_segments, nnzThresh, pCnt);
            COBRA_GPU_CUDA_CHECK(cudaGetLastError());
            unsigned long long h[2];
            COBRA_GPU_CUDA_CHECK(cudaMemcpy(h, pCnt, 2 * sizeof(unsigned long long),
                                            cudaMemcpyDeviceToHost));
            if (outBlocks) *outBlocks = (long long)h[1];
            return (long long)h[0];
        }

        // Fallback: dense global-atomic histogram (wide matrices, low contention).
        long long entries = (long long)nRowBlocks * block_segments;
        COBRA_GPU_CUDA_CHECK(cudaMemset(pHist, 0, entries * sizeof(int)));
        long long gh = (nnz + t - 1) / t;
        ctg_histogram<<<(unsigned)gh, t>>>(pIds, pRow, pAct, pMap, nnz, nrows,
                                           blockRows, blockColumns,
                                           block_segments, pHist);
        COBRA_GPU_CUDA_CHECK(cudaGetLastError());

        CtgAcc acc = thrust::transform_reduce(
            thrust::device, d_hist.begin(), d_hist.begin() + entries,
            CtgThresh{nnzThresh}, CtgAcc{0, 0}, CtgPlus{});
        if (outBlocks) *outBlocks = acc.blocks;
        return acc.nnz;
    }
};

#include "src/utils/reuse_gpu.cuh"

// Upload the column array and measure reuse. `h2dSeconds` receives the upload time,
// which is not part of the check itself.
static double gpuColumnReuse(const int *ids, long long nnz, long long window,
                             double *h2dSeconds = nullptr, double *checkSeconds = nullptr) {
    if (nnz <= 0) return 0.0;
    COBRA_GPU_CUDA_CHECK(cudaDeviceSynchronize());
    double t0 = get_time();
    thrust::device_vector<int> d_ids(ids, ids + nnz);
    COBRA_GPU_CUDA_CHECK(cudaDeviceSynchronize());
    double t1 = get_time();
    double r = columnReuseOnDevice(thrust::raw_pointer_cast(d_ids.data()), nnz, window);
    COBRA_GPU_CUDA_CHECK(cudaDeviceSynchronize());
    double t2 = get_time();
    if (h2dSeconds) *h2dSeconds = t1 - t0;
    if (checkSeconds) *checkSeconds = t2 - t1;
    return r;
}
