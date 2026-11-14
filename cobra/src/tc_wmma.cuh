// tc_wmma.cuh: COBRA's Tensor-Core kernel for the A100 (sm_80).
//
// Built instead of the H100 wgmma/TMA kernel when COBRA_TC_WMMA is defined, which the
// CMakeLists does for COBRA_ARCH=80. Everything around the kernel (GPU formatting, the
// CSR residue kernels, the stream overlap and the fp32 merge) is the same code on both GPUs.
//
// The algorithm is the a100 branch's `_v0` kernel (eval_cuda_param_*_v0.cu), the one behind
// the paper's A100 numbers: each thread block owns one row-block group, stages each BM x BK
// A tile in shared memory, loads the B fragments straight from global memory (no shared
// memory B, no cp.async double buffering), and runs 16x16x16 wmma with one warp per
// 16-column strip of the BN-wide output. Two mechanical changes from `_v0`:
//   - it reads the operand layouts the H100 path builds: B is transposed and compacted
//     (dBT, N x ldB row-major, i.e. a col-major B), and C is written transposed and
//     compacted (dCT, col-major with stride ldC), so it plugs into the same merge kernels;
//   - each B fragment is loaded once per k-step and reused across the BM/16 row tiles, and
//     the A tile is copied with 16-byte loads.
//
// floatX must be defined before this header is included. CT is the accumulator/output
// type: float for the fp32-accumulator builds, __half for the A16 builds.
#pragma once
#include <mma.h>

constexpr int tc_wmma_threads(int BN) { return (BN / 16) * 32; }

template <int BM, int BN, int BK, typename CT>
__global__ void __launch_bounds__((BN / 16) * 32)
tc_wmma(CT *C, const floatX *A, const floatX *BT, int ldC, int ldB,
        const int *x_ptr, const int *y_ptr, const int *offsets_ptr) {
    using namespace nvcuda;
    constexpr int W = 16;
    constexpr int TM = BM / W, TK = BK / W;
    static_assert(BM % W == 0 && BK % W == 0 && BN % W == 0, "tile sizes");
    static_assert((BM * BK * sizeof(floatX)) % 16 == 0, "16-byte A copy");

    __shared__ __align__(128) floatX sA[BM * BK];

    const int row0 = x_ptr[blockIdx.x];        // first (compacted) row of this row-block
    const int off0 = offsets_ptr[blockIdx.x];
    const int off1 = offsets_ptr[blockIdx.x + 1];
    const int col0 = (threadIdx.x / 32) * W;   // this warp's 16 output columns

    wmma::fragment<wmma::accumulator, W, W, W, CT> acc[TM];
#pragma unroll
    for (int m = 0; m < TM; m++) wmma::fill_fragment(acc[m], (CT)0.0f);

    constexpr int VEC = BM * BK * (int)sizeof(floatX) / 16;
    for (int ki = off0; ki < off1; ki++) {
        const int4 *src = reinterpret_cast<const int4 *>(A + (long long)ki * BM * BK);
        int4 *dst = reinterpret_cast<int4 *>(sA);
        for (int i = threadIdx.x; i < VEC; i += blockDim.x) dst[i] = src[i];
        __syncthreads();

        // B^T row n, column y_ptr[ki] + k: element (k, n) of the col-major B block.
        const floatX *b = BT + (long long)col0 * ldB + y_ptr[ki];
#pragma unroll
        for (int k = 0; k < TK; k++) {
            wmma::fragment<wmma::matrix_b, W, W, W, floatX, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, b + k * W, ldB);
#pragma unroll
            for (int m = 0; m < TM; m++) {
                wmma::fragment<wmma::matrix_a, W, W, W, floatX, wmma::row_major> fa;
                wmma::load_matrix_sync(fa, sA + m * W * BK + k * W, BK);
                wmma::mma_sync(acc[m], fa, fb, acc[m]);
            }
        }
        __syncthreads();
    }

    // dCT is col-major with stride ldC (a multiple of BM), so all BM rows are in-bounds.
#pragma unroll
    for (int m = 0; m < TM; m++)
        wmma::store_matrix_sync(C + (long long)col0 * ldC + row0 + m * W, acc[m], ldC,
                                wmma::mem_col_major);
}
