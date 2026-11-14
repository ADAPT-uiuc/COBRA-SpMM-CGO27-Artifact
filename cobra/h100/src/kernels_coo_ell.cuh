#pragma once
// Alternative CUDA-core (non-Tensor-Core) SpMM kernels for the COO and ELL
// sparse formats, provided as a direct comparison point to the CSR kernel used
// on COBRA's CUDA-core residue (see paper A-Q1 / rebuttal: CSR vs ELL/COO/BSR).
//
// All kernels mirror the CSR fp16 vectorized-load kernel
// (`default_function_kernel256_fp16_vld` in kernels.cu):
//   * launch block  = (32, 8)  -> one warp per work item, 8 warps per CTA
//   * dense width N  = 256      -> each lane owns 2 columns per chunk, 4 chunks
//                                  (offsets 0/64/128/192) covering all 256 cols
//   * fp16 accumulation via __half2, matching the all-fp16 CSR residue path.
// Only the *sparse-matrix* access pattern differs, so any runtime gap is
// attributable to the format, not the dense-side implementation.

#include <cuda_fp16.h>

// --------------------------------------------------------------------------
// ELL: column-major, padded to the maximum row length (maxrl).
//   ell_cols[j*nrows + row], ell_vals[j*nrows + row] for j in [0, maxrl).
// Warp-per-row + register accumulation + single store, exactly like CSR.
//
// Two variants:
//  * _pad : naive fixed-length loop over maxrl. Padding slots carry col=0,
//           val=0 and are multiplied-in without a branch -- every row pays for
//           the longest row (the classic ELL "padding blowup"). Kept as the
//           worst-case reference.
//  * (default, early-exit): padding slots carry col = -1. Because a whole warp
//           shares one row, the `col < 0` break is UNIFORM across the warp (no
//           intra-warp divergence), so each row does only its true length of
//           work -- ELL's regular layout with CSR-equivalent compute/traffic.
//           Padded storage is still allocated, but padding is never read.
// --------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256)
    ell_kernel256_fp16_vld_pad(__half *__restrict__ C,
                               const int *__restrict__ ell_cols,
                               const __half *__restrict__ ell_vals,
                               const __half *__restrict__ B,
                               int nrows, int maxrl, int dcols)
{
    int row = ((int)blockIdx.x) * 8 + (int)threadIdx.y;
    if (row < nrows)
    {
        __half z = 0.0f;
        __half2 acc0s = __halves2half2(z, z);
        __half2 acc1s = __halves2half2(z, z);
        __half2 acc2s = __halves2half2(z, z);
        __half2 acc3s = __halves2half2(z, z);

        const int cbase = (((int)blockIdx.y) * 256) + ((int)threadIdx.x) * 2;

        for (int j = 0; j < maxrl; ++j)
        {
            const long long slot = (long long)j * nrows + row;
            const int col = max(ell_cols[slot], 0);  // clamp -1 padding to B[0]
            const __half a_val = ell_vals[slot];      // padding val = 0
            const __half2 a_vals = __halves2half2(a_val, a_val);

            const __half2 *b0 = reinterpret_cast<const __half2 *>(
                B + (long long)col * dcols + cbase);
            const __half2 *b1 = reinterpret_cast<const __half2 *>(
                B + (long long)col * dcols + cbase + 64);
            const __half2 *b2 = reinterpret_cast<const __half2 *>(
                B + (long long)col * dcols + cbase + 128);
            const __half2 *b3 = reinterpret_cast<const __half2 *>(
                B + (long long)col * dcols + cbase + 192);

            acc0s = __hfma2(a_vals, b0[0], acc0s);
            acc1s = __hfma2(a_vals, b1[0], acc1s);
            acc2s = __hfma2(a_vals, b2[0], acc2s);
            acc3s = __hfma2(a_vals, b3[0], acc3s);
        }

        const long long o = (long long)row * dcols + cbase;
        C[o]        += acc0s.x;  C[o + 1]   += acc0s.y;
        C[o + 64]   += acc1s.x;  C[o + 65]  += acc1s.y;
        C[o + 128]  += acc2s.x;  C[o + 129] += acc2s.y;
        C[o + 192]  += acc3s.x;  C[o + 193] += acc3s.y;
    }
}

extern "C" __global__ void __launch_bounds__(256)
    ell_kernel256_fp16_vld(__half *__restrict__ C,
                           const int *__restrict__ ell_cols,
                           const __half *__restrict__ ell_vals,
                           const __half *__restrict__ B,
                           int nrows, int maxrl, int dcols)
{
    int row = ((int)blockIdx.x) * 8 + (int)threadIdx.y;
    if (row < nrows)
    {
        __half z = 0.0f;
        __half2 acc0s = __halves2half2(z, z);
        __half2 acc1s = __halves2half2(z, z);
        __half2 acc2s = __halves2half2(z, z);
        __half2 acc3s = __halves2half2(z, z);

        const int cbase = (((int)blockIdx.y) * 256) + ((int)threadIdx.x) * 2;

        for (int j = 0; j < maxrl; ++j)
        {
            const long long slot = (long long)j * nrows + row;
            const int col = ell_cols[slot];
            if (col < 0) break;   // uniform across the warp -> no divergence
            const __half a_val = ell_vals[slot];
            const __half2 a_vals = __halves2half2(a_val, a_val);

            const __half2 *b0 = reinterpret_cast<const __half2 *>(
                B + (long long)col * dcols + cbase);
            const __half2 *b1 = reinterpret_cast<const __half2 *>(
                B + (long long)col * dcols + cbase + 64);
            const __half2 *b2 = reinterpret_cast<const __half2 *>(
                B + (long long)col * dcols + cbase + 128);
            const __half2 *b3 = reinterpret_cast<const __half2 *>(
                B + (long long)col * dcols + cbase + 192);

            acc0s = __hfma2(a_vals, b0[0], acc0s);
            acc1s = __hfma2(a_vals, b1[0], acc1s);
            acc2s = __hfma2(a_vals, b2[0], acc2s);
            acc3s = __hfma2(a_vals, b3[0], acc3s);
        }

        const long long o = (long long)row * dcols + cbase;
        C[o]        += acc0s.x;  C[o + 1]   += acc0s.y;
        C[o + 64]   += acc1s.x;  C[o + 65]  += acc1s.y;
        C[o + 128]  += acc2s.x;  C[o + 129] += acc2s.y;
        C[o + 192]  += acc3s.x;  C[o + 193] += acc3s.y;
    }
}

// Row-major, early-exit ELL: ell_cols[row*maxrl + j] / ell_vals[row*maxrl + j].
// Under warp-per-row the col/val index stream is now contiguous per row (like
// CSR), removing the strided-broadcast penalty of the column-major layout;
// padding still uses col = -1 as the per-row early-exit sentinel.
extern "C" __global__ void __launch_bounds__(256)
    ell_kernel256_fp16_vld_rm(__half *__restrict__ C,
                              const int *__restrict__ ell_cols,
                              const __half *__restrict__ ell_vals,
                              const __half *__restrict__ B,
                              int nrows, int maxrl, int dcols)
{
    int row = ((int)blockIdx.x) * 8 + (int)threadIdx.y;
    if (row < nrows)
    {
        __half z = 0.0f;
        __half2 acc0s = __halves2half2(z, z);
        __half2 acc1s = __halves2half2(z, z);
        __half2 acc2s = __halves2half2(z, z);
        __half2 acc3s = __halves2half2(z, z);

        const int cbase = (((int)blockIdx.y) * 256) + ((int)threadIdx.x) * 2;
        const long long rbase = (long long)row * maxrl;

        for (int j = 0; j < maxrl; ++j)
        {
            const int col = ell_cols[rbase + j];
            if (col < 0) break;   // uniform across the warp -> no divergence
            const __half a_val = ell_vals[rbase + j];
            const __half2 a_vals = __halves2half2(a_val, a_val);

            const __half2 *b0 = reinterpret_cast<const __half2 *>(
                B + (long long)col * dcols + cbase);
            const __half2 *b1 = reinterpret_cast<const __half2 *>(
                B + (long long)col * dcols + cbase + 64);
            const __half2 *b2 = reinterpret_cast<const __half2 *>(
                B + (long long)col * dcols + cbase + 128);
            const __half2 *b3 = reinterpret_cast<const __half2 *>(
                B + (long long)col * dcols + cbase + 192);

            acc0s = __hfma2(a_vals, b0[0], acc0s);
            acc1s = __hfma2(a_vals, b1[0], acc1s);
            acc2s = __hfma2(a_vals, b2[0], acc2s);
            acc3s = __hfma2(a_vals, b3[0], acc3s);
        }

        const long long o = (long long)row * dcols + cbase;
        C[o]        += acc0s.x;  C[o + 1]   += acc0s.y;
        C[o + 64]   += acc1s.x;  C[o + 65]  += acc1s.y;
        C[o + 128]  += acc2s.x;  C[o + 129] += acc2s.y;
        C[o + 192]  += acc3s.x;  C[o + 193] += acc3s.y;
    }
}

// --------------------------------------------------------------------------
// COO: (coo_rows, coo_cols, coo_vals), one entry per non-zero, no row pointer.
// Warp-per-nonzero. Because entries of the same row are not grouped, the row
// reduction cannot be done in registers -- each non-zero must atomically add
// its contribution into C. This is the fundamental COO cost for SpMM's
// row-wise accumulation (atomics + no reuse of the loaded B row across a row's
// non-zeros). __half2 atomicAdd keeps the dense access coalesced/vectorized.
// C must be zero-initialised before launch.
// --------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256)
    coo_kernel256_fp16_vld(__half *__restrict__ C,
                           const int *__restrict__ coo_rows,
                           const int *__restrict__ coo_cols,
                           const __half *__restrict__ coo_vals,
                           const __half *__restrict__ B,
                           long long nnz, int dcols)
{
    const long long e = (long long)blockIdx.x * 8 + (int)threadIdx.y;
    if (e < nnz)
    {
        const int row = coo_rows[e];
        const int col = coo_cols[e];
        const __half a_val = coo_vals[e];
        const __half2 a_vals = __halves2half2(a_val, a_val);

        const int cbase = (((int)blockIdx.y) * 256) + ((int)threadIdx.x) * 2;

        const __half2 *b0 = reinterpret_cast<const __half2 *>(
            B + (long long)col * dcols + cbase);
        const __half2 *b1 = reinterpret_cast<const __half2 *>(
            B + (long long)col * dcols + cbase + 64);
        const __half2 *b2 = reinterpret_cast<const __half2 *>(
            B + (long long)col * dcols + cbase + 128);
        const __half2 *b3 = reinterpret_cast<const __half2 *>(
            B + (long long)col * dcols + cbase + 192);

        const __half2 c0 = __hmul2(a_vals, b0[0]);
        const __half2 c1 = __hmul2(a_vals, b1[0]);
        const __half2 c2 = __hmul2(a_vals, b2[0]);
        const __half2 c3 = __hmul2(a_vals, b3[0]);

        const long long o = (long long)row * dcols + cbase;
        atomicAdd(reinterpret_cast<__half2 *>(C + o),       c0);
        atomicAdd(reinterpret_cast<__half2 *>(C + o + 64),  c1);
        atomicAdd(reinterpret_cast<__half2 *>(C + o + 128), c2);
        atomicAdd(reinterpret_cast<__half2 *>(C + o + 192), c3);
    }
}
