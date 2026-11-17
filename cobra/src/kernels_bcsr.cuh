#pragma once
// --------------------------------------------------------------------------
// BCSR (Block-CSR / "Block-Sparse") SpMM, for the format comparison (eval_csr_formats).
//
// A is stored as R x C dense blocks. A block is materialised if it holds at
// least one non-zero, and then ALL R*C entries are stored, zeros included.
// That is the defining trade: a regular inner loop and amortised index
// metadata, paid for by re-materialising redundant zeros -- exactly what the
// CUDA-core path exists to avoid.
//
//   blk_offs[br]        first block of block-row br      (nbrows+1 entries)
//   blk_cols[b]         block-column of block b, i.e. its first real column
//   blk_vals[b*R*C + i] the R x C tile, row-major within the block
//
// Same dense-side implementation as the CSR/ELL kernels in kernels_coo_ell.cuh:
// warp per (row, 256-column tile), __half2 vectorised loads, four 64-column
// strides per warp. One warp handles one real row, so the R rows of a block row
// are handled by R warps that each re-read the same block metadata; that mirrors
// how a BCSR SpMM is normally written for a tall-skinny dense operand.
//
// C must be zero-initialised before launch (the epilogue accumulates).
// --------------------------------------------------------------------------

#include <cuda_fp16.h>

template <int R, int C>
__global__ void __launch_bounds__(256)
    bcsr_kernel256_fp16_vld(__half *__restrict__ Cm,
                            const int *__restrict__ blk_offs,
                            const int *__restrict__ blk_cols,
                            const __half *__restrict__ blk_vals,
                            const __half *__restrict__ B,
                            int nrows, int dcols)
{
    const int row = ((int)blockIdx.x) * 8 + (int)threadIdx.y;
    if (row >= nrows)
    {
        return;
    }
    const int br = row / R;         // block row
    const int rin = row - br * R;   // which row inside the block

    __half z = 0.0f;
    __half2 acc0s = __halves2half2(z, z);
    __half2 acc1s = __halves2half2(z, z);
    __half2 acc2s = __halves2half2(z, z);
    __half2 acc3s = __halves2half2(z, z);

    const int cbase = (((int)blockIdx.y) * 256) + ((int)threadIdx.x) * 2;
    const int bstart = blk_offs[br], bend = blk_offs[br + 1];

    for (int b = bstart; b < bend; ++b)
    {
        const int col0 = blk_cols[b];
        // The block's own row `rin`: C contiguous values, zeros included.
        const __half *av = blk_vals + (long long)b * (R * C) + (long long)rin * C;
#pragma unroll
        for (int c = 0; c < C; ++c)
        {
            const __half a_val = av[c];
            const __half2 a_vals = __halves2half2(a_val, a_val);
            const long long bo = (long long)(col0 + c) * dcols + cbase;
            const __half2 *b0 = reinterpret_cast<const __half2 *>(B + bo);
            const __half2 *b1 = reinterpret_cast<const __half2 *>(B + bo + 64);
            const __half2 *b2 = reinterpret_cast<const __half2 *>(B + bo + 128);
            const __half2 *b3 = reinterpret_cast<const __half2 *>(B + bo + 192);
            acc0s = __hfma2(a_vals, b0[0], acc0s);
            acc1s = __hfma2(a_vals, b1[0], acc1s);
            acc2s = __hfma2(a_vals, b2[0], acc2s);
            acc3s = __hfma2(a_vals, b3[0], acc3s);
        }
    }

    const long long o = (long long)row * dcols + cbase;
    Cm[o]       += acc0s.x;  Cm[o + 1]   += acc0s.y;
    Cm[o + 64]  += acc1s.x;  Cm[o + 65]  += acc1s.y;
    Cm[o + 128] += acc2s.x;  Cm[o + 129] += acc2s.y;
    Cm[o + 192] += acc3s.x;  Cm[o + 193] += acc3s.y;
}
