#pragma once
// fp32 Tensor-Core partial buffer (dCT) -- helpers for the two-stream merge.
//
// The TC stream and the CSR stream each produce a partial result for C and the
// two are summed. dCT used to be stored in floatX (fp16/bf16), so the wgmma
// fp32 accumulator was rounded on the way out and the merge itself was done in
// 16-bit: every TC-covered output element paid an extra rounding, and a row
// touched by both streams paid three where a CSR-only row pays one.
//
// Keeping dCT in fp32 and accumulating the merge in fp32 (rounding once, at the
// final store into C) removes that. Measured on the eval configs: TC-saturated
// cases improve a lot (Myciel17 -15.2% rmse, Reddit dens=64/skip=64 -14.0%),
// TC-light cases improve slightly (Products/LiveJournal -0.08%), non-TC configs
// are bit-identical, and the runtime cost is <= 0.8% (two configs got faster).
// dCT doubles in size (compRowsPad*N*4B), which is small next to B.
//
// This applies ONLY to the fp32-accumulator builds. In the A16 builds the wgmma
// accumulator is itself 16-bit, so the store loses nothing and the merge
// rounding is swamped by the thousands of fp16 additions inside the kernel:
// measured rmse there is identical to the last digit with or without this
// change (Myciel17 0.273077, Reddit 0.121869, Products 0.0245776), while the
// wider buffer costs 0.2-0.7% runtime. Those builds keep the 16-bit path.

#include <cuda_runtime.h>

// C (floatX, row-mapped) -> dCT (fp32, transposed/compacted). Replaces the
// same-type transpose_map for the one-off initialisation of dCT.
template <typename T>
__global__ void transpose_map_cvt(const T *in, float *out, int m, int n,
                                  int colFact, int *mapR)
{
     int ri = blockIdx.x;
     int ro = mapR[ri];
     int ci = threadIdx.x;
     int idxO = ci * colFact + ri;
     if (idxO < (colFact * n))
          out[idxO] = static_cast<float>(in[ro * blockDim.x + ci]);
}

// C += dCT, accumulated in fp32 and rounded once on the store back into C.
template <typename T>
__global__ void __launch_bounds__(256)
    inplace_addT_map_f32(T *a, const float *b, int mA, int mB, int *mapR)
{
     int tx = blockIdx.x;
     int ty = threadIdx.x;
     if (tx < mB) {
          int idx = mapR[tx] * blockDim.x + ty;
          a[idx] = static_cast<T>(static_cast<float>(a[idx]) + b[ty * mB + tx]);
     }
}
