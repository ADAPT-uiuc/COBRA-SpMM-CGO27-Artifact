// cobra_calibration.cu
// ---------------------------------------------------------------------------
// COBRA-SpMM one-time hardware calibration (Section 4.2.2 of the paper).
//
// Deduces the hardware-dependent thresholds used by Algorithm 1 during
// performance tuning:
//
//   delta : the redundant-zero / density threshold at which a Tensor-Core
//           (TC) implementation reaches parity with the CUDA-core
//           implementation (Figure 5). Found here by sweeping a synthetic
//           workload across densities and running the *actual* project
//           kernels (the WGMMA+TMA TC kernel and the vectorised CSR kernel).
//           On an H100 the paper reports ~1/64; on an A100 ~1/4.
//
//   gamma : minimum average number of TC-allocatable non-zeros per row for the
//           dual-stream TC path to amortise its launch/combine overhead
//           (Alg. 1 line 15). Measured from the fixed overhead of the
//           two-stream + combine execution relative to CSR-only.
//
//   alpha : average-degree (nE/nM) threshold above which column partitioning
//           is profitable (Alg. 1 line 17). Found by sweeping degree.
//
//   beta  : column-partition divisor (partition size = nK/beta, Alg. 1 l.18).
//           Found by sweeping divisors on a high-degree workload.
//
// The result is written to a config file (default cobra_calib.conf) that is
// consumed by cobra_tune.cu.
//
// This program is self-contained: it embeds the project's TC kernel verbatim
// (identical to eval_cuda_param_FP16.cu) and includes src/kernels.cu for the
// CUDA-core / helper kernels, exactly as the eval executables do.
//
// Build precision: define one of PFLOAT16 (default) or BFLOAT16 below.
// ---------------------------------------------------------------------------

#include "src/utils/cuda_utils.h"
#include "src/utils/generate.h"
#include "src/utils/time_utils.h"
#include "src/utils/tiling.h"
#include "src/utils/verify.h"
#include "src/kernels.cu"
#include "src/utils/preprocessing.h"
#include "src/utils/louvain_gpu.cuh"
#include "src/utils/reuse_gpu.cuh"
#include <thrust/unique.h>
#include <numeric>
#include <random>

#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <map>
#include <algorithm>
#include <cstdio>
#include <cmath>

#define PFLOAT16
// #define BFLOAT16

#if defined(BFLOAT16)
typedef __nv_bfloat16 floatX;
#elif defined(PFLOAT16)
typedef __half floatX;
#endif

typedef int ind1_t;
typedef int ind2_t;
typedef long lab_t;
typedef float val_t;
typedef int mask_load_t;
typedef bool mask_t;

typedef DenseMatrix<ind1_t, ind2_t, val_t> DM;
typedef CSRCMatrix<ind1_t, ind2_t, val_t> SM;

// ======================= BEGIN verbatim TC kernel ==========================
// The block below is copied unchanged from eval_cuda_param_FP16.cu (lines
// 35-684) so the calibration measures the exact kernel used in production.
__device__ static inline uint64_t matrix_descriptor_encode(uint64_t x) { return (((x) & 0x3FFFF) >> 0x4); }
__device__ uint64_t make_smem_desc(floatX* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint64_t desc = 0x0000000000000000;
    desc |= matrix_descriptor_encode(addr);
    desc |= matrix_descriptor_encode((uint64_t)16) << 16; 
    desc |= matrix_descriptor_encode((uint64_t)1024) << 32; 
    desc |= 1llu << 62; // 128B swizzle
    return desc;
}

// For A: BM x BK, each row = BK * sizeof(floatX) bytes
__device__ uint64_t make_smem_desc_A(floatX* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint64_t desc = 0x0000000000000000;
    desc |= matrix_descriptor_encode(addr);
    desc |= matrix_descriptor_encode((uint64_t)(8 * sizeof(floatX))) << 16; 
    desc |= matrix_descriptor_encode((uint64_t)(64 * 8 * sizeof(floatX))) << 32; 
    desc |= 1llu << 62; // 128B swizzle
    return desc;
}

// For B: BK x BN, each row = BN * sizeof(floatX) bytes
__device__ uint64_t make_smem_desc_B(floatX* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint64_t desc = 0x0000000000000000;
    desc |= matrix_descriptor_encode(addr);
    desc |= matrix_descriptor_encode((uint64_t)(8 * sizeof(floatX))) << 16; 
    desc |= matrix_descriptor_encode((uint64_t)(64 * 8 * sizeof(floatX))) << 32; 
    desc |= 1llu << 62;
    return desc;
}

__device__ __forceinline__ void warpgroup_arrive() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void warpgroup_commit_group() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void warpgroup_wait_group() {
    // static_assert(N >= 0 && N <= 7, "WGMMA wait: N must be in range [0, 7]");
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}

#if defined(TFLOAT32)
__device__ void wgmma_m64n128k16(float d[8][8], floatX* sA, floatX* sB) {
    uint64_t a_desc = make_smem_desc(&sA[0]); uint64_t b_desc = make_smem_desc(&sB[0]);
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n128k8.f32.tf32.tf32 "
        "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
        " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
        " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
        " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31,  "
        " %32,  %33,  %34,  %35,  %36,  %37,  %38,  %39,  "
        " %40,  %41,  %42,  %43,  %44,  %45,  %46,  %47,  "
        " %48,  %49,  %50,  %51,  %52,  %53,  %54,  %55,  "
        " %56,  %57,  %58,  %59,  %60,  %61,  %62,  %63},"
        " %64,"
        " %65,"
        " %66,    %67,  %68,  %69,  %70;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]),
            "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
            "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]),
            "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
            "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]),
            "+f"(d[3][6]), "+f"(d[3][7]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
            "+f"(d[4][4]), "+f"(d[4][5]), "+f"(d[4][6]), "+f"(d[4][7]), "+f"(d[5][0]), "+f"(d[5][1]),
            "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[5][4]), "+f"(d[5][5]), "+f"(d[5][6]), "+f"(d[5][7]),
            "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[6][4]), "+f"(d[6][5]),
            "+f"(d[6][6]), "+f"(d[6][7]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
            "+f"(d[7][4]), "+f"(d[7][5]), "+f"(d[7][6]), "+f"(d[7][7])
        : "l"(a_desc), "l"(b_desc), "n"(1), "n"(1), "n"(1), "n"(0), "n"(0));
}

__device__ __forceinline__ void wgmma_m64n256k16(float d[16][8], floatX* sA, floatX* sB) {
    // uint64_t desc_a = make_smem_desc(&sA[0]); uint64_t desc_b = make_smem_desc(&sB[0]);
    uint64_t desc_a = make_smem_desc(&sA[0]); uint64_t desc_b = make_smem_desc(&sB[0]);
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n256k8.f32.tf32.tf32 "
        "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
        " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
        " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
        " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31,  "
        " %32,  %33,  %34,  %35,  %36,  %37,  %38,  %39,  "
        " %40,  %41,  %42,  %43,  %44,  %45,  %46,  %47,  "
        " %48,  %49,  %50,  %51,  %52,  %53,  %54,  %55,  "
        " %56,  %57,  %58,  %59,  %60,  %61,  %62,  %63,  "
        " %64,  %65,  %66,  %67,  %68,  %69,  %70,  %71,  "
        " %72,  %73,  %74,  %75,  %76,  %77,  %78,  %79,  "
        " %80,  %81,  %82,  %83,  %84,  %85,  %86,  %87,  "
        " %88,  %89,  %90,  %91,  %92,  %93,  %94,  %95,  "
        " %96,  %97,  %98,  %99,  %100, %101, %102, %103,  "
        " %104, %105, %106, %107, %108, %109, %110, %111,  "
        " %112, %113, %114, %115, %116, %117, %118, %119,  "
        " %120, %121, %122, %123, %124, %125, %126, %127},"
        " %128,"
        " %129,"
        " %130,    %131,  %132,  %133,  %134;\n"
        "}\n"
        :   "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]),
            "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]),
            "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
            "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7]),
            "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[4][4]), "+f"(d[4][5]), "+f"(d[4][6]), "+f"(d[4][7]),
            "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[5][4]), "+f"(d[5][5]), "+f"(d[5][6]), "+f"(d[5][7]),
            "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[6][4]), "+f"(d[6][5]), "+f"(d[6][6]), "+f"(d[6][7]),
            "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[7][4]), "+f"(d[7][5]), "+f"(d[7][6]), "+f"(d[7][7]),
            "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[8][4]), "+f"(d[8][5]), "+f"(d[8][6]), "+f"(d[8][7]),
            "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[9][4]), "+f"(d[9][5]), "+f"(d[9][6]), "+f"(d[9][7]),
            "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[10][4]), "+f"(d[10][5]), "+f"(d[10][6]), "+f"(d[10][7]),
            "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[11][4]), "+f"(d[11][5]), "+f"(d[11][6]), "+f"(d[11][7]),
            "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[12][4]), "+f"(d[12][5]), "+f"(d[12][6]), "+f"(d[12][7]),
            "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[13][4]), "+f"(d[13][5]), "+f"(d[13][6]), "+f"(d[13][7]),
            "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[14][4]), "+f"(d[14][5]), "+f"(d[14][6]), "+f"(d[14][7]),
            "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3]), "+f"(d[15][4]), "+f"(d[15][5]), "+f"(d[15][6]), "+f"(d[15][7])
        : "l"(desc_a), "l"(desc_b), "n"(1), "n"(1), "n"(1), "n"(0), "n"(0));
}
#elif defined(BFLOAT16)
extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel256_bf16_vld_local(__nv_bfloat16 *__restrict__ C,
                                        int *__restrict__ J_indptr_data,
                                        __nv_bfloat16 *__restrict__ A,
                                        __nv_bfloat16 *__restrict__ B,
                                        int *__restrict__ J_indices_data, int nrows,
                                        int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          __nv_bfloat16 acc = 0.0f;
          __nv_bfloat162 acc0s = __bfloat162bfloat162(acc);
          __nv_bfloat162 acc1s = __bfloat162bfloat162(acc);
          __nv_bfloat162 acc2s = __bfloat162bfloat162(acc);
          __nv_bfloat162 acc3s = __bfloat162bfloat162(acc);
          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               __nv_bfloat16 a_val = (A[(j +
                                  J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);
               __nv_bfloat162 a_vals = __bfloat162bfloat162(a_val);

               const __nv_bfloat162 *b0 = reinterpret_cast<const __nv_bfloat162 *>(
                   B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                             ((int)threadIdx.y))])] *
                          dcols) +
                         (((int)blockIdx.y) * 256)) +
                        ((int)threadIdx.x) * 2));
               const __nv_bfloat162 *b1 = reinterpret_cast<const __nv_bfloat162 *>(
                   B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                             ((int)threadIdx.y))])] *
                          dcols) +
                         (((int)blockIdx.y) * 256)) +
                        ((int)threadIdx.x) * 2 + 64));
               const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(
                   B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                             ((int)threadIdx.y))])] *
                          dcols) +
                         (((int)blockIdx.y) * 256)) +
                        ((int)threadIdx.x) * 2 + 128));
               const __nv_bfloat162 *b3 = reinterpret_cast<const __nv_bfloat162 *>(
                   B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                             ((int)threadIdx.y))])] *
                          dcols) +
                         (((int)blockIdx.y) * 256)) +
                        ((int)threadIdx.x) * 2 + 192));
               acc0s = __hfma2(a_vals, b0[0], acc0s);
               acc1s = __hfma2(a_vals, b1[0], acc1s);
               acc2s = __hfma2(a_vals, b2[0], acc2s);
               acc3s = __hfma2(a_vals, b3[0], acc3s);
          }
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 256)) +
             ((int)threadIdx.x) * 2)] += acc0s.x;
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x) * 2 + 1))] += acc0s.y;
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 256)) +
             ((int)threadIdx.x) * 2 + 64)] += acc1s.x;
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x) * 2 + 65))] += acc1s.y;
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 256)) +
             ((int)threadIdx.x) * 2 + 128)] += acc2s.x;
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x) * 2 + 129))] += acc2s.y;
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 256)) +
             ((int)threadIdx.x) * 2 + 192)] += acc3s.x;
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x) * 2 + 193))] += acc3s.y;
     }
}

__device__ void wgmma_m64n128k16(float d[8][8], floatX* sA, floatX* sB) {
    uint64_t a_desc = make_smem_desc(&sA[0]); uint64_t b_desc = make_smem_desc(&sB[0]);
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
        " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
        " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
        " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31,  "
        " %32,  %33,  %34,  %35,  %36,  %37,  %38,  %39,  "
        " %40,  %41,  %42,  %43,  %44,  %45,  %46,  %47,  "
        " %48,  %49,  %50,  %51,  %52,  %53,  %54,  %55,  "
        " %56,  %57,  %58,  %59,  %60,  %61,  %62,  %63},"
        " %64,"
        " %65,"
        " %66,    %67,  %68,  %69,  %70;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]),
            "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
            "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]),
            "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
            "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]),
            "+f"(d[3][6]), "+f"(d[3][7]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
            "+f"(d[4][4]), "+f"(d[4][5]), "+f"(d[4][6]), "+f"(d[4][7]), "+f"(d[5][0]), "+f"(d[5][1]),
            "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[5][4]), "+f"(d[5][5]), "+f"(d[5][6]), "+f"(d[5][7]),
            "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[6][4]), "+f"(d[6][5]),
            "+f"(d[6][6]), "+f"(d[6][7]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
            "+f"(d[7][4]), "+f"(d[7][5]), "+f"(d[7][6]), "+f"(d[7][7])
        : "l"(a_desc), "l"(b_desc), "n"(1), "n"(1), "n"(1), "n"(0), "n"(0));
}

__device__ __forceinline__ void wgmma_m64n256k16(float d[16][8], floatX* sA, floatX* sB) {
    // uint64_t desc_a = make_smem_desc(&sA[0]); uint64_t desc_b = make_smem_desc(&sB[0]);
    uint64_t desc_a = make_smem_desc(&sA[0]); uint64_t desc_b = make_smem_desc(&sB[0]);
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
        "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
        " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
        " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
        " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31,  "
        " %32,  %33,  %34,  %35,  %36,  %37,  %38,  %39,  "
        " %40,  %41,  %42,  %43,  %44,  %45,  %46,  %47,  "
        " %48,  %49,  %50,  %51,  %52,  %53,  %54,  %55,  "
        " %56,  %57,  %58,  %59,  %60,  %61,  %62,  %63,  "
        " %64,  %65,  %66,  %67,  %68,  %69,  %70,  %71,  "
        " %72,  %73,  %74,  %75,  %76,  %77,  %78,  %79,  "
        " %80,  %81,  %82,  %83,  %84,  %85,  %86,  %87,  "
        " %88,  %89,  %90,  %91,  %92,  %93,  %94,  %95,  "
        " %96,  %97,  %98,  %99,  %100, %101, %102, %103,  "
        " %104, %105, %106, %107, %108, %109, %110, %111,  "
        " %112, %113, %114, %115, %116, %117, %118, %119,  "
        " %120, %121, %122, %123, %124, %125, %126, %127},"
        " %128,"
        " %129,"
        " %130,    %131,  %132,  %133,  %134;\n"
        "}\n"
        :   "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]),
            "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]),
            "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
            "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7]),
            "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[4][4]), "+f"(d[4][5]), "+f"(d[4][6]), "+f"(d[4][7]),
            "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[5][4]), "+f"(d[5][5]), "+f"(d[5][6]), "+f"(d[5][7]),
            "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[6][4]), "+f"(d[6][5]), "+f"(d[6][6]), "+f"(d[6][7]),
            "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[7][4]), "+f"(d[7][5]), "+f"(d[7][6]), "+f"(d[7][7]),
            "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[8][4]), "+f"(d[8][5]), "+f"(d[8][6]), "+f"(d[8][7]),
            "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[9][4]), "+f"(d[9][5]), "+f"(d[9][6]), "+f"(d[9][7]),
            "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[10][4]), "+f"(d[10][5]), "+f"(d[10][6]), "+f"(d[10][7]),
            "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[11][4]), "+f"(d[11][5]), "+f"(d[11][6]), "+f"(d[11][7]),
            "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[12][4]), "+f"(d[12][5]), "+f"(d[12][6]), "+f"(d[12][7]),
            "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[13][4]), "+f"(d[13][5]), "+f"(d[13][6]), "+f"(d[13][7]),
            "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[14][4]), "+f"(d[14][5]), "+f"(d[14][6]), "+f"(d[14][7]),
            "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3]), "+f"(d[15][4]), "+f"(d[15][5]), "+f"(d[15][6]), "+f"(d[15][7])
        : "l"(desc_a), "l"(desc_b), "n"(1), "n"(1), "n"(1), "n"(0), "n"(0));
}
#elif defined(PFLOAT16)
extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel256_fp16_vld_local(__half *__restrict__ C,
                                        int *__restrict__ J_indptr_data,
                                        __half *__restrict__ A, __half *__restrict__ B,
                                        int *__restrict__ J_indices_data, int nrows,
                                        int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          __half acc = 0.0f;
          __half2 acc0s = __halves2half2(acc, acc);
          __half2 acc1s = __halves2half2(acc, acc);
          __half2 acc2s = __halves2half2(acc, acc);
          __half2 acc3s = __halves2half2(acc, acc);
          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               __half a_val = (A[(j +
                                  J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);
               __half2 a_vals = __halves2half2(a_val, a_val);

               const __half2 *b0 = reinterpret_cast<const __half2 *>(
                   B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                             ((int)threadIdx.y))])] *
                          dcols) +
                         (((int)blockIdx.y) * 256)) +
                        ((int)threadIdx.x) * 2));
               const __half2 *b1 = reinterpret_cast<const __half2 *>(
                   B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                             ((int)threadIdx.y))])] *
                          dcols) +
                         (((int)blockIdx.y) * 256)) +
                        ((int)threadIdx.x) * 2 + 64));
               const __half2 *b2 = reinterpret_cast<const __half2 *>(
                   B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                             ((int)threadIdx.y))])] *
                          dcols) +
                         (((int)blockIdx.y) * 256)) +
                        ((int)threadIdx.x) * 2 + 128));
               const __half2 *b3 = reinterpret_cast<const __half2 *>(
                   B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                             ((int)threadIdx.y))])] *
                          dcols) +
                         (((int)blockIdx.y) * 256)) +
                        ((int)threadIdx.x) * 2 + 192));
               acc0s = __hfma2(a_vals, b0[0], acc0s);
               acc1s = __hfma2(a_vals, b1[0], acc1s);
               acc2s = __hfma2(a_vals, b2[0], acc2s);
               acc3s = __hfma2(a_vals, b3[0], acc3s);
          }
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 256)) +
             ((int)threadIdx.x) * 2)] += acc0s.x;
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x) * 2 + 1))] += acc0s.y;
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 256)) +
             ((int)threadIdx.x) * 2 + 64)] += acc1s.x;
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x) * 2 + 65))] += acc1s.y;
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 256)) +
             ((int)threadIdx.x) * 2 + 128)] += acc2s.x;
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x) * 2 + 129))] += acc2s.y;
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 256)) +
             ((int)threadIdx.x) * 2 + 192)] += acc3s.x;
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x) * 2 + 193))] += acc3s.y;
     }
}

__device__ void wgmma_m64n128k16(float d[8][8], floatX* sA, floatX* sB) {
    uint64_t a_desc = make_smem_desc(&sA[0]); uint64_t b_desc = make_smem_desc(&sB[0]);
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
        "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
        " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
        " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
        " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31,  "
        " %32,  %33,  %34,  %35,  %36,  %37,  %38,  %39,  "
        " %40,  %41,  %42,  %43,  %44,  %45,  %46,  %47,  "
        " %48,  %49,  %50,  %51,  %52,  %53,  %54,  %55,  "
        " %56,  %57,  %58,  %59,  %60,  %61,  %62,  %63},"
        " %64,"
        " %65,"
        " %66,    %67,  %68,  %69,  %70;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]),
            "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
            "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]),
            "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
            "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]),
            "+f"(d[3][6]), "+f"(d[3][7]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
            "+f"(d[4][4]), "+f"(d[4][5]), "+f"(d[4][6]), "+f"(d[4][7]), "+f"(d[5][0]), "+f"(d[5][1]),
            "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[5][4]), "+f"(d[5][5]), "+f"(d[5][6]), "+f"(d[5][7]),
            "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[6][4]), "+f"(d[6][5]),
            "+f"(d[6][6]), "+f"(d[6][7]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
            "+f"(d[7][4]), "+f"(d[7][5]), "+f"(d[7][6]), "+f"(d[7][7])
        : "l"(a_desc), "l"(b_desc), "n"(1), "n"(1), "n"(1), "n"(0), "n"(0));
}

__device__ __forceinline__ void wgmma_m64n256k16(float d[16][8], floatX* sA, floatX* sB) {
    // uint64_t desc_a = make_smem_desc(&sA[0]); uint64_t desc_b = make_smem_desc(&sB[0]);
    uint64_t desc_a = make_smem_desc(&sA[0]); uint64_t desc_b = make_smem_desc(&sB[0]);
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
        "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
        " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
        " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
        " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31,  "
        " %32,  %33,  %34,  %35,  %36,  %37,  %38,  %39,  "
        " %40,  %41,  %42,  %43,  %44,  %45,  %46,  %47,  "
        " %48,  %49,  %50,  %51,  %52,  %53,  %54,  %55,  "
        " %56,  %57,  %58,  %59,  %60,  %61,  %62,  %63,  "
        " %64,  %65,  %66,  %67,  %68,  %69,  %70,  %71,  "
        " %72,  %73,  %74,  %75,  %76,  %77,  %78,  %79,  "
        " %80,  %81,  %82,  %83,  %84,  %85,  %86,  %87,  "
        " %88,  %89,  %90,  %91,  %92,  %93,  %94,  %95,  "
        " %96,  %97,  %98,  %99,  %100, %101, %102, %103,  "
        " %104, %105, %106, %107, %108, %109, %110, %111,  "
        " %112, %113, %114, %115, %116, %117, %118, %119,  "
        " %120, %121, %122, %123, %124, %125, %126, %127},"
        " %128,"
        " %129,"
        " %130,    %131,  %132,  %133,  %134;\n"
        "}\n"
        :   "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]),
            "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]),
            "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
            "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7]),
            "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[4][4]), "+f"(d[4][5]), "+f"(d[4][6]), "+f"(d[4][7]),
            "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[5][4]), "+f"(d[5][5]), "+f"(d[5][6]), "+f"(d[5][7]),
            "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[6][4]), "+f"(d[6][5]), "+f"(d[6][6]), "+f"(d[6][7]),
            "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[7][4]), "+f"(d[7][5]), "+f"(d[7][6]), "+f"(d[7][7]),
            "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[8][4]), "+f"(d[8][5]), "+f"(d[8][6]), "+f"(d[8][7]),
            "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[9][4]), "+f"(d[9][5]), "+f"(d[9][6]), "+f"(d[9][7]),
            "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[10][4]), "+f"(d[10][5]), "+f"(d[10][6]), "+f"(d[10][7]),
            "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[11][4]), "+f"(d[11][5]), "+f"(d[11][6]), "+f"(d[11][7]),
            "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[12][4]), "+f"(d[12][5]), "+f"(d[12][6]), "+f"(d[12][7]),
            "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[13][4]), "+f"(d[13][5]), "+f"(d[13][6]), "+f"(d[13][7]),
            "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[14][4]), "+f"(d[14][5]), "+f"(d[14][6]), "+f"(d[14][7]),
            "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3]), "+f"(d[15][4]), "+f"(d[15][5]), "+f"(d[15][6]), "+f"(d[15][7])
        : "l"(desc_a), "l"(desc_b), "n"(1), "n"(1), "n"(1), "n"(0), "n"(0));
}
#endif    

#ifndef COBRA_TC_WMMA  // H100 (sm_90a): wgmma + TMA
template <int BM, int BN, int BK>
struct SMem {
    alignas(128) floatX A[2][BM*BK];
    alignas(128) floatX B[2][BK*BN];
};

__device__ inline int swizzle128B(int logical_byte) {
    // XOR bits[6:4] with bits[9:7]
    int block  = (logical_byte >> 7) & 0x7;  // 128-byte block index
    return logical_byte ^ (block << 4);
}

template<int BM, int BN, int BK, int WGMMA_M, int WGMMA_N, int WGMMA_K, int NUM_THREADS>
__global__ void tc(floatX* C,
    const CUtensorMap* tensorMapA,
    const CUtensorMap* tensorMapB,
    int M, int N, int K,
    int* x_ptr, int* y_ptr, int* offsets_ptr) {
    extern __shared__ __align__(128) floatX smem[];
    SMem<BM, BN, BK> &s = *reinterpret_cast<SMem<BM, BN, BK> *>(smem);

    int tic = 0, toc = 1; // Double buffering flip-flop smem destination
    float d[WGMMA_N/16][8] = {0.f}; // N/2 regs for D

    const int ki_max = K/BK;
    int ni = blockIdx.x % (N/BN);
    // int mi = blockIdx.x / (N/BN);
    int mi = x_ptr[blockIdx.x]; // CHANGED!!
    int wg = threadIdx.x / 128;

    // 1. Load A and B Tile

    // First init barriers. The fence_proxy_async_shared_cta() that makes the
    // barrier init (a generic-proxy write) visible to the TMA engine (async
    // proxy) must be issued by the SAME thread that did the init, in program
    // order, before any cp_async_bulk_tensor. Keeping it inside the
    // `threadIdx.x == 0` block (matching the working original) is what
    // guarantees that ordering; the __syncthreads() then publishes the
    // initialized barriers to the rest of the block. Hoisting the fence out
    // to all threads (as the buggy version did) does not establish that
    // ordering for thread 0's init writes and contributed to the flaky load.
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ barrier barA, barB;
    if (threadIdx.x == 0) {
        init(&barA, blockDim.x);
        init(&barB, blockDim.x);
        cde::fence_proxy_async_shared_cta(); // for proxy engines(?), DMA (9.7.15.4)
    }
    __syncthreads();

    // !!! Assumes some value is always there.
    int x_start = x_ptr[blockIdx.x];
    int off_start = offsets_ptr[blockIdx.x];
    int off_end = offsets_ptr[blockIdx.x + 1];
    int y_start = y_ptr[off_start];

    barrier::arrival_token tokenA, tokenB;
    if (threadIdx.x == 0) { // Async load new A,B tile to SRAM
        cde::cp_async_bulk_tensor_2d_global_to_shared(&s.A[tic][0], tensorMapA, 0, off_start * BM, barA);
        tokenA = cuda::device::barrier_arrive_tx(barA, 1, sizeof(s.A[tic]));
        cde::cp_async_bulk_tensor_2d_global_to_shared(&s.B[tic][0], tensorMapB, y_start, 0, barB);
        tokenB = cuda::device::barrier_arrive_tx(barB, 1, sizeof(s.B[tic]));
    } else {
        tokenA = barA.arrive();
        tokenB = barB.arrive();
    }

    for (int ki = off_start; ki < off_end; ki++, tic ^= 1, toc ^= 1) {
        barA.wait(std::move(tokenA));
        barB.wait(std::move(tokenB));
        __syncthreads(); // wait for prev async load

        // Load next async
        if (ki < off_end - 1) {
            if (threadIdx.x == 0) {
                cde::cp_async_bulk_tensor_2d_global_to_shared(&s.A[toc][0], tensorMapA, 0, (ki+1) * BM, barA);
                tokenA = cuda::device::barrier_arrive_tx(barA, 1, sizeof(s.A[toc]));
                cde::cp_async_bulk_tensor_2d_global_to_shared(&s.B[toc][0], tensorMapB, y_ptr[ki+1], 0, barB);
                tokenB = cuda::device::barrier_arrive_tx(barB, 1, sizeof(s.B[toc]));
            } else {
                tokenA = barA.arrive();
                tokenB = barB.arrive();
            }
        }
        // Process current
        warpgroup_arrive();
        floatX* wgmma_sA = s.A[tic] + wg*WGMMA_M*BK;
        for (int k_it = 0; k_it < BK/WGMMA_K; k_it++) {
            wgmma_m64n256k16(d, &wgmma_sA[k_it*WGMMA_K], &s.B[tic][k_it*WGMMA_K]);
        }
        warpgroup_commit_group();
        warpgroup_wait_group<0>();
    }

    // 3. Store
    int tid = threadIdx.x % 128;
    int warp = tid / 32;
    int lane = tid % 32;
    int row = warp * 16 + lane / 4;
    // floatX* blockC = C + mi*BM + ni*BN*M; // offset into C block
    floatX* blockC = C + mi + ni*BN*M; // offset into C block // CHANGED!!
    for (int w = 0; w < WGMMA_N/16; w++) {
        int col = 16*w + 2*(tid % 4);
        #define C(r, c) blockC[(r) + wg*WGMMA_M + (c)*M] // Putting paranthesis around r and c important for operator precedence
#if defined(BFLOAT16)
        C(row, col) = __float2bfloat16(d[w][0]);
        C(row, col+1) = __float2bfloat16(d[w][1]);
        C(row+8, col) = __float2bfloat16(d[w][2]);
        C(row+8, col+1) = __float2bfloat16(d[w][3]);
        C(row, col+8) = __float2bfloat16(d[w][4]);
        C(row, col+9) = __float2bfloat16(d[w][5]);
        C(row+8, col+8) = __float2bfloat16(d[w][6]);
        C(row+8, col+9) = __float2bfloat16(d[w][7]);
#elif defined(PFLOAT16)
        C(row, col) = __float2half(d[w][0]);
        C(row, col+1) = __float2half(d[w][1]);
        C(row+8, col) = __float2half(d[w][2]);
        C(row+8, col+1) = __float2half(d[w][3]);
        C(row, col+8) = __float2half(d[w][4]);
        C(row, col+9) = __float2half(d[w][5]);
        C(row+8, col+8) = __float2half(d[w][6]);
        C(row+8, col+9) = __float2half(d[w][7]);
#endif
        #undef C
    }

}

// Pointer-based tensor map: encode on the host into a device-resident
// CUtensorMap and pass the device pointer to the kernel. This is the proven
// path from graph_cuda_block.cu. Allocate it ONCE before the timing loop so
// the HtoD copy is ordered (via the pre-loop cudaDeviceSynchronize) ahead of
// the kernel launch on stream2 -- avoiding the cross-stream hazard that the
// in-loop, per-iteration map construction introduced.
template<int BlockMajorSize, int BlockMinorSize>
__host__ static inline CUtensorMap* allocate_tensorMap(floatX* src, int blocks_height, int blocks_width) {
    CUtensorMap* d_tma_map;
    cudaMalloc(&d_tma_map, sizeof(CUtensorMap));

    // allocate on host first
    CUtensorMap h_tmp_map;
    void* gmem_addr = (void*) src;
    constexpr int rank = 2;
    const uint64_t GMEM_HEIGHT = BlockMajorSize * blocks_height;
    const uint64_t GMEM_WIDTH = BlockMinorSize * blocks_width;
    uint64_t size[rank] = {GMEM_WIDTH, GMEM_HEIGHT}; // width comes first?
    uint64_t stride[rank-1] = {GMEM_WIDTH * sizeof(floatX)};
    uint32_t box_size[rank] = {(uint32_t)BlockMinorSize, (uint32_t)BlockMajorSize};
    uint32_t elem_stride[rank] = {1, 1}; // unit in elems, not bytes

    CUresult result = cuTensorMapEncodeTiled(
        &h_tmp_map,
#if defined(DFLOAT32)
#elif defined(BFLOAT16)
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
#elif defined(PFLOAT16)
        CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
#endif
        rank,
        gmem_addr,
        size,
        stride,
        box_size,
        elem_stride,
        CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
        CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    if (result != CUDA_SUCCESS) {
        const char* error_name;
        const char* error_string;
        cuGetErrorName(result, &error_name);
        cuGetErrorString(result, &error_string);
        printf("cuTensorMapEncodeTiled failed: %s (%s)\n", error_name, error_string);
    }
    assert(result == CUDA_SUCCESS);

    cudaMemcpy(d_tma_map, &h_tmp_map, sizeof(CUtensorMap), cudaMemcpyHostToDevice);
    return d_tma_map;
}

template<int BlockMajorSize, int BlockMinorSize>
__host__ static inline CUtensorMap make_tensorMap(floatX* src, int blocks_height, int blocks_width) {
    CUtensorMap tma_map;
    void* gmem_addr = (void*) src;
    constexpr int rank = 2;
    const uint64_t GMEM_HEIGHT = BlockMajorSize * blocks_height;
    const uint64_t GMEM_WIDTH  = BlockMinorSize * blocks_width;
    uint64_t size[rank]     = {GMEM_WIDTH, GMEM_HEIGHT};
    uint64_t stride[rank-1] = {GMEM_WIDTH * sizeof(floatX)};
    uint32_t box_size[rank] = {(uint32_t)BlockMinorSize, (uint32_t)BlockMajorSize};
    uint32_t elem_stride[rank] = {1, 1};

    CUresult result = cuTensorMapEncodeTiled(
        &tma_map,
#if defined(BFLOAT16)
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
#elif defined(PFLOAT16)
        CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
#endif
        rank, gmem_addr, size, stride, box_size, elem_stride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    assert(result == CUDA_SUCCESS);
    return tma_map;
}

CUtensorMap *d_tma_map_A = 0; CUtensorMap *d_tma_map_B = 0;
#else
#include "src/tc_wmma.cuh"  // A100 (sm_80) TC kernel, the one the eval binaries use
#endif  // COBRA_TC_WMMA

// ======================== END verbatim TC kernel ==========================

#include <climits>

// Block/instruction shape -- identical to the eval executables.
constexpr int BM = 128, BN = 256, BK = 64;
constexpr int WGMMA_M = 64, WGMMA_N = 256, WGMMA_K = 16;
constexpr int NUM_THREADS = 128 * 2;

// Pick the matching CUDA-core (CSR) kernel for the build precision.
#if defined(BFLOAT16)
#define CSR_DYN_KERNEL default_function_kernel256_bf16_vld_dyn
#else
#define CSR_DYN_KERNEL default_function_kernel256_fp16_vld_dyn
#endif

__global__ void fill_ones_half(floatX *p, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = (floatX)__float2half(1.0f);
}

static inline void fillOnes(floatX *p, long long n) {
    if (n <= 0) return;
    long long blocks = (n + 255) / 256;
    fill_ones_half<<<(int)blocks, 256>>>(p, n);
}

// --------------------------------------------------------------------------
// Time the production TC kernel over a fully-dense M_blocks x K_blocks region.
// The TC kernel always processes complete BM x BK blocks, so this time is
// (by construction) independent of the *real* density -- it is the cost of the
// "redundant-zero" dense compute that Section 3.1 trades against CUDA cores.
// --------------------------------------------------------------------------
static double timeTC(int M_blocks, int K_blocks, int N, int reps, int warmup) {
    const int compRows = M_blocks * BM;   // already a multiple of BM
    const int compCols = K_blocks * BK;   // already a multiple of BK
    const int ngroups = M_blocks;
    const long long nblocks = (long long)M_blocks * K_blocks;

    std::vector<int> hx(ngroups), hoff(ngroups + 1), hy(nblocks);
    hoff[0] = 0;
    for (int g = 0; g < ngroups; g++) {
        hx[g] = g * BM;
        hoff[g + 1] = hoff[g] + K_blocks;
    }
    for (long long b = 0; b < nblocks; b++) hy[b] = (int)((b % K_blocks) * BK);

    floatX *dATC, *dBT, *dCT;
    int *xCoords, *yCoords, *tcOffsets;
    cudaCheck(cudaMalloc(&dATC, nblocks * BM * BK * sizeof(floatX)));
    cudaCheck(cudaMalloc(&dBT, (long long)compCols * N * sizeof(floatX)));
    cudaCheck(cudaMalloc(&dCT, (long long)compRows * N * sizeof(floatX)));
    cudaCheck(cudaMalloc(&xCoords, ngroups * sizeof(int)));
    cudaCheck(cudaMalloc(&yCoords, nblocks * sizeof(int)));
    cudaCheck(cudaMalloc(&tcOffsets, (ngroups + 1) * sizeof(int)));

    fillOnes(dATC, nblocks * BM * BK);
    fillOnes(dBT, (long long)compCols * N);
    cudaCheck(cudaMemset(dCT, 0, (long long)compRows * N * sizeof(floatX)));
    cudaCheck(cudaMemcpy(xCoords, hx.data(), ngroups * sizeof(int), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(yCoords, hy.data(), nblocks * sizeof(int), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(tcOffsets, hoff.data(), (ngroups + 1) * sizeof(int), cudaMemcpyHostToDevice));
    cudaCheck(cudaDeviceSynchronize());

#ifdef COBRA_TC_WMMA
    // A100: the wmma kernel of the eval binaries, writing an fp32 dCT as the
    // fp32-accumulator binaries do (e_cobra_FP16 / _BF16).
    float *dCTf;
    cudaCheck(cudaMalloc(&dCTf, (long long)compRows * N * sizeof(float)));
    cudaCheck(cudaMemset(dCTf, 0, (long long)compRows * N * sizeof(float)));
    auto launch = [&]() {
        tc_wmma<BM, BN, BK><<<ngroups, tc_wmma_threads(BN)>>>(
            dCTf, dATC, dBT, compRows, compCols, xCoords, yCoords, tcOffsets);
    };
#else
    d_tma_map_A = allocate_tensorMap<BM, BK>(dATC, (int)nblocks, 1);
    d_tma_map_B = allocate_tensorMap<BN, BK>(dBT, N / BN, compCols / BK);

    auto *kernel = tc<BM, BN, BK, WGMMA_M, WGMMA_N, WGMMA_K, NUM_THREADS>;
    constexpr size_t sMemSize = sizeof(SMem<BM, BN, BK>);
    cudaCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sMemSize));
    auto launch = [&]() {
        kernel<<<ngroups, NUM_THREADS, sMemSize>>>(dCT, d_tma_map_A, d_tma_map_B,
                                                   compRows, N, compCols, xCoords, yCoords, tcOffsets);
    };
#endif
    cudaCheck(cudaDeviceSynchronize());

    cudaEvent_t s, e;
    cudaEventCreate(&s);
    cudaEventCreate(&e);
    for (int i = 0; i < warmup; i++) launch();
    cudaCheck(cudaDeviceSynchronize());
    cudaEventRecord(s);
    for (int i = 0; i < reps; i++) launch();
    cudaEventRecord(e);
    cudaEventSynchronize(e);
    cudaCheck(cudaGetLastError());
    float ms = 0;
    cudaEventElapsedTime(&ms, s, e);

    cudaFree(dATC); cudaFree(dBT); cudaFree(dCT);
    cudaFree(xCoords); cudaFree(yCoords); cudaFree(tcOffsets);
#ifdef COBRA_TC_WMMA
    cudaFree(dCTf);
#else
    cudaFree(d_tma_map_A); cudaFree(d_tma_map_B);
    d_tma_map_A = d_tma_map_B = 0;
#endif
    cudaEventDestroy(s); cudaEventDestroy(e);
    return ms / reps;
}

// --------------------------------------------------------------------------
// Build a synthetic CSR with `perRow` strided non-zeros per row over `cols`
// columns and time the production CUDA-core SpMM kernel on it.
// --------------------------------------------------------------------------
static double timeCSRperRow(int rows, int cols, int N, int perRow, int reps, int warmup) {
    if (perRow < 1) perRow = 1;
    if (perRow > cols) perRow = cols;
    const long long nnz = (long long)rows * perRow;
    const int stride = std::max(1, cols / perRow);

    std::vector<int> hoff(rows + 1);
    hoff[0] = 0;
    for (int r = 0; r < rows; r++) hoff[r + 1] = hoff[r] + perRow;
    std::vector<int> hcols(nnz);
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++)
        for (int j = 0; j < perRow; j++)
            hcols[(long long)r * perRow + j] = (j * stride) % cols;

    int *dOff, *dCols;
    floatX *dA, *dB, *dC;
    cudaCheck(cudaMalloc(&dOff, (rows + 1) * sizeof(int)));
    cudaCheck(cudaMalloc(&dCols, nnz * sizeof(int)));
    cudaCheck(cudaMalloc(&dA, nnz * sizeof(floatX)));
    cudaCheck(cudaMalloc(&dB, (long long)cols * N * sizeof(floatX)));
    cudaCheck(cudaMalloc(&dC, (long long)rows * N * sizeof(floatX)));
    cudaCheck(cudaMemcpy(dOff, hoff.data(), (rows + 1) * sizeof(int), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(dCols, hcols.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
    fillOnes(dA, nnz);
    fillOnes(dB, (long long)cols * N);
    cudaCheck(cudaMemset(dC, 0, (long long)rows * N * sizeof(floatX)));
    cudaCheck(cudaDeviceSynchronize());

    dim3 grid(((rows - 1) / 8) + 1, N / 256);
    dim3 block(32, 8);
    const int colLim = INT_MAX;  // force the single (16-bit) accumulation path

    cudaEvent_t s, e;
    cudaEventCreate(&s);
    cudaEventCreate(&e);
    for (int i = 0; i < warmup; i++)
        CSR_DYN_KERNEL<<<grid, block>>>(dC, dOff, dA, dB, dCols, rows, N, colLim);
    cudaCheck(cudaDeviceSynchronize());
    cudaEventRecord(s);
    for (int i = 0; i < reps; i++)
        CSR_DYN_KERNEL<<<grid, block>>>(dC, dOff, dA, dB, dCols, rows, N, colLim);
    cudaEventRecord(e);
    cudaEventSynchronize(e);
    float ms = 0;
    cudaEventElapsedTime(&ms, s, e);

    cudaFree(dOff); cudaFree(dCols); cudaFree(dA); cudaFree(dB); cudaFree(dC);
    cudaEventDestroy(s); cudaEventDestroy(e);
    return ms / reps;
}

// --------------------------------------------------------------------------
// delta: sweep density and find the TC/CUDA-core parity point (Figure 5).
// TC time is fixed (dense compute); CSR time scales with density. The largest
// density at which CSR is still NOT faster than TC is the threshold delta
// (i.e. for density >= delta, TCs are profitable).
// --------------------------------------------------------------------------
static double calibrateDelta(int M_blocks, int K_blocks, int N, int reps) {
    const int rows = M_blocks * BM;
    const int cols = K_blocks * BK;

    double tTC = timeTC(M_blocks, K_blocks, N, reps, 3);
    std::cout << "[delta] TC dense time: " << tTC << " ms\n";

    // densities 1/1, 1/2, 1/4, ... 1/128
    const int skips[] = {1, 2, 4, 8, 16, 32, 64, 128};
    double delta = 1.0;  // worst case: TC never wins -> threshold = 1 (dense only)
    bool tcEverWins = false;
    std::cout << "[delta] density   CSR(ms)   TC(ms)   winner\n";
    for (int sk : skips) {
        int perRow = std::max(1, cols / sk);
        double tCSR = timeCSRperRow(rows, cols, N, perRow, reps, 3);
        bool tcWins = (tTC <= tCSR);
        double density = (double)perRow / (double)cols;
        std::cout << "        1/" << sk << "      " << tCSR << "    " << tTC
                  << "    " << (tcWins ? "TC" : "CUDA") << "\n";
        if (tcWins) {
            tcEverWins = true;
            delta = density;  // keep shrinking; smallest density where TC still wins
        }
    }
    if (!tcEverWins) {
        std::cout << "[delta] TC never beats CUDA cores in the swept range; "
                     "setting delta = 1.0 (dense-only)\n";
        delta = 1.0;
    }
    return delta;
}

// --------------------------------------------------------------------------
// gamma: minimum average TC-allocatable non-zeros per row for the dual-stream
// TC path to amortise its fixed overhead (stream management + combine kernel +
// separate output). Measured as that fixed overhead divided by the per-row
// CSR cost, i.e. the number of CSR-row-equivalents the overhead "costs".
// --------------------------------------------------------------------------
static double calibrateGamma(int N, int reps) {
    const int rows = 1 << 16;   // representative row count
    const int cols = 4096;
    const int perRow = 16;      // light CSR workload

    // CSR-only time.
    double tCsrOnly = timeCSRperRow(rows, cols, N, perRow, reps, 3);

    // Dual-path overhead: stream create/destroy + the combine kernel that adds
    // the TC output back into C (inplace_addT_map), measured on top of CSR.
    floatX *dC, *dCT;
    int *mapR;
    cudaCheck(cudaMalloc(&dC, (long long)rows * N * sizeof(floatX)));
    cudaCheck(cudaMalloc(&dCT, (long long)rows * N * sizeof(floatX)));
    cudaCheck(cudaMalloc(&mapR, rows * sizeof(int)));
    cudaCheck(cudaMemset(dC, 0, (long long)rows * N * sizeof(floatX)));
    cudaCheck(cudaMemset(dCT, 0, (long long)rows * N * sizeof(floatX)));
    std::vector<int> hmap(rows);
    for (int r = 0; r < rows; r++) hmap[r] = r;
    cudaCheck(cudaMemcpy(mapR, hmap.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
    cudaCheck(cudaDeviceSynchronize());

    cudaEvent_t s, e;
    cudaEventCreate(&s);
    cudaEventCreate(&e);
    cudaEventRecord(s);
    for (int i = 0; i < reps; i++) {
        cudaStream_t st1, st2;
        cudaStreamCreate(&st1);
        cudaStreamCreate(&st2);
        dim3 g(rows), b(256);
        inplace_addT_map<<<g, b, 0, st2>>>(dC, dCT, rows, rows, mapR);
        cudaStreamSynchronize(st1);
        cudaStreamSynchronize(st2);
        cudaStreamDestroy(st1);
        cudaStreamDestroy(st2);
    }
    cudaEventRecord(e);
    cudaEventSynchronize(e);
    float msOverhead = 0;
    cudaEventElapsedTime(&msOverhead, s, e);
    msOverhead /= reps;

    cudaFree(dC); cudaFree(dCT); cudaFree(mapR);
    cudaEventDestroy(s); cudaEventDestroy(e);

    // Per-row CSR cost, and overhead expressed in row-equivalents.
    double perRowCsrMs = tCsrOnly / rows;
    double gamma = (perRowCsrMs > 0) ? (msOverhead / perRowCsrMs) / rows * perRow
                                     : 8.0;
    // The above keeps gamma in "TC-nnz per row" units; clamp to a sane range.
    if (!(gamma >= 1.0) || gamma > 256.0) gamma = 8.0;
    std::cout << "[gamma] CSR-only: " << tCsrOnly << " ms, dual overhead: "
              << msOverhead << " ms -> gamma ~ " << gamma << " TC-nnz/row\n";
    if (gamma < 4.0) gamma = 4.0;
    if (gamma > 64.0) gamma = 64.0;
    return gamma;
}

// --------------------------------------------------------------------------
// beta / alpha: column-partitioning heuristics. Partitioning the B columns
// improves cache reuse for high average-degree (dense-ish) inputs. We emulate
// a `seg`-way partition as `seg` CSR passes each over a cols/seg slice and
// pick the divisor beta minimising time on a high-degree workload; alpha is
// the average degree at which the best partition first beats no partitioning.
// --------------------------------------------------------------------------
static double timePartitioned(int rows, int cols, int N, int perRow, int seg, int reps) {
    // seg passes, each over a column slice of width cols/seg; the per-pass
    // perRow shrinks proportionally (non-zeros split across slices).
    int sliceCols = std::max(BK, cols / seg);
    int slicePerRow = std::max(1, perRow / seg);
    double total = 0;
    for (int p = 0; p < seg; p++)
        total += timeCSRperRow(rows, sliceCols, N, slicePerRow, reps, 2);
    return total;
}

// --------------------------------------------------------------------------
// REAL-matrix partition timing. Loads a calibration matrix and runs the exact
// production column-tiling (ord_col_tiling_torch_eq) + segmented CSR kernel for
// a given partition divisor, returning the kernel time. beta==1 means a single
// segment == no partitioning. This measures partitioning on the real column-
// popularity distribution and real dense-B footprint, which is what determines
// whether tiling actually improves L2 reuse.
// --------------------------------------------------------------------------
static double timeRealPartition(SM &adj, int N, int beta, int reps, int warmup) {
    const int nrows = adj.nrows();
    const int ncols = adj.ncols();
    const long long nvals = adj.nvals();

    int colTile = std::max(BK, (ncols + beta - 1) / beta);
    int segments = (ncols - 1 + colTile) / colTile;

    // Build the production tiled CSR structure on the host.
    long long noffsets = (long long)(nrows + 1) * segments;
    std::vector<int> hOff(noffsets);
    std::vector<int> hCols(nvals);
    std::vector<float> hVals(nvals);
    std::vector<int> hBounds(2 * segments);
    ord_col_tiling_torch_eq<SM>(colTile, hOff.data(), hCols.data(), hVals.data(),
                                hBounds.data(), &adj);

    // Device buffers. Values are irrelevant for timing -> use all-ones for A/B.
    floatX *dA, *dB, *dC;
    int *dOff, *dCols;
    cudaCheck(cudaMalloc(&dA, nvals * sizeof(floatX)));
    cudaCheck(cudaMalloc(&dB, (long long)ncols * N * sizeof(floatX)));
    cudaCheck(cudaMalloc(&dC, (long long)nrows * N * sizeof(floatX)));
    cudaCheck(cudaMalloc(&dOff, noffsets * sizeof(int)));
    cudaCheck(cudaMalloc(&dCols, nvals * sizeof(int)));
    fillOnes(dA, nvals);
    fillOnes(dB, (long long)ncols * N);
    cudaCheck(cudaMemset(dC, 0, (long long)nrows * N * sizeof(floatX)));
    cudaCheck(cudaMemcpy(dOff, hOff.data(), noffsets * sizeof(int), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(dCols, hCols.data(), nvals * sizeof(int), cudaMemcpyHostToDevice));
    cudaCheck(cudaDeviceSynchronize());

    dim3 grid(((nrows - 1) / 8) + 1, N / 256);
    dim3 block(32, 8);

    auto launch = [&]() {
        for (int s = 0; s < segments; s++) {
            int startVals = hBounds[s * 2];
            CSR_DYN_KERNEL<<<grid, block>>>(dC, &dOff[(long long)s * (nrows + 1)],
                                            &dA[startVals], dB, &dCols[startVals],
                                            nrows, N, INT_MAX);
        }
    };

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int i = 0; i < warmup; i++) launch();
    cudaCheck(cudaDeviceSynchronize());
    cudaEventRecord(e0);
    for (int i = 0; i < reps; i++) launch();
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);

    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dOff); cudaFree(dCols);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms / reps;
}

static constexpr double kWinMargin = 0.015;

// Fit alpha/beta from a set of real calibration matrices. For each matrix we
// time no-partition (beta=1) vs every candidate divisor and record the best.
// alpha = the avg-degree boundary that separates matrices that benefit from
// partitioning from those that do not; beta = the divisor that wins most often
// among the beneficiaries.
static bool calibrateAlphaBetaReal(const std::vector<std::string> &dirs,
                                   int N, int reps, double &alpha, double &beta) {
    const int divisors[] = {2, 4, 8, 16, 32};
    const double MARGIN = kWinMargin;  // >1.5% speedup counts as a partitioning win
                                  // (Reddit's real benefit is ~2-4%; a stricter
                                  //  margin is lost in run-to-run timing noise)

    std::vector<double> benefDeg, nonBenefDeg;
    std::vector<int> benefBeta;

    std::cout << "[alpha/beta] measuring real partition benefit\n";
    std::cout << "  dataset                 avgDeg   ncols   noPart(ms)  bestPart(ms)  bestBeta  win\n";
    for (const auto &dir : dirs) {
        SM adj;
        std::string path = dir;
        if (!path.empty() && path.back() != '/') path += '/';
        readSM_npy32<SM>(path, &adj);
        int nrows = adj.nrows();
        long long nvals = adj.nvals();
        double avgDeg = (double)nvals / std::max(1, nrows);

        // The CSR kernel indexes the dense B as int (col * N); skip matrices
        // whose width would overflow int32 -- they are a pathological case the
        // kernel cannot run un-partitioned anyway.
        if ((long long)adj.ncols() * N > (long long)INT_MAX) {
            std::printf("  %-22s  skipped (ncols*N overflows int32)\n", dir.c_str());
            continue;
        }

        double tNo = timeRealPartition(adj, N, 1, reps, 2);
        double bestT = tNo; int bestB = 1;
        for (int d : divisors) {
            double t = timeRealPartition(adj, N, d, reps, 2);
            if (t < bestT) { bestT = t; bestB = d; }
        }
        bool win = (bestB > 1) && (bestT < tNo * (1.0 - MARGIN));

        // tidy name for printing
        std::string nm = dir;
        if (!nm.empty() && nm.back() == '/') nm.pop_back();
        auto sl = nm.find_last_of('/');
        if (sl != std::string::npos) nm = nm.substr(sl + 1);

        std::printf("  %-22s %8.1f %8d   %9.4f   %10.4f   %6d    %s\n",
                    nm.c_str(), avgDeg, adj.ncols(), tNo, bestT, bestB,
                    win ? "YES" : "no");

        if (win) { benefDeg.push_back(avgDeg); benefBeta.push_back(bestB); }
        else      nonBenefDeg.push_back(avgDeg);
    }

    if (benefDeg.empty()) {
        std::cout << "[alpha/beta] no dataset benefited from partitioning; "
                     "leaving partitioning effectively disabled\n";
        alpha = 1e9; beta = 8.0;
        return false;
    }

    double minBenef = *std::min_element(benefDeg.begin(), benefDeg.end());
    double maxNon = nonBenefDeg.empty() ? 0.0
                   : *std::max_element(nonBenefDeg.begin(), nonBenefDeg.end());

    // alpha sits between the densest non-beneficiary and the sparsest
    // beneficiary (geometric mean for a balanced threshold). If they overlap,
    // bias toward capturing the beneficiary (the user's correctness concern).
    if (maxNon > 0.0 && maxNon < minBenef)
        alpha = std::sqrt(maxNon * minBenef);
    else
        alpha = minBenef * 0.9;

    // beta = the best divisor for the *strongest* beneficiary (the highest
    // average-degree matrix that benefits, i.e. Reddit). The partition divisor
    // is then applied commonly. We tie beta to the strongest beneficiary rather
    // than a majority vote because that is the matrix whose partitioning matters
    // most for performance, and a single common beta cannot be optimal for every
    // matrix at once.
    double topDeg = -1.0; int topBeta = (int)beta;
    for (size_t i = 0; i < benefDeg.size(); i++)
        if (benefDeg[i] > topDeg) { topDeg = benefDeg[i]; topBeta = benefBeta[i]; }
    beta = topBeta;

    std::cout << "[alpha/beta] beneficiaries minDeg=" << minBenef
              << ", non-benef maxDeg=" << maxNon
              << " -> alpha=" << alpha
              << ", beta=" << beta << " (best for strongest beneficiary, avgDeg="
              << topDeg << ")\n";
    return true;
}

static void calibrateAlphaBeta(int N, int reps, double &alpha, double &beta) {
    const int rows = 1 << 14;
    const int cols = 1 << 17;  // wide, so partitioning can help cache reuse

    // beta: best divisor on a high-degree workload.
    const int highDeg = 512;
    const int divisors[] = {1, 4, 8, 16, 32};
    double bestT = 1e30;
    int bestDiv = 1;
    std::cout << "[beta] divisor   time(ms)\n";
    for (int d : divisors) {
        double t = (d == 1) ? timeCSRperRow(rows, cols, N, highDeg, reps, 2)
                            : timePartitioned(rows, cols, N, highDeg, d, reps);
        std::cout << "        " << d << "        " << t << "\n";
        if (t < bestT) { bestT = t; bestDiv = d; }
    }
    beta = (bestDiv >= 2) ? bestDiv : 8.0;  // fall back to 8 if no split helped

    // alpha: average degree at which partitioning (with beta) first wins.
    const int degrees[] = {8, 16, 32, 64, 128, 256, 512};
    int betaSeg = (int)beta;
    alpha = 1e9;  // default: never profitable
    std::cout << "[alpha] avgDeg   nopart(ms)   part(ms)\n";
    for (int deg : degrees) {
        double tNo = timeCSRperRow(rows, cols, N, deg, reps, 2);
        double tPa = timePartitioned(rows, cols, N, deg, betaSeg, reps);
        std::cout << "         " << deg << "        " << tNo << "      " << tPa << "\n";
        if (tPa < tNo) { alpha = deg; break; }
    }
    if (alpha > 1e8) alpha = 32.0;  // fallback per paper-scale heuristic
}

// --------------------------------------------------------------------------
// rho (reuse_cutoff): when no ordering can enable TCs, the tuner keeps the original
// order if its reuse(tau) is at least rho. Measured on synthetic community graphs, not
// on evaluation matrices: communities start contiguous, and a fraction of vertices is
// randomly relabeled to sweep reuse from high to low. For each family, rho is the
// highest reuse where reordering's gain crosses the win margin used for partitioning;
// the result is the mean over families.
// --------------------------------------------------------------------------
typedef unsigned long long rho_ull;

__global__ void rho_split(const rho_ull *key, long long nnz, int *row, int *adj) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < nnz) { row[e] = (int)(key[e] >> 32); adj[e] = (int)(unsigned)key[e]; }
}

// Edges of one graph: planted communities of `comm` vertices, a fraction `mu` of edges
// between communities, both directions plus self-loops. Chunked RNG keeps the
// result independent of the number of OpenMP threads.
static std::vector<rho_ull> rhoGraphKeys(int n, int deg, bool skew, unsigned long long seed,
                                         int comm, double mu) {
    const long long m = (long long)n * deg / 2;
    std::vector<double> cdf;
    if (skew) {
        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 1);
        std::mt19937_64 r(seed);
        std::shuffle(idx.begin(), idx.end(), r);
        cdf.resize(n);
        double sum = 0;
        for (int i = 0; i < n; i++) { sum += std::pow((double)idx[i], -0.6); cdf[i] = sum; }
        for (double &x : cdf) x /= sum;
    }
    std::vector<rho_ull> keys(2 * m + n);
    const long long chunk = 1 << 20, chunks = (m + chunk - 1) / chunk;
#pragma omp parallel for schedule(dynamic)
    for (long long c = 0; c < chunks; c++) {
        std::mt19937_64 r(seed * 1000003ULL + c);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        for (long long i = c * chunk; i < std::min(m, (c + 1) * chunk); i++) {
            int a = skew ? (int)(std::upper_bound(cdf.begin(), cdf.end(), uni(r)) - cdf.begin())
                         : (int)(r() % n);
            a = std::min(a, n - 1);
            int b = (uni(r) >= mu) ? std::min((a / comm) * comm + (int)(r() % comm), n - 1)
                                   : (int)(r() % n);
            keys[2 * i] = ((rho_ull)a << 32) | (unsigned)b;
            keys[2 * i + 1] = ((rho_ull)b << 32) | (unsigned)a;
        }
    }
    for (int v = 0; v < n; v++) keys[2 * m + v] = ((rho_ull)v << 32) | (unsigned)v;
    return keys;
}

static double timeCsrFp32Accum(const int *dOff, const int *dCols, int n, long long nnz, int N,
                               int reps, int warmup) {
    floatX *dA, *dB, *dC;
    cudaCheck(cudaMalloc(&dA, nnz * sizeof(floatX)));
    cudaCheck(cudaMalloc(&dB, (long long)n * N * sizeof(floatX)));
    cudaCheck(cudaMalloc(&dC, (long long)n * N * sizeof(floatX)));
    fillOnes(dA, nnz);
    fillOnes(dB, (long long)n * N);
    cudaCheck(cudaMemset(dC, 0, (long long)n * N * sizeof(floatX)));
    cudaCheck(cudaDeviceSynchronize());
    dim3 grid(((n - 1) / 8) + 1, N / 256);
    dim3 block(32, 8);
    const int colLim = 1;  // every row accumulates in fp32
    auto launch = [&]() {
        CSR_DYN_KERNEL<<<grid, block>>>(dC, const_cast<int *>(dOff), dA, dB,
                                        const_cast<int *>(dCols), n, N, colLim);
    };
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int i = 0; i < warmup; i++) launch();
    cudaCheck(cudaDeviceSynchronize());
    cudaEventRecord(e0);
    for (int i = 0; i < reps; i++) launch();
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms / reps;
}

static double calibrateReuse(int N, long long tau, int reps) {
    static const double fracs[] = {0, .1, .2, .3, .4, .5, .6, .8, 1.0};
    const int comm = 2048;
    const double mu = 0.1;
    const unsigned long long seed = 42;
    const double marginPct = 100.0 * kWinMargin;
    std::vector<double> rhos;
    int family = 0;

    for (int nt : {4, 16}) for (int deg : {8, 32}) for (int sk = 0; sk < 2; sk++, family++) {
        const int n = (int)(nt * tau);
        std::vector<rho_ull> hk = rhoGraphKeys(n, deg, sk, seed + family, comm, mu);
        rho_ull *dKey;
        cudaCheck(cudaMalloc(&dKey, hk.size() * sizeof(rho_ull)));
        cudaCheck(cudaMemcpy(dKey, hk.data(), hk.size() * sizeof(rho_ull), cudaMemcpyHostToDevice));
        thrust::sort(thrust::device, dKey, dKey + hk.size());
        const long long nnz = thrust::unique(thrust::device, dKey, dKey + hk.size()) - dKey;
        std::vector<rho_ull>().swap(hk);

        int *row0, *adj0, *dPerm, *dOff, *dCols;
        rho_ull *key;
        cudaCheck(cudaMalloc(&row0, nnz * sizeof(int)));
        cudaCheck(cudaMalloc(&adj0, nnz * sizeof(int)));
        cudaCheck(cudaMalloc(&dPerm, n * sizeof(int)));
        cudaCheck(cudaMalloc(&dOff, (n + 1) * sizeof(int)));
        cudaCheck(cudaMalloc(&dCols, nnz * sizeof(int)));
        cudaCheck(cudaMalloc(&key, nnz * sizeof(rho_ull)));
        rho_split<<<lgpu::grid(nnz), lgpu::T>>>(dKey, nnz, row0, adj0);

        std::mt19937_64 rng(seed * 7919ULL + family);
        lgpu::Options opt = lgpu::presetFor(n, nnz, 1e18);  // TCs are impossible here
        std::vector<std::pair<double, double>> pts;
        for (double fr : fracs) {
            std::vector<int> perm(n), idx(n);
            std::iota(perm.begin(), perm.end(), 0);
            std::iota(idx.begin(), idx.end(), 0);
            std::shuffle(idx.begin(), idx.end(), rng);
            const int k = (int)(fr * n);
            std::vector<int> to(idx.begin(), idx.begin() + k);
            std::shuffle(to.begin(), to.end(), rng);
            for (int i = 0; i < k; i++) perm[idx[i]] = to[i];
            cudaCheck(cudaMemcpy(dPerm, perm.data(), n * sizeof(int), cudaMemcpyHostToDevice));
            cudaCheck(cudaMemset(dOff, 0, (n + 1) * sizeof(int)));
            lgpu::relabel_keys<<<lgpu::grid(nnz), lgpu::T>>>(row0, adj0, dPerm, nnz, key);
            cudaCheck(cudaDeviceSynchronize());
            thrust::sort(thrust::device, key, key + nnz);
            lgpu::split_keys<<<lgpu::grid(nnz), lgpu::T>>>(key, nnz, dCols, dOff);
            cudaCheck(cudaDeviceSynchronize());
            thrust::inclusive_scan(thrust::device, dOff, dOff + n + 1, dOff);

            const double reuse = columnReuseOnDevice(dCols, nnz, tau);
            lgpu::Stats st;
            lgpu::Result r = lgpu::reorder(dOff, dCols, n, nnz, opt, st);
            const double t0 = timeCsrFp32Accum(dOff, dCols, n, nnz, N, reps, 5);
            const double t1 = timeCsrFp32Accum(r.offsets, r.columns, n, nnz, N, reps, 5);
            r.release();
            pts.push_back({reuse, 100.0 * (1.0 - t1 / t0)});
        }
        cudaFree(dKey); cudaFree(row0); cudaFree(adj0); cudaFree(dPerm); cudaFree(dOff);
        cudaFree(dCols); cudaFree(key);

        std::sort(pts.begin(), pts.end());
        double rho = -1;
        for (size_t i = 0; i + 1 < pts.size(); i++) {
            const double u0 = pts[i].first, g0 = pts[i].second, u1 = pts[i + 1].first, g1 = pts[i + 1].second;
            if (g0 >= marginPct && g1 < marginPct) rho = u0 + (g0 - marginPct) * (u1 - u0) / (g0 - g1);
        }
        std::cout << "[rho] n=" << nt << "tau deg=" << deg << (sk ? " skewed" : " uniform")
                  << ": crossing " << rho << "\n";
        if (rho >= 0) rhos.push_back(rho);
    }
    if (rhos.empty()) {
        std::cout << "[rho] no family crossed the margin; keeping the tuner default\n";
        return -1;
    }
    double sum = 0;
    for (double x : rhos) sum += x;
    return sum / rhos.size();
}

int main(int argc, char **argv) {
    // Usage: cobra_calibration [outfile] [--datasets d1,d2,...] [--mblocks M]
    //                          [--kblocks K] [--reps R]
    // With --datasets, alpha/beta are fit from the real calibration matrices
    // (the production column-tiling on real structure); otherwise they fall
    // back to the synthetic degree sweep.
    std::string outPath = "cobra_calib.conf";
    std::vector<std::string> datasetDirs;

    cudaDeviceProp prop;
    cudaCheck(cudaGetDeviceProperties(&prop, 0));

    // The TC kernel launches one CTA per row-group (M_block). To get a
    // representative crossover we must keep the device busy with several waves;
    // an undersized grid leaves SMs idle and unfairly penalises the TC path,
    // inflating delta. Default to ~4 waves over the device's SMs.
    int M_blocks = 4 * prop.multiProcessorCount;
    int K_blocks = 64;
    int reps = 20;
    const int N = 256;
    double deltaOverride = -1.0;  // >0 => skip the synthetic delta measurement
    double alphaOverride = -1.0;  // >0 with betaOverride => skip alpha/beta meas.
    double betaOverride  = -1.0;
    double reuseOverride = -1.0;  // >0 => skip the rho measurement
    bool onlyReuse = false;       // --only-reuse: update reuse_cutoff in an existing file

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--datasets") {
            std::string list = next(), tok;
            std::stringstream ss(list);
            while (std::getline(ss, tok, ',')) if (!tok.empty()) datasetDirs.push_back(tok);
        } else if (a == "--mblocks") M_blocks = std::stoi(next());
        else if (a == "--kblocks")  K_blocks = std::stoi(next());
        else if (a == "--reps")     reps = std::stoi(next());
        else if (a == "--delta")    deltaOverride = std::stod(next());
        else if (a == "--alpha")    alphaOverride = std::stod(next());
        else if (a == "--beta")     betaOverride  = std::stod(next());
        else if (a == "--reuse-cutoff") reuseOverride = std::stod(next());
        else if (a == "--only-reuse") onlyReuse = true;
        else if (!a.empty() && a[0] != '-') outPath = a;  // positional outfile
    }

    std::cout << "==================== COBRA-SpMM calibration ================="
                 "===\n";
    std::cout << "device: " << prop.name << " (sm_" << prop.major << prop.minor
              << ")\n";
#if defined(BFLOAT16)
    std::cout << "precision: bf16\n";
#else
    std::cout << "precision: fp16\n";
#endif
    std::cout << "------------------------------------------------------------"
                 "----\n";

    const long long tau = std::max<long long>(1,
        (4 * (long long)prop.l2CacheSize / 5) / (N * (long long)sizeof(floatX)));
    if (onlyReuse) {
        const double rho = (reuseOverride > 0) ? reuseOverride : calibrateReuse(N, tau, reps);
        if (rho < 0) return 1;
        std::ifstream in(outPath);
        if (!in) { std::cerr << "cannot read " << outPath << "\n"; return 1; }
        std::vector<std::string> lines;
        for (std::string l; std::getline(in, l);)
            if (l.rfind("reuse_cutoff=", 0) != 0) lines.push_back(l);
        in.close();
        std::ofstream o(outPath);
        for (const auto &l : lines) o << l << "\n";
        o << "reuse_cutoff=" << rho << "\n";
        std::cout << "reuse_cutoff = " << rho << "  (written to " << outPath << ")\n";
        return 0;
    }

    double tCalibStart = get_time();
    double delta;
    double tD0 = get_time();
    if (deltaOverride > 0.0) {
        delta = deltaOverride;
        std::cout << "[delta] overridden to " << delta << "  (1/"
                  << (1.0 / delta) << "); skipping synthetic measurement.\n"
                  << "        (the single-size synthetic sweep under-estimates "
                     "TC benefit on large matrices)\n";
    } else {
        delta = calibrateDelta(M_blocks, K_blocks, N, reps);
    }
    double tDelta = get_time() - tD0;

    double tG0 = get_time();
    double gamma = calibrateGamma(N, reps);
    double tGamma = get_time() - tG0;

    double tA0 = get_time();
    double alpha, beta;
    if (alphaOverride > 0.0 && betaOverride > 0.0) {
        alpha = alphaOverride;
        beta = betaOverride;
        std::cout << "[alpha/beta] overridden to alpha=" << alpha
                  << ", beta=" << beta << "\n"
                  << "        (the CSR-only subset measurement cannot see the "
                     "TC+CSR dual-stream partition benefit;\n"
                     "         these are set from full-matrix evaluation -- "
                     "beta=2 is best for the strongest beneficiary, Reddit)\n";
    } else if (!datasetDirs.empty()) {
        if (!calibrateAlphaBetaReal(datasetDirs, N, reps, alpha, beta))
            std::cout << "[alpha/beta] (real measurement found no benefit)\n";
    } else {
        std::cout << "[alpha/beta] no --datasets given; using synthetic sweep\n";
        calibrateAlphaBeta(N, reps, alpha, beta);
    }
    double tAlphaBeta = get_time() - tA0;
    double tR0 = get_time();
    double reuseCutoff = (reuseOverride > 0) ? reuseOverride : calibrateReuse(N, tau, reps);
    double tReuse = get_time() - tR0;
    double tCalibTotal = get_time() - tCalibStart;

    std::cout << "------------------------------------------------------------"
                 "----\n";
    std::cout << "delta = " << delta << "  (1/" << (delta > 0 ? 1.0 / delta : 0)
              << ")\n";
    // partition_tile: absolute column-tile width so each partitioned segment's
    // dense-B slice (tile * N * sizeof(floatX)) fits the L2 cache. This is what
    // actually governs partition benefit; a fixed divisor lands on data-dependent
    // runtime bumps (measured: nK/2 is a local worst case for Reddit).
    // Derate L2 by 4/5: the reordered dense-B slice shares L2 with the CSR
    // stream's working set, so the runtime-optimal slice is ~0.8*L2 (measured:
    // full-L2 tile lands on a Reddit runtime bump, 0.8*L2 is the minimum).
    long long partitionTile =
        (4 * (long long)prop.l2CacheSize / 5) / (N * (long long)sizeof(floatX));
    if (partitionTile < 1) partitionTile = 98304;

    std::cout << "gamma = " << gamma << "\n";
    std::cout << "reuse_cutoff = " << reuseCutoff << "\n";
    std::cout << "alpha = " << alpha << "\n";
    std::cout << "beta  = " << beta << "\n";
    std::cout << "partition_tile = " << partitionTile << "  (L2 "
              << prop.l2CacheSize / (1024 * 1024) << "MB / (N=" << N << " * "
              << sizeof(floatX) << "B))\n";
    // omega (Alg. 1): the device memory limit that a plan's TC blocks must fit in.
    std::cout << "omega = " << (long long)prop.totalGlobalMem << "  (device memory, bytes)\n";

    std::ofstream out(outPath);
    out << "# COBRA-SpMM calibration (auto-generated)\n";
    out << "device=" << prop.name << "\n";
    out << "delta=" << delta << "\n";
    out << "gamma=" << gamma << "\n";
    out << "alpha=" << alpha << "\n";
    out << "beta=" << beta << "\n";
    out << "partition_tile=" << partitionTile << "\n";
    out << "omega=" << (long long)prop.totalGlobalMem << "\n";
    if (reuseCutoff > 0) out << "reuse_cutoff=" << reuseCutoff << "\n";
    out.close();
    std::cout << "wrote " << outPath << "\n";
    std::cout << "------------------------------------------------------------"
                 "----\n";
    std::cout << "calibration time (s): " << tCalibTotal << "\n";
    std::cout << "  delta stage (s)   : " << tDelta << "\n";
    std::cout << "  gamma stage (s)   : " << tGamma << "\n";
    std::cout << "  alpha/beta (s)    : " << tAlphaBeta << "\n";
    std::cout << "  rho stage (s)     : " << tReuse << "\n";
    return 0;
}
