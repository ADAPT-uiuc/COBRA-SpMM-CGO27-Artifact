#include "src/utils/cuda_utils.h"
#include "src/utils/generate.h"
#include "src/utils/time_utils.h"
#include "src/utils/tiling.h"
#include "src/utils/verify.h"
#include "src/kernels.cu"
#include "src/tc_merge_f32.cuh"
#include "src/kernels_coo_ell.cuh"
#include "src/utils/preprocessing.h"
#include "src/utils/preprocessing_gpu.cuh"

// #define TFLOAT32;
// #define BFLOAT16;
#define PFLOAT16;

#if defined(TFLOAT32)
typedef float floatX;
#elif defined(BFLOAT16)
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

// Dense matrix with double values.
typedef DenseMatrix<ind1_t, ind2_t, val_t> DM;
typedef DenseMatrix<ind1_t, ind2_t, lab_t> DL;
typedef DenseMatrix<ind1_t, ind2_t, mask_load_t> DBL;
typedef DenseMatrix<ind1_t, ind2_t, mask_t> DB;
typedef CSRCMatrix<ind1_t, ind2_t, val_t> SM;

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
__global__ void tc(float* C,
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
    float* blockC = C + mi + ni*BN*M; // offset into C block // CHANGED!!
    for (int w = 0; w < WGMMA_N/16; w++) {
        int col = 16*w + 2*(tid % 4);
        #define C(r, c) blockC[(r) + wg*WGMMA_M + (c)*M] // Putting paranthesis around r and c important for operator precedence
#if defined(BFLOAT16)
        C(row, col) = d[w][0];
        C(row, col+1) = d[w][1];
        C(row+8, col) = d[w][2];
        C(row+8, col+1) = d[w][3];
        C(row, col+8) = d[w][4];
        C(row, col+9) = d[w][5];
        C(row+8, col+8) = d[w][6];
        C(row+8, col+9) = d[w][7];
#elif defined(PFLOAT16)
        C(row, col) = d[w][0];
        C(row, col+1) = d[w][1];
        C(row+8, col) = d[w][2];
        C(row+8, col+1) = d[w][3];
        C(row, col+8) = d[w][4];
        C(row, col+9) = d[w][5];
        C(row+8, col+8) = d[w][6];
        C(row+8, col+9) = d[w][7];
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
#include "src/tc_wmma.cuh"  // A100 (sm_80) TC kernel
#endif  // COBRA_TC_WMMA

int main(int argc, char **argv) {
    std::string filename;
    SM adj;
    // int cols_per_tile = 130000;

    // int cols_per_tile = 1000000;

    filename = argv[1];
    // Iterations
    int num_iters = stoi(string(argv[2]));
    // CSR Params
    // Column tiling
    int cols_per_tile = stoi(string(argv[3]));
    // Degree threshold
    int degree_threshold = stoi(string(argv[4]));
    // TC Params
    // Block density
    int block_density = stoi(string(argv[5]));
    // Block skip
    int block_skip = stoi(string(argv[6]));
    
    readSM_npy32<SM>(filename, &adj);

    const int M = adj.nrows(), N = 256, K = adj.nrows();

    // COBRA_REPORT_MEM=1: report the device memory this run holds (appendix memory figure).
    size_t memFree0 = 0, memTotal = 0;
    if (getenv("COBRA_REPORT_MEM")) { cudaFree(0); cudaMemGetInfo(&memFree0, &memTotal); }
    // cudaCheck(cudaDeviceSynchronize());
    // std::cout << "Initial Memory Usage: " << std::endl;
    // printMemoryUsage();
    // cudaCheck(cudaDeviceSynchronize());

    constexpr int BM = 128, BN = 256, BK = 64;
    constexpr int WGMMA_M = 64, WGMMA_N = 256, WGMMA_K = 16;
    constexpr int NUM_THREADS = 128 * 2;
    constexpr int SKIP_IN_BLOCK = BM;

    int test_iterations = num_iters;
    int skip_iterations = 3;

    float *hB, *hC; // Need separate hBT because you are working with B transposed for TC
    floatX *dA, *dATC, *dB, *dBT;
    floatX *dC, *hCres;
    float *dCT;
    int *dCols, *dOffsets, *mapRowsD, *mapColsD;

    float *dA32, *dATC32, *dB32, *dC32, *hCref;
    int *xCoords, *yCoords, *tcOffsets;

    SpTCGroup* blocks2_4;


    float blockT = 1.0/block_density;

    // Format on the device: the input CSR goes up once and stays there.
    int *dOff0, *dIds0;
    float *dVals0;
    cudaCheck(cudaMalloc((void**)&dOff0, (M + 1)*sizeof(int)));
    cudaCheck(cudaMalloc((void**)&dIds0, adj.nvals()*sizeof(int)));
    cudaCheck(cudaMalloc((void**)&dVals0, adj.nvals()*sizeof(float)));
    cudaMemcpy(dOff0, adj.offset_ptr(), (M + 1)*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dIds0, adj.ids_ptr(), adj.nvals()*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dVals0, adj.vals_ptr(), adj.nvals()*sizeof(float), cudaMemcpyHostToDevice);
    cudaCheck(cudaDeviceSynchronize());

    double start_init = get_time();
    GpuFormat fmt = formatOnGpu(dOff0, dIds0, dVals0, M, adj.nvals(), BM, BK,
                                (int)(BM * BK * blockT), block_skip, cols_per_tile);
    double end_init = get_time();
    std::cout << end_init - start_init << ",";

    const int segments = fmt.segments;
    const int nsvals = (int)fmt.nsvals;
    const long long tcDataSize = (long long)fmt.nblocks * BM * BK;
    int *total_bounds = fmt.bounds.data();

    int compRows = fmt.nActive;
    int compCols = fmt.nActive;

    // The TC kernel always writes BM rows per row-block. When compRows is not a
    // multiple of BM the last row-block is partial, and since dCT is stored
    // column-major with the row count as the column stride, the padding rows of
    // column c would wrap into the first rows of column c+1 and overwrite
    // correct outputs with zero -- a handful of badly-wrong rows that dominate
    // the RMSE. Round the dCT row count (== column stride) up to a multiple of
    // BM so those padding writes stay inside their own column's padding region.
    int compRowsPad = (((compRows - 1 + BM) / BM) * BM);

    int NUMK4BL = (((compCols - 1 + BK)/ BK) * BK);

 
    hB = (float *)malloc(K*N*sizeof(float));
    hC = (float *)malloc(M*N*sizeof(float));
    hCref = (float *)malloc(M*N*sizeof(float));
    hCres = (floatX *)malloc(M*N*sizeof(floatX));

    std::mt19937 gen(42);
    std::normal_distribution<float> distribution(0, 2);
    for (int i = 0; i < K*N; i++) hB[i] = distribution(gen);
   
    for (int i = 0; i < M*N; i++) hC[i] = 0.0f;
    cudaCheck(cudaDeviceSynchronize());
    // printMemoryUsage();
    cudaCheck(cudaDeviceSynchronize());
    // TODO: You need to transfer each val, col, and offsets for each block
    cudaCheck(cudaMalloc((void**)&dA, nsvals*sizeof(floatX)));

    cudaCheck(cudaMalloc((void**)&dATC, tcDataSize*sizeof(floatX)));
    cudaCheck(cudaMalloc((void**)&dB, K*N*sizeof(floatX)));
    cudaCheck(cudaMalloc((void**)&dBT, NUMK4BL*N*sizeof(floatX)));
    cudaCheck(cudaMalloc((void**)&dC, M*N*sizeof(floatX)));
    cudaCheck(cudaMalloc((void**)&dCT, compRowsPad*N*sizeof(float)));

    // NUMK4BL rounds compCols up to a multiple of BK, so the transposed B
    // buffer has padding rows [compCols, NUMK4BL) that transpose_map never
    // writes. The B tensor map spans the full NUMK4BL width, so the last
    // column-block of every row-block pulls those lanes into shared memory.
    // The matching A lanes are zero, but 0 * (uninitialized/NaN) = NaN, which
    // poisons the accumulator. Zero the whole buffer (note: cudaMemset takes
    // BYTES, so multiply by sizeof(floatX)) so the padding contributes 0.
    cudaCheck(cudaMemset(dBT, 0, NUMK4BL*N*sizeof(floatX)));
    // dCT is sized compRowsPad x N (column stride compRowsPad). The padding
    // rows [compRows, compRowsPad) are written with zeros by the TC kernel's
    // partial last block and never read back, but zero the whole buffer up
    // front for safety.
    cudaCheck(cudaMemset(dCT, 0, compRowsPad*N*sizeof(float)));


    cudaCheck(cudaDeviceSynchronize());

    dCols = fmt.cols; dOffsets = fmt.offsets; dA32 = fmt.vals; dATC32 = fmt.tcVals;
    mapRowsD = fmt.revMap; mapColsD = fmt.revMap;
    xCoords = fmt.x; yCoords = fmt.y; tcOffsets = fmt.tcOffsets;
    cudaCheck(cudaMalloc((void**)&dB32, K*N*sizeof(float)));
    cudaCheck(cudaMalloc((void**)&dC32, M*N*sizeof(float)));

    // Dense tiles
    int numDenseBlocks = fmt.nblocks;
    int numDenseGroups = fmt.ngroups;

    // std::cout << "Original Graph, nodes: " << adj.nrows() << ", edges: " << adj.nvals() << std::endl; 
    // std::cout << "Sparse Graph, nodes: " << M << ", edges: " << nsvals << std::endl; 
    // std::cout << "Printing blocks: num: " << blocksDense->ngroups() << " " << numDenseBlocks << " nnzs: " << (adj.nvals() - nsvals) <<  std::endl;
    // std::cout << "x-Size: " << blocksDense->xSize() << ", y-Size: " << blocksDense->ySize() << std::endl;
    // float tcDensity = static_cast<float>(adj.nvals() - nsvals) / (numDenseBlocks * BM * BK);
    // std::cout << "density: " << (tcDensity) << std::endl;
    {
      long tc_edges = (long)adj.nvals() - (long)nsvals;
      double tcDensity = (double)tc_edges / ((double)numDenseBlocks * BM * BK + 1e-9);
      double tcFrac = (double)tc_edges / ((double)adj.nvals() + 1e-9);
      // extra columns: total_edges,tc_edges,num_blocks,tcDensity,tcFrac
      // Disabled for the standard cobra_eval.csv (clean graph,preci,algo,pre,err,time,std).
      // Re-enable this print for the extra-columns evaluation.
      // std::cout << adj.nvals() << "," << tc_edges << "," << numDenseBlocks << ","
      //           << tcDensity << "," << tcFrac << ",";
      (void)tc_edges; (void)tcDensity; (void)tcFrac;
    }


    cudaMemcpy(dB32, hB, K*N*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dC32, hC, M*N*sizeof(float), cudaMemcpyHostToDevice);


    
    // TODO add conversion kernels based on the evaluation type

    cudaCheck(cudaDeviceSynchronize());
    cudaCheck(cudaGetLastError());

#if defined(DFLOAT32)
    cudaMemcpy(dA, adj.vals_ptr(), adj.nvals()*sizeof(floatX), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, K*N*sizeof(floatX), cudaMemcpyHostToDevice);
    cudaMemcpy(dC, hC, M*N*sizeof(floatX), cudaMemcpyHostToDevice);
#elif defined(BFLOAT16)
    if (nsvals > 0){
        f32_to_bf16_kernel<<<(nsvals+255)/256, 256>>>(dA32, dA, nsvals);
    }
    if (numDenseBlocks > 0){
        f32_to_bf16_kernel<<<(tcDataSize+255)/256, 256>>>(dATC32, dATC, tcDataSize);
    }
    f32_to_bf16_kernel<<<(K*N+255)/256, 256>>>(dB32, dB, K*N);
    f32_to_bf16_kernel<<<(M*N+255)/256, 256>>>(dC32, dC, M*N);
#elif defined(PFLOAT16)
    if (nsvals > 0){
        f32_to_fp16_kernel<<<(nsvals+255)/256, 256>>>(dA32, dA, nsvals);
    }
    if (numDenseBlocks > 0){
        f32_to_fp16_kernel<<<(tcDataSize+255)/256, 256>>>(dATC32, dATC, tcDataSize);
    }
    f32_to_fp16_kernel<<<(K*N+255)/256, 256>>>(dB32, dB, K*N);
    f32_to_fp16_kernel<<<(M*N+255)/256, 256>>>(dC32, dC, M*N);  
#endif    

    // COBRA_REPORT_MEM: drop the harness's fp32 staging (the uploaded input CSR, the
    // formatter's fp32 output, fp32 B and C) so the report counts what the SpMM itself uses.
    if (getenv("COBRA_REPORT_MEM")) {
        cudaCheck(cudaDeviceSynchronize());
        cudaFree(dB32); cudaFree(dC32); cudaFree(fmt.tcVals);
        cudaFree(fmt.vals);                       // dVals0 itself when the CSR is the input
        if (!fmt.csrIsInput) { cudaFree(dOff0); cudaFree(dIds0); cudaFree(dVals0); }
    }
    // TODO need to change this if you're going for some other N value
    if (compCols > 0){
        transpose_map<<<compCols, 256>>>(dB, dBT, compCols, N, NUMK4BL, mapColsD);
        // transpose_fact<<<compCols, 256>>>(dB, dBT, compCols, N, NUMK4BL);
    }
    if (compRows > 0){
        transpose_map_cvt<<<compRows, 256>>>(dC, dCT, compRows, N, compRowsPad, mapRowsD);
    }
    cudaCheck(cudaDeviceSynchronize());
    cudaCheck(cudaGetLastError());

    // Build the TMA tensor maps ONCE, here, after the device sync above. dATC
    // and dBT are static for the whole benchmark, so there is no need to
    // rebuild the maps every iteration. Doing it here (on the default stream,
    // before the timed loop) also guarantees the HtoD copy of the map is
    // complete before any kernel launch on stream2 reads it -- removing the
    // cross-stream race the per-iteration construction was exposed to.
#ifndef COBRA_TC_WMMA
    if (numDenseBlocks > 0){
        d_tma_map_A = allocate_tensorMap<BM, BK>(dATC, numDenseBlocks, 1);
        d_tma_map_B = allocate_tensorMap<BN, BK>(dBT, N/BN, NUMK4BL/BK);

        auto* kernel = tc<BM, BN, BK, WGMMA_M, WGMMA_N, WGMMA_K, NUM_THREADS>;
        constexpr size_t sMemSize = sizeof(SMem<BM, BN, BK>);
        cudaCheck(cudaFuncSetAttribute(kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, sMemSize));
    }
#endif
    cudaCheck(cudaDeviceSynchronize());
    cudaCheck(cudaGetLastError());

    int nrows = M;
    int nvals = nsvals;

    int nvalsRef = adj.nvals();
    std::vector<float> times_arr;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    const int nvals_res = M * N;

    bool tested = false;

    // Back-to-back timing (2026-11-16), the way FlashSparse and SparseTIR time their kernels:
    // the iterations are issued without host waits in between, and an event at each
    // iteration boundary gives one call's GPU time. Timing each call alone on an idle GPU
    // also counted the launch latency and the host round trip of the final wait (~6 us per
    // call on the H100 NVL: ~15% of Pubmed's SpMM, negligible on the larger matrices).
    // A plan with TC blocks runs the TC kernel and the CSR kernels on two streams that
    // overlap; a plan without runs the CSR kernels on the default stream, with no fork/join
    // (each cross-stream dependency costs GPU time: ~10 us per call on Pubmed).
    const bool dual = numDenseBlocks > 0;
    cudaStream_t stream1 = 0, stream2 = nullptr;
    cudaEvent_t done1, done2;
    if (dual) { cudaStreamCreate(&stream1); cudaStreamCreate(&stream2); }
    cudaEventCreateWithFlags(&done1, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&done2, cudaEventDisableTiming);
    std::vector<cudaEvent_t> evs(test_iterations + skip_iterations + 1);
    for (auto &e : evs) cudaEventCreate(&e);
    for (int i = 0; i < test_iterations + skip_iterations; ++i) {
        // Record start

        cudaEventRecord(evs[i]);   // end of iteration i-1, start of iteration i
        if (dual) {
            cudaStreamWaitEvent(stream1, evs[i], 0);
            cudaStreamWaitEvent(stream2, evs[i], 0);
        }


        if (numDenseBlocks > 0){
            /// Tensor core dense executions
            // ------------------------------

            // Tensor maps (d_tma_map_A / d_tma_map_B) were built once before
            // the loop. Just launch the kernel with the device pointers.
#ifndef COBRA_TC_WMMA
            auto* kernel = tc<BM, BN, BK, WGMMA_M, WGMMA_N, WGMMA_K, NUM_THREADS>;
            constexpr size_t sMemSize = sizeof(SMem<BM, BN, BK>);
#endif

#ifdef COBRA_TC_WMMA
            tc_wmma<BM, BN, BK><<<numDenseGroups, tc_wmma_threads(BN), 0, stream2>>>(
                dCT, dATC, dBT, compRowsPad, NUMK4BL, xCoords, yCoords, tcOffsets);
#else
            kernel<<<numDenseGroups, NUM_THREADS, sMemSize, stream2>>>(dCT,
                d_tma_map_A, d_tma_map_B, compRowsPad, N, compCols, xCoords, yCoords, tcOffsets);
#endif
        }

#if defined(BFLOAT16)
        if (degree_threshold > 2048) {
            for (int i = 0; i < segments; i++) {
                int i1 = i;
                int start_vals = total_bounds[i1 * 2];
                if (N / 256){
                    // dim3 gridDim_rem(((int)(nrows - 1) / 32) + 1, (int)N / 256);
                    // dim3 blockDim_rem(32, 32);
                    // default_function_kernel256_bf16_vld_32<<<gridDim_rem, blockDim_rem, 0, stream1>>>(
                    //     dC, dOffsets, dA, dB, dCols, nrows, N);

                    dim3 gridDim_rem(((int)(nrows - 1) / 8) + 1, (int)N / 256);
                    dim3 blockDim_rem(32, 8);
                    default_function_kernel256_bf16_vld_local<<<gridDim_rem, blockDim_rem, 0, stream1>>>(
                        dC, &dOffsets[i1 * (nrows + 1)], &dA[start_vals], dB, &dCols[start_vals], nrows, N); 
                } else if (N / 64){
                    dim3 gridDim_rem(((int)(nrows - 1) / 8) + 1, (int)N / 64);
                    dim3 blockDim_rem(32, 8);
                    default_function_kernel64_bf16_loc<<<gridDim_rem, blockDim_rem, 0, stream1>>>(
                        dC, &dOffsets[i1 * (nrows + 1)], &dA[start_vals], dB, &dCols[start_vals], nrows, N); 
                } else {
                    dim3 gridDim_rem(((int)(nrows - 1) / 8) + 1, (int)N / 32);
                    dim3 blockDim_rem(32, 8);
                    default_function_kernel32_bf16_loc<<<gridDim_rem, blockDim_rem, 0, stream1>>>(
                        dC, &dOffsets[i1 * (nrows + 1)], &dA[start_vals], dB, &dCols[start_vals], nrows, N); 
                }
            }
        } else {
            for (int i = 0; i < segments; i++) {
                int i1 = i;
                int start_vals = total_bounds[i1 * 2];
                if (N / 256){
                    dim3 gridDim_rem(((int)(nrows - 1) / 8) + 1, (int)N / 256);
                    dim3 blockDim_rem(32, 8);
                    default_function_kernel256_bf16_vld_dyn<<<gridDim_rem, blockDim_rem, 0, stream1>>>(
                        dC, &dOffsets[i1 * (nrows + 1)], &dA[start_vals], dB, &dCols[start_vals], nrows, N, degree_threshold); 
                } else if (N / 64){
                    dim3 gridDim_rem(((int)(nrows - 1) / 8) + 1, (int)N / 64);
                    dim3 blockDim_rem(32, 8);
                    default_function_kernel64_bf16_loc<<<gridDim_rem, blockDim_rem, 0, stream1>>>(
                        dC, &dOffsets[i1 * (nrows + 1)], &dA[start_vals], dB, &dCols[start_vals], nrows, N); 
                } else {
                    dim3 gridDim_rem(((int)(nrows - 1) / 8) + 1, (int)N / 32);
                    dim3 blockDim_rem(32, 8);
                    default_function_kernel32_bf16_loc<<<gridDim_rem, blockDim_rem, 0, stream1>>>(
                        dC, &dOffsets[i1 * (nrows + 1)], &dA[start_vals], dB, &dCols[start_vals], nrows, N); 
                }
            }
        }
#elif defined(PFLOAT16)
        if (degree_threshold > 2048) {
            for (int i = 0; i < segments; i++) {
                int i1 = i;
                int start_vals = total_bounds[i1 * 2];
                if (N / 256){
                    dim3 gridDim_rem(((int)(nrows - 1) / 8) + 1, (int)N / 256);
                    dim3 blockDim_rem(32, 8);
                    default_function_kernel256_fp16_vld_local<<<gridDim_rem, blockDim_rem, 0, stream1>>>(
                        dC, &dOffsets[i1 * (nrows + 1)], &dA[start_vals], dB, &dCols[start_vals], nrows, N); 
                } else if (N / 64){
                    dim3 gridDim_rem(((int)(nrows - 1) / 8) + 1, (int)N / 64);
                    dim3 blockDim_rem(32, 8);
                    default_function_kernel64_fp16_vld<<<gridDim_rem, blockDim_rem, 0, stream1>>>(
                        dC, &dOffsets[i1 * (nrows + 1)], &dA[start_vals], dB, &dCols[start_vals], nrows, N); 
                } else {
                    std::cout << "Not supported" << std::endl;
                    break;
                }
            }
        } else {
            for (int i = 0; i < segments; i++) {
                int i1 = i;
                int start_vals = total_bounds[i1 * 2];
                if (N / 256){
                    dim3 gridDim_rem(((int)(nrows - 1) / 8) + 1, (int)N / 256);
                    dim3 blockDim_rem(32, 8);
                    default_function_kernel256_fp16_vld_dyn<<<gridDim_rem, blockDim_rem, 0, stream1>>>(
                        dC, &dOffsets[i1 * (nrows + 1)], &dA[start_vals], dB, &dCols[start_vals], nrows, N, degree_threshold); 
                } else if (N / 64){
                    dim3 gridDim_rem(((int)(nrows - 1) / 8) + 1, (int)N / 64);
                    dim3 blockDim_rem(32, 8);
                    default_function_kernel64_fp16_vld<<<gridDim_rem, blockDim_rem, 0, stream1>>>(
                        dC, &dOffsets[i1 * (nrows + 1)], &dA[start_vals], dB, &dCols[start_vals], nrows, N); 
                } else {
                    std::cout << "Not supported" << std::endl;
                    break;
                }
            }
        }
#endif       

        // Join both streams on the GPU (no host wait) before the merge.
        if (dual) {
            cudaEventRecord(done1, stream1);
            cudaStreamWaitEvent(0, done1, 0);
            cudaEventRecord(done2, stream2);
            cudaStreamWaitEvent(0, done2, 0);
        }
      
        if (numDenseBlocks > 0){
            dim3 gridDim_add(compRows);
            // dim3 gridDim_add(((int)(compRows - 1) / 8) + 1);
            dim3 blockDim_add(256);
            // 4th arg is the dCT column stride (compRowsPad); the grid only
            // launches compRows blocks so the tx < stride bound is still met.
            inplace_addT_map_f32<<<gridDim_add, blockDim_add>>>(dC, dCT, M, compRowsPad, mapRowsD);
        }



        if (!tested){
            cudaMemcpy(hCres, dC, M*N*sizeof(floatX), cudaMemcpyDeviceToHost);

            cudaCheck(cudaDeviceSynchronize());
            
            // CPU Reference
            gSpMM(&adj, N, hB, hCref);
            
            bool diffFound = false;

            double error = 0;
            double error_abs = 0;
            double error_sqr = 0;

            // #pragma omp parallel for schedule(static)
            for (int v = 0; v < M; v++) {
                for (int e = v * N; e < (v + 1) * N; e++) {
                    float refVal = hCref[e];

#if defined(DFLOAT32)
                    float compVal = hCres[e];
#elif defined(BFLOAT16)
                    float compVal = __bfloat162float(hCres[e]);
#elif defined(PFLOAT16)
                    float compVal = __half2float(hCres[e]);                                        
#endif
                    float diff = std::fabs(refVal - compVal);
                    float diffSqr = diff * diff;
                    float relDiff = std::fabs((refVal - compVal)/refVal);


                    if (refVal < 1){
                        error += diff;
                    } else {
                        error += relDiff;
                    }
                    error_abs += diff;
                    error_sqr += diffSqr;
                }
            }
            tested = true;
            std::cout << std::sqrt(error_sqr/(M*N));

            // cudaCheck(cudaDeviceSynchronize());
            // std::cout << "Memory Usage: " << std::endl;
            // printMemoryUsage();
            cudaCheck(cudaDeviceSynchronize());

        }
    }
    // Close the last iteration, then read the per-call times off the boundary events.
    cudaEventRecord(evs[test_iterations + skip_iterations]);
    cudaEventSynchronize(evs[test_iterations + skip_iterations]);
    cudaCheck(cudaGetLastError());
    for (int i = skip_iterations + 1; i < test_iterations + skip_iterations; ++i) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, evs[i], evs[i + 1]);
        times_arr.push_back(ms);
    }
    for (auto &e : evs) cudaEventDestroy(e);
    if (dual) { cudaStreamDestroy(stream1); cudaStreamDestroy(stream2); }
    cudaEventDestroy(done1);
    cudaEventDestroy(done2);

    if (getenv("COBRA_REPORT_MEM")) {
        size_t memFree1 = 0; cudaDeviceSynchronize(); cudaMemGetInfo(&memFree1, &memTotal);
        fprintf(stderr, "mem_bytes=%zu\n", memFree0 - memFree1);
    }
    std::cout << "," << calc_mean(times_arr) << "," << calc_std(times_arr) << std::endl;
    // std::cout << "," << calc_mean(times_arr) << "," << calc_std(times_arr) << std::endl;

    // ---- COBRA_PROFILE_STREAMS: isolate the TC-stream vs CSR-residue-stream
    // costs so we can tell which is the critical path (overall ~ max of the two,
    // as they run concurrently). Written to stderr so the stdout CSV is intact.
    if (getenv("COBRA_PROFILE_STREAMS")) {
        // This profiling path builds COO and ELL copies on the host, so bring the
        // formatted residue back from the device first.
        std::vector<int> hOffsetsV((size_t)segments * (M + 1)), hColsV((size_t)nsvals);
        std::vector<float> hValsV((size_t)nsvals);
        cudaMemcpy(hOffsetsV.data(), dOffsets, hOffsetsV.size() * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hColsV.data(), dCols, hColsV.size() * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hValsV.data(), dA32, hValsV.size() * sizeof(float), cudaMemcpyDeviceToHost);
        int *total_offsets = hOffsetsV.data(), *total_cols = hColsV.data();
        float *total_vals = hValsV.data();
        int reps = 50, warm = 5;
        cudaEvent_t es, ee; cudaEventCreate(&es); cudaEventCreate(&ee);
        std::vector<float> tct, rest;
        if (numDenseBlocks > 0) {
#ifndef COBRA_TC_WMMA
            auto* kernel = tc<BM, BN, BK, WGMMA_M, WGMMA_N, WGMMA_K, NUM_THREADS>;
            constexpr size_t sMemSize = sizeof(SMem<BM, BN, BK>);
#endif
            for (int r = 0; r < reps + warm; r++) {
                cudaEventRecord(es);
#ifdef COBRA_TC_WMMA
                tc_wmma<BM, BN, BK><<<numDenseGroups, tc_wmma_threads(BN), 0, 0>>>(
                    dCT, dATC, dBT, compRowsPad, NUMK4BL, xCoords, yCoords, tcOffsets);
#else
                kernel<<<numDenseGroups, NUM_THREADS, sMemSize>>>(dCT,
                    d_tma_map_A, d_tma_map_B, compRowsPad, N, compCols,
                    xCoords, yCoords, tcOffsets);
#endif
                cudaEventRecord(ee); cudaEventSynchronize(ee);
                float ms; cudaEventElapsedTime(&ms, es, ee);
                if (r >= warm) tct.push_back(ms);
            }
        }
        for (int r = 0; r < reps + warm; r++) {
            cudaEventRecord(es);
            for (int i = 0; i < segments; i++) {
                int start_vals = total_bounds[i * 2];
                dim3 g(((int)(nrows - 1) / 8) + 1, (int)N / 256), b(32, 8);
                if (degree_threshold > 2048)
                    default_function_kernel256_fp16_vld_local<<<g, b>>>(
                        dC, &dOffsets[i * (nrows + 1)], &dA[start_vals], dB,
                        &dCols[start_vals], nrows, N);
                else
                    default_function_kernel256_fp16_vld_dyn<<<g, b>>>(
                        dC, &dOffsets[i * (nrows + 1)], &dA[start_vals], dB,
                        &dCols[start_vals], nrows, N, degree_threshold);
            }
            cudaEventRecord(ee); cudaEventSynchronize(ee);
            float ms; cudaEventElapsedTime(&ms, es, ee);
            if (r >= warm) rest.push_back(ms);
        }
        double tc_ms = tct.empty() ? 0.0 : calc_mean(tct);
        double res_ms = calc_mean(rest);

        // ---- Same residue, swapped format: COO and ELL (per segment) ----
        // COO reuses the residue values (dA) and column ids (dCols); only a
        // per-nonzero row index array is new.
        int *dResRows;
        cudaCheck(cudaMalloc(&dResRows, (size_t)nsvals * sizeof(int)));
        {
            std::vector<int> hR((size_t)nsvals);
            for (int sg = 0; sg < segments; sg++) {
                int base = total_bounds[sg * 2];
                int *segoff = &total_offsets[sg * (nrows + 1)];
                for (int r = 0; r < nrows; r++)
                    for (int k = segoff[r]; k < segoff[r + 1]; k++) hR[base + k] = r;
            }
            cudaMemcpy(dResRows, hR.data(), (size_t)nsvals * sizeof(int),
                       cudaMemcpyHostToDevice);
        }
        std::vector<float> coot;
        for (int r = 0; r < reps + warm; r++) {
            cudaEventRecord(es);
            for (int i = 0; i < segments; i++) {
                int base = total_bounds[i * 2];
                long long segnnz = total_offsets[i * (nrows + 1) + nrows];
                dim3 g((unsigned)(((segnnz - 1) / 8) + 1), (int)N / 256), b(32, 8);
                coo_kernel256_fp16_vld<<<g, b>>>(
                    dC, &dResRows[base], &dCols[base], &dA[base], dB, segnnz, N);
            }
            cudaEventRecord(ee); cudaEventSynchronize(ee);
            float ms; cudaEventElapsedTime(&ms, es, ee);
            if (r >= warm) coot.push_back(ms);
        }
        double coo_ms = calc_mean(coot);

        // ELL per segment (column-major, zero-padded to that segment's max row
        // length). Guard against padding blowup.
        double ell_ms = -1.0; double ellGB = 0.0; int ellMax = 0;
        std::vector<int*> dEllC(segments, nullptr);
        std::vector<__half*> dEllV(segments, nullptr);
        std::vector<int> segMaxrl(segments, 0);
        double ellBytes = 0.0;
        for (int sg = 0; sg < segments; sg++) {
            int *segoff = &total_offsets[sg * (nrows + 1)];
            int mrl = 0;
            for (int r = 0; r < nrows; r++) mrl = std::max(mrl, segoff[r + 1] - segoff[r]);
            segMaxrl[sg] = mrl; ellMax = std::max(ellMax, mrl);
            ellBytes += (double)mrl * nrows * (sizeof(int) + sizeof(__half));
        }
        ellGB = ellBytes / 1e9;
        if (ellGB <= 40.0) {
            for (int sg = 0; sg < segments; sg++) {
                int base = total_bounds[sg * 2];
                int *segoff = &total_offsets[sg * (nrows + 1)];
                int mrl = segMaxrl[sg];
                std::vector<int> hC2((size_t)mrl * nrows, -1);   // -1 = early-exit sentinel
                std::vector<__half> hV2((size_t)mrl * nrows, __float2half(0.0f));
                for (int r = 0; r < nrows; r++) {
                    int len = segoff[r + 1] - segoff[r];
                    for (int k = 0; k < len; k++) {
                        size_t slot = (size_t)r * mrl + k;   // row-major (optimal)
                        hC2[slot] = total_cols[base + segoff[r] + k];
                        hV2[slot] = __float2half(total_vals[base + segoff[r] + k]);
                    }
                }
                cudaCheck(cudaMalloc(&dEllC[sg], (size_t)mrl * nrows * sizeof(int)));
                cudaCheck(cudaMalloc(&dEllV[sg], (size_t)mrl * nrows * sizeof(__half)));
                cudaMemcpy(dEllC[sg], hC2.data(), (size_t)mrl * nrows * sizeof(int), cudaMemcpyHostToDevice);
                cudaMemcpy(dEllV[sg], hV2.data(), (size_t)mrl * nrows * sizeof(__half), cudaMemcpyHostToDevice);
            }
            std::vector<float> ellt;
            for (int r = 0; r < reps + warm; r++) {
                cudaEventRecord(es);
                for (int sg = 0; sg < segments; sg++) {
                    dim3 g(((int)(nrows - 1) / 8) + 1, (int)N / 256), b(32, 8);
                    ell_kernel256_fp16_vld_rm<<<g, b>>>(
                        dC, dEllC[sg], dEllV[sg], dB, nrows, segMaxrl[sg], N);
                }
                cudaEventRecord(ee); cudaEventSynchronize(ee);
                float ms; cudaEventElapsedTime(&ms, es, ee);
                if (r >= warm) ellt.push_back(ms);
            }
            ell_ms = calc_mean(ellt);
        }

        std::cerr << "\n[profile] denseBlocks=" << numDenseBlocks
                  << " segments=" << segments << " residue_nnz=" << nsvals
                  << " degThr=" << degree_threshold << "\n"
                  << "[profile] TC-only stream          : " << tc_ms << " ms\n"
                  << "[profile] residue CSR             : " << res_ms << " ms   -> overall max(TC,res) = " << std::max(tc_ms, res_ms) << " ms\n"
                  << "[profile] residue COO             : " << coo_ms << " ms   -> overall max(TC,res) = " << std::max(tc_ms, coo_ms) << " ms\n";
        if (ell_ms >= 0)
            std::cerr << "[profile] residue ELL (maxrl=" << ellMax << ", " << ellGB << "GB) : " << ell_ms << " ms   -> overall max(TC,res) = " << std::max(tc_ms, ell_ms) << " ms\n";
        else
            std::cerr << "[profile] residue ELL (maxrl=" << ellMax << ", " << ellGB << "GB) : SKIPPED (padding blowup)\n";
        cudaFree(dResRows);
        for (int sg = 0; sg < segments; sg++) { if (dEllC[sg]) cudaFree(dEllC[sg]); if (dEllV[sg]) cudaFree(dEllV[sg]); }
    }

    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
                                
    cudaCheck(cudaDeviceSynchronize());
    cudaCheck(cudaGetLastError());

    // cudaMemcpy(hC, dC, M*N*sizeof(floatX), cudaMemcpyDeviceToHost);
    // // print_matrix(hC, M, N, false, "C");
    // // print_matrix(hCref, M, N, false, "Cref");
    // if (!verify(hC, hCref, M*N)) return -1;

    // cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dC_ref); cudaFree(dAcompressed); cudaFree(dMetadata);
    // free(hA); free(hB); free(hC); free(hCref); free(hAcompressed); free(hMetadata);
    return 0;
}