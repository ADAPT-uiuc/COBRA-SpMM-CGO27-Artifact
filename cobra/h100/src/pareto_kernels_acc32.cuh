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

