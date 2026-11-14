// f16-accumulator TC kernel, extracted from eval_cuda_param_A16_FP16.cu.
// Shares SMem/swizzle128B/make_smem_desc/warpgroup_* with the acc32 header.
__device__ __forceinline__ void wgmma_m64n256k16(uint32_t d[16][4], floatX* sA, floatX* sB) {
    // uint64_t desc_a = make_smem_desc(&sA[0]); uint64_t desc_b = make_smem_desc(&sB[0]);
    uint64_t desc_a = make_smem_desc(&sA[0]); uint64_t desc_b = make_smem_desc(&sB[0]);
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
        "{%0,   %1,   %2,   %3,   %4,   %5,   %6,  %7,  "
        " %8,   %9,  %10,  %11,   %12,  %13,  %14,  %15,  "
        " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
        " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31,  "
        " %32,  %33,  %34,  %35,  %36,  %37,  %38,  %39,  "
        " %40,  %41,  %42,  %43,  %44,  %45,  %46,  %47,  "
        " %48,  %49,  %50,  %51,  %52,  %53,  %54,  %55,  "
        " %56,  %57,  %58,  %59,  %60,  %61,  %62,  %63},"
        " %64,"
        " %65,"
        " %66,  %67,  %68,  %69,  %70;\n"
        "}\n"
        :   "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[0][2]), "+r"(d[0][3]),
            "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[1][2]), "+r"(d[1][3]),
            "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[2][2]), "+r"(d[2][3]),
            "+r"(d[3][0]), "+r"(d[3][1]), "+r"(d[3][2]), "+r"(d[3][3]),
            "+r"(d[4][0]), "+r"(d[4][1]), "+r"(d[4][2]), "+r"(d[4][3]),
            "+r"(d[5][0]), "+r"(d[5][1]), "+r"(d[5][2]), "+r"(d[5][3]),
            "+r"(d[6][0]), "+r"(d[6][1]), "+r"(d[6][2]), "+r"(d[6][3]),
            "+r"(d[7][0]), "+r"(d[7][1]), "+r"(d[7][2]), "+r"(d[7][3]),
            "+r"(d[8][0]), "+r"(d[8][1]), "+r"(d[8][2]), "+r"(d[8][3]),
            "+r"(d[9][0]), "+r"(d[9][1]), "+r"(d[9][2]), "+r"(d[9][3]),
            "+r"(d[10][0]), "+r"(d[10][1]), "+r"(d[10][2]), "+r"(d[10][3]), 
            "+r"(d[11][0]), "+r"(d[11][1]), "+r"(d[11][2]), "+r"(d[11][3]), 
            "+r"(d[12][0]), "+r"(d[12][1]), "+r"(d[12][2]), "+r"(d[12][3]), 
            "+r"(d[13][0]), "+r"(d[13][1]), "+r"(d[13][2]), "+r"(d[13][3]), 
            "+r"(d[14][0]), "+r"(d[14][1]), "+r"(d[14][2]), "+r"(d[14][3]), 
            "+r"(d[15][0]), "+r"(d[15][1]), "+r"(d[15][2]), "+r"(d[15][3])
        : "l"(desc_a), "l"(desc_b), "n"(1), "n"(1), "n"(1), "n"(0), "n"(0));
}

template<int BM, int BN, int BK, int WGMMA_M, int WGMMA_N, int WGMMA_K, int NUM_THREADS>
__global__ void tc_a16(floatX* C,
    const CUtensorMap* tensorMapA,
    const CUtensorMap* tensorMapB,
    int M, int N, int K,
    int* x_ptr, int* y_ptr, int* offsets_ptr) {
    extern __shared__ __align__(128) floatX smem[];
    SMem<BM, BN, BK> &s = *reinterpret_cast<SMem<BM, BN, BK> *>(smem);

    int tic = 0, toc = 1; // Double buffering flip-flop smem destination
    uint32_t d[WGMMA_N/16][4] = {0.f}; // N/2 regs for D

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
        __half2 h2_0 = reinterpret_cast<__half2&>(d[w][0]);
        __half2 h2_1 = reinterpret_cast<__half2&>(d[w][1]);
        __half2 h2_2 = reinterpret_cast<__half2&>(d[w][2]);
        __half2 h2_3 = reinterpret_cast<__half2&>(d[w][3]);
        C(row, col) = __low2half(h2_0);
        C(row, col+1) = __high2half(h2_0);
        C(row+8, col) = __low2half(h2_1);
        C(row+8, col+1) =__high2half(h2_1);
        C(row, col+8) = __low2half(h2_2);
        C(row, col+9) = __high2half(h2_2);
        C(row+8, col+8) = __low2half(h2_3);
        C(row+8, col+9) = __high2half(h2_3);
        #undef C
    }

}
