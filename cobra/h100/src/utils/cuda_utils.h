#ifndef COBRA_SPMM_CUDAUTILS_H
#define COBRA_SPMM_CUDAUTILS_H

#include <cuda.h>
// #include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <cuda/barrier>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>
#include <cstdio>
#include <random>
#include <vector>
#include <string>
#include <bitset>
#include <iostream>

// NOTE(kim): https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-sparse-matrix-storage 
// makes it look like the other way around. Notice the 1st element starts from the right not the left.
#define METADATA_4BIT_FIRST_SELECT 0b0100
#define METADATA_4BIT_SECOND_SELECT 0b1100

using barrier = cuda::barrier<cuda::thread_scope_block>;
namespace cde = cuda::device::experimental;

void cudaCheck(cudaError_t error, const char *file, int line) {
    if (error != cudaSuccess) {
        printf("[CUDA ERROR] at file %s:%d:\n%s\n", file, line,
                cudaGetErrorString(error));
        exit(1);
    }
}
#define cudaCheck(err) (cudaCheck(err, __FILE__, __LINE__))

// #define CUSPARSE_CHECK(func)                                                   \
//   do {                                                                         \
//     cusparseStatus_t status = (func);                                          \
//     if (status != CUSPARSE_STATUS_SUCCESS) {                                   \
//       printf("CUSPARSE API failed at line %d with error: %s (%d)\n", __LINE__, \
//              cusparseGetErrorString(status), status);                          \
//       exit(EXIT_FAILURE);                                                      \
//     }                                                                          \
//   } while (0)

void CUSPARSE_CHECK(cusparseStatus_t error, const char *file, int line) {
    if (error != CUSPARSE_STATUS_SUCCESS) {
        printf("[CUDA ERROR] at file %s:%d:\n%s\n", file, line,
                cusparseGetErrorString(error));
        exit(1);
    }
}
#define CUSPARSE_CHECK(err) (CUSPARSE_CHECK(err, __FILE__, __LINE__))  

#endif //COBRA_SPMM_CUDAUTILS_H
