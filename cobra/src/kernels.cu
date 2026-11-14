#include "utils/cuda_utils.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>

void printMemoryUsage() {
  size_t freeMem, totalMem;
  cudaMemGetInfo(&freeMem, &totalMem);

  // std::cout << "Free Memory: " << freeMem / (1024 * 1024) << " MB" <<
  // std::endl; std::cout << "Total Memory: " << totalMem / (1024 * 1024) << "
  // MB" << std::endl;
  std::cout << "Used Memory: " << (totalMem - freeMem) / (1024 * 1024) << " MB"
            << std::endl;
}


extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel64(float *__restrict__ C,
                              int *__restrict__ J_indptr_data,
                              float *__restrict__ A, float *__restrict__ B,
                              int *__restrict__ J_indices_data, int nrows,
                              int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                   (((int)blockIdx.y) * 64)) +
                  ((int)threadIdx.x))] =
                   (C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                        (((int)blockIdx.y) * 64)) +
                       ((int)threadIdx.x))] +
                    (A[(j +
                        J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])] *
                     B[(((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                             ((int)threadIdx.y))])] *
                          dcols) +
                         (((int)blockIdx.y) * 64)) +
                        ((int)threadIdx.x))]));
               C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                    (((int)blockIdx.y) * 64)) +
                   ((int)threadIdx.x)) +
                  32)] =
                   (C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                         (((int)blockIdx.y) * 64)) +
                        ((int)threadIdx.x)) +
                       32)] +
                    (A[(j +
                        J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])] *
                     B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                              ((int)threadIdx.y))])] *
                           dcols) +
                          (((int)blockIdx.y) * 64)) +
                         ((int)threadIdx.x)) +
                        32)]));
          }
     }
}
extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel32(float *__restrict__ C,
                              int *__restrict__ J_indptr_data,
                              float *__restrict__ A, float *__restrict__ B,
                              int *__restrict__ J_indices_data, int nrows,
                              int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                   (((int)blockIdx.y) * 64)) +
                  ((int)threadIdx.x))] =
                   (C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                        (((int)blockIdx.y) * 64)) +
                       ((int)threadIdx.x))] +
                    (A[(j +
                        J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])] *
                     B[(((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                             ((int)threadIdx.y))])] *
                          dcols) +
                         (((int)blockIdx.y) * 64)) +
                        ((int)threadIdx.x))]));
          }
     }
}
extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel32_offset(float *__restrict__ C,
                                     int *__restrict__ J_indptr_data,
                                     float *__restrict__ A,
                                     float *__restrict__ B,
                                     int *__restrict__ J_indices_data,
                                     int nrows, int dcols, int offset)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                   (((int)blockIdx.y) * 64)) +
                  ((int)threadIdx.x)) +
                 offset] =
                   (C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                        (((int)blockIdx.y) * 64)) +
                       ((int)threadIdx.x)) +
                      offset] +
                    (A[(j +
                        J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])] *
                     B[(((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                             ((int)threadIdx.y))])] *
                          dcols) +
                         (((int)blockIdx.y) * 64)) +
                        ((int)threadIdx.x)) +
                       offset]));
          }
     }
}
extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel_rem(float *__restrict__ C,
                                int *__restrict__ J_indptr_data,
                                float *__restrict__ A, float *__restrict__ B,
                                int *__restrict__ J_indices_data, int nrows,
                                int dcols, int offset)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                   (((int)blockIdx.y) * 64)) +
                  ((int)threadIdx.x)) +
                 offset] =
                   (C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                        (((int)blockIdx.y) * 64)) +
                       ((int)threadIdx.x)) +
                      offset] +
                    (A[(j +
                        J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])] *
                     B[(((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                             ((int)threadIdx.y))])] *
                          dcols) +
                         (((int)blockIdx.y) * 64)) +
                        ((int)threadIdx.x)) +
                       offset]));
          }
     }
}

// SpMM kernel function for sparse blocks
extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel32_block(float *__restrict__ C,
                                    int *__restrict__ J_indptr_data,
                                    float *__restrict__ A, float *__restrict__ B,
                                    int *__restrict__ J_indices_data, int nrows,
                                    int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                   (((int)blockIdx.y) * 64)) +
                  ((int)threadIdx.x))] =
                   (C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                        (((int)blockIdx.y) * 64)) +
                       ((int)threadIdx.x))] +
                    (A[(j +
                        J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])] *
                     B[(((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                             ((int)threadIdx.y))])] *
                          dcols) +
                         (((int)blockIdx.y) * 64)) +
                        ((int)threadIdx.x))]));
          }
     }
}

extern "C" __global__ void __launch_bounds__(256)
    inplace_add(__nv_bfloat16 *a, const __nv_bfloat16 *b, int n)
{
     int idx = blockIdx.x * blockDim.x + threadIdx.x;
     if (idx < n)
          a[idx] = a[idx] + b[idx];
}

// Here M is rows, N is columns
extern "C" __global__ void __launch_bounds__(256)
    inplace_addT(__nv_bfloat16 *a, const __nv_bfloat16 *b, int m, int n, int k)
{
     int idx = blockIdx.x * blockDim.x + threadIdx.x;
     int tx = idx / k;
     int ty = idx % k;
     if (idx < m)
          //    a[idx] = a[idx] + b[idx];
          a[idx] = a[idx] + b[ty * n + tx];
}

// Here M is rows, N is columns
template <typename T>
__global__ void __launch_bounds__(256)
    inplace_addT_map(T *a, const T *b, int mA, int mB, int *mapR)
{
     // int tx = blockIdx.x * 8;
     // int ty = threadIdx.x;
     // // if (tx < mB)
     //      //    a[idx] = a[idx] + b[idx];
     // for (int i = tx; i < tx + 8; i++){
     //      if (i < mB){
     //           int idx = mapR[i] * blockDim.x + ty;
     //           a[idx] = a[idx] + b[ty * mB + i];
     //      }
     // }     

     int tx = blockIdx.x;
     int ty = threadIdx.x;
     if (tx < mB){
          int idx = mapR[tx] * blockDim.x + ty;
          a[idx] = a[idx] + b[ty * mB + tx];
     }
     
          
     // if (tx == 0 && ty == 0){
     //      printf("%d: ", idx); 
     //      // printf("%d: ", blockIdx.x); 
     //      // for (int i = 0; i < 256; i++){
     //      //      printf("%f, ", __half2float(b[i * mB + tx]));
     //      // }
     //      // printf("\n");
     // }
}

// Here M is rows, N is columns
template <typename T>
__global__ void __launch_bounds__(256)
    inplace_addT2(T *a, const T *b, int m, int n)
{
     int idx = blockIdx.x * 256 + threadIdx.x;
     int tx = blockIdx.x;
     int ty = threadIdx.x;
     if (tx < m)
          //    a[idx] = a[idx] + b[idx];
          a[idx] = a[idx] + b[ty * m + tx];

     
     // if (tx == 35712 && ty == 0){
     //      printf("%d: ", blockIdx.x); 
     //      for (int i = 0; i < 256; i++){
     //           printf("%f, ", __half2float(b[i * m + tx]));
     //      }
     //      printf("\n");
     // }     
}

// // Here M is rows, N is columns
// extern "C" __global__ void __launch_bounds__(256)
//     inplace_addV2(__nv_bfloat16 *a, const __nv_bfloat16 *b, int m, int n)
// {
//      // Work on every 2 rows and every 2 columns
//      int tx = blockIdx.x * 2;
//      int ty = threadIdx.x * 2;

//      const __nv_bfloat162* B_vec = reinterpret_cast<const __nv_bfloat162*>(&b[b_base]);

//      if (tx < m)
//           //    a[idx] = a[idx] + b[idx];
//           a[idx] = a[idx] + b[ty * m + tx];
// }


// // Here M is rows, N is columns
// extern "C" __global__ void __launch_bounds__(256)
//     inplace_addTC4(__nv_bfloat16 *a, const __nv_bfloat16 *b, int n, int k)
// {
//      int tx = blockIdx.x * 8;
//      int ty1 = threadIdx.x % 128; // Col
//      int ty2 = threadIdx.x / 128; // Row
//      for (int i = 0; i < 8; i+=2){
//           int idx = (tx + i + ty2) * k + ty1;
//           if ((tx + i) < n){
//                a[idx] = a[idx] + b[ty1 * n + (tx + i + ty2)];
//           }
//      }

// }

extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel64_bf16(__nv_bfloat16 *__restrict__ C,
                                   int *__restrict__ J_indptr_data,
                                   __nv_bfloat16 *__restrict__ A, __nv_bfloat16 *__restrict__ B,
                                   int *__restrict__ J_indices_data, int nrows,
                                   int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                   (((int)blockIdx.y) * 64)) +
                  ((int)threadIdx.x))] =
                   (C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                        (((int)blockIdx.y) * 64)) +
                       ((int)threadIdx.x))] +
                    (A[(j +
                        J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])] *
                     B[(((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                             ((int)threadIdx.y))])] *
                          dcols) +
                         (((int)blockIdx.y) * 64)) +
                        ((int)threadIdx.x))]));
               C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                    (((int)blockIdx.y) * 64)) +
                   ((int)threadIdx.x)) +
                  32)] =
                   (C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                         (((int)blockIdx.y) * 64)) +
                        ((int)threadIdx.x)) +
                       32)] +
                    (A[(j +
                        J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])] *
                     B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                              ((int)threadIdx.y))])] *
                           dcols) +
                          (((int)blockIdx.y) * 64)) +
                         ((int)threadIdx.x)) +
                        32)]));
          }
     }
}
extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel32_bf16(__nv_bfloat16 *__restrict__ C,
                                   int *__restrict__ J_indptr_data,
                                   __nv_bfloat16 *__restrict__ A, __nv_bfloat16 *__restrict__ B,
                                   int *__restrict__ J_indices_data, int nrows,
                                   int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          __nv_bfloat16 acc = 0.0f;

          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {

               acc += (A[(j +
                          J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])] *
                       B[(((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                               ((int)threadIdx.y))])] *
                            dcols) +
                           (((int)blockIdx.y) * 32)) +
                          ((int)threadIdx.x))]);
          }
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 32)) +
             ((int)threadIdx.x))] =
              (C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                   (((int)blockIdx.y) * 32)) +
                  ((int)threadIdx.x))] +
               acc);
     }
}

extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel32_loc(float *__restrict__ C,
                                  int *__restrict__ J_indptr_data,
                                  float *__restrict__ A, float *__restrict__ B,
                                  int *__restrict__ J_indices_data, int nrows,
                                  int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          float acc = 0.0f;

          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               float a_val = A[(j +
                                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])];
               float b_val = B[(((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                     ((int)threadIdx.y))])] *
                                  dcols) +
                                 (((int)blockIdx.y) * 32)) +
                                ((int)threadIdx.x))];
               acc += (a_val * b_val);
          }
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 32)) +
             ((int)threadIdx.x))] = acc;
     }
}

extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel64_loc(float *__restrict__ C,
                                  int *__restrict__ J_indptr_data,
                                  float *__restrict__ A, float *__restrict__ B,
                                  int *__restrict__ J_indices_data, int nrows,
                                  int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          float acc0 = 0.0f;
          float acc1 = 0.0f;
          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               float a_val = A[(j +
                                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])];
               float b_val0 = B[(((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                      ((int)threadIdx.y))])] *
                                   dcols) +
                                  (((int)blockIdx.y) * 64)) +
                                 ((int)threadIdx.x))];
               float b_val1 = B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                       ((int)threadIdx.y))])] *
                                    dcols) +
                                   (((int)blockIdx.y) * 64)) +
                                  ((int)threadIdx.x)) +
                                 32)];
               acc0 += (a_val * b_val0);
               acc1 += (a_val * b_val1);
          }
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 64)) +
             ((int)threadIdx.x))] = acc0;
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 64)) +
              ((int)threadIdx.x)) +
             32)] = acc1;
     }
}

extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel256_loc(float *__restrict__ C,
                                   int *__restrict__ J_indptr_data,
                                   float *__restrict__ A, float *__restrict__ B,
                                   int *__restrict__ J_indices_data, int nrows,
                                   int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          float acc32 = 0.0f;
          float acc64 = 0.0f;
          float acc96 = 0.0f;
          float acc128 = 0.0f;
          float acc160 = 0.0f;
          float acc192 = 0.0f;
          float acc224 = 0.0f;
          float acc256 = 0.0f;
          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               float a_val = A[(j +
                                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])];
               float b_val32 = B[(((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                       ((int)threadIdx.y))])] *
                                    dcols) +
                                   (((int)blockIdx.y) * 256)) +
                                  ((int)threadIdx.x))];
               float b_val64 = B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                        ((int)threadIdx.y))])] *
                                     dcols) +
                                    (((int)blockIdx.y) * 256)) +
                                   ((int)threadIdx.x)) +
                                  32)];
               float b_val96 = B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                        ((int)threadIdx.y))])] *
                                     dcols) +
                                    (((int)blockIdx.y) * 256)) +
                                   ((int)threadIdx.x)) +
                                  64)];
               float b_val128 = B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                         ((int)threadIdx.y))])] *
                                      dcols) +
                                     (((int)blockIdx.y) * 256)) +
                                    ((int)threadIdx.x)) +
                                   96)];
               float b_val160 = B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                         ((int)threadIdx.y))])] *
                                      dcols) +
                                     (((int)blockIdx.y) * 256)) +
                                    ((int)threadIdx.x)) +
                                   128)];
               float b_val192 = B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                         ((int)threadIdx.y))])] *
                                      dcols) +
                                     (((int)blockIdx.y) * 256)) +
                                    ((int)threadIdx.x)) +
                                   160)];
               float b_val224 = B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                         ((int)threadIdx.y))])] *
                                      dcols) +
                                     (((int)blockIdx.y) * 256)) +
                                    ((int)threadIdx.x)) +
                                   192)];
               float b_val256 = B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                         ((int)threadIdx.y))])] *
                                      dcols) +
                                     (((int)blockIdx.y) * 256)) +
                                    ((int)threadIdx.x)) +
                                   224)];
               acc32 += (a_val * b_val32);
               acc64 += (a_val * b_val64);
               acc96 += (a_val * b_val96);
               acc128 += (a_val * b_val128);
               acc160 += (a_val * b_val160);
               acc192 += (a_val * b_val192);
               acc224 += (a_val * b_val224);
               acc256 += (a_val * b_val256);
          }
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 256)) +
             ((int)threadIdx.x))] = acc32;
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             32)] = acc64;
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             64)] = acc96;
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             96)] = acc128;
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             128)] = acc160;
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             160)] = acc192;
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             192)] = acc224;
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             224)] = acc256;
     }
}

extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel32_bf16_loc(__nv_bfloat16 *__restrict__ C,
                                       int *__restrict__ J_indptr_data,
                                       __nv_bfloat16 *__restrict__ A, __nv_bfloat16 *__restrict__ B,
                                       int *__restrict__ J_indices_data, int nrows,
                                       int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          float acc = 0.0f;

          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               float a_val = __bfloat162float(A[(j +
                                                 J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);
               float b_val = __bfloat162float(B[(((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                      ((int)threadIdx.y))])] *
                                                   dcols) +
                                                  (((int)blockIdx.y) * 32)) +
                                                 ((int)threadIdx.x))]);
               acc += (a_val * b_val);
          }
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 32)) +
             ((int)threadIdx.x))] = __float2bfloat16(acc);
     }
}

extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel64_bf16_loc(__nv_bfloat16 *__restrict__ C,
                                       int *__restrict__ J_indptr_data,
                                       __nv_bfloat16 *__restrict__ A, __nv_bfloat16 *__restrict__ B,
                                       int *__restrict__ J_indices_data, int nrows,
                                       int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          float acc0 = 0.0f;
          float acc1 = 0.0f;
          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               float a_val = __bfloat162float(A[(j +
                                                 J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);
               float b_val0 = __bfloat162float(B[(((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                       ((int)threadIdx.y))])] *
                                                    dcols) +
                                                   (((int)blockIdx.y) * 64)) +
                                                  ((int)threadIdx.x))]);
               float b_val1 = __bfloat162float(B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                        ((int)threadIdx.y))])] *
                                                     dcols) +
                                                    (((int)blockIdx.y) * 64)) +
                                                   ((int)threadIdx.x)) +
                                                  32)]);
               acc0 += (a_val * b_val0);
               acc1 += (a_val * b_val1);
          }
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 64)) +
             ((int)threadIdx.x))] = __float2bfloat16(acc0);
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 64)) +
              ((int)threadIdx.x)) +
             32)] = __float2bfloat16(acc1);
     }
}

extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel64_bf16_vld(__nv_bfloat16 *__restrict__ C,
                                       int *__restrict__ J_indptr_data,
                                       __nv_bfloat16 *__restrict__ A, __nv_bfloat16 *__restrict__ B,
                                       int *__restrict__ J_indices_data, int nrows,
                                       int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          float acc0 = 0.0f;
          float acc1 = 0.0f;
          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               float a_val = __bfloat162float(A[(j +
                                                 J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);

               const __nv_bfloat162 *b_row_h2 = reinterpret_cast<const __nv_bfloat162 *>(
                   B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                             ((int)threadIdx.y))])] *
                          dcols) +
                         (((int)blockIdx.y) * 64)) +
                        ((int)threadIdx.x) * 2));
               float2 fv = __bfloat1622float2(b_row_h2[0]);

               acc0 += (a_val * fv.x);
               acc1 += (a_val * fv.y);
          }
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 64)) +
             ((int)threadIdx.x) * 2)] = __float2bfloat16(acc0);
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 64)) +
              ((int)threadIdx.x) * 2 + 1))] = __float2bfloat16(acc1);
     }
}

extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel64_bf16_loc_in(__nv_bfloat16 *__restrict__ C,
                                          int *__restrict__ J_indptr_data,
                                          __nv_bfloat16 *__restrict__ A, __nv_bfloat16 *__restrict__ B,
                                          int *__restrict__ J_indices_data, int nrows,
                                          int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          float acc0 = 0.0f;
          float acc1 = 0.0f;
          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               __nv_bfloat16 a_val = (A[(j +
                                         J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);
               __nv_bfloat16 b_val0 = (B[(((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                               ((int)threadIdx.y))])] *
                                            dcols) +
                                           (((int)blockIdx.y) * 64)) +
                                          ((int)threadIdx.x))]);
               __nv_bfloat16 b_val1 = (B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                ((int)threadIdx.y))])] *
                                             dcols) +
                                            (((int)blockIdx.y) * 64)) +
                                           ((int)threadIdx.x)) +
                                          32)]);
               acc0 += __bfloat162float(a_val * b_val0);
               acc1 += __bfloat162float(a_val * b_val1);
          }
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 64)) +
             ((int)threadIdx.x))] = __float2bfloat16(acc0);
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 64)) +
              ((int)threadIdx.x)) +
             32)] = __float2bfloat16(acc1);
     }
}

extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel256_bf16_loc(__nv_bfloat16 *__restrict__ C,
                                        int *__restrict__ J_indptr_data,
                                        __nv_bfloat16 *__restrict__ A, __nv_bfloat16 *__restrict__ B,
                                        int *__restrict__ J_indices_data, int nrows,
                                        int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          float acc32 = 0.0f;
          float acc64 = 0.0f;
          float acc96 = 0.0f;
          float acc128 = 0.0f;
          float acc160 = 0.0f;
          float acc192 = 0.0f;
          float acc224 = 0.0f;
          float acc256 = 0.0f;
          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               float a_val = __bfloat162float(A[(j +
                                                 J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);
               float b_val32 = __bfloat162float(B[(((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                        ((int)threadIdx.y))])] *
                                                     dcols) +
                                                    (((int)blockIdx.y) * 256)) +
                                                   ((int)threadIdx.x))]);
               float b_val64 = __bfloat162float(B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                         ((int)threadIdx.y))])] *
                                                      dcols) +
                                                     (((int)blockIdx.y) * 256)) +
                                                    ((int)threadIdx.x)) +
                                                   32)]);
               float b_val96 = __bfloat162float(B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                         ((int)threadIdx.y))])] *
                                                      dcols) +
                                                     (((int)blockIdx.y) * 256)) +
                                                    ((int)threadIdx.x)) +
                                                   64)]);
               float b_val128 = __bfloat162float(B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                          ((int)threadIdx.y))])] *
                                                       dcols) +
                                                      (((int)blockIdx.y) * 256)) +
                                                     ((int)threadIdx.x)) +
                                                    96)]);
               float b_val160 = __bfloat162float(B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                          ((int)threadIdx.y))])] *
                                                       dcols) +
                                                      (((int)blockIdx.y) * 256)) +
                                                     ((int)threadIdx.x)) +
                                                    128)]);
               float b_val192 = __bfloat162float(B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                          ((int)threadIdx.y))])] *
                                                       dcols) +
                                                      (((int)blockIdx.y) * 256)) +
                                                     ((int)threadIdx.x)) +
                                                    160)]);
               float b_val224 = __bfloat162float(B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                          ((int)threadIdx.y))])] *
                                                       dcols) +
                                                      (((int)blockIdx.y) * 256)) +
                                                     ((int)threadIdx.x)) +
                                                    192)]);
               float b_val256 = __bfloat162float(B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                          ((int)threadIdx.y))])] *
                                                       dcols) +
                                                      (((int)blockIdx.y) * 256)) +
                                                     ((int)threadIdx.x)) +
                                                    224)]);
               acc32 += (a_val * b_val32);
               acc64 += (a_val * b_val64);
               acc96 += (a_val * b_val96);
               acc128 += (a_val * b_val128);
               acc160 += (a_val * b_val160);
               acc192 += (a_val * b_val192);
               acc224 += (a_val * b_val224);
               acc256 += (a_val * b_val256);
          }
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 256)) +
             ((int)threadIdx.x))] = __float2bfloat16(acc32);
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             32)] = __float2bfloat16(acc64);
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             64)] = __float2bfloat16(acc96);
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             96)] = __float2bfloat16(acc128);
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             128)] = __float2bfloat16(acc160);
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             160)] = __float2bfloat16(acc192);
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             192)] = __float2bfloat16(acc224);
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             224)] = __float2bfloat16(acc256);
     }
}

// FP16
extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel32_fp16_loc(__half *__restrict__ C,
                                       int *__restrict__ J_indptr_data,
                                       __half *__restrict__ A, __half *__restrict__ B,
                                       int *__restrict__ J_indices_data, int nrows,
                                       int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          float acc = 0.0f;

          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               float a_val = __half2float(A[(j +
                                             J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);
               float b_val = __half2float(B[(((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                  ((int)threadIdx.y))])] *
                                               dcols) +
                                              (((int)blockIdx.y) * 32)) +
                                             ((int)threadIdx.x))]);
               acc += (a_val * b_val);
          }
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 32)) +
             ((int)threadIdx.x))] = __float2half(acc);
     }
}

extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel64_fp16_loc(__half *__restrict__ C,
                                       int *__restrict__ J_indptr_data,
                                       __half *__restrict__ A, __half *__restrict__ B,
                                       int *__restrict__ J_indices_data, int nrows,
                                       int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          float acc0 = 0.0f;
          float acc1 = 0.0f;
          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               float a_val = __half2float(A[(j +
                                             J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);
               float b_val0 = __half2float(B[(((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                   ((int)threadIdx.y))])] *
                                                dcols) +
                                               (((int)blockIdx.y) * 64)) +
                                              ((int)threadIdx.x))]);
               float b_val1 = __half2float(B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                    ((int)threadIdx.y))])] *
                                                 dcols) +
                                                (((int)blockIdx.y) * 64)) +
                                               ((int)threadIdx.x)) +
                                              32)]);
               acc0 += (a_val * b_val0);
               acc1 += (a_val * b_val1);
          }
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 64)) +
             ((int)threadIdx.x))] = __float2half(acc0);
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 64)) +
              ((int)threadIdx.x)) +
             32)] = __float2half(acc1);
     }
}

extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel64_fp16_pur(__half *__restrict__ C,
                                       int *__restrict__ J_indptr_data,
                                       __half *__restrict__ A, __half *__restrict__ B,
                                       int *__restrict__ J_indices_data, int nrows,
                                       int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          __half acc0 = 0.0f;
          __half acc1 = 0.0f;
          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               __half a_val = A[(j +
                                 J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])];
               __half b_val0 = B[(((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                       ((int)threadIdx.y))])] *
                                    dcols) +
                                   (((int)blockIdx.y) * 64)) +
                                  ((int)threadIdx.x))];
               __half b_val1 = B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                        ((int)threadIdx.y))])] *
                                     dcols) +
                                    (((int)blockIdx.y) * 64)) +
                                   ((int)threadIdx.x)) +
                                  32)];
               acc0 += (a_val * b_val0);
               acc1 += (a_val * b_val1);
          }
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 64)) +
             ((int)threadIdx.x))] = acc0;
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 64)) +
              ((int)threadIdx.x)) +
             32)] = acc1;
     }
}

// extern "C" __global__ void __launch_bounds__(256)
//     default_function_kernel64_fp16_vld(__half *__restrict__ C,
//                               int *__restrict__ J_indptr_data,
//                               __half *__restrict__ A, __half *__restrict__ B,
//                               int *__restrict__ J_indices_data, int nrows,
//                               int dcols) {
//   if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows) {
//     float acc0 = 0.0f;
//     float acc1 = 0.0f;
//     for (int j = 0;
//          j <
//          (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
//           J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
//          ++j) {
//           float a_val = __half2float(A[(j +
//                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);

//           const __half2* b_row_h2 = reinterpret_cast<const __half2*>(
//                B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 64)) +
//                ((int)threadIdx.x) * 2));
//           float2 fv = __half22float2(b_row_h2[0]);

//           acc0 += (a_val * fv.x);
//           acc1 += (a_val * fv.y);
//     }
//     C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//           (((int)blockIdx.y) * 64)) +
//          ((int)threadIdx.x) * 2)] = __float2half(acc0);
//     C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//            (((int)blockIdx.y) * 64)) +
//           ((int)threadIdx.x) * 2 + 1))] = __float2half(acc1);
//   }
// }

// extern "C" __global__ void __launch_bounds__(256)
//     default_function_kernel256_fp16_vld_dcsr(__half *__restrict__ C,
//                                         int *__restrict__ J_indptr_data,
//                                         __half *__restrict__ A,
//                                          __half *__restrict__ B,
//                                         int *__restrict__ J_indices_data, 
//                                         int *__restrict__ I_indices_data,
//                                         int nrows,
//                                         int dcols)
// {
//      if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
//      {
//           __half acc = 0.0f;
//           __half2 acc0s = __halves2half2(acc, acc);
//           __half2 acc1s = __halves2half2(acc, acc);
//           __half2 acc2s = __halves2half2(acc, acc);
//           __half2 acc3s = __halves2half2(acc, acc);
//           int row = I_indices_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))];
//           for (int j = 0;
//                j <
//                (J_indptr_data[(row + 1)] -
//                 J_indptr_data[(row)]);
//                ++j)
//           {
//                __half a_val = (A[(j +
//                                   J_indptr_data[row])]);
//                __half2 a_vals = __halves2half2(a_val, a_val);

//                const __half2 *b0 = reinterpret_cast<const __half2 *>(
//                    B + (((J_indices_data[(j + J_indptr_data[row])] *
//                           dcols) +
//                          (((int)blockIdx.y) * 256)) +
//                         ((int)threadIdx.x) * 2));
//                const __half2 *b1 = reinterpret_cast<const __half2 *>(
//                    B + (((J_indices_data[(j + J_indptr_data[row])] *
//                           dcols) +
//                          (((int)blockIdx.y) * 256)) +
//                         ((int)threadIdx.x) * 2 + 64));
//                const __half2 *b2 = reinterpret_cast<const __half2 *>(
//                    B + (((J_indices_data[(j + J_indptr_data[row])] *
//                           dcols) +
//                          (((int)blockIdx.y) * 256)) +
//                         ((int)threadIdx.x) * 2 + 128));
//                const __half2 *b3 = reinterpret_cast<const __half2 *>(
//                    B + (((J_indices_data[(j + J_indptr_data[row])] *
//                           dcols) +
//                          (((int)blockIdx.y) * 256)) +
//                         ((int)threadIdx.x) * 2 + 192));
//                acc0s = __hfma2(a_vals, b0[0], acc0s);
//                acc1s = __hfma2(a_vals, b1[0], acc1s);
//                acc2s = __hfma2(a_vals, b2[0], acc2s);
//                acc3s = __hfma2(a_vals, b3[0], acc3s);
//           }
//           C[((row * dcols +
//               (((int)blockIdx.y) * 256)) +
//              ((int)threadIdx.x) * 2)] += acc0s.x;
//           C[(((row * dcols +
//                (((int)blockIdx.y) * 256)) +
//               ((int)threadIdx.x) * 2 + 1))] += acc0s.y;
//           C[((row * dcols +
//               (((int)blockIdx.y) * 256)) +
//              ((int)threadIdx.x) * 2 + 64)] += acc1s.x;
//           C[(((row * dcols +
//                (((int)blockIdx.y) * 256)) +
//               ((int)threadIdx.x) * 2 + 65))] += acc1s.y;
//           C[((row * dcols +
//               (((int)blockIdx.y) * 256)) +
//              ((int)threadIdx.x) * 2 + 128)] += acc2s.x;
//           C[(((row * dcols +
//                (((int)blockIdx.y) * 256)) +
//               ((int)threadIdx.x) * 2 + 129))] += acc2s.y;
//           C[((row * dcols +
//               (((int)blockIdx.y) * 256)) +
//              ((int)threadIdx.x) * 2 + 192)] += acc3s.x;
//           C[(((row * dcols +
//                (((int)blockIdx.y) * 256)) +
//               ((int)threadIdx.x) * 2 + 193))] += acc3s.y;
//      }
// }

extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel256_fp16_vld_dcsr(__half *__restrict__ C,
                                             int *__restrict__ J_indptr_data,
                                             __half *__restrict__ A,
                                             __half *__restrict__ B,
                                             int *__restrict__ J_indices_data,
                                             int *__restrict__ I_indices_data,
                                             int nrows,
                                             int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          float acc0 = 0.0f;
          float acc1 = 0.0f;
          float acc2 = 0.0f;
          float acc3 = 0.0f;
          float acc4 = 0.0f;
          float acc5 = 0.0f;
          float acc6 = 0.0f;
          float acc7 = 0.0f;

          int row = I_indices_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))];
          for (int j = 0;
               j <
               (J_indptr_data[(row + 1)] -
                J_indptr_data[(row)]);
               ++j)
          {
               __half a_val = (A[(j +
                                  J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);
               __half2 a_vals = __halves2half2(a_val, a_val);

               const __half2 *b0 = reinterpret_cast<const __half2 *>(
                   B + (((J_indices_data[(j + J_indptr_data[row])] * dcols) + (((int)blockIdx.y) * 256)) +
                        ((int)threadIdx.x) * 2));
               const __half2 *b1 = reinterpret_cast<const __half2 *>(
                   B + (((J_indices_data[(j + J_indptr_data[row])] * dcols) + (((int)blockIdx.y) * 256)) +
                        ((int)threadIdx.x) * 2 + 64));
               const __half2 *b2 = reinterpret_cast<const __half2 *>(
                   B + (((J_indices_data[(j + J_indptr_data[row])] * dcols) + (((int)blockIdx.y) * 256)) +
                        ((int)threadIdx.x) * 2 + 128));
               const __half2 *b3 = reinterpret_cast<const __half2 *>(
                   B + (((J_indices_data[(j + J_indptr_data[row])] * dcols) + (((int)blockIdx.y) * 256)) +
                        ((int)threadIdx.x) * 2 + 192));
               float2 acc0s = __half22float2(__hmul2(a_vals, b0[0]));
               float2 acc1s = __half22float2(__hmul2(a_vals, b1[0]));
               float2 acc2s = __half22float2(__hmul2(a_vals, b2[0]));
               float2 acc3s = __half22float2(__hmul2(a_vals, b3[0]));
               acc0 += acc0s.x;
               acc1 += acc0s.y;
               acc2 += acc1s.x;
               acc3 += acc1s.y;
               acc4 += acc2s.x;
               acc5 += acc2s.y;
               acc6 += acc3s.x;
               acc7 += acc3s.y;
          }
          C[((row * dcols + (((int)blockIdx.y) * 256)) +
             ((int)threadIdx.x) * 2)] += __float2half(acc0);
          C[(((row * dcols + (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x) * 2 + 1))] += __float2half(acc1);
          C[((row * dcols + (((int)blockIdx.y) * 256)) +
             ((int)threadIdx.x) * 2 + 64)] += __float2half(acc2);
          C[(((row * dcols + (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x) * 2 + 65))] += __float2half(acc3);
          C[((row * dcols + (((int)blockIdx.y) * 256)) +
             ((int)threadIdx.x) * 2 + 128)] += __float2half(acc4);
          C[(((row * dcols + (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x) * 2 + 129))] += __float2half(acc5);
          C[((row * dcols + (((int)blockIdx.y) * 256)) +
             ((int)threadIdx.x) * 2 + 192)] += __float2half(acc6);
          C[(((row * dcols + (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x) * 2 + 193))] += __float2half(acc7);
     }
}

// // VLD: Performance FP16
extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel256_fp16_vld(__half *__restrict__ C,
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

// // VLD: Low Error FP16
// extern "C" __global__ void __launch_bounds__(256)
//     default_function_kernel256_fp16_vld(__half *__restrict__ C,
//                               int *__restrict__ J_indptr_data,
//                               __half *__restrict__ A, __half *__restrict__ B,
//                               int *__restrict__ J_indices_data, int nrows,
//                               int dcols) {
//   if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows) {
//     float acc0 = 0.0f;
//     float acc1 = 0.0f;
//     float acc2 = 0.0f;
//     float acc3 = 0.0f;
//     float acc4 = 0.0f;
//     float acc5 = 0.0f;
//     float acc6 = 0.0f;
//     float acc7 = 0.0f;
//     for (int j = 0;
//          j <
//          (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
//           J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
//          ++j) {
//           __half a_val = (A[(j +
//                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);
//           __half2 a_vals = __half2half2(a_val);

//           const __half2* b0 = reinterpret_cast<const __half2*>(
//                B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
//                ((int)threadIdx.x) * 2));
//           const __half2* b1 = reinterpret_cast<const __half2*>(
//                B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
//                ((int)threadIdx.x) * 2 + 64));
//           const __half2* b2 = reinterpret_cast<const __half2*>(
//                B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
//                ((int)threadIdx.x) * 2 + 128));
//           const __half2* b3 = reinterpret_cast<const __half2*>(
//                B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
//                ((int)threadIdx.x) * 2 + 192));
//           float2 acc0s = __half22float2(__hmul2(a_vals, b0[0]));
//           float2 acc1s = __half22float2(__hmul2(a_vals, b1[0]));
//           float2 acc2s = __half22float2(__hmul2(a_vals, b2[0]));
//           float2 acc3s = __half22float2(__hmul2(a_vals, b3[0]));
//           acc0 += acc0s.x;
//           acc1 += acc0s.y;
//           acc2 += acc1s.x;
//           acc3 += acc1s.y;
//           acc4 += acc2s.x;
//           acc5 += acc2s.y;
//           acc6 += acc3s.x;
//           acc7 += acc3s.y;
//     }
//     C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//           (((int)blockIdx.y) * 256)) +
//          ((int)threadIdx.x) * 2)] += __float2half(acc0);
//     C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//            (((int)blockIdx.y) * 256)) +
//           ((int)threadIdx.x) * 2 + 1))] += __float2half(acc1);
//     C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//           (((int)blockIdx.y) * 256)) +
//          ((int)threadIdx.x) * 2 + 64)] += __float2half(acc2);
//     C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//            (((int)blockIdx.y) * 256)) +
//           ((int)threadIdx.x) * 2 + 65))] += __float2half(acc3);
//     C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//           (((int)blockIdx.y) * 256)) +
//          ((int)threadIdx.x) * 2 + 128)] += __float2half(acc4);
//     C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//            (((int)blockIdx.y) * 256)) +
//           ((int)threadIdx.x) * 2 + 129))] += __float2half(acc5);
//     C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//           (((int)blockIdx.y) * 256)) +
//          ((int)threadIdx.x) * 2 + 192)] += __float2half(acc6);
//     C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//            (((int)blockIdx.y) * 256)) +
//           ((int)threadIdx.x) * 2 + 193))] += __float2half(acc7);
//   }
// }

// extern "C" __global__ void __launch_bounds__(256)
//     default_function_kernel256_fp16_vld(__half *__restrict__ C,
//                                         int *__restrict__ J_indptr_data,
//                                         __half *__restrict__ A, __half *__restrict__ B,
//                                         int *__restrict__ J_indices_data, int nrows,
//                                         int dcols)
// {
//      if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
//      {
//           float acc0 = 0.0f;
//           float acc1 = 0.0f;
//           float acc2 = 0.0f;
//           float acc3 = 0.0f;
//           float acc4 = 0.0f;
//           float acc5 = 0.0f;
//           float acc6 = 0.0f;
//           float acc7 = 0.0f;

//           __half acc = 0.0f;
//           __half2 acc0s = __halves2half2(acc, acc);
//           __half2 acc1s = __halves2half2(acc, acc);
//           __half2 acc2s = __halves2half2(acc, acc);
//           __half2 acc3s = __halves2half2(acc, acc);

//           int jlim = J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
//                      J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))];

//           for (int k = 0; k < jlim; k += 1024)
//           {
//                int minLim = min(jlim, k+1024);
//                for (int j = k; j < minLim; ++j)
//                {
//                     __half a_val = (A[(j +
//                                        J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);
//                     __half2 a_vals = __halves2half2(a_val, a_val);

//                     const __half2 *b0 = reinterpret_cast<const __half2 *>(
//                         B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                                                                   ((int)threadIdx.y))])] *
//                                dcols) +
//                               (((int)blockIdx.y) * 256)) +
//                              ((int)threadIdx.x) * 2));
//                     const __half2 *b1 = reinterpret_cast<const __half2 *>(
//                         B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                                                                   ((int)threadIdx.y))])] *
//                                dcols) +
//                               (((int)blockIdx.y) * 256)) +
//                              ((int)threadIdx.x) * 2 + 64));
//                     const __half2 *b2 = reinterpret_cast<const __half2 *>(
//                         B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                                                                   ((int)threadIdx.y))])] *
//                                dcols) +
//                               (((int)blockIdx.y) * 256)) +
//                              ((int)threadIdx.x) * 2 + 128));
//                     const __half2 *b3 = reinterpret_cast<const __half2 *>(
//                         B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                                                                   ((int)threadIdx.y))])] *
//                                dcols) +
//                               (((int)blockIdx.y) * 256)) +
//                              ((int)threadIdx.x) * 2 + 192));

//                     acc0s = __hfma2(a_vals, b0[0], acc0s);
//                     acc1s = __hfma2(a_vals, b1[0], acc1s);
//                     acc2s = __hfma2(a_vals, b2[0], acc2s);
//                     acc3s = __hfma2(a_vals, b3[0], acc3s);
//                }

//                float2 acc0f = __half22float2(acc0s);
//                float2 acc1f = __half22float2(acc1s);
//                float2 acc2f = __half22float2(acc2s);
//                float2 acc3f = __half22float2(acc3s);
//                acc0 += acc0f.x;
//                acc1 += acc0f.y;
//                acc2 += acc1f.x;
//                acc3 += acc1f.y;
//                acc4 += acc2f.x;
//                acc5 += acc2f.y;
//                acc6 += acc3f.x;
//                acc7 += acc3f.y;

//                acc0s = __halves2half2(acc, acc);
//                acc1s = __halves2half2(acc, acc);
//                acc2s = __halves2half2(acc, acc);
//                acc3s = __halves2half2(acc, acc);
//           }

//           C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//               (((int)blockIdx.y) * 256)) +
//              ((int)threadIdx.x) * 2)] = __float2half(acc0);
//           C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//                (((int)blockIdx.y) * 256)) +
//               ((int)threadIdx.x) * 2 + 1))] = __float2half(acc1);
//           C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//               (((int)blockIdx.y) * 256)) +
//              ((int)threadIdx.x) * 2 + 64)] = __float2half(acc2);
//           C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//                (((int)blockIdx.y) * 256)) +
//               ((int)threadIdx.x) * 2 + 65))] = __float2half(acc3);
//           C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//               (((int)blockIdx.y) * 256)) +
//              ((int)threadIdx.x) * 2 + 128)] = __float2half(acc4);
//           C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//                (((int)blockIdx.y) * 256)) +
//               ((int)threadIdx.x) * 2 + 129))] = __float2half(acc5);
//           C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//               (((int)blockIdx.y) * 256)) +
//              ((int)threadIdx.x) * 2 + 192)] = __float2half(acc6);
//           C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//                (((int)blockIdx.y) * 256)) +
//               ((int)threadIdx.x) * 2 + 193))] = __float2half(acc7);
//      }
// }


// /// TODO: Work on the bf16 versions of vld
// extern "C" __global__ void __launch_bounds__(256)
//     default_function_kernel256_bf16_vld(__nv_bfloat16 *__restrict__ C,
//                                         int *__restrict__ J_indptr_data,
//                                         __nv_bfloat16 *__restrict__ A,
//                                         __nv_bfloat16 *__restrict__ B,
//                                         int *__restrict__ J_indices_data, int nrows,
//                                         int dcols)
// {
//      if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
//      {
//           __nv_bfloat16 acc = 0.0f;
//           __nv_bfloat162 acc0s = __bfloat162bfloat162(acc);
//           __nv_bfloat162 acc1s = __bfloat162bfloat162(acc);
//           __nv_bfloat162 acc2s = __bfloat162bfloat162(acc);
//           __nv_bfloat162 acc3s = __bfloat162bfloat162(acc);
//           for (int j = 0;
//                j <
//                (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
//                 J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
//                ++j)
//           {
//                __nv_bfloat16 a_val = (A[(j +
//                                   J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);
//                __nv_bfloat162 a_vals = __bfloat162bfloat162(a_val);

//                const __nv_bfloat162 *b0 = reinterpret_cast<const __nv_bfloat162 *>(
//                    B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                                                              ((int)threadIdx.y))])] *
//                           dcols) +
//                          (((int)blockIdx.y) * 256)) +
//                         ((int)threadIdx.x) * 2));
//                const __nv_bfloat162 *b1 = reinterpret_cast<const __nv_bfloat162 *>(
//                    B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                                                              ((int)threadIdx.y))])] *
//                           dcols) +
//                          (((int)blockIdx.y) * 256)) +
//                         ((int)threadIdx.x) * 2 + 64));
//                const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(
//                    B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                                                              ((int)threadIdx.y))])] *
//                           dcols) +
//                          (((int)blockIdx.y) * 256)) +
//                         ((int)threadIdx.x) * 2 + 128));
//                const __nv_bfloat162 *b3 = reinterpret_cast<const __nv_bfloat162 *>(
//                    B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                                                              ((int)threadIdx.y))])] *
//                           dcols) +
//                          (((int)blockIdx.y) * 256)) +
//                         ((int)threadIdx.x) * 2 + 192));
//                acc0s = __hfma2(a_vals, b0[0], acc0s);
//                acc1s = __hfma2(a_vals, b1[0], acc1s);
//                acc2s = __hfma2(a_vals, b2[0], acc2s);
//                acc3s = __hfma2(a_vals, b3[0], acc3s);
//           }
//           C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//               (((int)blockIdx.y) * 256)) +
//              ((int)threadIdx.x) * 2)] += acc0s.x;
//           C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//                (((int)blockIdx.y) * 256)) +
//               ((int)threadIdx.x) * 2 + 1))] += acc0s.y;
//           C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//               (((int)blockIdx.y) * 256)) +
//              ((int)threadIdx.x) * 2 + 64)] += acc1s.x;
//           C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//                (((int)blockIdx.y) * 256)) +
//               ((int)threadIdx.x) * 2 + 65))] += acc1s.y;
//           C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//               (((int)blockIdx.y) * 256)) +
//              ((int)threadIdx.x) * 2 + 128)] += acc2s.x;
//           C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//                (((int)blockIdx.y) * 256)) +
//               ((int)threadIdx.x) * 2 + 129))] += acc2s.y;
//           C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//               (((int)blockIdx.y) * 256)) +
//              ((int)threadIdx.x) * 2 + 192)] += acc3s.x;
//           C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//                (((int)blockIdx.y) * 256)) +
//               ((int)threadIdx.x) * 2 + 193))] += acc3s.y;
//      }
// }

extern "C" __global__ void __launch_bounds__(1024)
    default_function_kernel256_bf16_vld_32(__nv_bfloat16 *__restrict__ C,
                              int *__restrict__ J_indptr_data,
                              __nv_bfloat16 *__restrict__ A, 
                              __nv_bfloat16 *__restrict__ B,
                              int *__restrict__ J_indices_data, int nrows,
                              int dcols) {
  if (((((int)blockIdx.x) * 32) + ((int)threadIdx.y)) < nrows) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float acc4 = 0.0f;
    float acc5 = 0.0f;
    float acc6 = 0.0f;
    float acc7 = 0.0f;
    for (int j = 0;
         j <
         (J_indptr_data[(((((int)blockIdx.x) * 32) + ((int)threadIdx.y)) + 1)] -
          J_indptr_data[((((int)blockIdx.x) * 32) + ((int)threadIdx.y))]);
         ++j) {
          __nv_bfloat16 a_val = (A[(j +
               J_indptr_data[((((int)blockIdx.x) * 32) + ((int)threadIdx.y))])]);
          __nv_bfloat162 a_vals = __bfloat162bfloat162(a_val);

          const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(
               B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 32) +
               ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
               ((int)threadIdx.x) * 2));
          const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(
               B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 32) +
               ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
               ((int)threadIdx.x) * 2 + 64));
          const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(
               B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 32) +
               ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
               ((int)threadIdx.x) * 2 + 128));
          const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(
               B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 32) +
               ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
               ((int)threadIdx.x) * 2 + 192));
          float2 acc0s = __bfloat1622float2(__hmul2(a_vals, b0[0]));
          float2 acc1s = __bfloat1622float2(__hmul2(a_vals, b1[0]));
          float2 acc2s = __bfloat1622float2(__hmul2(a_vals, b2[0]));
          float2 acc3s = __bfloat1622float2(__hmul2(a_vals, b3[0]));
          acc0 += acc0s.x;
          acc1 += acc0s.y;
          acc2 += acc1s.x;
          acc3 += acc1s.y;
          acc4 += acc2s.x;
          acc5 += acc2s.y;
          acc6 += acc3s.x;
          acc7 += acc3s.y;
    }
    C[((((((int)blockIdx.x) * 32) + ((int)threadIdx.y)) * dcols +
          (((int)blockIdx.y) * 256)) +
         ((int)threadIdx.x) * 2)] += __float2bfloat16(acc0);
    C[(((((((int)blockIdx.x) * 32) + ((int)threadIdx.y)) * dcols +
           (((int)blockIdx.y) * 256)) +
          ((int)threadIdx.x) * 2 + 1))] += __float2bfloat16(acc1);
    C[((((((int)blockIdx.x) * 32) + ((int)threadIdx.y)) * dcols +
          (((int)blockIdx.y) * 256)) +
         ((int)threadIdx.x) * 2 + 64)] += __float2bfloat16(acc2);
    C[(((((((int)blockIdx.x) * 32) + ((int)threadIdx.y)) * dcols +
           (((int)blockIdx.y) * 256)) +
          ((int)threadIdx.x) * 2 + 65))] += __float2bfloat16(acc3);
    C[((((((int)blockIdx.x) * 32) + ((int)threadIdx.y)) * dcols +
          (((int)blockIdx.y) * 256)) +
         ((int)threadIdx.x) * 2 + 128)] += __float2bfloat16(acc4);
    C[(((((((int)blockIdx.x) * 32) + ((int)threadIdx.y)) * dcols +
           (((int)blockIdx.y) * 256)) +
          ((int)threadIdx.x) * 2 + 129))] += __float2bfloat16(acc5);
    C[((((((int)blockIdx.x) * 32) + ((int)threadIdx.y)) * dcols +
          (((int)blockIdx.y) * 256)) +
         ((int)threadIdx.x) * 2 + 192)] += __float2bfloat16(acc6);
    C[(((((((int)blockIdx.x) * 32) + ((int)threadIdx.y)) * dcols +
           (((int)blockIdx.y) * 256)) +
          ((int)threadIdx.x) * 2 + 193))] += __float2bfloat16(acc7);
  }
}

extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel256_bf16_vld(__nv_bfloat16 *__restrict__ C,
                              int *__restrict__ J_indptr_data,
                              __nv_bfloat16 *__restrict__ A, 
                              __nv_bfloat16 *__restrict__ B,
                              int *__restrict__ J_indices_data, int nrows,
                              int dcols) {
  if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float acc4 = 0.0f;
    float acc5 = 0.0f;
    float acc6 = 0.0f;
    float acc7 = 0.0f;
    for (int j = 0;
         j <
         (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
          J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
         ++j) {
          __nv_bfloat16 a_val = (A[(j +
               J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);
          __nv_bfloat162 a_vals = __bfloat162bfloat162(a_val);

          const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(
               B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
               ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
               ((int)threadIdx.x) * 2));
          const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(
               B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
               ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
               ((int)threadIdx.x) * 2 + 64));
          const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(
               B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
               ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
               ((int)threadIdx.x) * 2 + 128));
          const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(
               B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
               ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
               ((int)threadIdx.x) * 2 + 192));
          float2 acc0s = __bfloat1622float2(__hmul2(a_vals, b0[0]));
          float2 acc1s = __bfloat1622float2(__hmul2(a_vals, b1[0]));
          float2 acc2s = __bfloat1622float2(__hmul2(a_vals, b2[0]));
          float2 acc3s = __bfloat1622float2(__hmul2(a_vals, b3[0]));
          acc0 += acc0s.x;
          acc1 += acc0s.y;
          acc2 += acc1s.x;
          acc3 += acc1s.y;
          acc4 += acc2s.x;
          acc5 += acc2s.y;
          acc6 += acc3s.x;
          acc7 += acc3s.y;
    }
    C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
          (((int)blockIdx.y) * 256)) +
         ((int)threadIdx.x) * 2)] = __float2bfloat16(acc0);
    C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
           (((int)blockIdx.y) * 256)) +
          ((int)threadIdx.x) * 2 + 1))] = __float2bfloat16(acc1);
    C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
          (((int)blockIdx.y) * 256)) +
         ((int)threadIdx.x) * 2 + 64)] = __float2bfloat16(acc2);
    C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
           (((int)blockIdx.y) * 256)) +
          ((int)threadIdx.x) * 2 + 65))] = __float2bfloat16(acc3);
    C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
          (((int)blockIdx.y) * 256)) +
         ((int)threadIdx.x) * 2 + 128)] = __float2bfloat16(acc4);
    C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
           (((int)blockIdx.y) * 256)) +
          ((int)threadIdx.x) * 2 + 129))] = __float2bfloat16(acc5);
    C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
          (((int)blockIdx.y) * 256)) +
         ((int)threadIdx.x) * 2 + 192)] = __float2bfloat16(acc6);
    C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
           (((int)blockIdx.y) * 256)) +
          ((int)threadIdx.x) * 2 + 193))] = __float2bfloat16(acc7);
  }
}

extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel256_bf16_vld_dyn(__nv_bfloat16 *__restrict__ C,
                                            int *__restrict__ J_indptr_data,
                                            __nv_bfloat16 *__restrict__ A, __nv_bfloat16 *__restrict__ B,
                                            int *__restrict__ J_indices_data, int nrows,
                                            int dcols, int colLim)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          int jlim = J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                     J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))];

          if (jlim < colLim)
          {
               __nv_bfloat16 acc = 0.0f;
               __nv_bfloat162 acc0s = __bfloat162bfloat162(acc);
               __nv_bfloat162 acc1s = __bfloat162bfloat162(acc);
               __nv_bfloat162 acc2s = __bfloat162bfloat162(acc);
               __nv_bfloat162 acc3s = __bfloat162bfloat162(acc);
               for (int j = 0; j < jlim; ++j)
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
          else
          {
               float acc0 = 0.0f;
               float acc1 = 0.0f;
               float acc2 = 0.0f;
               float acc3 = 0.0f;
               float acc4 = 0.0f;
               float acc5 = 0.0f;
               float acc6 = 0.0f;
               float acc7 = 0.0f;

               for (int j = 0; j < jlim; ++j)
               {
                    __nv_bfloat16 a_val = (A[(j +
                         J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);
                    __nv_bfloat162 a_vals = __bfloat162bfloat162(a_val);

                    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(
                         B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                         ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
                         ((int)threadIdx.x) * 2));
                    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(
                         B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                         ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
                         ((int)threadIdx.x) * 2 + 64));
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(
                         B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                         ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
                         ((int)threadIdx.x) * 2 + 128));
                    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(
                         B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                         ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
                         ((int)threadIdx.x) * 2 + 192));
                    float2 acc0s = __bfloat1622float2(__hmul2(a_vals, b0[0]));
                    float2 acc1s = __bfloat1622float2(__hmul2(a_vals, b1[0]));
                    float2 acc2s = __bfloat1622float2(__hmul2(a_vals, b2[0]));
                    float2 acc3s = __bfloat1622float2(__hmul2(a_vals, b3[0]));
                    acc0 += acc0s.x;
                    acc1 += acc0s.y;
                    acc2 += acc1s.x;
                    acc3 += acc1s.y;
                    acc4 += acc2s.x;
                    acc5 += acc2s.y;
                    acc6 += acc3s.x;
                    acc7 += acc3s.y;
               }

               C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                         (((int)blockIdx.y) * 256)) +
                    ((int)threadIdx.x) * 2)] += __float2bfloat16(acc0);
               C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                         (((int)blockIdx.y) * 256)) +
                         ((int)threadIdx.x) * 2 + 1))] += __float2bfloat16(acc1);
               C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                         (((int)blockIdx.y) * 256)) +
                    ((int)threadIdx.x) * 2 + 64)] += __float2bfloat16(acc2);
               C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                         (((int)blockIdx.y) * 256)) +
                         ((int)threadIdx.x) * 2 + 65))] += __float2bfloat16(acc3);
               C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                         (((int)blockIdx.y) * 256)) +
                    ((int)threadIdx.x) * 2 + 128)] += __float2bfloat16(acc4);
               C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                         (((int)blockIdx.y) * 256)) +
                         ((int)threadIdx.x) * 2 + 129))] += __float2bfloat16(acc5);
               C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                         (((int)blockIdx.y) * 256)) +
                    ((int)threadIdx.x) * 2 + 192)] += __float2bfloat16(acc6);
               C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                         (((int)blockIdx.y) * 256)) +
                         ((int)threadIdx.x) * 2 + 193))] += __float2bfloat16(acc7);
          }
     }
}

extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel256_fp16_vld_dyn(__half *__restrict__ C,
                                            int *__restrict__ J_indptr_data,
                                            __half *__restrict__ A, __half *__restrict__ B,
                                            int *__restrict__ J_indices_data, int nrows,
                                            int dcols, int colLim)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          int jlim = J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                     J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))];

          if (jlim < colLim)
          {
               __half acc = 0.0f;
               __half2 acc0s = __half2half2(acc);
               __half2 acc1s = __half2half2(acc);
               __half2 acc2s = __half2half2(acc);
               __half2 acc3s = __half2half2(acc);
               for (int j = 0; j < jlim; ++j)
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
          else
          {
               float acc0 = 0.0f;
               float acc1 = 0.0f;
               float acc2 = 0.0f;
               float acc3 = 0.0f;
               float acc4 = 0.0f;
               float acc5 = 0.0f;
               float acc6 = 0.0f;
               float acc7 = 0.0f;

               __half acc = 0.0f;
               __half2 acc0s = __halves2half2(acc, acc);
               __half2 acc1s = __halves2half2(acc, acc);
               __half2 acc2s = __halves2half2(acc, acc);
               __half2 acc3s = __halves2half2(acc, acc);
               for (int j = 0; j < jlim; ++j)
               {
                    __half a_val = (A[(j +
                         J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);
                    __half2 a_vals = __halves2half2(a_val, a_val);

                    const __half2* b0 = reinterpret_cast<const __half2*>(
                         B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                         ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
                         ((int)threadIdx.x) * 2));
                    const __half2* b1 = reinterpret_cast<const __half2*>(
                         B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                         ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
                         ((int)threadIdx.x) * 2 + 64));
                    const __half2* b2 = reinterpret_cast<const __half2*>(
                         B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                         ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
                         ((int)threadIdx.x) * 2 + 128));
                    const __half2* b3 = reinterpret_cast<const __half2*>(
                         B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                         ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
                         ((int)threadIdx.x) * 2 + 192));
                    float2 acc0s = __half22float2(__hmul2(a_vals, b0[0]));
                    float2 acc1s = __half22float2(__hmul2(a_vals, b1[0]));
                    float2 acc2s = __half22float2(__hmul2(a_vals, b2[0]));
                    float2 acc3s = __half22float2(__hmul2(a_vals, b3[0]));
                    acc0 += acc0s.x;
                    acc1 += acc0s.y;
                    acc2 += acc1s.x;
                    acc3 += acc1s.y;
                    acc4 += acc2s.x;
                    acc5 += acc2s.y;
                    acc6 += acc3s.x;
                    acc7 += acc3s.y;
               }

               C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                         (((int)blockIdx.y) * 256)) +
                    ((int)threadIdx.x) * 2)] += __float2half(acc0);
               C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                         (((int)blockIdx.y) * 256)) +
                         ((int)threadIdx.x) * 2 + 1))] += __float2half(acc1);
               C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                         (((int)blockIdx.y) * 256)) +
                    ((int)threadIdx.x) * 2 + 64)] += __float2half(acc2);
               C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                         (((int)blockIdx.y) * 256)) +
                         ((int)threadIdx.x) * 2 + 65))] += __float2half(acc3);
               C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                         (((int)blockIdx.y) * 256)) +
                    ((int)threadIdx.x) * 2 + 128)] += __float2half(acc4);
               C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                         (((int)blockIdx.y) * 256)) +
                         ((int)threadIdx.x) * 2 + 129))] += __float2half(acc5);
               C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                         (((int)blockIdx.y) * 256)) +
                    ((int)threadIdx.x) * 2 + 192)] += __float2half(acc6);
               C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
                         (((int)blockIdx.y) * 256)) +
                         ((int)threadIdx.x) * 2 + 193))] += __float2half(acc7);
          }
     }
}

extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel64_fp16_vld(__half *__restrict__ C,
                                       int *__restrict__ J_indptr_data,
                                       __half *__restrict__ A, __half *__restrict__ B,
                                       int *__restrict__ J_indices_data, int nrows,
                                       int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          __half acc0 = 0.0f;
          __half2 acc = __halves2half2(acc0, acc0);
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
                         (((int)blockIdx.y) * 64)) +
                        ((int)threadIdx.x) * 2));
               acc = __hfma2(a_vals, b0[0], acc);
          }
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 64)) +
             ((int)threadIdx.x) * 2)] = acc.x;
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 64)) +
              ((int)threadIdx.x) * 2 + 1))] = acc.y;
     }
}

// extern "C" __global__ void __launch_bounds__(256)
//     default_function_kernel256_fp16_vld(__half *__restrict__ C,
//                               int *__restrict__ J_indptr_data,
//                               __half *__restrict__ A, __half *__restrict__ B,
//                               int *__restrict__ J_indices_data, int nrows,
//                               int dcols) {
//   if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows) {
//     float acc0 = 0.0f;
//     float acc1 = 0.0f;
//     float acc2 = 0.0f;
//     float acc3 = 0.0f;
//     float acc4 = 0.0f;
//     float acc5 = 0.0f;
//     float acc6 = 0.0f;
//     float acc7 = 0.0f;
//     for (int j = 0;
//          j <
//          (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
//           J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
//          ++j) {
//           float a_val = __half2float(A[(j +
//                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);

//           const __half2* b1 = reinterpret_cast<const __half2*>(
//                B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
//                ((int)threadIdx.x) * 8));
//           const __half2* b2 = reinterpret_cast<const __half2*>(
//                B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
//                ((int)threadIdx.x) * 8 + 64));
//           const __half2* b3 = reinterpret_cast<const __half2*>(
//                B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
//                ((int)threadIdx.x) * 8 + 128));
//           const __half2* b4 = reinterpret_cast<const __half2*>(
//                B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
//                ((int)threadIdx.x) * 8 + 192));
//           float2 fv0 = __half22float2(b1[0]);
//           float2 fv1 = __half22float2(b2[0]);
//           float2 fv2 = __half22float2(b3[0]);
//           float2 fv3 = __half22float2(b4[0]);

//           acc0 += (a_val * fv0.x);
//           acc1 += (a_val * fv0.y);
//           acc2 += (a_val * fv1.x);
//           acc3 += (a_val * fv1.y);
//           acc4 += (a_val * fv2.x);
//           acc5 += (a_val * fv2.y);
//           acc6 += (a_val * fv3.x);
//           acc7 += (a_val * fv3.y);
//     }
//     C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//           (((int)blockIdx.y) * 256)) +
//          ((int)threadIdx.x) * 8)] += __float2half(acc0);
//     C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//            (((int)blockIdx.y) * 256)) +
//           ((int)threadIdx.x) * 8 + 1))] += __float2half(acc1);
//     C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//            (((int)blockIdx.y) * 256)) +
//           ((int)threadIdx.x) * 8 + 64))] += __float2half(acc2);
//     C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//            (((int)blockIdx.y) * 256)) +
//           ((int)threadIdx.x) * 8 + 65))] += __float2half(acc3);
//     C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//           (((int)blockIdx.y) * 256)) +
//          ((int)threadIdx.x) * 8 + 128)] += __float2half(acc4);
//     C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//            (((int)blockIdx.y) * 256)) +
//           ((int)threadIdx.x) * 8 + 129))] += __float2half(acc5);
//     C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//            (((int)blockIdx.y) * 256)) +
//           ((int)threadIdx.x) * 8 + 192))] += __float2half(acc6);
//     C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//            (((int)blockIdx.y) * 256)) +
//           ((int)threadIdx.x) * 8 + 193))] += __float2half(acc7);
//   }
// }

// extern "C" __global__ void __launch_bounds__(256)
//     default_function_kernel256_fp16_vld(__half *__restrict__ C,
//                               int *__restrict__ J_indptr_data,
//                               __half *__restrict__ A, __half *__restrict__ B,
//                               int *__restrict__ J_indices_data, int nrows,
//                               int dcols) {
//   if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows) {
//     __half2 acc0 = 0.0f;
//     __half2 acc1 = 0.0f;
//     __half2 acc2 = 0.0f;
//     __half2 acc3 = 0.0f;
//     for (int j = 0;
//          j <
//          (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
//           J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
//          ++j) {
//           __half a_val = __half2float(A[(j +
//                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);

//           __half2 a_vals = __halves2half2(a_val, a_val);

//           const __half2* b1 = reinterpret_cast<const __half2*>(
//                B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
//                ((int)threadIdx.x) * 8));
//           const __half2* b2 = reinterpret_cast<const __half2*>(
//                B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
//                ((int)threadIdx.x) * 8 + 64));
//           const __half2* b3 = reinterpret_cast<const __half2*>(
//                B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
//                ((int)threadIdx.x) * 8 + 128));
//           const __half2* b4 = reinterpret_cast<const __half2*>(
//                B + (((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
//                ((int)threadIdx.y))])] * dcols) + (((int)blockIdx.y) * 256)) +
//                ((int)threadIdx.x) * 8 + 192));
//           // float2 fv0 = __half22float2(b1[0]);
//           // float2 fv1 = __half22float2(b2[0]);
//           // float2 fv2 = __half22float2(b3[0]);
//           // float2 fv3 = __half22float2(b4[0]);

//           acc0 = __hfma2(a_vals, b1, acc0);
//           acc1 = __hfma2(a_vals, b2, acc1);
//           acc2 = __hfma2(a_vals, b3, acc2);
//           acc3 = __hfma2(a_vals, b4, acc3);
//     }
//     C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//           (((int)blockIdx.y) * 256)) +
//          ((int)threadIdx.x) * 8)] += __float2half(acc0);
//     C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//            (((int)blockIdx.y) * 256)) +
//           ((int)threadIdx.x) * 8 + 1))] += __float2half(acc1);
//     C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//            (((int)blockIdx.y) * 256)) +
//           ((int)threadIdx.x) * 8 + 64))] += __float2half(acc2);
//     C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//            (((int)blockIdx.y) * 256)) +
//           ((int)threadIdx.x) * 8 + 65))] += __float2half(acc3);
//     C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//           (((int)blockIdx.y) * 256)) +
//          ((int)threadIdx.x) * 8 + 128)] += __float2half(acc4);
//     C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//            (((int)blockIdx.y) * 256)) +
//           ((int)threadIdx.x) * 8 + 129))] += __float2half(acc5);
//     C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//            (((int)blockIdx.y) * 256)) +
//           ((int)threadIdx.x) * 8 + 192))] += __float2half(acc6);
//     C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
//            (((int)blockIdx.y) * 256)) +
//           ((int)threadIdx.x) * 8 + 193))] += __float2half(acc7);
//   }
// }

extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel256_fp16_loc(__half *__restrict__ C,
                                        int *__restrict__ J_indptr_data,
                                        __half *__restrict__ A, __half *__restrict__ B,
                                        int *__restrict__ J_indices_data, int nrows,
                                        int dcols)
{
     if (((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) < nrows)
     {
          float acc32 = 0.0f;
          float acc64 = 0.0f;
          float acc96 = 0.0f;
          float acc128 = 0.0f;
          float acc160 = 0.0f;
          float acc192 = 0.0f;
          float acc224 = 0.0f;
          float acc256 = 0.0f;
          for (int j = 0;
               j <
               (J_indptr_data[(((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) + 1)] -
                J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))]);
               ++j)
          {
               float a_val = __half2float(A[(j +
                                             J_indptr_data[((((int)blockIdx.x) * 8) + ((int)threadIdx.y))])]);
               float b_val32 = __half2float(B[(((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                    ((int)threadIdx.y))])] *
                                                 dcols) +
                                                (((int)blockIdx.y) * 256)) +
                                               ((int)threadIdx.x))]);
               float b_val64 = __half2float(B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                     ((int)threadIdx.y))])] *
                                                  dcols) +
                                                 (((int)blockIdx.y) * 256)) +
                                                ((int)threadIdx.x)) +
                                               32)]);
               float b_val96 = __half2float(B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                     ((int)threadIdx.y))])] *
                                                  dcols) +
                                                 (((int)blockIdx.y) * 256)) +
                                                ((int)threadIdx.x)) +
                                               64)]);
               float b_val128 = __half2float(B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                      ((int)threadIdx.y))])] *
                                                   dcols) +
                                                  (((int)blockIdx.y) * 256)) +
                                                 ((int)threadIdx.x)) +
                                                96)]);
               float b_val160 = __half2float(B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                      ((int)threadIdx.y))])] *
                                                   dcols) +
                                                  (((int)blockIdx.y) * 256)) +
                                                 ((int)threadIdx.x)) +
                                                128)]);
               float b_val192 = __half2float(B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                      ((int)threadIdx.y))])] *
                                                   dcols) +
                                                  (((int)blockIdx.y) * 256)) +
                                                 ((int)threadIdx.x)) +
                                                160)]);
               float b_val224 = __half2float(B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                      ((int)threadIdx.y))])] *
                                                   dcols) +
                                                  (((int)blockIdx.y) * 256)) +
                                                 ((int)threadIdx.x)) +
                                                192)]);
               float b_val256 = __half2float(B[((((J_indices_data[(j + J_indptr_data[((((int)blockIdx.x) * 8) +
                                                                                      ((int)threadIdx.y))])] *
                                                   dcols) +
                                                  (((int)blockIdx.y) * 256)) +
                                                 ((int)threadIdx.x)) +
                                                224)]);
               acc32 += (a_val * b_val32);
               acc64 += (a_val * b_val64);
               acc96 += (a_val * b_val96);
               acc128 += (a_val * b_val128);
               acc160 += (a_val * b_val160);
               acc192 += (a_val * b_val192);
               acc224 += (a_val * b_val224);
               acc256 += (a_val * b_val256);
          }
          C[((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
              (((int)blockIdx.y) * 256)) +
             ((int)threadIdx.x))] = __float2half(acc32);
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             32)] = __float2half(acc64);
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             64)] = __float2half(acc96);
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             96)] = __float2half(acc128);
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             128)] = __float2half(acc160);
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             160)] = __float2half(acc192);
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             192)] = __float2half(acc224);
          C[(((((((int)blockIdx.x) * 8) + ((int)threadIdx.y)) * dcols +
               (((int)blockIdx.y) * 256)) +
              ((int)threadIdx.x)) +
             224)] = __float2half(acc256);
     }
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16 *in, float *out, int n)
{
     int idx = blockIdx.x * blockDim.x + threadIdx.x;
     if (idx < n)
     {
          out[idx] = __bfloat162float(in[idx]);
     }
}

template <typename T>
__global__ void transpose(const T *in, T *out, int m, int n)
{
     int idx = blockIdx.x * blockDim.x + threadIdx.x;
     int ri = idx / n; 
     int ci = idx % n;
     if (idx < (m * n))
     {
          out[ci * m + ri] = in[idx];
     }
}

template <typename T>
__global__ void transpose_fact(const T *in, T *out, int m, int n, int colFact)
{
     int idx = blockIdx.x * blockDim.x + threadIdx.x;
     // int ri = idx / n; 
     // int ci = idx % n;
     int ri = blockIdx.x; 
     int ci = threadIdx.x;
     if (idx < (m * n))
     {
          out[ci * colFact + ri] = in[idx];
     }
}

template <typename T>
__global__ void transpose_map(const T *in, T *out, int m, int n, int colFact, int *mapR)
{
     // int ri = idx / n; 
     // int ci = idx % n;
     int ri = blockIdx.x;
     int ro = mapR[ri]; 
     int ci = threadIdx.x;
     int idxI = ro * blockDim.x + ci;
     int idxO = ci * colFact + ri;
     if (idxO < (colFact * n))
     {
          out[idxO] = in[idxI];
     }

     // if ((ri == 0) && (ci == 0)) {
     //      printf("Thread %d: value is %d\n", ri, ro);
     // }
     
}


// 64-bit n/idx: these convert the materialized TC block buffer, whose size can
// exceed INT_MAX for low TC-thresholds (see NOTE in group_block.h).
__global__ void f32_to_bf16_kernel(const float *in, __nv_bfloat16 *out, long long n)
{
     long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
     if (idx < n)
     {
          out[idx] = __float2bfloat16(in[idx]);
     }
}

__global__ void f32_to_fp16_kernel(const float *in, __half *out, long long n)
{
     long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
     if (idx < n)
     {
          out[idx] = __float2half(in[idx]);
     }
}

// __global__ void spmm_bf16_native(
//     int M,
//     const int *rowPtr,
//     const int *colIdx,
//     const __nv_bfloat16 *values,
//     const __nv_bfloat16 *B,
//     __nv_bfloat16 *C,
//     int N)
// {
//     int row = blockIdx.x;         // one block per row

//     if (row < M){
//           int lane = threadIdx.x;       // one warp per block

//           for(int n = lane; n < N; n += 32){
//                __nv_bfloat16 acc = __float2bfloat16(0.f);

//                // lane-parallel walk over nonzeros
//                for(int j = rowPtr[row] + lane; j < rowPtr[row+1]; j += 32){
//                     int col = colIdx[j];
//                     acc = __hadd(acc, __hmul(values[j], B[col*N + n]));
//                }

//                // warp-wide reduction
//                for(int offset = 16; offset > 0; offset /= 2)
//                     acc = __hadd(acc, __shfl_down_sync(0xffffffff, acc, offset));

//                if (lane == 0)
//                     C[row*N + n] = acc;
//           }
//     }
// }

__inline__ __device__ float warp_reduce_float(float val)
{
     for (int offset = 16; offset > 0; offset >>= 1)
          val += __shfl_down_sync(0xffffffff, val, offset);
     return val;
}

__global__ void spmm_bf16_native(
    int M,
    const int *rowPtr, const int *colIdx,
    const __nv_bfloat16 *values, const __nv_bfloat16 *B,
    __nv_bfloat16 *C, int N)
{
     int row = blockIdx.x;
     int lane = threadIdx.x; // 0..31
     if (row >= M)
          return;

     // Process columns in blocks of 32 so the warp can compute up to 32 columns.
     for (int base = 0; base < N; base += 32)
     {
          int n = base + lane; // Output kernel point
          float partial = 0.0f;

          // Each lane walks only a subset of the nonzeros (stride by 32)
          for (int j = rowPtr[row] + lane; j < rowPtr[row + 1]; j += 32)
          {
               int col = colIdx[j];
               if (n < N)
               {
                    float a = __bfloat162float(values[j]);
                    float b = __bfloat162float(B[col * N + n]);
                    partial += a * b;
               }
          }

          // Now reduce partial sums across the warp to get the full sum for column `n`.
          float total = warp_reduce_float(partial);

          // Lane 0 holds the full reduction for lane-grouped reductions of each lane's "n"
          // but we need to write the result for every 'n' in the block.
          // Use a shuffle to broadcast the reduced value from the lane that owns that 'n'.
          // After reduction, lane 0 contains sum of partials across lanes for lane 0's n,
          // but we want to write for all n (base + 0..31). Use shfl to get each lane's total.

          // alternative: after reduction, lane 0 has the result for lane 0's n,
          // to write all 32 results we must ensure each lane has its own total:
          // perform the same reduction but collapses to lane 0 of the *column owner*. Simpler:
          // do the reduction so that each lane gets its column's total using shfl_xor trick:
          for (int offset = 16; offset > 0; offset >>= 1)
               partial += __shfl_down_sync(0xffffffff, partial, offset);
          // now lane==0 of each subgroup? Simpler approach below: use explicit ballot+shuffle
          // (but many CUDA versions don't have a direct warp-wide per-lane broadcast routine).
          // Easiest: use the warp_reduce_float above and then broadcast using shfl_sync:
          // get the 'total' value that belongs to this lane:
          float lane_total = __shfl_sync(0xffffffff, total, lane);

          if (n < N)
          {
               C[row * N + n] = __float2bfloat16(lane_total);
          }
     }
}

#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif

using nv_bf16 = __nv_bfloat16;

// If you want output in BF16 instead of FP32, launch the kernel with OutT = __nv_bfloat16
// and convert acc to BF16 when writing. Example kernel-call wrapper below:
__global__ void spmm_csr_warp_shuffle_bf16_outbf16(
    const int M,
    const int *__restrict__ row_ptr,
    const int *__restrict__ col_idx,
    const nv_bf16 *__restrict__ values,
    const nv_bf16 *__restrict__ B,
    nv_bf16 *__restrict__ C_bf16,
    const int N)
{
     const int tid = blockIdx.x * blockDim.x + threadIdx.x;
     const int warp_id = tid / WARP_SIZE;
     const int lane = threadIdx.x & (WARP_SIZE - 1);

     if (warp_id >= M)
          return;
     const int row = warp_id;
     const int row_start = row_ptr[row];
     const int row_end = row_ptr[row + 1];

     for (int j = lane; j < N; j += WARP_SIZE)
     {
          float acc = 0.0f;
          for (int t = row_start; t < row_end; ++t)
          {
               int nz_col;
               float nz_val_f;
               if (lane == 0)
               {
                    nz_col = col_idx[t];
                    nz_val_f = __bfloat162float(values[t]);
               }
               nz_col = __shfl_sync(0xFFFFFFFFu, nz_col, 0);
               nz_val_f = __shfl_sync(0xFFFFFFFFu, nz_val_f, 0);

               const nv_bf16 b_bf = B[(size_t)nz_col * (size_t)N + (size_t)j];
               const float b_f = __bfloat162float(b_bf);
               acc += nz_val_f * b_f;
          }
          // convert float acc -> bf16
          C_bf16[(size_t)row * (size_t)N + (size_t)j] = __float2bfloat16(acc);
     }
}


// ---------------------------------------------------------------------------
// Vectorised variant – processes 2 bf16 values per thread via bfloat162
// Requires num_cols to be even.  Falls back to the scalar kernel otherwise.
// ---------------------------------------------------------------------------
__global__ void bf16_add_colmajor_to_rowmajor_vec2(
    const __nv_bfloat16* __restrict__ A_col,
    __nv_bfloat16*       __restrict__ B_row,
    int num_rows,
    int num_cols)
{
    // Each thread handles two consecutive columns: (row, col) and (row, col+1)
    const int half_cols = num_cols >> 1;
    const int col2 = blockIdx.x * blockDim.x + threadIdx.x;  // index into pairs
    const int row  = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < num_rows && col2 < half_cols) {
        const int col = col2 * 2;

        // Column-major: two elements are NOT contiguous (stride = num_rows)
        float a0 = __bfloat162float(A_col[row + col       * num_rows]);
        float a1 = __bfloat162float(A_col[row + (col + 1) * num_rows]);

        // Row-major: two consecutive columns ARE contiguous
        const int b_base = row * num_cols + col;
        const __nv_bfloat162* B_vec = reinterpret_cast<const __nv_bfloat162*>(&B_row[b_base]);
        __nv_bfloat162 b_pair = *B_vec;

        float b0 = __bfloat162float(__low2bfloat16(b_pair));
        float b1 = __bfloat162float(__high2bfloat16(b_pair));

        __nv_bfloat162 result = __floats2bfloat162_rn(a0 + b0, a1 + b1);
        *reinterpret_cast<__nv_bfloat162*>(&B_row[b_base]) = result;
    }
}
