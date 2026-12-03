#include "src/utils/cuda_utils.h"
#include "src/utils/generate.h"
#include "src/utils/time_utils.h"
#include "src/utils/verify.h"
#include "src/kernels.cu"

// #define DFLOAT32;
// #define BFLOAT16;
#define PFLOAT16;

#if defined(DFLOAT32)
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

int main(int argc, char **argv) {
    std::string filename;
    SM adj;
    filename = argv[1];
    // Iterations
    int test_iterations = stoi(string(argv[2]));
    readSM_npy32<SM>(filename, &adj);

    const int M = adj.nrows(), N = 256, K = adj.nrows();


    // int test_iterations = 100;
    int skip_iterations = 5;

    float *hB, *hC;
    floatX *dA, *dB;
    floatX *dC, *hCres, *dC2;
    int *dCols, *dOffsets;

    float *dA32, *dB32, *dC32, *hCref;

    floatX *hCref2;

    // Reduce the number of approximations. 
    // Start with the highest accuracy and then reduce. 
    // std::cout << adj.nrows() << " " << adj.nvals() << std::endl;
 
    hB = (float *)malloc(K*N*sizeof(float));
    hC = (float *)malloc(M*N*sizeof(float));
    hCref = (float *)malloc(M*N*sizeof(float));
    hCref2 = (floatX *)malloc(M*N*sizeof(floatX));
    // hCref2 = (float *)malloc(M*N*sizeof(float));
    hCres = (floatX *)malloc(M*N*sizeof(floatX));

    std::mt19937 gen(42);
    std::normal_distribution<float> distribution(0, 2);
    for (int i = 0; i < K*N; i++) hB[i] = distribution(gen);
    // for (int i = 0; i < K*N; i++) hB[i] = 0.1f;
    // adj.set_all(0.1f);
    // for (int i = 0; i < K*N; i++) hB[i] = 0.1f;
    for (int i = 0; i < M*N; i++) hC[i] = 0.0f;

    cudaCheck(cudaMalloc((void**)&dA, adj.nvals()*sizeof(floatX)));
    cudaCheck(cudaMalloc((void**)&dCols, adj.nvals()*sizeof(int)));
    cudaCheck(cudaMalloc((void**)&dOffsets, (adj.nrows() + 1)*sizeof(int)));

    cudaCheck(cudaMalloc((void**)&dB, K*N*sizeof(floatX)));
    cudaCheck(cudaMalloc((void**)&dC, M*N*sizeof(floatX)));
    cudaCheck(cudaMalloc((void**)&dC2, M*N*sizeof(floatX)));

    cudaCheck(cudaMalloc((void**)&dA32, adj.nvals()*sizeof(float)));
    cudaCheck(cudaMalloc((void**)&dB32, K*N*sizeof(float)));
    cudaCheck(cudaMalloc((void**)&dC32, M*N*sizeof(float)));

    cudaMemcpy(dA32, adj.vals_ptr(), adj.nvals()*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB32, hB, K*N*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dC32, hC, M*N*sizeof(float), cudaMemcpyHostToDevice);

    cudaMemcpy(dCols, adj.ids_ptr(), adj.nvals()*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dOffsets, adj.offset_ptr(), (adj.nrows() + 1)*sizeof(int), cudaMemcpyHostToDevice);

#if defined(DFLOAT32)
    cudaMemcpy(dA, adj.vals_ptr(), adj.nvals()*sizeof(floatX), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB, K*N*sizeof(floatX), cudaMemcpyHostToDevice);
    cudaMemcpy(dC, hC, M*N*sizeof(floatX), cudaMemcpyHostToDevice);
#elif defined(BFLOAT16)
    f32_to_bf16_kernel<<<(adj.nvals()+255)/256, 256>>>(dA32, dA, adj.nvals());
    f32_to_bf16_kernel<<<(K*N+255)/256, 256>>>(dB32, dB, K*N);
    f32_to_bf16_kernel<<<(M*N+255)/256, 256>>>(dC32, dC, M*N);
    f32_to_bf16_kernel<<<(M*N+255)/256, 256>>>(dC32, dC2, M*N);
#elif defined(PFLOAT16)
    f32_to_fp16_kernel<<<(adj.nvals()+255)/256, 256>>>(dA32, dA, adj.nvals());
    f32_to_fp16_kernel<<<(K*N+255)/256, 256>>>(dB32, dB, K*N);
    f32_to_fp16_kernel<<<(M*N+255)/256, 256>>>(dC32, dC, M*N);
    f32_to_fp16_kernel<<<(M*N+255)/256, 256>>>(dC32, dC2, M*N);    
#endif    
    
    float alpha = 1.0f;
    float beta = 1.0f;

    // Create the sparse / dense objects
    cusparseHandle_t handle = NULL;
    cusparseSpMatDescr_t matA;
    cusparseDnMatDescr_t matB, matC;
    void *dBuffer = NULL;
    size_t bufferSize = 0;

    int nrows = adj.nrows();
    int nvals = adj.nvals();

    CUSPARSE_CHECK(cusparseCreate(&handle));

    // cusparseSpMMAlg_t algCusp = CUSPARSE_SPMM_ALG_DEFAULT;
    // cusparseSpMMAlg_t algCusp = CUSPARSE_SPMM_CSR_ALG1;
    // cusparseSpMMAlg_t algCusp = CUSPARSE_SPMM_CSR_ALG2;
    cusparseSpMMAlg_t algCusp = CUSPARSE_SPMM_CSR_ALG3;

#if defined(DFLOAT32)
    CUSPARSE_CHECK(cusparseCreateCsr(&matA, nrows, nrows, nvals, dOffsets,
                                    dCols, dA, CUSPARSE_INDEX_32I,
                                    CUSPARSE_INDEX_32I, // Need to change these
                                    CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CUSPARSE_CHECK(cusparseCreateDnMat(&matB, nrows, N, N, dB,
                                        CUDA_R_32F,
                                        CUSPARSE_ORDER_ROW)); // changed
    CUSPARSE_CHECK(cusparseCreateDnMat(&matC, nrows, N, N, dC,
                                        CUDA_R_32F,
                                        CUSPARSE_ORDER_ROW)); // changed
#elif defined(BFLOAT16)
    CUSPARSE_CHECK(cusparseCreateCsr(&matA, nrows, nrows, nvals, dOffsets,
                                    dCols, dA, CUSPARSE_INDEX_32I,
                                    CUSPARSE_INDEX_32I, // Need to change these
                                    CUSPARSE_INDEX_BASE_ZERO, CUDA_R_16BF));
    CUSPARSE_CHECK(cusparseCreateDnMat(&matB, nrows, N, N, dB,
                                        CUDA_R_16BF,
                                        CUSPARSE_ORDER_ROW)); // changed
    CUSPARSE_CHECK(cusparseCreateDnMat(&matC, nrows, N, N, dC,
                                        CUDA_R_16BF,
                                        CUSPARSE_ORDER_ROW)); // changed    
#elif defined(PFLOAT16)
    CUSPARSE_CHECK(cusparseCreateCsr(&matA, nrows, nrows, nvals, dOffsets,
                                    dCols, dA, CUSPARSE_INDEX_32I,
                                    CUSPARSE_INDEX_32I, // Need to change these
                                    CUSPARSE_INDEX_BASE_ZERO, CUDA_R_16F));
    CUSPARSE_CHECK(cusparseCreateDnMat(&matB, nrows, N, N, dB,
                                        CUDA_R_16F,
                                        CUSPARSE_ORDER_ROW)); // changed
    CUSPARSE_CHECK(cusparseCreateDnMat(&matC, nrows, N, N, dC,
                                        CUDA_R_16F,
                                        CUSPARSE_ORDER_ROW)); // changed       
#endif       
    CUSPARSE_CHECK(cusparseSpMM_bufferSize(
    handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
    CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matB, &beta, matC,
    CUDA_R_32F, algCusp, &bufferSize));        

    cudaCheck(cudaMalloc(&dBuffer, bufferSize));

    // With a third argument "pre": one-time preprocessing of the sparse matrix for this
    // algorithm (cusparseSpMM_preprocess), outside the timed loop, as COBRA's formatting is
    // excluded from its SpMM times. Its time goes to stderr. Without it, the SpMM runs on the
    // CSR as is.
    if (argc > 3 && std::string(argv[3]) == "pre") {
        cudaEvent_t p0, p1;
        cudaEventCreate(&p0); cudaEventCreate(&p1);
        cudaEventRecord(p0);
        CUSPARSE_CHECK(cusparseSpMM_preprocess(
            handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
            CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matB, &beta, matC,
            CUDA_R_32F, algCusp, dBuffer));
        cudaEventRecord(p1);
        cudaEventSynchronize(p1);
        float pre_ms = 0;
        cudaEventElapsedTime(&pre_ms, p0, p1);
        std::cerr << "cusparse_preprocess_ms=" << pre_ms << std::endl;
        cudaEventDestroy(p0); cudaEventDestroy(p1);
    }

    std::vector<float> times_arr;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    bool tested = false;

    // Back-to-back timing, the way FlashSparse and SparseTIR time their kernels:
    // the iterations are issued without host waits in between, and an event at each
    // iteration boundary gives one call's GPU time. Timing each call alone on an idle GPU
    // also counted the launch latency and the host round trip of the final wait (~6 us per
    // call on the H100 NVL: ~15% of Pubmed's SpMM, negligible on the larger matrices).
    std::vector<cudaEvent_t> evs(test_iterations + skip_iterations + 1);
    for (auto &e : evs) cudaEventCreate(&e);
    for (int i = 0; i < test_iterations + skip_iterations; ++i) {
        // Record start

        cudaEventRecord(evs[i]);   // end of iteration i-1, start of iteration i
        CUSPARSE_CHECK(cusparseSpMM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                        CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA,
                        matB, &beta, matC, CUDA_R_32F,
                        algCusp, dBuffer));

        if (!tested){
            cudaMemcpy(hCres, dC, M*N*sizeof(floatX), cudaMemcpyDeviceToHost);
            
            cudaMemcpy(hCref2, dC2, M*N*sizeof(floatX), cudaMemcpyDeviceToHost);
                
            // CPU Reference
            gSpMM(&adj, N, hB, hCref);
            
            bool diffFound = false;

            double errorcusp = 0;
            double errorimpl = 0;

            double errorcusp_abs = 0;
            double errorimpl_abs = 0;

            double errorcusp_sqr = 0;
            double errorimpl_sqr = 0;

            // #pragma omp parallel for schedule(static)
            for (int v = 0; v < M; v++) {
                for (int e = v * N; e < (v + 1) * N; e++) {
                    float refVal = hCref[e];

#if defined(DFLOAT32)
                    float compVal = hCres[e];
                    float compVal2 = hCref2[e];
#elif defined(BFLOAT16)
                    float compVal = __bfloat162float(hCres[e]);
                    float compVal2 = __bfloat162float(hCref2[e]);
#elif defined(PFLOAT16)
                    float compVal = __half2float(hCres[e]);
                    float compVal2 = __half2float(hCref2[e]);                                            
#endif
                    float diff = std::fabs(refVal - compVal);
                    float diffSqr = diff * diff;
                    float relDiff = std::fabs((refVal - compVal)/refVal);

                    float diff2 = std::fabs(refVal - compVal2);
                    float diff2Sqr = diff2 * diff2;
                    float relDiff2 = std::fabs((refVal - compVal2)/refVal);

                    // if (e == 0){
                    //     std::cout << "0,0 val: " << compVal << std::endl;
                    // }

                    // if (e == (M * N - 1)){
                    //     std::cout << "end val: " << compVal << std::endl;
                    // }

                    if (refVal < 1){
                        errorcusp += diff;
                        errorimpl += diff2;
                    } else {
                        errorcusp += relDiff;
                        errorimpl += relDiff2;
                    }
                    errorcusp_abs += diff;
                    errorimpl_abs += diff2;

                    errorcusp_sqr += diffSqr;
                    errorimpl_sqr += diff2Sqr;
                    // if ((diff > 0.1) && (relDiff > 0.1)){
                    //   std::cout << "Higher difference than expected for: " << v << " at: " << e - (v * N) << " [" 
                    //   << refVal << " .vs " << compVal << " .vs " << compVal2 << "]"<< std::endl;
                    //   diffFound = true;
                    // //   break;
                    // }
                }
                // if (diffFound){
                //   break;
                // }
            }
            tested = true;
            // std::cout << "Error for cuSparse: " << errorcusp << std::endl;
            // std::cout << "Error for impl: " << errorimpl << std::endl;
            // std::cout << "Error for cuSparse (element-wise avg.): " << errorcusp_abs/(M*N) << std::endl;
            // std::cout << "Error for impl (element-wise avg.): " << errorimpl_abs/(M*N) << std::endl;
            // std::cout << "Error for cuSparse (RMSE): " << std::sqrt(errorcusp_sqr/(M*N)) << std::endl;
            // std::cout << "Error for impl (RMSE): " << std::sqrt(errorimpl_sqr/(M*N)) << std::endl;

            std::cout << std::sqrt(errorcusp_sqr/(M*N));
//             for (int v = 0; v < M; v++) {
//                 std::cout << v << ": ";
//                 for (int e = v * N; e < (v + 1) * N; e++) {
//                     float refVal = hCref[e];
// #if defined(DFLOAT32)
//                     float compVal = hCres[e];
//                     float compVal2 = hCres[e];
// #elif defined(BFLOAT16)                    
//                     float compVal = __bfloat162float(hCres[e]);
//                     float compVal2 = __bfloat162float(hCref2[e]);
// #endif                    
//                     std::cout << "(" << refVal << "," << compVal << "," << compVal2 << "),"; 
//                 }
//                 std::cout << std::endl;
//             }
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

    // std::cout << "CuSparse (average) execution time (ms): " << calc_mean(times_arr) << ", std:"
    //     << calc_std(times_arr) << std::endl;
    
    std::cout << "," << calc_mean(times_arr) << "," << calc_std(times_arr) << std::endl;    

    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
                                
    CUSPARSE_CHECK(cusparseDestroySpMat(matA));
    CUSPARSE_CHECK(cusparseDestroyDnMat(matB));
    CUSPARSE_CHECK(cusparseDestroyDnMat(matC));
    CUSPARSE_CHECK(cusparseDestroy(handle));
    cudaCheck(cudaFree(dBuffer));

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