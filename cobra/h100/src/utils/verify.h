#include <omp.h>
#include "mtx_io.h"
#include "threading_utils.h"
#include "../matrix/csrc_matrix.h"
#include "../matrix/dense_matrix.h"


inline void wsumAgg(float *accum, __nv_bfloat16 *to_add, float weight, int length) {
    //Weighted sum aggregator.
    for (int j = 0; j < length; j++) {
        accum[j] += weight * __bfloat162float(to_add[j]);
    }
}
inline void wsumAgg(float *accum, __nv_bfloat16 *to_add, __nv_bfloat16 weight, int length) {
    //Weighted sum aggregator.
    for (int j = 0; j < length; j++) {
        accum[j] += __bfloat162float(weight * to_add[j]);
    }
}
inline void wsumAgg(float *accum, float *to_add, float weight, int length) {
    //Weighted sum aggregator.
    for (int j = 0; j < length; j++) {
        accum[j] += weight * to_add[j];
    }
}

template<class SM>
void gSpMM(const SM *A, int B_cols, 
    __nv_bfloat16 *B_vals_ptr, __nv_bfloat16 *out_vals_ptr) {
    //Generalized SpMM.
    //The output dense matrix line is used as an accumulator for the aggregated neighbour vectors.

    typedef typename SM::itype iT;
    typedef typename SM::ntype nT;
    typedef typename SM::vtype vT;

    typedef int dnT;

    iT A_rows = A->nrows();
    vT *A_vals_ptr = A->vals_ptr();

//    auto tempArr = (dvT *) aligned_alloc(64, sizeof(dvT) * B_cols);
    nT *A_offset_ptr = A->offset_ptr();
    iT *A_ids_ptr = A->ids_ptr();
#pragma omp parallel for schedule(static)
    for (iT v = 0; v < A_rows; v++) {
        dnT row_offset1 = (dnT) v * B_cols;
        __nv_bfloat16 *base1 = out_vals_ptr + row_offset1;

        float tempArr[B_cols] = {0};
        std::memset(tempArr, 0, B_cols);
        nT first_node_edge = A_offset_ptr[v];
        nT last_node_edge = A_offset_ptr[v + 1];

        // iterate over all edges (adjucent)
        for (nT e = first_node_edge; e < last_node_edge; e++) {
            // float A_val = __bfloat162float(A_vals_ptr[e]);
            __nv_bfloat16 A_val = A_vals_ptr[e];
            iT u = A_ids_ptr[e];
            dnT row_offset2 = (dnT) u * B_cols;
            __nv_bfloat16 *base2 = B_vals_ptr + row_offset2;
            //(*aggregator)<dvT, vT, dnT>(base1, base2, A_val, B_cols);
            wsumAgg(tempArr, base2, A_val, B_cols);
            // aggregator(base1, base2, A_val, B_cols);
        }

        // if (v == 0){
        //     std::cout << tempArr[0] << std::endl;
        // }

        for (dnT k = 0; k < B_cols; k++) {
            base1[k] = __float2bfloat16(tempArr[k]);
        }
    }
//    free(tempArr);
}

template<class SM>
void gSpMM(const SM *A, int B_cols, 
    float *B_vals_ptr, float *out_vals_ptr) {
    //Generalized SpMM.
    //The output dense matrix line is used as an accumulator for the aggregated neighbour vectors.

    typedef typename SM::itype iT;
    typedef typename SM::ntype nT;
    typedef typename SM::vtype vT;

    typedef int dnT;

    iT A_rows = A->nrows();
    vT *A_vals_ptr = A->vals_ptr();

//    auto tempArr = (dvT *) aligned_alloc(64, sizeof(dvT) * B_cols);
    nT *A_offset_ptr = A->offset_ptr();
    iT *A_ids_ptr = A->ids_ptr();
#pragma omp parallel for schedule(static)
    for (iT v = 0; v < A_rows; v++) {
        dnT row_offset1 = (dnT) v * B_cols;
        float *base1 = out_vals_ptr + row_offset1;

        float tempArr[B_cols] = {0};
        std::memset(tempArr, 0, B_cols);
        nT first_node_edge = A_offset_ptr[v];
        nT last_node_edge = A_offset_ptr[v + 1];

        // iterate over all edges (adjucent)
        for (nT e = first_node_edge; e < last_node_edge; e++) {
            float A_val = A_vals_ptr[e];
            iT u = A_ids_ptr[e];
            dnT row_offset2 = (dnT) u * B_cols;
            float *base2 = B_vals_ptr + row_offset2;
            //(*aggregator)<dvT, vT, dnT>(base1, base2, A_val, B_cols);
            wsumAgg(tempArr, base2, A_val, B_cols);
            // aggregator(base1, base2, A_val, B_cols);
        }

        // if (v == 0){
        //     std::cout << tempArr[0] << std::endl;
        // }

        for (dnT k = 0; k < B_cols; k++) {
            base1[k] = tempArr[k];
        }
    }
//    free(tempArr);
}

template<class SM>
void printDegRanges(const SM *A, int B_cols, 
    float *B_vals_ptr, float *out_vals_ptr) {
    //Generalized SpMM.
    //The output dense matrix line is used as an accumulator for the aggregated neighbour vectors.

    typedef typename SM::itype iT;
    typedef typename SM::ntype nT;
    typedef typename SM::vtype vT;

    int c256 = 0;
    int c1024 = 0;
    int c4096 = 0;

    typedef int dnT;

    iT A_rows = A->nrows();
    vT *A_vals_ptr = A->vals_ptr();

//    auto tempArr = (dvT *) aligned_alloc(64, sizeof(dvT) * B_cols);
    nT *A_offset_ptr = A->offset_ptr();
    iT *A_ids_ptr = A->ids_ptr();
    for (iT v = 0; v < A_rows; v++) {
        dnT row_offset1 = (dnT) v * B_cols;
        float *base1 = out_vals_ptr + row_offset1;

        float tempArr[B_cols] = {0};
        std::memset(tempArr, 0, B_cols);
        nT first_node_edge = A_offset_ptr[v];
        nT last_node_edge = A_offset_ptr[v + 1];

        if (last_node_edge - first_node_edge > 4096){
            c4096++;
        } else if (last_node_edge - first_node_edge > 1024){
            c1024++;
        } else if (last_node_edge - first_node_edge > 256){
            c256++;
        }
    }
    std::cout << "Deg < 256: " << A->nrows() - c256 - c1024 - c4096 << std::endl;
    std::cout << "Deg > 256: " << c256 << std::endl;
    std::cout << "Deg > 1024: " << c1024 << std::endl;
    std::cout << "Deg > 4096: " << c4096 << std::endl;
//    free(tempArr);    
}