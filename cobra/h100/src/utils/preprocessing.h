//
// Created by damitha on 9/29/25.
//

#ifndef COBRA_SPMM_PREPROC_H
#define COBRA_SPMM_PREPROC_H

#include "../matrix/csrc_matrix.h"


// int sum(int* arr, int bound){
//     int sum = 0;
//     for (int i = 0; i < bound, i++){
//         sum += arr[i];
//     } 
// }

template<class SM>
void createBlocksP(int blockRows, 
    int blockColumns,
    SM* A,
    TCGroup* &blocksDense,
    SM* csrOut,
    float nnzPercen = 1)
{
    typedef typename SM::itype iT;
    typedef typename SM::ntype nT;
    typedef typename SM::vtype vT;

    typedef int dnT;

    iT A_rows = A->nrows();
    vT *A_vals_ptr = A->vals_ptr();
    nT *A_offset_ptr = A->offset_ptr();
    iT *A_ids_ptr = A->ids_ptr();
    nT A_vals = A->nvals();

    // Total number of column segments in a row block
    int block_segments = (A_rows + blockColumns - 1)/blockColumns;
    int block_segmentsRows = (A_rows + blockRows - 1)/blockRows;

    int nnzThresh = blockRows * blockColumns * nnzPercen; 
    
    int maxBlockRows = block_segmentsRows * blockRows;
    int maxBlockCols = block_segments * blockColumns;

    int* countRBBlocks = (int *) aligned_alloc(64, (block_segmentsRows + 1) * sizeof(int));
    std::memset(countRBBlocks, 0, (block_segmentsRows + 1) * sizeof(int));
    int* countRowCuNNZs = (int *) aligned_alloc(64, (block_segmentsRows) * sizeof(int));
    std::memset(countRowCuNNZs, 0, block_segmentsRows * sizeof(int));

#pragma omp parallel for schedule(static)
    for (iT vB = 0; vB < A_rows; vB+=blockRows) {
        int vBlock = vB/blockRows;
        
        int tempArr[block_segments] = {0};

        for (iT v = vB; v < std::min(vB+blockRows, A_rows); v++) {
            nT first_node_edge = A_offset_ptr[v];
            nT last_node_edge = A_offset_ptr[v + 1];

            countRowCuNNZs[vBlock] += last_node_edge - first_node_edge;
            
            for (nT e = first_node_edge; e < last_node_edge; e++) {
                iT u = A_ids_ptr[e];

                iT uBlock = u / blockColumns;
                tempArr[uBlock] += 1;
            }
        }

        for (nT b = 0; b < block_segments; b++) {
            if (tempArr[b] >= nnzThresh){
                countRBBlocks[vBlock + 1] += 1;
                countRowCuNNZs[vBlock] -= tempArr[b];
            }
        }
    }

    int blockCount = 0;
    int blockCountGroups = 0;

    // TODO: Allocating more to avoid another loop
    int* offsets_tc = (int *) aligned_alloc(64, (block_segmentsRows + 1) * sizeof(int));
    int* x_tc = (int *) aligned_alloc(64, block_segmentsRows * sizeof(int));

    offsets_tc[0] = 0;

    int cuNNZCount = 0;
    int* csrOffsets = (int *) aligned_alloc(64, (block_segmentsRows) * sizeof(int));
    csrOffsets[0] = 0;

    for (iT vBlock = 0; vBlock < block_segmentsRows; vBlock++) {
        if (countRBBlocks[vBlock + 1] > 0){
            x_tc[blockCountGroups] = vBlock * blockRows;
            blockCountGroups += 1;
            offsets_tc[blockCountGroups] = offsets_tc[blockCountGroups - 1] + countRBBlocks[vBlock + 1];
        }
        blockCount += countRBBlocks[vBlock + 1];
        cuNNZCount += countRowCuNNZs[vBlock];
        csrOffsets[vBlock+1] = countRowCuNNZs[vBlock] + csrOffsets[vBlock];
        countRBBlocks[vBlock + 1] = countRBBlocks[vBlock + 1] + countRBBlocks[vBlock];
    }

    std::cout << cuNNZCount <<  "(" << A_vals - cuNNZCount << ") " << blockCount << " " << blockCountGroups << std::endl;

    int* y_tc = (int *) aligned_alloc(64, blockCount * sizeof(int));
    float* vals_tc = (float *) aligned_alloc(64, ((long long)blockCount * blockRows * blockColumns) * sizeof(float));
    std::memset(vals_tc, 0, ((long long)blockCount * blockRows * blockColumns) * sizeof(float));
    // std::fill(vals_tc, vals_tc + (blockCount * blockRows * blockColumns), 0);

    iT* rows = (iT *) aligned_alloc(64, cuNNZCount * sizeof(iT));
    iT* cols = (iT *) aligned_alloc(64, cuNNZCount * sizeof(iT));
    vT* vals = (vT *) aligned_alloc(64, cuNNZCount * sizeof(vT));

#pragma omp parallel for schedule(static)
    for (iT vB = 0; vB < A_rows; vB+=blockRows) {
        int vBlock = vB/blockRows;
        
        nT tempArr[block_segments] = {0};
        nT tempRowArr[(block_segments + 1) * blockRows] = {0};

        for (iT v = vB; v < std::min(vB+blockRows, A_rows); v++) {
            nT first_node_edge = A_offset_ptr[v];
            nT last_node_edge = A_offset_ptr[v + 1];

            for (nT e = first_node_edge; e < last_node_edge; e++) {
                iT u = A_ids_ptr[e];

                iT uBlock = u / blockColumns;
                
                tempArr[uBlock] += 1;
                tempRowArr[(iT)((uBlock + 1) * blockRows + (v-vB))] += 1;
            }

            for (nT b = 0; b < block_segments; b++) {
                tempRowArr[(iT)((b + 1) * blockRows + (v-vB))] += tempRowArr[(iT)((b) * blockRows + (v-vB))];
            }
        }

        int localBlocks = 0;
        int localCuNNZs = 0;
        nT first_csr_offset = csrOffsets[vBlock];
        nT first_block_offset = countRBBlocks[vBlock];
        for (nT b = 0; b < block_segments; b++) {
            if (tempArr[b] >= nnzThresh){
                int block_i = first_block_offset + localBlocks;
                y_tc[block_i] = b * blockColumns;

                for (iT v = vB; v < std::min(vB+blockRows, A_rows); v++) {
                    nT first_node_edge = A_offset_ptr[v];
                    nT first_block_edge = first_node_edge + tempRowArr[(iT)((b) * blockRows + (v-vB))];
                    nT last_block_edge = first_node_edge + tempRowArr[(iT)((b + 1) * blockRows + (v-vB))];

                    for (nT e = first_block_edge; e < last_block_edge; e++) {
                        iT u = A_ids_ptr[e];
                        vT val = A_vals_ptr[e];

                        vals_tc[blockRows * blockColumns * block_i 
                        + blockColumns * (v % blockRows) 
                        + (u % blockColumns)] = val;
                    }
                }
                localBlocks++;
            } else {
                // iterate through all the values
                for (iT v = vB; v < std::min(vB+blockRows, A_rows); v++) {
                    nT first_node_edge = A_offset_ptr[v];
                    nT first_block_edge = first_node_edge + tempRowArr[(iT)((b) * blockRows + (v-vB))];
                    nT last_block_edge = first_node_edge + tempRowArr[(iT)((b + 1) * blockRows + (v-vB))];

                    for (nT e = first_block_edge; e < last_block_edge; e++) {
                        int cu_nnz_i = first_csr_offset + localCuNNZs;

                        iT u = A_ids_ptr[e];
                        vT val = A_vals_ptr[e];

                        rows[cu_nnz_i] = v;
                        cols[cu_nnz_i] = u;
                        vals[cu_nnz_i] = val;

                        localCuNNZs++;                        
                    }
                }
            }
        }
    }

    blocksDense = new TCGroup(x_tc, y_tc, offsets_tc, blockRows, blockColumns, blockCount, blockCountGroups, vals_tc);
    csrOut->build(A_rows, A_rows, cuNNZCount, rows, cols, vals, CSRC_TYPE::CSR);
};

template<class SM>
void createBlocks(int blockRows, 
    int blockColumns,
    SM* A,
    TCGroup* &blocksDense,
    SM* csrOut,
    float nnzPercen = 1)
{
    typedef typename SM::itype iT;
    typedef typename SM::ntype nT;
    typedef typename SM::vtype vT;

    typedef int dnT;

    iT A_rows = A->nrows();
    vT *A_vals_ptr = A->vals_ptr();
    nT *A_offset_ptr = A->offset_ptr();
    iT *A_ids_ptr = A->ids_ptr();
    nT A_vals = A->nvals();

    int countBlocks = 0;
    int countBlockGroups = 0;
    float nnzCount = 0;

    int countBlockVals = 0;

    // Total number of column segments in a row block
    int block_segments = (A_rows + blockColumns - 1)/blockColumns;
    int block_segmentsRows = (A_rows + blockRows - 1)/blockRows;

    int nnzThresh = blockRows * blockColumns * nnzPercen; 
    
    std::vector<iT> sparseRows;
    std::vector<iT> sparseCols;
    std::vector<vT> sparseVals;

    std::vector<iT> xTCVals;
    std::vector<iT> yTCVals;
    std::vector<iT> offsetTCVals;
    std::vector<vT> valTCVals;

    offsetTCVals.push_back(0);

    int maxBlockRows = block_segmentsRows * blockRows;
    int maxBlockCols = block_segments * blockColumns;

    int* activeRows = (int *) aligned_alloc(64, (A_rows) * sizeof(int));
    int* activeCols = (int *) aligned_alloc(64, (A_rows) * sizeof(int));

    int* activeRowsIB = (int *) aligned_alloc(64, (maxBlockRows) * sizeof(int));
    int* activeColsIB = (int *) aligned_alloc(64, (maxBlockCols) * sizeof(int));

    int* mapRows = (int *) aligned_alloc(64, (A_rows) * sizeof(int));
    int* mapCols = (int *) aligned_alloc(64, (A_rows) * sizeof(int));

    std::fill(activeRows, activeRows + A_rows, 0); 
    std::fill(activeCols, activeCols + A_rows, 0); 
    std::fill(activeRowsIB, activeRowsIB + maxBlockRows, 0); 
    std::fill(activeRowsIB, activeRowsIB + maxBlockCols, 0); 
    std::fill(mapRows, mapRows + A_rows, 0); 
    std::fill(mapCols, mapCols + A_rows, 0); 

// #pragma omp parallel for schedule(static)
    for (iT vB = 0; vB < A_rows; vB+=blockRows) {
        
        float tempArr[block_segments] = {0};
        std::memset(tempArr, 0, block_segments);

        std::vector<iT> rowVals[block_segments];
        std::vector<iT> colVals[block_segments];
        std::vector<vT> valVals[block_segments];

        for (iT v = vB; v < std::min(vB+blockRows, A_rows); v++) {
            nT first_node_edge = A_offset_ptr[v];
            nT last_node_edge = A_offset_ptr[v + 1];
            
            for (nT e = first_node_edge; e < last_node_edge; e++) {
                iT u = A_ids_ptr[e];
                vT val = A_vals_ptr[e];

                iT uBlock = u / blockColumns;
                
                tempArr[uBlock] += 1;
                rowVals[uBlock].push_back(v);
                colVals[uBlock].push_back(u);
                valVals[uBlock].push_back(val);
            }
        }

        // Offsets
        iT localBlocks = 0;
        bool hasTC =  false;

        for (nT b = 0; b < block_segments; b++) {
            if (tempArr[b] >= nnzThresh){
                hasTC = true;

                // Add offsets and X later. Just add data and Y here.

                iT vY = b * blockColumns;
                yTCVals.push_back(b * blockColumns);
                for (int iby = vY; iby < vY + blockColumns; iby++){
                    activeColsIB[iby] = 1;
                }


                // Add the data (add a block's values then add the nnzs)
                for (iT vl = 0; vl < blockRows * blockColumns; vl++){
                    valTCVals.push_back(0);
                }
                // std::cout <<"Size: " << valTCVals.size() << std::endl;
                // Mark the NNZ values 
                // std::cout << tempArr[b] << ":" << countBlocks << ":" << rowVals[b].size() << std::endl;

                // std::cout << "row: " << vB << " ,col: " << b * blockColumns << " ,block:" << countBlockGroups << "," << countBlocks << std::endl;
                for (int i = 0; i < rowVals[b].size(); i++){
                    // std::cout <<"I: " << blockRows * blockColumns * countBlocks 
                    //     + blockColumns * (rowVals[b].at(i) % blockRows) 
                    //     + (colVals[b].at(i) % blockColumns) << std::endl;
                    // std::cout << rowVals[b].at(i) << "," << colVals[b].at(i) << " ,local:" << blockColumns * (rowVals[b].at(i) % blockRows) 
                    //     + (colVals[b].at(i) % blockColumns) << std::endl;
                    activeRows[rowVals[b].at(i)] = 1;
                    activeCols[colVals[b].at(i)] = 1;

                    valTCVals[blockRows * blockColumns * countBlocks 
                        + blockColumns * (rowVals[b].at(i) % blockRows) 
                        + (colVals[b].at(i) % blockColumns)] = valVals[b].at(i);

                    countBlockVals++;    
                }
// #pragma omp atomic
                countBlocks++;
// #pragma omp atomic                    
                nnzCount+=tempArr[b];
                localBlocks++;
            } else {
                for (int i = 0; i < rowVals[b].size(); i++){
// #pragma omp critical
// {
                    sparseRows.push_back(rowVals[b].at(i));                   
                    sparseCols.push_back(colVals[b].at(i));
                    sparseVals.push_back(valVals[b].at(i));
// }
                }
            }
        }

        if (hasTC){
            xTCVals.push_back(vB);
            offsetTCVals.push_back(offsetTCVals[offsetTCVals.size() - 1] + localBlocks);
            countBlockGroups++;

            for (int ibx = vB; ibx < vB + blockRows; ibx++){
                activeRowsIB[ibx] = 1;
            }
        }
    }

    // Iterate the number of blocks per dim row-wise
    // Then iterate over each generation block type
    int* x_tc = (int *) aligned_alloc(64, countBlockGroups * sizeof(int));
    int* y_tc = (int *) aligned_alloc(64, countBlocks * sizeof(int));
    int* offsets_tc = (int *) aligned_alloc(64, (countBlockGroups + 1) * sizeof(int));
    float* vals_tc = (float *) aligned_alloc(64, ((long long)countBlocks * blockRows * blockColumns) * sizeof(float));

    std::copy(xTCVals.begin(), xTCVals.end(), x_tc);
    std::copy(yTCVals.begin(), yTCVals.end(), y_tc);
    std::copy(offsetTCVals.begin(), offsetTCVals.end(), offsets_tc);
    std::copy(valTCVals.begin(), valTCVals.end(), vals_tc);

    // std::cout << blockSizeX << "::" << blockSizeY << "::" << nTC * nBlocksDimX << std::endl;
    blocksDense = new TCGroup(x_tc, y_tc, offsets_tc, blockRows, blockColumns, countBlocks, countBlockGroups, vals_tc);

    // Copy sparse vals to a array
    nT newNVals = sparseRows.size();
    iT* rows = (iT *) aligned_alloc(64, newNVals * sizeof(iT));
    iT* cols = (iT *) aligned_alloc(64, newNVals * sizeof(iT));
    vT* vals = (vT *) aligned_alloc(64, newNVals * sizeof(vT));

    std::copy(sparseRows.begin(), sparseRows.end(), rows);
    std::copy(sparseCols.begin(), sparseCols.end(), cols);
    std::copy(sparseVals.begin(), sparseVals.end(), vals);
    csrOut->build(A_rows, A_rows, newNVals, rows, cols, vals, CSRC_TYPE::CSR);

    int activeArrarySize = sizeof(activeRows) / sizeof(activeRows[0]);
    int activeRowCount = std::accumulate(activeRows, activeRows + A_rows, 0);
    int activeColCount = std::accumulate(activeCols, activeCols + A_rows, 0); 

    int activeRowCountIB = std::accumulate(activeRowsIB, activeRowsIB + A_rows, 0);
    int activeColCountIB = std::accumulate(activeColsIB, activeColsIB + A_rows, 0); 

    std::partial_sum(activeRows, activeRows + A_rows, mapRows);
    std::partial_sum(activeCols, activeCols + A_rows, mapCols);

    std::cout << "Number of blocks: " << countBlocks << " , and block vals: " << countBlockVals << std::endl; 
    std::cout << "Out of total: " << A_rows << ", active Rows:" << activeRowCount << ", active Cols:" << activeColCount << std::endl;
    std::cout << "In an bloc, active Rows:" << activeRowCountIB << ", active Cols:" << activeColCountIB << std::endl;
    std::cout << "Percentage of NNZs: " << nnzCount * 100 / A_vals << "(" << nnzCount << ")" << std::endl; 
};

void mapRowsToArr(int* inp, int* outp, int tr, int len){
    for (int i = 0; i < len; i++){
        if (inp[i] >= tr){
            if (i == 0){
                outp[i] = 1;
            } else {
                outp[i] = outp[i - 1] + 1;
            }
        } else {
            if (i == 0){
                outp[i] = 0;
            } else {
                outp[i] = outp[i - 1];
            }
        }
    }
};

void mapRowsToArrAndBool(int* inp, int* outp, bool* outb, int tr, int len){
    for (int i = 0; i < len; i++){
        if (inp[i] >= tr){
            outb[i] = true;
            if (i == 0){
                outp[i] = 1;
            } else {
                outp[i] = outp[i - 1] + 1;
            }
        } else {
            if (i == 0){
                outp[i] = 0;
            } else {
                outp[i] = outp[i - 1];
            }
        }
    }
};

template<class SM>
int reverseMapToArrAndBool(int* inp, std::vector<int> &outp_vec, int* outp_arr, bool* outb, int tr, int len, SM* A){
    int countARows = 0;

    int countSkips = 0;
    int countNonSkips = 0;

    // for (int i = 0; i < len; i++){
    //     if (inp[i] >= tr){
    //         countARows++;
    //         outb[i] = true;

    //         outp_vec.push_back(i);

    //         if (i == 0){
    //             outp_arr[i] = 1;
    //         } else {
    //             outp_arr[i] = outp_arr[i - 1] + 1;
    //         }
    //     } else {
    //         if (i == 0){
    //             outp_arr[i] = 0;
    //         } else {
    //             outp_arr[i] = outp_arr[i - 1];
    //         }
    //         countSkips++;
    //         int *A_offset_ptr = A->offset_ptr();
    //         int start_e = A_offset_ptr[i];
    //         int end_e = A_offset_ptr[i+1];
    //         if ((end_e - start_e) >= tr){
    //             countNonSkips++;
    //         }
    //         // std::cout << "Full: " << end_e - start_e <<  ", Block:" << inp[i] << std::endl; 
    //     }
    // }

    for (int i = 0; i < len; i++){
        int *A_offset_ptr = A->offset_ptr();
        int start_e = A_offset_ptr[i];
        int end_e = A_offset_ptr[i+1];
        int diff = (end_e - start_e);
        if (diff >= tr){
            countARows++;
            outb[i] = true;

            outp_vec.push_back(i);

            if (i == 0){
                outp_arr[i] = 1;
            } else {
                outp_arr[i] = outp_arr[i - 1] + 1;
            }
        } else {
            if (i == 0){
                outp_arr[i] = 0;
            } else {
                outp_arr[i] = outp_arr[i - 1];
            }
            countSkips++;
            if ((end_e - start_e) >= tr){
                countNonSkips++;
            }
            // std::cout << "Full: " << end_e - start_e <<  ", Block:" << inp[i] << std::endl; 
        }
    }
    std::cout << "Skips: " << countSkips << " " << countNonSkips << std::endl;

    return countARows;
};

template<class SM>
void createBlocksStripTest(int blockRows, 
    int blockColumns,
    SM* A,
    TCGroup* &blocksDense,
    SM* csrOut,
    float nnzPercen = 1)
{
    typedef typename SM::itype iT;
    typedef typename SM::ntype nT;
    typedef typename SM::vtype vT;

    typedef int dnT;

    iT A_rows = A->nrows();
    vT *A_vals_ptr = A->vals_ptr();
    nT *A_offset_ptr = A->offset_ptr();
    iT *A_ids_ptr = A->ids_ptr();
    nT A_vals = A->nvals();

    int countBlocks = 0;
    int countBlockGroups = 0;
    float nnzCount = 0;

    // Total number of column segments in a row block
    int block_segments = (A_rows + blockColumns - 1)/blockColumns;
    int block_segmentsRows = (A_rows + blockRows - 1)/blockRows;

    int nnzThresh = blockRows * blockColumns * nnzPercen; 
    
    std::vector<iT> sparseRows;
    std::vector<iT> sparseCols;
    std::vector<vT> sparseVals;

    std::vector<iT> xTCVals;
    std::vector<iT> yTCVals;
    std::vector<iT> offsetTCVals;
    std::vector<vT> valTCVals;

    offsetTCVals.push_back(0);

    int maxBlockRows = block_segmentsRows * blockRows;
    int maxBlockCols = block_segments * blockColumns;

    int* activeRows = (int *) aligned_alloc(64, (A_rows) * sizeof(int));
    int* activeCols = (int *) aligned_alloc(64, (A_rows) * sizeof(int));

    int* activeRowsIB = (int *) aligned_alloc(64, (maxBlockRows) * sizeof(int));
    int* activeColsIB = (int *) aligned_alloc(64, (maxBlockCols) * sizeof(int));

    int* mapRows = (int *) aligned_alloc(64, (A_rows) * sizeof(int));
    int* mapCols = (int *) aligned_alloc(64, (A_rows) * sizeof(int));

    std::fill(activeRows, activeRows + A_rows, 0); 
    std::fill(activeCols, activeCols + A_rows, 0); 
    std::fill(activeRowsIB, activeRowsIB + maxBlockRows, 0); 
    std::fill(activeColsIB, activeColsIB + maxBlockCols, 0); 
    std::fill(mapRows, mapRows + A_rows, 0); 
    std::fill(mapCols, mapCols + A_rows, 0); 

// #pragma omp parallel for schedule(static)
    for (iT vB = 0; vB < A_rows; vB+=blockRows) {
        
        float tempArr[block_segments] = {0};
        std::memset(tempArr, 0, block_segments);

        std::vector<iT> rowVals[block_segments];
        std::vector<iT> colVals[block_segments];
        std::vector<vT> valVals[block_segments];

        for (iT v = vB; v < std::min(vB+blockRows, A_rows); v++) {
            nT first_node_edge = A_offset_ptr[v];
            nT last_node_edge = A_offset_ptr[v + 1];
            
            for (nT e = first_node_edge; e < last_node_edge; e++) {
                iT u = A_ids_ptr[e];
                vT val = A_vals_ptr[e];

                iT uBlock = u / blockColumns;
                
                tempArr[uBlock] += 1;
                rowVals[uBlock].push_back(v);
                colVals[uBlock].push_back(u);
                valVals[uBlock].push_back(val);
            }
        }

        // Offsets
        iT localBlocks = 0;
        bool hasTC =  false;

        for (nT b = 0; b < block_segments; b++) {
            if (tempArr[b] >= nnzThresh){
                hasTC = true;

                // Add offsets and X later. Just add data and Y here.
                iT vY = b * blockColumns;
                yTCVals.push_back(b * blockColumns);
                for (int iby = vY; iby < vY + blockColumns; iby++){
                    activeColsIB[iby] = 1;
                }


                // Add the data (add a block's values then add the nnzs)
                for (iT vl = 0; vl < blockRows * blockColumns; vl++){
                    valTCVals.push_back(0);
                }

                // std::cout << "row: " << vB << " ,col: " << b * blockColumns << " ,block:" << countBlockGroups << "," << countBlocks << std::endl;
                for (int i = 0; i < rowVals[b].size(); i++){
                    // std::cout <<"I: " << blockRows * blockColumns * countBlocks 
                    //     + blockColumns * (rowVals[b].at(i) % blockRows) 
                    //     + (colVals[b].at(i) % blockColumns) << std::endl;
                    // std::cout << rowVals[b].at(i) << "," << colVals[b].at(i) << " ,local:" << blockColumns * (rowVals[b].at(i) % blockRows) 
                    //     + (colVals[b].at(i) % blockColumns) << std::endl;
                    activeRows[rowVals[b].at(i)] += 1;
                    activeCols[colVals[b].at(i)] += 1;

                    valTCVals[blockRows * blockColumns * countBlocks 
                        + blockColumns * (rowVals[b].at(i) % blockRows) 
                        + (colVals[b].at(i) % blockColumns)] = valVals[b].at(i);
                }
// #pragma omp atomic
                countBlocks++;
// #pragma omp atomic                    
                nnzCount+=tempArr[b];
                localBlocks++;
            } else {
                for (int i = 0; i < rowVals[b].size(); i++){
// #pragma omp critical
// {
                    sparseRows.push_back(rowVals[b].at(i));                   
                    sparseCols.push_back(colVals[b].at(i));
                    sparseVals.push_back(valVals[b].at(i));
// }
                }
            }
        }

        if (hasTC){
            xTCVals.push_back(vB);
            offsetTCVals.push_back(offsetTCVals[offsetTCVals.size() - 1] + localBlocks);
            countBlockGroups++;

            for (int ibx = vB; ibx < vB + blockRows; ibx++){
                activeRowsIB[ibx] = 1;
            }
        }
    }

    // Iterate the number of blocks per dim row-wise
    // Then iterate over each generation block type
    int* x_tc = (int *) aligned_alloc(64, countBlockGroups * sizeof(int));
    int* y_tc = (int *) aligned_alloc(64, countBlocks * sizeof(int));
    int* offsets_tc = (int *) aligned_alloc(64, (countBlockGroups + 1) * sizeof(int));
    float* vals_tc = (float *) aligned_alloc(64, ((long long)countBlocks * blockRows * blockColumns) * sizeof(float));

    std::copy(xTCVals.begin(), xTCVals.end(), x_tc);
    std::copy(yTCVals.begin(), yTCVals.end(), y_tc);
    std::copy(offsetTCVals.begin(), offsetTCVals.end(), offsets_tc);
    std::copy(valTCVals.begin(), valTCVals.end(), vals_tc);

    // std::cout << blockSizeX << "::" << blockSizeY << "::" << nTC * nBlocksDimX << std::endl;
    blocksDense = new TCGroup(x_tc, y_tc, offsets_tc, blockRows, blockColumns, countBlocks, countBlockGroups, vals_tc);

    // Copy sparse vals to a array
    nT newNVals = sparseRows.size();
    iT* rows = (iT *) aligned_alloc(64, newNVals * sizeof(iT));
    iT* cols = (iT *) aligned_alloc(64, newNVals * sizeof(iT));
    vT* vals = (vT *) aligned_alloc(64, newNVals * sizeof(vT));

    std::copy(sparseRows.begin(), sparseRows.end(), rows);
    std::copy(sparseCols.begin(), sparseCols.end(), cols);
    std::copy(sparseVals.begin(), sparseVals.end(), vals);
    csrOut->build(A_rows, A_rows, newNVals, rows, cols, vals, CSRC_TYPE::CSR);

    // int activeRowCount = std::accumulate(activeRows, activeRows + A_rows, 0);
    // int activeColCount = std::accumulate(activeCols, activeCols + A_rows, 0); 

    int activeRowCountIB = std::accumulate(activeRowsIB, activeRowsIB + A_rows, 0);
    int activeColCountIB = std::accumulate(activeColsIB, activeColsIB + A_rows, 0); 

    std::partial_sum(activeRows, activeRows + A_rows, mapRows);
    std::partial_sum(activeCols, activeCols + A_rows, mapCols);

    std::cout << "Number of blocks: " << countBlocks << std::endl; 
    std::cout << "In an bloc, active Rows:" << activeRowCountIB << ", active Cols:" << activeColCountIB << std::endl;

    mapRowsToArr(activeRows, mapRows, 1, A_rows);
    mapRowsToArr(activeCols, mapCols, 1, A_rows);
    std::cout << "Out of total (1): " << A_rows << ", active Rows:" << mapRows[A_rows-1] << ", active Cols:" << mapCols[A_rows-1] << std::endl;

    mapRowsToArr(activeRows, mapRows, 2, A_rows);
    mapRowsToArr(activeCols, mapCols, 2, A_rows);
    std::cout << "Out of total (2): " << A_rows << ", active Rows:" << mapRows[A_rows-1] << ", active Cols:" << mapCols[A_rows-1] << std::endl;

    mapRowsToArr(activeRows, mapRows, 4, A_rows);
    mapRowsToArr(activeCols, mapCols, 4, A_rows);
    std::cout << "Out of total (4): " << A_rows << ", active Rows:" << mapRows[A_rows-1] << ", active Cols:" << mapCols[A_rows-1] << std::endl;

    mapRowsToArr(activeRows, mapRows, 8, A_rows);
    mapRowsToArr(activeCols, mapCols, 8, A_rows);
    std::cout << "Out of total (8): " << A_rows << ", active Rows:" << mapRows[A_rows-1] << ", active Cols:" << mapCols[A_rows-1] << std::endl;


    std::cout << "Percentage of NNZs: " << nnzCount * 100 / A_vals  << std::endl; 
}


template<class SM>
void createBlocksStrip(int blockRows, 
    int blockColumns,
    SM* A,
    TCGroup* &blocksDense,
    SM* csrOut,
    std::vector<int> &revMapRows,
    std::vector<int> &revMapCols,
    float nnzPercen = 1,
    int clipPoint = 1)
{
    typedef typename SM::itype iT;
    typedef typename SM::ntype nT;
    typedef typename SM::vtype vT;

    typedef int dnT;

    iT A_rows = A->nrows();
    vT *A_vals_ptr = A->vals_ptr();
    nT *A_offset_ptr = A->offset_ptr();
    iT *A_ids_ptr = A->ids_ptr();
    nT A_vals = A->nvals();

    int countBlocks = 0;
    int countBlockGroups = 0;
    float nnzCount = 0;
    int countBlockVals = 0;

    int nnzThresh = blockRows * blockColumns * nnzPercen; 
    
    std::vector<iT> sparseRows;
    std::vector<iT> sparseCols;
    std::vector<vT> sparseVals;

    std::vector<iT> xTCVals;
    std::vector<iT> yTCVals;
    std::vector<iT> offsetTCVals;
    std::vector<vT> valTCVals;

    offsetTCVals.push_back(0);

    int* activeRows = (int *) aligned_alloc(64, (A_rows) * sizeof(int));
    int* activeCols = (int *) aligned_alloc(64, (A_rows) * sizeof(int));

    bool* activeRowsIB = (bool *) aligned_alloc(64, (A_rows) * sizeof(bool));
    bool* activeColsIB = (bool *) aligned_alloc(64, (A_rows) * sizeof(bool));

    int* mapRows = (int *) aligned_alloc(64, (A_rows) * sizeof(int));
    int* mapCols = (int *) aligned_alloc(64, (A_rows) * sizeof(int));
    

    std::fill(activeRows, activeRows + A_rows, 0); 
    std::fill(activeCols, activeCols + A_rows, 0); 
    std::fill(activeRowsIB, activeRowsIB + A_rows, false); 
    std::fill(activeColsIB, activeColsIB + A_rows, false); 
    std::fill(mapRows, mapRows + A_rows, 0); 
    std::fill(mapCols, mapCols + A_rows, 0); 

    // Total number of column segments in a row block
    int block_segments = (A_rows + blockColumns - 1)/blockColumns;
    int block_segmentsRows = (A_rows + blockRows - 1)/blockRows;
    int maxBlockRows = block_segmentsRows * blockRows;
    int maxBlockCols = block_segments * blockColumns;

    for (iT vB = 0; vB < A_rows; vB+=blockRows) {
        float tempArr[block_segments] = {0};
        std::memset(tempArr, 0, block_segments);

        std::vector<iT> rowVals[block_segments];
        std::vector<iT> colVals[block_segments];
        std::vector<vT> valVals[block_segments];

        for (iT v = vB; v < std::min(vB+blockRows, A_rows); v++) {
            nT first_node_edge = A_offset_ptr[v];
            nT last_node_edge = A_offset_ptr[v + 1];
            
            for (nT e = first_node_edge; e < last_node_edge; e++) {
                iT u = A_ids_ptr[e];
                vT val = A_vals_ptr[e];

                iT uBlock = u / blockColumns;
                
                tempArr[uBlock] += 1;
                rowVals[uBlock].push_back(v);
                colVals[uBlock].push_back(u);
                valVals[uBlock].push_back(val);
            }
        }

        for (nT b = 0; b < block_segments; b++) {
            if (tempArr[b] >= nnzThresh){
                for (int i = 0; i < rowVals[b].size(); i++){
                    activeRows[rowVals[b].at(i)] += 1;
                    activeCols[colVals[b].at(i)] += 1;
                }           
            }
        }
    }

    int actRows = reverseMapToArrAndBool(activeRows, revMapRows, mapRows, activeRowsIB, clipPoint, A_rows, A);
    int actCols = reverseMapToArrAndBool(activeCols, revMapCols, mapCols, activeColsIB, clipPoint, A_rows, A);
    // std::cout << "Out of total (" << clipPoint << "): " 
    //     << A_rows << ", active Rows:" << actRows << ", active Cols:" << actCols << std::endl;

    // Total number of column segments in a row block
    block_segments = (actCols + blockColumns - 1)/blockColumns;
    block_segmentsRows = (actRows + blockRows - 1)/blockRows;
    maxBlockRows = block_segmentsRows * blockRows;
    maxBlockCols = block_segments * blockColumns;

    int count1355 = 0;

    for (iT v = 0; v < A_rows; v+=1) {
        if (!activeRowsIB[v]){
            nT first_node_edge = A_offset_ptr[v];
            nT last_node_edge = A_offset_ptr[v + 1];

            for (nT e = first_node_edge; e < last_node_edge; e++) {
                iT u = A_ids_ptr[e];
                vT val = A_vals_ptr[e];

                sparseRows.push_back(v);                   
                sparseCols.push_back(u);
                sparseVals.push_back(val);
            }
        }
    }

    for (iT vB = 0; vB < actRows; vB+=blockRows) {
        float tempArr[block_segments] = {0};
        std::memset(tempArr, 0, block_segments);

        std::vector<iT> rowVals[block_segments];
        std::vector<iT> colVals[block_segments];
        std::vector<vT> valVals[block_segments];

        for (iT vi = vB; vi < std::min(vB+blockRows, actRows); vi++) {
            int v = revMapRows[vi];
            nT first_node_edge = A_offset_ptr[v];
            nT last_node_edge = A_offset_ptr[v + 1];
            
            for (nT e = first_node_edge; e < last_node_edge; e++) {
                iT ui = A_ids_ptr[e];
                if (activeColsIB[ui]){
                    iT u = mapCols[ui] - 1;
                    vT val = A_vals_ptr[e];

                    iT uBlock = u / blockColumns;
                    
                    tempArr[uBlock] += 1;
                    rowVals[uBlock].push_back(vi);
                    colVals[uBlock].push_back(u);
                    valVals[uBlock].push_back(val);
                } else {
                    // if (v == 1355){
                    //     std::cout << "Print-0:" << ui << " " << count1355++ << std::endl;   
                    // }
                    vT val = A_vals_ptr[e];

                    sparseRows.push_back(v);                   
                    sparseCols.push_back(ui);
                    sparseVals.push_back(val);
                } 
            }
        }

        // Offsets
        iT localBlocks = 0;
        bool hasTC = false;

        // yTCVals.push_back(0);
        // // Add the data (add a block's values then add the nnzs)
        // for (iT vl = 0; vl < blockRows * blockColumns; vl++){
        //     valTCVals.push_back(0);
        // }
        // xTCVals.push_back(0);
        // offsetTCVals.push_back(1);
        // countBlockGroups++;
        // countBlocks++;   


        // This is for a block segement
        for (nT b = 0; b < block_segments; b++) {
            if (tempArr[b] >= nnzThresh){
                hasTC = true;

                // Add offsets and X later. Just add data and Y here.
                iT vY = b * blockColumns;
                yTCVals.push_back(b * blockColumns);

                // Add the data (add a block's values then add the nnzs)
                for (iT vl = 0; vl < blockRows * blockColumns; vl++){
                    valTCVals.push_back(0);
                }
                // std::cout << "Works13: " << b << " " << countBlocks << " " << valTCVals.size() << std::endl;
                for (int i = 0; i < rowVals[b].size(); i++){
                    countBlockVals++;

                    uint64_t idx1 = blockRows * blockColumns * countBlocks;
                    uint64_t idx2 = blockColumns * (rowVals[b].at(i) % blockRows);
                    uint64_t idx3 = (colVals[b].at(i) % blockColumns);
                    uint64_t idx4 = rowVals[b].at(i);
                    uint64_t idx5 = colVals[b].at(i);

                    // if (revMapRows.at(rowVals[b].at(i)) == 1355){
                    //     std::cout << "Print-1:" << revMapCols.at(colVals[b].at(i)) << " " << count1355++ << std::endl;   
                    // }

                    uint64_t idx = blockRows * blockColumns * countBlocks + blockColumns * (rowVals[b].at(i) % blockRows) 
                        + (colVals[b].at(i) % blockColumns);

                    // if (revMapRows[rowVals[b].at(i)] == 1355){
                    //     std::cout << "Print-1:" << i << " " << colVals[b].at(i) << " " << colVals[b].at(i) << " " << idx2 << " " << idx3 << " " << idx4 << " " << idx5 << std::endl;   
                    // }    

                    // std::cout << i << " " << idx << " " << idx1 << " " << idx2 << " " << idx3 << " " << idx4 << " " << idx5 << std::endl;   
                    
                    valTCVals.at(idx) = valVals[b].at(i);
                }
                countBlocks++;                 
                nnzCount+=tempArr[b];
                localBlocks++;
            } else {
                for (int i = 0; i < rowVals[b].size(); i++){
                    // if (revMapRows[rowVals[b].at(i)] == 1355){
                    //     std::cout << "Print-2:" << i << " " << idx << " " << idx1 << " " << idx2 << " " << idx3 << " " << idx4 << " " << idx5 << std::endl;   
                    // }
                    // if (revMapRows.at(rowVals[b].at(i)) == 1355){
                    //     std::cout << "Print-2:" << revMapCols.at(colVals[b].at(i)) << " " << count1355++ << std::endl;   
                    // }
                    sparseRows.push_back(revMapRows.at(rowVals[b].at(i)));                   
                    sparseCols.push_back(revMapCols.at(colVals[b].at(i)));
                    sparseVals.push_back(valVals[b].at(i));
                }
            }
        }

        if (hasTC){
            xTCVals.push_back(vB);
            offsetTCVals.push_back(offsetTCVals[offsetTCVals.size() - 1] + localBlocks);
            countBlockGroups++;
        }
    }

    // Iterate the number of blocks per dim row-wise
    // Then iterate over each generation block type
    int* x_tc = (int *) aligned_alloc(64, countBlockGroups * sizeof(int));
    int* y_tc = (int *) aligned_alloc(64, countBlocks * sizeof(int));
    int* offsets_tc = (int *) aligned_alloc(64, (countBlockGroups + 1) * sizeof(int));
    float* vals_tc = (float *) aligned_alloc(64, ((long long)countBlocks * blockRows * blockColumns) * sizeof(float));

    std::copy(xTCVals.begin(), xTCVals.end(), x_tc);
    std::copy(yTCVals.begin(), yTCVals.end(), y_tc);
    std::copy(offsetTCVals.begin(), offsetTCVals.end(), offsets_tc);
    std::copy(valTCVals.begin(), valTCVals.end(), vals_tc);

    // std::cout << blockSizeX << "::" << blockSizeY << "::" << nTC * nBlocksDimX << std::endl;
    blocksDense = new TCGroup(x_tc, y_tc, offsets_tc, blockRows, blockColumns, countBlocks, countBlockGroups, vals_tc);

    // Copy sparse vals to a array
    nT newNVals = sparseRows.size();
    iT* rows = (iT *) aligned_alloc(64, newNVals * sizeof(iT));
    iT* cols = (iT *) aligned_alloc(64, newNVals * sizeof(iT));
    vT* vals = (vT *) aligned_alloc(64, newNVals * sizeof(vT));

    std::copy(sparseRows.begin(), sparseRows.end(), rows);
    std::copy(sparseCols.begin(), sparseCols.end(), cols);
    std::copy(sparseVals.begin(), sparseVals.end(), vals);
    csrOut->build(A_rows, A_rows, newNVals, rows, cols, vals, CSRC_TYPE::CSR);

    // // int activeRowCount = std::accumulate(activeRows, activeRows + A_rows, 0);
    // // int activeColCount = std::accumulate(activeCols, activeCols + A_rows, 0); 

    // // int activeRowCountIB = std::accumulate(activeRowsIB, activeRowsIB + A_rows, 0);
    // // int activeColCountIB = std::accumulate(activeColsIB, activeColsIB + A_rows, 0); 

    // std::cout << "Number of blocks: " << countBlocks << " , and block vals: " << countBlockVals << std::endl; 
    // // std::cout << "In an bloc, active Rows:" << activeRowCountIB << ", active Cols:" << activeColCountIB << std::endl;

    // // mapRowsToArr(activeRows, mapRows, 2, A_rows);
    // // mapRowsToArr(activeCols, mapCols, 2, A_rows);
    // // std::cout << "Out of total (2): " << A_rows << ", active Rows:" << mapRows[A_rows-1] << ", active Cols:" << mapCols[A_rows-1] << std::endl;

    // // mapRowsToArr(activeRows, mapRows, 4, A_rows);
    // // mapRowsToArr(activeCols, mapCols, 4, A_rows);
    // // std::cout << "Out of total (4): " << A_rows << ", active Rows:" << mapRows[A_rows-1] << ", active Cols:" << mapCols[A_rows-1] << std::endl;

    // // mapRowsToArr(activeRows, mapRows, 8, A_rows);
    // // mapRowsToArr(activeCols, mapCols, 8, A_rows);
    // // std::cout << "Out of total (8): " << A_rows << ", active Rows:" << mapRows[A_rows-1] << ", active Cols:" << mapCols[A_rows-1] << std::endl;

    // std::cout << "Percentage of NNZs: " << nnzCount * 100 / A_vals  << std::endl;
}

// OpenMP parallel equivalent of createBlocksStrip (same signature, functionally
// equivalent output). Activeness is by row degree >= clipPoint (mirroring
// reverseMapToArrAndBool), columns are compacted into the active space, dense
// blocks (column-block nnz >= nnzThresh) go to the TCGroup in compacted space,
// and everything else goes to csrOut as sparse COO with original indices.
// Output ordering may differ from the serial version; csrOut->build()
// counting-sorts the COO triples into a valid CSR regardless.
template<class SM>
void createBlocksStripPar(int blockRows,
    int blockColumns,
    SM* A,
    TCGroup* &blocksDense,
    SM* csrOut,
    std::vector<int> &revMapRows,
    std::vector<int> &revMapCols,
    float nnzPercen = 1,
    int clipPoint = 1)
{
    typedef typename SM::itype iT;
    typedef typename SM::ntype nT;
    typedef typename SM::vtype vT;

    iT A_rows = A->nrows();
    vT *A_vals_ptr = A->vals_ptr();
    nT *A_offset_ptr = A->offset_ptr();
    iT *A_ids_ptr = A->ids_ptr();
    nT A_vals = A->nvals();

    int nnzThresh = blockRows * blockColumns * nnzPercen;

    // --- Phase 0: degree-based active detection + column/row compaction map ---
    bool* isActive = (bool *) aligned_alloc(64, (A_rows) * sizeof(bool));
    // mapComp[v] = number of active rows in [0, v] (1-based compacted index of v
    // when v is active). Serves as both the row map and the column map.
    int* mapComp = (int *) aligned_alloc(64, (A_rows) * sizeof(int));

#pragma omp parallel for schedule(static)
    for (iT v = 0; v < A_rows; v++) {
        isActive[v] = (A_offset_ptr[v + 1] - A_offset_ptr[v]) >= clipPoint;
    }

    int nActive = 0;
    for (iT v = 0; v < A_rows; v++) {
        nActive += isActive[v] ? 1 : 0;
        mapComp[v] = nActive;
    }

    revMapRows.resize(nActive);
    revMapCols.resize(nActive);

#pragma omp parallel for schedule(static)
    for (iT v = 0; v < A_rows; v++) {
        if (isActive[v]) {
            int idx = mapComp[v] - 1;
            revMapRows[idx] = v;
            revMapCols[idx] = v;
        }
    }

    int block_segments = (nActive + blockColumns - 1) / blockColumns;
    int nRowBlocks = (nActive + blockRows - 1) / blockRows;

    // --- Phase 1: per row-block counts (dense blocks + sparse spill) ---
    int* tcCountPerRB = (int *) aligned_alloc(64, (nRowBlocks + 1) * sizeof(int));
    int* activeSparsePerRB = (int *) aligned_alloc(64, (nRowBlocks + 1) * sizeof(int));

#pragma omp parallel for schedule(dynamic)
    for (int rb = 0; rb < nRowBlocks; rb++) {
        int vB = rb * blockRows;
        int vBend = std::min(vB + blockRows, nActive);

        int tempArr[block_segments];
        std::memset(tempArr, 0, block_segments * sizeof(int));

        int localSparse = 0;
        for (int vi = vB; vi < vBend; vi++) {
            iT v = revMapRows[vi];
            for (nT e = A_offset_ptr[v]; e < A_offset_ptr[v + 1]; e++) {
                iT ui = A_ids_ptr[e];
                if (isActive[ui]) {
                    int u = mapComp[ui] - 1;
                    tempArr[u / blockColumns]++;
                } else {
                    localSparse++;
                }
            }
        }

        int tc = 0;
        for (int b = 0; b < block_segments; b++) {
            if (tempArr[b] >= nnzThresh) {
                tc++;
            } else {
                localSparse += tempArr[b];
            }
        }
        tcCountPerRB[rb] = tc;
        activeSparsePerRB[rb] = localSparse;
    }

    // --- Phase 2: prefix sums to lay out output regions (serial, cheap) ---
    int* blockBase = (int *) aligned_alloc(64, (nRowBlocks + 1) * sizeof(int));
    int* activeSparseStart = (int *) aligned_alloc(64, (nRowBlocks + 1) * sizeof(int));
    int* x_tc = (int *) aligned_alloc(64, std::max(1, nRowBlocks) * sizeof(int));
    int* offsets_tc = (int *) aligned_alloc(64, (nRowBlocks + 1) * sizeof(int));

    blockBase[0] = 0;
    activeSparseStart[0] = 0;
    offsets_tc[0] = 0;
    int blockCountGroups = 0;
    for (int rb = 0; rb < nRowBlocks; rb++) {
        blockBase[rb + 1] = blockBase[rb] + tcCountPerRB[rb];
        activeSparseStart[rb + 1] = activeSparseStart[rb] + activeSparsePerRB[rb];
        if (tcCountPerRB[rb] > 0) {
            x_tc[blockCountGroups] = rb * blockRows;
            offsets_tc[blockCountGroups + 1] = offsets_tc[blockCountGroups] + tcCountPerRB[rb];
            blockCountGroups++;
        }
    }
    int blockCount = blockBase[nRowBlocks];

    // Sparse spill from inactive rows (all their nnz) laid out first.
    int* inactiveSparsePrefix = (int *) aligned_alloc(64, (A_rows + 1) * sizeof(int));
    inactiveSparsePrefix[0] = 0;
    for (iT v = 0; v < A_rows; v++) {
        int deg = isActive[v] ? 0 : (int)(A_offset_ptr[v + 1] - A_offset_ptr[v]);
        inactiveSparsePrefix[v + 1] = inactiveSparsePrefix[v] + deg;
    }
    int totalInactiveSparse = inactiveSparsePrefix[A_rows];
    int cuNNZCount = totalInactiveSparse + activeSparseStart[nRowBlocks];

    // --- Output allocations ---
    int* y_tc = (int *) aligned_alloc(64, std::max(1, blockCount) * sizeof(int));
    float* vals_tc = (float *) aligned_alloc(64, std::max((long long)1, (long long)blockCount * blockRows * blockColumns) * sizeof(float));
    std::memset(vals_tc, 0, std::max((long long)1, (long long)blockCount * blockRows * blockColumns) * sizeof(float));

    iT* rows = (iT *) aligned_alloc(64, std::max(1, cuNNZCount) * sizeof(iT));
    iT* cols = (iT *) aligned_alloc(64, std::max(1, cuNNZCount) * sizeof(iT));
    vT* vals = (vT *) aligned_alloc(64, std::max(1, cuNNZCount) * sizeof(vT));

    // --- Phase 3a: spill all nnz of inactive rows to sparse (disjoint regions) ---
#pragma omp parallel for schedule(static)
    for (iT v = 0; v < A_rows; v++) {
        if (!isActive[v]) {
            int pos = inactiveSparsePrefix[v];
            for (nT e = A_offset_ptr[v]; e < A_offset_ptr[v + 1]; e++) {
                rows[pos] = v;
                cols[pos] = A_ids_ptr[e];
                vals[pos] = A_vals_ptr[e];
                pos++;
            }
        }
    }

    // --- Phase 3b: fill dense blocks + active-row sparse spill (per row-block) ---
#pragma omp parallel for schedule(dynamic)
    for (int rb = 0; rb < nRowBlocks; rb++) {
        int vB = rb * blockRows;
        int vBend = std::min(vB + blockRows, nActive);

        int tempArr[block_segments];
        std::memset(tempArr, 0, block_segments * sizeof(int));

        for (int vi = vB; vi < vBend; vi++) {
            iT v = revMapRows[vi];
            for (nT e = A_offset_ptr[v]; e < A_offset_ptr[v + 1]; e++) {
                iT ui = A_ids_ptr[e];
                if (isActive[ui]) {
                    int u = mapComp[ui] - 1;
                    tempArr[u / blockColumns]++;
                }
            }
        }

        // Local ordinal of each column-block among the TC blocks of this row-block.
        int tcLocal[block_segments];
        int loc = 0;
        for (int b = 0; b < block_segments; b++) {
            if (tempArr[b] >= nnzThresh) {
                tcLocal[b] = loc;
                y_tc[blockBase[rb] + loc] = b * blockColumns;
                loc++;
            } else {
                tcLocal[b] = -1;
            }
        }

        int sparsePos = totalInactiveSparse + activeSparseStart[rb];
        for (int vi = vB; vi < vBend; vi++) {
            iT v = revMapRows[vi];
            for (nT e = A_offset_ptr[v]; e < A_offset_ptr[v + 1]; e++) {
                iT ui = A_ids_ptr[e];
                vT val = A_vals_ptr[e];
                if (isActive[ui]) {
                    int u = mapComp[ui] - 1;
                    int b = u / blockColumns;
                    if (tcLocal[b] >= 0) {
                        int block_i = blockBase[rb] + tcLocal[b];
                        size_t idx = (size_t)blockRows * blockColumns * block_i
                            + (size_t)blockColumns * (vi - vB)
                            + (u % blockColumns);
                        vals_tc[idx] = val;
                    } else {
                        rows[sparsePos] = v;      // original indices
                        cols[sparsePos] = ui;
                        vals[sparsePos] = val;
                        sparsePos++;
                    }
                } else {
                    rows[sparsePos] = v;          // original indices
                    cols[sparsePos] = ui;
                    vals[sparsePos] = val;
                    sparsePos++;
                }
            }
        }
    }

    blocksDense = new TCGroup(x_tc, y_tc, offsets_tc, blockRows, blockColumns, blockCount, blockCountGroups, vals_tc);
    csrOut->build(A_rows, A_rows, cuNNZCount, rows, cols, vals, CSRC_TYPE::CSR);

    free(isActive);
    free(mapComp);
    free(tcCountPerRB);
    free(activeSparsePerRB);
    free(blockBase);
    free(activeSparseStart);
    free(inactiveSparsePrefix);
}

// void createBlocksStrip(int blockRows,
//     int blockColumns,
//     SM* A,
//     TCGroup* &blocksDense,
//     SM* csrOut,
//     std::vector<int> &revMapRows,
//     std::vector<int> &revMapCols,
//     float nnzPercen = 1,
//     int clipPoint = 1)

template<class SM>
void createBlocksStripP(int blockRows, 
    int blockColumns,
    SM* A,
    TCGroup* &blocksDense,
    SM* csrOut,
    int* &revMapRows,
    int* &revMapCols,
    float nnzPercen = 1,
    int clipPoint = 1)
{
    typedef typename SM::itype iT;
    typedef typename SM::ntype nT;
    typedef typename SM::vtype vT;

    typedef int dnT;

    iT A_rows = A->nrows();
    vT *A_vals_ptr = A->vals_ptr();
    nT *A_offset_ptr = A->offset_ptr();
    iT *A_ids_ptr = A->ids_ptr();
    nT A_vals = A->nvals();

    // Total number of column segments in a row block
    int block_segments = (A_rows + blockColumns - 1)/blockColumns;
    int block_segmentsRows = (A_rows + blockRows - 1)/blockRows;

    int nnzThresh = blockRows * blockColumns * nnzPercen; 
    
    int maxBlockRows = block_segmentsRows * blockRows;
    int maxBlockCols = block_segments * blockColumns;

    int* countRBBlocks = (int *) aligned_alloc(64, (block_segmentsRows + 1) * sizeof(int));
    std::memset(countRBBlocks, 0, (block_segmentsRows + 1) * sizeof(int));

    
    // int* countRowCuNNZs = (int *) aligned_alloc(64, (block_segmentsRows) * sizeof(int));
    // std::memset(countRowCuNNZs, 0, block_segmentsRows * sizeof(int));
    int* countRowCuNNZs = (int *) aligned_alloc(64, (A_rows) * sizeof(int));
    std::memset(countRowCuNNZs, 0, A_rows * sizeof(int));


    // Iterate through all the nodes and identify the nodes to consider
    int* countActive = (int *) aligned_alloc(64, (A_rows) * sizeof(int));
    bool* isActive = (bool *) aligned_alloc(64, (A_rows) * sizeof(bool));
    
    // std::memset(countActive, 0, (A_rows) * sizeof(int));

#pragma omp parallel for schedule(static)
    for (iT v = 0; v < A_rows; v+=1) {
        nT first_node_edge = A_offset_ptr[v];
        nT last_node_edge = A_offset_ptr[v + 1];

        if ((last_node_edge - first_node_edge) >= clipPoint ){
            countActive[v] = 1;
            isActive[v] = true;
        } else {
            countActive[v] = 0;
            isActive[v] = false;
        }
    }

    // Count active rows
    for (iT v = 1; v < A_rows; v+=1) {
        countActive[v] += countActive[v - 1];
    }

    int nActive =  countActive[A_rows - 1];

    revMapRows = revMapCols = (int *) aligned_alloc(64, (nActive) * sizeof(int));

#pragma omp parallel for schedule(static)
    for (iT v = 0; v < A_rows; v+=1) {
        if (isActive[v]){
            int iAcc = countActive[v];
            revMapRows[iAcc] = v;  
        }
    }

    // You need to create "blocks" from the active rows
#pragma omp parallel for schedule(static)
    for (iT vB = 0; vB < nActive; vB+=blockRows) {
        int vBlock = vB/blockRows;
        
        int tempArr[block_segments * blockRows] = {0};

        for (iT vI = vB; vI < std::min(vB+blockRows, nActive); vI++) {
            int v = revMapRows[vI];
            nT first_node_edge = A_offset_ptr[v];
            nT last_node_edge = A_offset_ptr[v + 1];
 
            for (nT e = first_node_edge; e < last_node_edge; e++) {
                iT u = A_ids_ptr[e];

                if (isActive[u]){
                    iT uBlock = u / blockColumns;
                    tempArr[uBlock * blockRows + v] += 1;
                }
            }
        }

        for (nT b = 0; b < block_segments; b++) {
            if (tempArr[b] >= nnzThresh){
                countRBBlocks[vBlock + 1] += 1;
                for (iT vI = vB; vI < std::min(vB+blockRows, nActive); vI++) {
                    int v = revMapRows[vI];
                    countRowCuNNZs[v] -= tempArr[b * blockRows + v];
                }    
            }
        }
    }

#pragma omp parallel for schedule(static)
    for (iT vB = 0; vB < A_rows; vB+=blockRows) {
        for (iT v = vB; v < std::min(vB+blockRows, A_rows); v++) {
            nT first_node_edge = A_offset_ptr[v];
            nT last_node_edge = A_offset_ptr[v + 1];

            countRowCuNNZs[v] += last_node_edge - first_node_edge;
        }
    }

    int blockCount = 0;
    int blockCountGroups = 0;

    int stippedBlockSegmentRows = (nActive + blockRows - 1)/blockRows; 
    // TODO: Create an array of vectors to store the 

    // TODO: Allocating more to avoid another loop
    int* offsets_tc = (int *) aligned_alloc(64, (stippedBlockSegmentRows + 1) * sizeof(int));
    int* x_tc = (int *) aligned_alloc(64, stippedBlockSegmentRows * sizeof(int));

    offsets_tc[0] = 0;

    int cuNNZCount = 0;
    int* csrOffsets = (int *) aligned_alloc(64, (A_rows) * sizeof(int));
    csrOffsets[0] = 0;

    for (iT vBlock = 0; vBlock < stippedBlockSegmentRows; vBlock++) {
        if (countRBBlocks[vBlock + 1] > 0){
            x_tc[blockCountGroups] = vBlock * blockRows;
            blockCountGroups += 1;
            offsets_tc[blockCountGroups] = offsets_tc[blockCountGroups - 1] + countRBBlocks[vBlock + 1];
        }
        blockCount += countRBBlocks[vBlock + 1];
        countRBBlocks[vBlock + 1] = countRBBlocks[vBlock + 1] + countRBBlocks[vBlock];
    }

    for (iT v = 0; v < A_rows; v+=1) {
        csrOffsets[v + 1] = countRowCuNNZs[v] + csrOffsets[v];
    }
    cuNNZCount = csrOffsets[A_rows];

    std::cout << cuNNZCount <<  "(" << A_vals - cuNNZCount << ") " << blockCount << " " << blockCountGroups << std::endl;

    int* y_tc = (int *) aligned_alloc(64, blockCount * sizeof(int));
    float* vals_tc = (float *) aligned_alloc(64, ((long long)blockCount * blockRows * blockColumns) * sizeof(float));
    std::memset(vals_tc, 0, ((long long)blockCount * blockRows * blockColumns) * sizeof(float));
    // std::fill(vals_tc, vals_tc + (blockCount * blockRows * blockColumns), 0);

    iT* rows = (iT *) aligned_alloc(64, cuNNZCount * sizeof(iT));
    iT* cols = (iT *) aligned_alloc(64, cuNNZCount * sizeof(iT));
    vT* vals = (vT *) aligned_alloc(64, cuNNZCount * sizeof(vT));

    // You know where the initial computaitons
    //

#pragma omp parallel for schedule(static)
    for (iT vB = 0; vB < A_rows; vB+=blockRows) {
        int vBlock = vB/blockRows;
        
        nT tempArr[block_segments] = {0};
        nT tempRowArr[(block_segments + 1) * blockRows] = {0};

        for (iT v = vB; v < std::min(vB+blockRows, A_rows); v++) {
            nT first_node_edge = A_offset_ptr[v];
            nT last_node_edge = A_offset_ptr[v + 1];

            for (nT e = first_node_edge; e < last_node_edge; e++) {
                iT u = A_ids_ptr[e];

                iT uBlock = u / blockColumns;
                
                tempArr[uBlock] += 1;
                tempRowArr[(iT)((uBlock + 1) * blockRows + (v-vB))] += 1;
            }

            for (nT b = 0; b < block_segments; b++) {
                tempRowArr[(iT)((b + 1) * blockRows + (v-vB))] += tempRowArr[(iT)((b) * blockRows + (v-vB))];
            }
        }

        int localBlocks = 0;
        int localCuNNZs = 0;
        nT first_csr_offset = csrOffsets[vBlock];
        nT first_block_offset = countRBBlocks[vBlock];
        for (nT b = 0; b < block_segments; b++) {
            if (tempArr[b] >= nnzThresh){
                int block_i = first_block_offset + localBlocks;
                y_tc[block_i] = b * blockColumns;

                for (iT v = vB; v < std::min(vB+blockRows, A_rows); v++) {
                    nT first_node_edge = A_offset_ptr[v];
                    nT first_block_edge = first_node_edge + tempRowArr[(iT)((b) * blockRows + (v-vB))];
                    nT last_block_edge = first_node_edge + tempRowArr[(iT)((b + 1) * blockRows + (v-vB))];

                    for (nT e = first_block_edge; e < last_block_edge; e++) {
                        iT u = A_ids_ptr[e];
                        vT val = A_vals_ptr[e];

                        vals_tc[blockRows * blockColumns * block_i 
                        + blockColumns * (v % blockRows) 
                        + (u % blockColumns)] = val;
                    }
                }
                localBlocks++;
            } else {
                /// TODO this should be something separate
                // iterate through all the values
                for (iT v = vB; v < std::min(vB+blockRows, A_rows); v++) {
                    nT first_node_edge = A_offset_ptr[v];
                    nT first_block_edge = first_node_edge + tempRowArr[(iT)((b) * blockRows + (v-vB))];
                    nT last_block_edge = first_node_edge + tempRowArr[(iT)((b + 1) * blockRows + (v-vB))];

                    for (nT e = first_block_edge; e < last_block_edge; e++) {
                        int cu_nnz_i = first_csr_offset + localCuNNZs;

                        iT u = A_ids_ptr[e];
                        vT val = A_vals_ptr[e];

                        rows[cu_nnz_i] = v;
                        cols[cu_nnz_i] = u;
                        vals[cu_nnz_i] = val;

                        localCuNNZs++;                        
                    }
                }
            }
        }
    }

    blocksDense = new TCGroup(x_tc, y_tc, offsets_tc, blockRows, blockColumns, blockCount, blockCountGroups, vals_tc);
    csrOut->build(A_rows, A_rows, cuNNZCount, rows, cols, vals, CSRC_TYPE::CSR);
};

#endif //COBRA_SPMM_PREPROC_H