//
// Created by damitha on 9/29/25.
//

#ifndef COBRA_SPMM_GRAPHGEN_H
#define COBRA_SPMM_GRAPHGEN_H

#include "../matrix/csrc_matrix.h"
#include "../matrix/dense_matrix.h"
#include "../matrix/matrix_block.h"
#include "../matrix/group_block.h"
#include "../matrix/group_block_bf16.h"
#include "../third_party/libnpy/npy.hpp"
#include "../utils/mtx_io.h"

// TODO rename this to generator and move to the utils folder or a 
// separate generator folder (former is better since this won't really be a part of the work)

template<class SM>
void simpleGraph (int nrows, // rows in the graph (=columns)
    int blockSize, // block size (assume a squre block)
    float percenTC, // percentage of workloads ideal for a tensor core (i.e. dense)
    float percenSpTC, // percentage " " for a sparse TC (i.e. 2:4 sparse)
    std::vector<TCBlock*> &blocksDense,
    std::vector<SpTCBlock*> &blocks2_4,
    std::vector<CSRBlock*> &blocksSparse,
    SM* csrOut,
    int skipBlockVals = 1)
{
    // Number of blocks per dimension
    int nBlocksPerDim = (nrows + blockSize - 1) / blockSize;

    int nTC = nBlocksPerDim * percenTC;
    int nSpTC = nBlocksPerDim * percenSpTC;
    int nCuda = nBlocksPerDim - (nTC + nSpTC); // For now assume just one block 

    int nvalsTC = (blockSize * nTC + (blockSize/2) * nSpTC) * nrows;
    int nvalsCuda = (nCuda * ((blockSize + skipBlockVals - 1) / skipBlockVals)) * nBlocksPerDim;
    double nvals = nvalsTC + nvalsCuda;
    float* vals = (float *) aligned_alloc(64, nvals * sizeof(float));
    std::fill_n(vals, nvals, 1);
    int* rows = (int *) aligned_alloc(64, nvals * sizeof(int));
    int* cols = (int *) aligned_alloc(64, nvals * sizeof(int));

    std::vector<int> row_vec;
    std::vector<int> col_vec;

    std::cout << nTC << " " << nSpTC << " " << nCuda << " " << skipBlockVals << std::endl;

    // #pragma omp parallel for
    for (int ix = 0; ix < nBlocksPerDim; ix++){
        
        // iterate over rows in each block
        for (int i = 0; i < blockSize; i++){
            int row_nTC =  nTC;
            int row_nSpTC = nSpTC;
            int row_nCuda =  nCuda;

            int row_point = ix * blockSize + i;

            // iterate over the columns
            for (int iy = 0; iy < nBlocksPerDim; iy++){
                bool is_si = true;
                bool is_sp = false;
                int block_vals = 1;
                if (row_nTC > 0){
                    block_vals = blockSize;
                    is_si = false;
                    row_nTC--;
                } else if (row_nSpTC > 0){
                    block_vals = blockSize/2;
                    is_sp = true;
                    row_nSpTC--;
                } else {
                    // std::cout << i << " " << (i % skipBlockVals) << std::endl;
                    if ((i % skipBlockVals) != 0){
                        block_vals = 0;
                        continue;
                    }
                }

                for (int j = 0; j < block_vals; j++){
                    int col_point = iy * blockSize + j;

                    if (is_sp){
                        int i_mod = i % 2;
                        col_point = iy * blockSize + (2*j + i_mod);
                    } else if (is_si) {
                        col_point = iy * blockSize + i;
                    }
                    
                    int val_point = (row_point) * blockSize + col_point;
                    row_vec.push_back(row_point);
                    col_vec.push_back(col_point);
                    // rows[val_point] = row_point;
                    // cols[val_point] = col_point;
                }
            }
        }
    }
    // std::cout << nvals << " " << row_vec.size() << std::endl;
    std::copy(row_vec.begin(), row_vec.end(), rows);
    std::copy(col_vec.begin(), col_vec.end(), cols);
    csrOut->build(nrows, nrows, nvals, rows, cols, vals, CSRC_TYPE::CSR);

    // Iterate the number of blocks per dim row-wise
    // Then iterate over each generation block type
    // TODO For now just iterate in order 
    for (int ix = 0; ix < nBlocksPerDim; ix++){
        int local_nTC =  nTC;
        int local_nSpTC = nSpTC;
 
        int x = ix * nBlocksPerDim;

        for (int iy = 0; iy < nBlocksPerDim; iy++){
            if (local_nTC > 0){
                int y =  iy * nBlocksPerDim;
                
                // Add data as blocks 
                auto newBlock = new TCBlock(x, y, blockSize);
                newBlock->initSimple();
                blocksDense.push_back(newBlock);
                local_nTC--;
            } else if (local_nTC > 0){
                int y = iy * nBlocksPerDim;
                
                // Add data as blocks 
                auto newBlock = new SpTCBlock(x, y, blockSize);
                newBlock->initSimple();
                blocks2_4.push_back(newBlock);
                local_nSpTC--;
            } else {
                break;
                // Note!-Not necessary, or rather would just add additional metadata overheads
                // int x = ix * nBlocksPerDim;
                // int y = iy * nBlocksPerDim;
                // auto newBlock = new CSRSimpleBlock(x, y, blockSize, skipBlockVals);
                // newBlock->initSimple();
                // blocksSparse.push_back(newBlock);
            }
        }

        // // TODO: Create a singlular CSR block and then just run that
        // int remainingBlocks = nBlocksPerDim - nTC - nSpTC;
        // // Combine all the remianing units to create the long CSR blocks
        // auto newBlock = new CSRSimpleLongBlock(x, blockSize, remainingBlocks);
        // newBlock->initSimple();
        // blocksSparse.push_back(newBlock);
    }

    // // Generate 
    // float* csr_vals = (float *) aligned_alloc(64, nvalsCuda * sizeof(float));
    // std::fill_n(csr_vals, nvalsCuda, 1);
    // int* csr_rows = (int *) aligned_alloc(64, nvalsCuda * sizeof(int));
    // int* csr_cols = (int *) aligned_alloc(64, nvalsCuda * sizeof(int));

    // std::vector<int> csr_row_vec;
    // std::vector<int> csr_col_vec;

    // int initial_x = (nTC + nSpTC) * blockSize;

    // for (int ix = 0; ix < nBlocksPerDim; ix++){
    //     for (int i = 0; i < blockSize_; i++){
    //         if (i%skipBlockVals_ != 0){
    //             continue;
    //         }

    //         for (int j = 0; j < mergedYBlocks; j++){
    //             ids_[valsAdded] = iy_ + j*blockSize_ + i;
    //             valsAdded += 1;
    //         }
    //         offsets_[i + 1] = valsAdded;
    //     }
    // }


};


template<class SM>
void simpleGraphGrouped32 (int nrows, // rows in the graph (=columns)
    int blockSizeX, // block size (assume a squre block)
    int blockSizeY, // block size (assume a squre block)
    float percenTC, // percentage of workloads ideal for a tensor core (i.e. dense)
    float percenSpTC, // percentage " " for a sparse TC (i.e. 2:4 sparse)
    TCGroup* &blocksDense,
    SpTCGroup* &blocks2_4,
    SM* blocksSparse,
    SM* csrOut,
    int skipBlockVals = 1)
{
    // Number of blocks per dimension
    int nBlocksDimX = (nrows + blockSizeX - 1) / blockSizeX;
    // std::cout << "A:" << nBlocksDimX << std::endl;
    int nBlocksDimY = (nrows + blockSizeY - 1) / blockSizeY;
    // std::cout << "A:" << nBlocksDimY << std::endl;

    // Number of blocks of each type in a column dimension 
    int nTC = nBlocksDimY * percenTC;
    int nSpTC = nBlocksDimY * percenSpTC;
    int nCuda = nBlocksDimY - (nTC + nSpTC); // For now assume just one block 

    // Tensor core number of blocks
    // The total number of tc nnzs is the number of elements per row (since the same for each row) 
    // is nTC * blockSize + nSpTC * (blockSize/2), then multiply that by the number of rows
    int nvalsTC = (blockSizeY * nTC + (blockSizeY/2) * nSpTC) * nrows;
    // Cuda (sparse) nnzs
    int minBlockSize = std::min(blockSizeX, blockSizeY);
    int nvalsCuda = (nCuda * ((minBlockSize + skipBlockVals - 1) / skipBlockVals)) * nBlocksDimX;
    double nvals = nvalsTC + nvalsCuda;
    float* vals = (float *) aligned_alloc(64, nvals * sizeof(float));
    std::fill_n(vals, nvals, 1);
    int* rows = (int *) aligned_alloc(64, nvals * sizeof(int));
    int* cols = (int *) aligned_alloc(64, nvals * sizeof(int));

    std::vector<int> row_vec;
    std::vector<int> col_vec;

    // std::cout << nTC << " " << nSpTC << " " << nCuda << " " << skipBlockVals << std::endl;

    // #pragma omp parallel for
    for (int ix = 0; ix < nBlocksDimX; ix++){
        
        // iterate over rows in each block
        for (int i = 0; i < blockSizeX; i++){
            int row_nTC =  nTC;
            int row_nSpTC = nSpTC;
            int row_nCuda =  nCuda;

            int row_point = ix * blockSizeX + i;

            // iterate over the columns
            for (int iy = 0; iy < nBlocksDimY; iy++){
                bool is_si = true;
                bool is_sp = false;
                int block_vals = ((minBlockSize + skipBlockVals - 1) / skipBlockVals);
                if (row_nTC > 0){
                    block_vals = blockSizeY;
                    is_si = false;
                    row_nTC--;
                } else if (row_nSpTC > 0){
                    block_vals = blockSizeY/2;
                    is_sp = true;
                    row_nSpTC--;
                } else {
                    // std::cout << i << " " << (i % skipBlockVals) << std::endl;
                    if ((i % skipBlockVals) != 0){
                        block_vals = 0;
                        continue;
                    }
                }

                for (int j = 0; j < block_vals; j++){
                    int col_point = iy * blockSizeY + j;

                    // std::cout << ix << " " << i << " " << iy << " " << j  << " " << row_point << " " << col_point << " " << block_vals  << " " << minBlockSize  << " " << skipBlockVals << std::endl;

                    if (is_sp){
                        int i_mod = i % 2;
                        col_point = iy * blockSizeY + (2*j + i_mod);
                    } else if (is_si) {
                        col_point = iy * blockSizeY + i;
                    }
                    
                    row_vec.push_back(row_point);
                    col_vec.push_back(col_point);
                }
            }
        }
    }
    std::copy(row_vec.begin(), row_vec.end(), rows);
    std::copy(col_vec.begin(), col_vec.end(), cols);
    csrOut->build(nrows, nrows, nvals, rows, cols, vals, CSRC_TYPE::CSR);

    // Iterate the number of blocks per dim row-wise
    // Then iterate over each generation block type
    int* x_tc = (int *) aligned_alloc(64, nBlocksDimX * sizeof(int));
    int* y_tc = (int *) aligned_alloc(64, nTC * nBlocksDimX * sizeof(int));
    int* offsets_tc = (int *) aligned_alloc(64, (nBlocksDimX + 1) * sizeof(int));

    int* x_sptc = (int *) aligned_alloc(64, nBlocksDimX * sizeof(int));
    int* y_sptc = (int *) aligned_alloc(64, nSpTC * nBlocksDimX * sizeof(int));
    int* offsets_sptc = (int *) aligned_alloc(64, (nBlocksDimX + 1) * sizeof(int));

    offsets_tc[0] = 0;
    offsets_sptc[0] = 0;

    int countTC = 0;
    int countSpTC = 0;

    for (int ix = 0; ix < nBlocksDimX; ix++){
        int local_nTC =  nTC;
        int local_nSpTC = nSpTC;
 
        int x = ix * blockSizeX;

        x_tc[ix] = x;
        x_sptc[ix] = x;

        // std::cout << "x:" << x << std::endl;

        offsets_tc[ix + 1] = offsets_tc[ix] + local_nTC;
        offsets_sptc[ix + 1] = offsets_sptc[ix] + local_nSpTC;

        for (int iy = 0; iy < nBlocksDimY; iy++){
            if (local_nTC > 0){
                int y =  iy * blockSizeY;
                // std::cout << "y:" << y << std::endl;
                
                // x_tc[countTC] = x;
                y_tc[countTC] = y;
                countTC++;

                local_nTC--;
            } else if (local_nSpTC > 0){
                int y = iy * blockSizeY;
                
                // x_sptc[countSpTC] = x;
                y_sptc[countSpTC] = y;
                countSpTC++;

                local_nSpTC--;
            } else {
                break;
            }
        }
    }

    // std::cout << blockSizeX << "::" << blockSizeY << "::" << nTC * nBlocksDimX << std::endl;
    blocksDense = new TCGroup(x_tc, y_tc, offsets_tc, blockSizeX, blockSizeY, nTC * nBlocksDimX, nBlocksDimX);
    blocks2_4 = new SpTCGroup(x_sptc, y_sptc, offsets_sptc, blockSizeX, blockSizeY, nSpTC * nBlocksDimX, nBlocksDimX);
    blocksDense->initSimple();
    blocks2_4->initSimple();

    // Sparse CSR generation 
    std::vector<int> row_sp_vec;
    std::vector<int> col_sp_vec;

    // #pragma omp parallel for
    for (int ix = 0; ix < nBlocksDimX; ix++){
        
        // iterate over rows in each block
        for (int i = 0; i < blockSizeX; i++){
            int row_nTC =  nTC;
            int row_nSpTC = nSpTC;
            int row_nCuda =  nCuda;

            int row_point = ix * blockSizeX + i;

            // iterate over the columns
            for (int iy = 0; iy < nBlocksDimY; iy++){
                int block_vals = 1;
                if (row_nTC > 0){
                    block_vals = 0;
                    row_nTC--;
                } else if (row_nSpTC > 0){
                    block_vals = 0;
                    row_nSpTC--;
                } else {
                    // std::cout << i << " " << (i % skipBlockVals) << std::endl;
                    if ((i % skipBlockVals) != 0){
                        block_vals = 0;
                        continue;
                    }
                }

                for (int j = 0; j < block_vals; j++){
                    int col_point = iy * blockSizeY + j;
                
                    row_sp_vec.push_back(row_point);
                    col_sp_vec.push_back(col_point);
                }
            }
        }
    }
    double nvals_sp = row_sp_vec.size();
    int* rows_sp = (int *) aligned_alloc(64, nvals_sp * sizeof(int));
    int* cols_sp = (int *) aligned_alloc(64, nvals_sp * sizeof(int));
    float* vals_sp = (float *) aligned_alloc(64, nvals_sp * sizeof(float));
    std::fill_n(vals_sp, nvals_sp, 1);

    std::copy(row_sp_vec.begin(), row_sp_vec.end(), rows_sp);
    std::copy(col_sp_vec.begin(), col_sp_vec.end(), cols_sp);
    blocksSparse->build(nrows, nrows, nvals_sp, rows_sp, cols_sp, vals_sp, CSRC_TYPE::CSR);
};

template<class SM>
void simpleGraphGrouped32v2(int nrows, // rows in the graph (=columns)
    int blockSizeX, // block size (assume a squre block)
    int blockSizeY, // block size (assume a squre block)
    float percenTC, // percentage of workloads ideal for a tensor core (i.e. dense)
    float percenSpTC, // percentage " " for a sparse TC (i.e. 2:4 sparse)
    TCGroup* &blocksDense,
    SpTCGroup* &blocks2_4,
    SM* blocksSparse,
    SM* csrOut,
    int skipBlockVals = 1)
{
    // Number of blocks per dimension
    int nBlocksDimX = (nrows + blockSizeX - 1) / blockSizeX;
    // std::cout << "A:" << nBlocksDimX << std::endl;
    int nBlocksDimY = (nrows + blockSizeY - 1) / blockSizeY;
    // std::cout << "A:" << nBlocksDimY << std::endl;

    // Number of blocks of each type in a column dimension 
    int nTC = nBlocksDimY * percenTC;
    int nSpTC = nBlocksDimY * percenSpTC;
    int nCuda = nBlocksDimY - (nTC + nSpTC); // For now assume just one block 

    // Tensor core number of blocks
    // The total number of tc nnzs is the number of elements per row (since the same for each row) 
    // is nTC * blockSize + nSpTC * (blockSize/2), then multiply that by the number of rows
    int nvalsTC = (blockSizeY * nTC + (blockSizeY/2) * nSpTC) * nrows;
    // Cuda (sparse) nnzs
    int minBlockSize = std::min(blockSizeX, blockSizeY);
    int nvalsCuda = (nCuda * ((minBlockSize + skipBlockVals - 1) / skipBlockVals)) * nBlocksDimX;
    double nvals = nvalsTC + nvalsCuda;
    float* vals = (float *) aligned_alloc(64, nvals * sizeof(float));
    std::fill_n(vals, nvals, 1);
    int* rows = (int *) aligned_alloc(64, nvals * sizeof(int));
    int* cols = (int *) aligned_alloc(64, nvals * sizeof(int));

    std::vector<int> row_vec;
    std::vector<int> col_vec;

    // std::cout << nTC << " " << nSpTC << " " << nCuda << " " << skipBlockVals << std::endl;

    // #pragma omp parallel for
    for (int ix = 0; ix < nBlocksDimX; ix++){
        
        // iterate over rows in each block
        for (int i = 0; i < blockSizeX; i++){
            int row_nTC =  nTC;
            int row_nSpTC = nSpTC;
            int row_nCuda =  nCuda;

            int row_point = ix * blockSizeX + i;

            // iterate over the columns
            for (int iy = 0; iy < nBlocksDimY; iy++){
                bool is_si = true;
                bool is_sp = false;
                int block_vals = ((minBlockSize + skipBlockVals - 1) / skipBlockVals);
                if (row_nTC > 0){
                    block_vals = blockSizeY;
                    is_si = false;
                    row_nTC--;
                } else if (row_nSpTC > 0){
                    block_vals = blockSizeY/2;
                    is_sp = true;
                    row_nSpTC--;
                } else {
                    // std::cout << i << " " << (i % skipBlockVals) << std::endl;
                    if ((i % skipBlockVals) != 0){
                        block_vals = 0;
                        continue;
                    }
                }

                for (int j = 0; j < block_vals; j++){
                    int col_point = (nBlocksDimY - iy - 1) * blockSizeY + j;

                    // std::cout << ix << " " << i << " " << iy << " " << j  << " " << row_point << " " << col_point << " " << block_vals  << " " << minBlockSize  << " " << skipBlockVals << std::endl;

                    if (is_sp){
                        int i_mod = i % 2;
                        col_point = iy * blockSizeY + (2*j + i_mod);
                    } else if (is_si) {
                        col_point = (nBlocksDimY - iy - 1) * blockSizeY + i;
                    }
                    
                    row_vec.push_back(row_point);
                    col_vec.push_back(col_point);
                }
            }
        }
    }
    std::copy(row_vec.begin(), row_vec.end(), rows);
    std::copy(col_vec.begin(), col_vec.end(), cols);
    csrOut->build(nrows, nrows, nvals, rows, cols, vals, CSRC_TYPE::CSR);

    std::cout << "Built CSR" << std::endl;

    // Iterate the number of blocks per dim row-wise
    // Then iterate over each generation block type
    int* x_tc = (int *) aligned_alloc(64, nBlocksDimX * sizeof(int));
    int* y_tc = (int *) aligned_alloc(64, nTC * nBlocksDimX * sizeof(int));
    int* offsets_tc = (int *) aligned_alloc(64, (nBlocksDimX + 1) * sizeof(int));

    int* x_sptc = (int *) aligned_alloc(64, nBlocksDimX * sizeof(int));
    int* y_sptc = (int *) aligned_alloc(64, nSpTC * nBlocksDimX * sizeof(int));
    int* offsets_sptc = (int *) aligned_alloc(64, (nBlocksDimX + 1) * sizeof(int));

    offsets_tc[0] = 0;
    offsets_sptc[0] = 0;

    int countTC = 0;
    int countSpTC = 0;

    for (int ix = 0; ix < nBlocksDimX; ix++){
        int local_nTC =  nTC;
        int local_nSpTC = nSpTC;
 
        int x = ix * blockSizeX;

        x_tc[ix] = x;
        x_sptc[ix] = x;

        // std::cout << "x:" << x << std::endl;

        offsets_tc[ix + 1] = offsets_tc[ix] + local_nTC;
        offsets_sptc[ix + 1] = offsets_sptc[ix] + local_nSpTC;

        for (int iy = 0; iy < nBlocksDimY; iy++){
            if (local_nTC > 0){
                int y =  (nBlocksDimY - iy - 1) * blockSizeY;
                // std::cout << "y:" << y << std::endl;
                
                // x_tc[countTC] = x;
                y_tc[countTC] = y;
                countTC++;

                local_nTC--;
            } else if (local_nSpTC > 0){
                int y = (nBlocksDimY - iy - 1) * blockSizeY;
                
                // x_sptc[countSpTC] = x;
                y_sptc[countSpTC] = y;
                countSpTC++;

                local_nSpTC--;
            } else {
                break;
            }
        }
    }

    // std::cout << blockSizeX << "::" << blockSizeY << "::" << nTC * nBlocksDimX << std::endl;
    blocksDense = new TCGroup(x_tc, y_tc, offsets_tc, blockSizeX, blockSizeY, nTC * nBlocksDimX, nBlocksDimX);
    blocks2_4 = new SpTCGroup(x_sptc, y_sptc, offsets_sptc, blockSizeX, blockSizeY, nSpTC * nBlocksDimX, nBlocksDimX);
    blocksDense->initSimple();
    blocks2_4->initSimple();

    std::cout << "Built Dense Blocks" << std::endl;


    // Sparse CSR generation 
    std::vector<int> row_sp_vec;
    std::vector<int> col_sp_vec;

    // #pragma omp parallel for
    for (int ix = 0; ix < nBlocksDimX; ix++){
        
        // iterate over rows in each block
        for (int i = 0; i < blockSizeX; i++){
            int row_nTC =  nTC;
            int row_nSpTC = nSpTC;
            int row_nCuda =  nCuda;

            int row_point = ix * blockSizeX + i;

            // iterate over the columns
            for (int iy = 0; iy < nBlocksDimY; iy++){
                int block_vals = 1;
                if (row_nTC > 0){
                    block_vals = 0;
                    row_nTC--;
                } else if (row_nSpTC > 0){
                    block_vals = 0;
                    row_nSpTC--;
                } else {
                    // std::cout << i << " " << (i % skipBlockVals) << std::endl;
                    if ((i % skipBlockVals) != 0){
                        block_vals = 0;
                        continue;
                    }
                }

                for (int j = 0; j < block_vals; j++){
                    int col_point = (nBlocksDimY - iy - 1) * blockSizeY + j;
                
                    row_sp_vec.push_back(row_point);
                    col_sp_vec.push_back(col_point);
                }
            }
        }
    }
    double nvals_sp = row_sp_vec.size();
    int* rows_sp = (int *) aligned_alloc(64, nvals_sp * sizeof(int));
    int* cols_sp = (int *) aligned_alloc(64, nvals_sp * sizeof(int));
    float* vals_sp = (float *) aligned_alloc(64, nvals_sp * sizeof(float));
    std::fill_n(vals_sp, nvals_sp, 1);

    std::cout << "Built Sparse Blocks" << std::endl;

    std::copy(row_sp_vec.begin(), row_sp_vec.end(), rows_sp);
    std::copy(col_sp_vec.begin(), col_sp_vec.end(), cols_sp);
    blocksSparse->build(nrows, nrows, nvals_sp, rows_sp, cols_sp, vals_sp, CSRC_TYPE::CSR);
};

template<class SM>
void simpleGraphGrouped32_speed(int nrows, // rows in the graph (=columns)
    int ncols, // rows in the graph (=columns)
    int blockSizeX, // block size (assume a squre block)
    int blockSizeY, // block size (assume a squre block)
    TCGroup* &blocksDense,
    SM* blocksSparse,
    int skipVals = 1)
{
    // Number of blocks per dimension
    int nBlocksDimX = (nrows + blockSizeX - 1) / blockSizeX;
    // std::cout << "A:" << nBlocksDimX << std::endl;
    int nBlocksDimY = (ncols + blockSizeY - 1) / blockSizeY;
    // std::cout << "A:" << nBlocksDimY << std::endl;

    // Tensor core number of blocks
    // The total number of tc nnzs is the number of elements per row (since the same for each row) 
    // is nTC * blockSize + nSpTC * (blockSize/2), then multiply that by the number of rows
    double nvalsTC = nrows * ncols;
    // Cuda (sparse) nnzs
    double nvalsCuda = nvalsTC/(skipVals);

    float* vals = (float *) aligned_alloc(64, nvalsCuda * sizeof(float));
    
    std::fill_n(vals, nvalsCuda, 1);
    int* rows = (int *) aligned_alloc(64, nvalsCuda * sizeof(int));
    int* cols = (int *) aligned_alloc(64, nvalsCuda * sizeof(int));

    std::vector<int> row_vec;
    std::vector<int> col_vec;

    // std::cout << nTC << " " << nSpTC << " " << nCuda << " " << skipBlockVals << std::endl;

    // #pragma omp parallel for
    for (int ix = 0; ix < nrows; ix++){
        for (int iy = 0; iy < ncols; iy++){
            int i = ix * ncols + iy;
            if (i % (skipVals) == 0){
                row_vec.push_back(ix);
                col_vec.push_back(iy);
            }
        }
    }

    // std::cout << "Intended size vs. actual: " << nvalsCuda << " " << row_vec.size() << std::endl;
        
    std::copy(row_vec.begin(), row_vec.end(), rows);
    std::copy(col_vec.begin(), col_vec.end(), cols);
    blocksSparse->build(nrows, nrows, nvalsCuda, rows, cols, vals, CSRC_TYPE::CSR);

    std::cout << "Built CSR" << std::endl;

    // Iterate the number of blocks per dim row-wise
    // Then iterate over each generation block type
    int* x_tc = (int *) aligned_alloc(64, nBlocksDimX * sizeof(int));
    int* y_tc = (int *) aligned_alloc(64, nBlocksDimX * nBlocksDimX * sizeof(int));
    int* offsets_tc = (int *) aligned_alloc(64, (nBlocksDimX + 1) * sizeof(int));

    offsets_tc[0] = 0;
    int countTC = 0;

    for (int ix = 0; ix < nBlocksDimX; ix++){
        int local_nTC =  nBlocksDimX;
        int x = ix * blockSizeX;
        x_tc[ix] = x;
        offsets_tc[ix + 1] = offsets_tc[ix] + local_nTC;

        for (int iy = 0; iy < nBlocksDimY; iy++){
            if (local_nTC > 0){
                int y =  (nBlocksDimY - iy - 1) * blockSizeY;
                // std::cout << "y:" << y << std::endl;
                
                // x_tc[countTC] = x;
                y_tc[countTC] = y;
                countTC++;

                local_nTC--;
            // } else if (local_nSpTC > 0){
            //     int y = (nBlocksDimY - iy - 1) * blockSizeY;
                
            //     // x_sptc[countSpTC] = x;
            //     y_sptc[countSpTC] = y;
            //     countSpTC++;

            //     local_nSpTC--;
            // } else {
            //     break;
            }
        }
    }

    // std::cout << blockSizeX << "::" << blockSizeY << "::" << nTC * nBlocksDimX << std::endl;
    blocksDense = new TCGroup(x_tc, y_tc, offsets_tc, blockSizeX, blockSizeY, nBlocksDimX * nBlocksDimX, nBlocksDimX);
    // blocks2_4 = new SpTCGroup(x_sptc, y_sptc, offsets_sptc, blockSizeX, blockSizeY, nSpTC * nBlocksDimX, nBlocksDimX);
    blocksDense->initSimple();
    // blocks2_4->initSimple();

    std::cout << "Built Dense Blocks" << std::endl;
};

template<class SM>
void simpleGraphGrouped16 (int nrows, // rows in the graph (=columns)
    int blockSizeX, // block size (assume a squre block)
    int blockSizeY, // block size (assume a squre block)
    float percenTC, // percentage of workloads ideal for a tensor core (i.e. dense)
    float percenSpTC, // percentage " " for a sparse TC (i.e. 2:4 sparse)
    TCGroupbf16* &blocksDense,
    SpTCGroupbf16* &blocks2_4,
    SM* blocksSparse,
    SM* csrOut,
    int skipBlockVals = 1)
{
    // Number of blocks per dimension
    int nBlocksDimX = (nrows + blockSizeX - 1) / blockSizeX;
    // std::cout << "A:" << nBlocksDimX << std::endl;
    int nBlocksDimY = (nrows + blockSizeY - 1) / blockSizeY;
    // std::cout << "A:" << nBlocksDimY << std::endl;

    // Number of blocks of each type in a column dimension 
    int nTC = nBlocksDimY * percenTC;
    int nSpTC = nBlocksDimY * percenSpTC;
    int nCuda = nBlocksDimY - (nTC + nSpTC); // For now assume just one block 

    // Tensor core number of blocks
    // The total number of tc nnzs is the number of elements per row (since the same for each row) 
    // is nTC * blockSize + nSpTC * (blockSize/2), then multiply that by the number of rows
    int nvalsTC = (blockSizeY * nTC + (blockSizeY/2) * nSpTC) * nrows;
    // Cuda (sparse) nnzs
    int minBlockSize = std::min(blockSizeX, blockSizeY);
    int nvalsCuda = (nCuda * ((minBlockSize + skipBlockVals - 1) / skipBlockVals)) * nBlocksDimX;
    double nvals = nvalsTC + nvalsCuda;
    __nv_bfloat16* vals = (__nv_bfloat16 *) aligned_alloc(64, nvals * sizeof(__nv_bfloat16));
    std::fill_n(vals, nvals, 1);
    int* rows = (int *) aligned_alloc(64, nvals * sizeof(int));
    int* cols = (int *) aligned_alloc(64, nvals * sizeof(int));

    std::vector<int> row_vec;
    std::vector<int> col_vec;

    // std::cout << nTC << " " << nSpTC << " " << nCuda << " " << skipBlockVals << std::endl;

    // #pragma omp parallel for
    for (int ix = 0; ix < nBlocksDimX; ix++){
        
        // iterate over rows in each block
        for (int i = 0; i < blockSizeX; i++){
            int row_nTC =  nTC;
            int row_nSpTC = nSpTC;
            int row_nCuda =  nCuda;

            int row_point = ix * blockSizeX + i;

            // iterate over the columns
            for (int iy = 0; iy < nBlocksDimY; iy++){
                bool is_si = true;
                bool is_sp = false;
                int block_vals = ((minBlockSize + skipBlockVals - 1) / skipBlockVals);
                if (row_nTC > 0){
                    block_vals = blockSizeY;
                    is_si = false;
                    row_nTC--;
                } else if (row_nSpTC > 0){
                    block_vals = blockSizeY/2;
                    is_sp = true;
                    row_nSpTC--;
                } else {
                    // std::cout << i << " " << (i % skipBlockVals) << std::endl;
                    if ((i % skipBlockVals) != 0){
                        block_vals = 0;
                        continue;
                    }
                }

                for (int j = 0; j < block_vals; j++){
                    int col_point = iy * blockSizeY + j;

                    // std::cout << ix << " " << i << " " << iy << " " << j  << " " << row_point << " " << col_point << " " << block_vals  << " " << minBlockSize  << " " << skipBlockVals << std::endl;

                    if (is_sp){
                        int i_mod = i % 2;
                        col_point = iy * blockSizeY + (2*j + i_mod);
                    } else if (is_si) {
                        col_point = iy * blockSizeY + i;
                    }
                    
                    row_vec.push_back(row_point);
                    col_vec.push_back(col_point);
                }
            }
        }
    }
    std::copy(row_vec.begin(), row_vec.end(), rows);
    std::copy(col_vec.begin(), col_vec.end(), cols);
    csrOut->build(nrows, nrows, nvals, rows, cols, vals, CSRC_TYPE::CSR);

    // Iterate the number of blocks per dim row-wise
    // Then iterate over each generation block type
    int* x_tc = (int *) aligned_alloc(64, nBlocksDimX * sizeof(int));
    int* y_tc = (int *) aligned_alloc(64, nTC * nBlocksDimX * sizeof(int));
    int* offsets_tc = (int *) aligned_alloc(64, (nBlocksDimX + 1) * sizeof(int));

    int* x_sptc = (int *) aligned_alloc(64, nBlocksDimX * sizeof(int));
    int* y_sptc = (int *) aligned_alloc(64, nSpTC * nBlocksDimX * sizeof(int));
    int* offsets_sptc = (int *) aligned_alloc(64, (nBlocksDimX + 1) * sizeof(int));

    offsets_tc[0] = 0;
    offsets_sptc[0] = 0;

    int countTC = 0;
    int countSpTC = 0;

    for (int ix = 0; ix < nBlocksDimX; ix++){
        int local_nTC =  nTC;
        int local_nSpTC = nSpTC;
 
        int x = ix * blockSizeX;

        x_tc[ix] = x;
        x_sptc[ix] = x;

        // std::cout << "x:" << x << std::endl;

        offsets_tc[ix + 1] = offsets_tc[ix] + local_nTC;
        offsets_sptc[ix + 1] = offsets_sptc[ix] + local_nSpTC;

        for (int iy = 0; iy < nBlocksDimY; iy++){
            if (local_nTC > 0){
                int y =  iy * blockSizeY;
                // std::cout << "y:" << y << std::endl;
                
                // x_tc[countTC] = x;
                y_tc[countTC] = y;
                countTC++;

                local_nTC--;
            } else if (local_nSpTC > 0){
                int y = iy * blockSizeY;
                
                // x_sptc[countSpTC] = x;
                y_sptc[countSpTC] = y;
                countSpTC++;

                local_nSpTC--;
            } else {
                break;
            }
        }
    }

    // std::cout << blockSizeX << "::" << blockSizeY << "::" << nTC * nBlocksDimX << std::endl;
    blocksDense = new TCGroupbf16(x_tc, y_tc, offsets_tc, blockSizeX, blockSizeY, nTC * nBlocksDimX, nBlocksDimX);
    blocks2_4 = new SpTCGroupbf16(x_sptc, y_sptc, offsets_sptc, blockSizeX, blockSizeY, nSpTC * nBlocksDimX, nBlocksDimX);
    blocksDense->initSimple();
    blocks2_4->initSimple();

    // Sparse CSR generation 
    std::vector<int> row_sp_vec;
    std::vector<int> col_sp_vec;

    // #pragma omp parallel for
    for (int ix = 0; ix < nBlocksDimX; ix++){
        
        // iterate over rows in each block
        for (int i = 0; i < blockSizeX; i++){
            int row_nTC =  nTC;
            int row_nSpTC = nSpTC;
            int row_nCuda =  nCuda;

            int row_point = ix * blockSizeX + i;

            // iterate over the columns
            for (int iy = 0; iy < nBlocksDimY; iy++){
                int block_vals = 1;
                if (row_nTC > 0){
                    block_vals = 0;
                    row_nTC--;
                } else if (row_nSpTC > 0){
                    block_vals = 0;
                    row_nSpTC--;
                } else {
                    // std::cout << i << " " << (i % skipBlockVals) << std::endl;
                    if ((i % skipBlockVals) != 0){
                        block_vals = 0;
                        continue;
                    }
                }

                for (int j = 0; j < block_vals; j++){
                    int col_point = iy * blockSizeY + j;
                
                    row_sp_vec.push_back(row_point);
                    col_sp_vec.push_back(col_point);
                }
            }
        }
    }
    double nvals_sp = row_sp_vec.size();
    int* rows_sp = (int *) aligned_alloc(64, nvals_sp * sizeof(int));
    int* cols_sp = (int *) aligned_alloc(64, nvals_sp * sizeof(int));
    __nv_bfloat16* vals_sp = (__nv_bfloat16 *) aligned_alloc(64, nvals_sp * sizeof(__nv_bfloat16));
    std::fill_n(vals_sp, nvals_sp, 1);

    std::copy(row_sp_vec.begin(), row_sp_vec.end(), rows_sp);
    std::copy(col_sp_vec.begin(), col_sp_vec.end(), cols_sp);
    blocksSparse->build(nrows, nrows, nvals_sp, rows_sp, cols_sp, vals_sp, CSRC_TYPE::CSR);
};


template<class SM>
void simpleGraphAdj (int nrows, // rows in the graph (=columns)
    int blockSizeX, // block size (assume a squre block)
    int blockSizeY, // block size (assume a squre block)
    float percenTC, // percentage of workloads ideal for a tensor core (i.e. dense)
    float percenSpTC, // percentage " " for a sparse TC (i.e. 2:4 sparse)
    SM* csrOut,
    int skipBlockVals = 1,
    float denseSparsify = 1)
{
    typedef typename SM::vtype floatType;

    // Number of blocks per dimension
    int nBlocksDimX = (nrows + blockSizeX - 1) / blockSizeX;
    int nBlocksDimY = (nrows + blockSizeY - 1) / blockSizeY;

    // Number of blocks of each type in a column dimension 
    int nTC = nBlocksDimY * percenTC;
    int nSpTC = nBlocksDimY * percenSpTC;
    int nCuda = nBlocksDimY - (nTC + nSpTC); // For now assume just one block 

    // Tensor core number of blocks
    // The total number of tc nnzs is the number of elements per row (since the same for each row) 
    // is nTC * blockSize + nSpTC * (blockSize/2), then multiply that by the number of rows
    int nvalsTC = (blockSizeY * nTC + (blockSizeY/2) * nSpTC) * nrows * denseSparsify;
    // Cuda (sparse) nnzs
    int minBlockSize = std::min(blockSizeX, blockSizeY);
    int nvalsCuda = (nCuda * ((minBlockSize + skipBlockVals - 1) / skipBlockVals)) * nBlocksDimX;
    double nvals = nvalsTC + nvalsCuda;
    floatType* vals = (floatType *) aligned_alloc(64, nvals * sizeof(floatType));
    std::fill_n(vals, nvals, 1);

    // std::mt19937 gen(42);
    // std::normal_distribution<floatType> distribution(0, 2);
    // for (int i = 0; i < nvals; i++) vals[i] = distribution(gen);

    int* rows = (int *) aligned_alloc(64, nvals * sizeof(int));
    int* cols = (int *) aligned_alloc(64, nvals * sizeof(int));

    std::vector<int> row_vec;
    std::vector<int> col_vec;

    // std::cout << nTC << " " << nSpTC << " " << nCuda << " " << skipBlockVals << std::endl;

    // #pragma omp parallel for
    for (int ix = 0; ix < nBlocksDimX; ix++){
        
        // iterate over rows in each block
        for (int i = 0; i < blockSizeX; i++){
            int row_nTC =  nTC;
            int row_nSpTC = nSpTC;
            int row_nCuda =  nCuda;

            int row_point = ix * blockSizeX + i;

            // iterate over the columns
            for (int iy = 0; iy < nBlocksDimY; iy++){
                bool is_si = true;
                bool is_sp = false;
                int block_vals = ((minBlockSize + skipBlockVals - 1) / skipBlockVals);
                if (row_nTC > 0){
                    block_vals = blockSizeY * denseSparsify;
                    is_si = false;
                    row_nTC--;
                } else if (row_nSpTC > 0){
                    block_vals = blockSizeY/2;
                    is_sp = true;
                    row_nSpTC--;
                } else {
                    // std::cout << i << " " << (i % skipBlockVals) << std::endl;
                    if ((i % skipBlockVals) != 0){
                        block_vals = 0;
                        continue;
                    }
                }

                for (int j = 0; j < block_vals; j++){
                    int col_point = iy * blockSizeY + j;

                    // std::cout << ix << " " << i << " " << iy << " " << j  << " " << row_point << " " << col_point << " " << block_vals  << " " << minBlockSize  << " " << skipBlockVals << std::endl;

                    if (is_sp){
                        int i_mod = i % 2;
                        col_point = iy * blockSizeY + (2*j + i_mod);
                    } else if (is_si) {
                        col_point = iy * blockSizeY + i;
                    }
                    
                    row_vec.push_back(row_point);
                    col_vec.push_back(col_point);
                }
            }
        }
    }
    std::copy(row_vec.begin(), row_vec.end(), rows);
    std::copy(col_vec.begin(), col_vec.end(), cols);
    csrOut->build(nrows, nrows, nvals, rows, cols, vals, CSRC_TYPE::CSR);
};

template<class SM>
void simpleGraphAdjExport (int nrows, // rows in the graph (=columns)
    int blockSizeX, // block size (assume a squre block)
    int blockSizeY, // block size (assume a squre block)
    float percenTC, // percentage of workloads ideal for a tensor core (i.e. dense)
    float percenSpTC, // percentage " " for a sparse TC (i.e. 2:4 sparse)
    std::string outputPath, // Output file write path
    SM* csrOut,
    int skipBlockVals = 1)
{
    // Number of blocks per dimension
    int nBlocksDimX = (nrows + blockSizeX - 1) / blockSizeX;
    int nBlocksDimY = (nrows + blockSizeY - 1) / blockSizeY;

    // Number of blocks of each type in a column dimension 
    int nTC = nBlocksDimY * percenTC;
    int nSpTC = nBlocksDimY * percenSpTC;
    int nCuda = nBlocksDimY - (nTC + nSpTC); // For now assume just one block 

    // Tensor core number of blocks
    // The total number of tc nnzs is the number of elements per row (since the same for each row) 
    // is nTC * blockSize + nSpTC * (blockSize/2), then multiply that by the number of rows
    int nvalsTC = (blockSizeY * nTC + (blockSizeY/2) * nSpTC) * nrows;
    // Cuda (sparse) nnzs
    int minBlockSize = std::min(blockSizeX, blockSizeY);
    int nvalsCuda = (nCuda * ((minBlockSize + skipBlockVals - 1) / skipBlockVals)) * nBlocksDimX;
    double nvals = nvalsTC + nvalsCuda;

    float* vals = (float *) aligned_alloc(64, nvals * sizeof(float));

    int* rows = (int *) aligned_alloc(64, nvals * sizeof(int));
    int* cols = (int *) aligned_alloc(64, nvals * sizeof(int));

    std::vector<int> row_vec;
    std::vector<int> col_vec;

    // row_vec.push_back(nrows);
    // col_vec.push_back(nrows);

    // std::cout << nTC << " " << nSpTC << " " << nCuda << " " << skipBlockVals << std::endl;

    // #pragma omp parallel for
    for (int ix = 0; ix < nBlocksDimX; ix++){
        
        // iterate over rows in each block
        for (int i = 0; i < blockSizeX; i++){
            int row_nTC =  nTC;
            int row_nSpTC = nSpTC;
            int row_nCuda =  nCuda;

            int row_point = ix * blockSizeX + i;

            // iterate over the columns
            for (int iy = 0; iy < nBlocksDimY; iy++){
                bool is_si = true;
                bool is_sp = false;
                int block_vals = ((minBlockSize + skipBlockVals - 1) / skipBlockVals);
                if (row_nTC > 0){
                    block_vals = blockSizeY;
                    is_si = false;
                    row_nTC--;
                } else if (row_nSpTC > 0){
                    block_vals = blockSizeY/2;
                    is_sp = true;
                    row_nSpTC--;
                } else {
                    // std::cout << i << " " << (i % skipBlockVals) << std::endl;
                    if ((i % skipBlockVals) != 0){
                        block_vals = 0;
                        continue;
                    }
                }

                for (int j = 0; j < block_vals; j++){
                    int col_point = iy * blockSizeY + j;

                    // std::cout << ix << " " << i << " " << iy << " " << j  << " " << row_point << " " << col_point << " " << block_vals  << " " << minBlockSize  << " " << skipBlockVals << std::endl;

                    if (is_sp){
                        int i_mod = i % 2;
                        col_point = iy * blockSizeY + (2*j + i_mod);
                    } else if (is_si) {
                        col_point = iy * blockSizeY + i;
                    }
                    
                    row_vec.push_back(row_point);
                    col_vec.push_back(col_point);
                }
            }
        }
    }
    std::copy(row_vec.begin(), row_vec.end(), rows);
    std::copy(col_vec.begin(), col_vec.end(), cols);

    std::string outRows = outputPath + "Adj_rows.npy";
    std::string outCols = outputPath + "Adj_cols.npy";

    const unsigned long shape[1] = {row_vec.size()};

    npy::SaveArrayAsNumpy(outRows, false, 1, shape, rows);
    npy::SaveArrayAsNumpy(outCols, false, 1, shape, cols);

    csrOut->build(nrows, nrows, nvals, rows, cols, vals, CSRC_TYPE::CSR);
};

// template<class SM>
// void readSM_npy(std::string path, SM *adj) {
//     typedef typename SM::itype iT;
//     typedef typename SM::ntype nT;
//     typedef typename SM::vtype vT;

//     std::string filename;
//     std::vector<unsigned long> shape{};
//     bool fortran_order;

// //    std::cout << 1 << std::endl;
//     iT adj_nrows, adj_ncols;
//     filename = path + "Adj_src.npy";
//     shape.clear();
//     std::vector<iT> data_adj_src;
//     npy::LoadArrayFromNumpy(filename, shape, fortran_order, data_adj_src);
//     adj_nrows = data_adj_src.at(0);
//     adj_ncols = data_adj_src.at(1);
// //    std::cout << 2 << std::endl;
//     filename = path + "Adj_dst.npy";
//     shape.clear();
//     std::vector<iT> data_adj_dst;
//     npy::LoadArrayFromNumpy(filename, shape, fortran_order, data_adj_dst);
//     nT adj_nvals = (nT) shape.at(0);
//     iT *adj_row_ids = (iT *) aligned_alloc(64, (adj_nvals) * sizeof(iT));
//     std::copy(data_adj_src.begin() + 2, data_adj_src.end(), adj_row_ids);
//     iT *adj_col_ids = (iT *) aligned_alloc(64, (adj_nvals) * sizeof(iT));
//     std::copy(data_adj_dst.begin(), data_adj_dst.end(), adj_col_ids);
//     vT *adj_vals = (vT *) aligned_alloc(64, (adj_nvals) * sizeof(vT));

//     adj->build(adj_nrows, adj_ncols, adj_nvals, adj_row_ids, adj_col_ids, adj_vals, CSRC_TYPE::CSR);
//     adj->set_all(1);
//     data_adj_dst.clear();
//     data_adj_src.clear();
// }

// template<class SM>
// void readSM_npy32(std::string path, SM *adj) {
//     typedef typename SM::itype iT;
//     typedef typename SM::ntype nT;
//     typedef typename SM::vtype vT;

//     std::string filename;
//     std::vector<unsigned long> shape{};
//     bool fortran_order;

//     iT adj_nrows, adj_ncols;
//     filename = path + "Adj_src.npy";
//     shape.clear();
//     std::vector<uint32_t> data_adj_src;
//     npy::LoadArrayFromNumpy(filename, shape, fortran_order, data_adj_src);
//     adj_nrows = (iT) data_adj_src.at(0);
//     adj_ncols = (iT) data_adj_src.at(1);

//     filename = path + "Adj_dst.npy";
//     shape.clear();
//     std::vector<uint32_t> data_adj_dst;
//     npy::LoadArrayFromNumpy(filename, shape, fortran_order, data_adj_dst);
//     nT adj_nvals = (nT) shape.at(0);
//     iT *adj_row_ids = (iT *) aligned_alloc(64, (adj_nvals) * sizeof(iT));
//     std::copy(data_adj_src.begin() + 2, data_adj_src.end(), adj_row_ids);
//     iT *adj_col_ids = (iT *) aligned_alloc(64, (adj_nvals) * sizeof(iT));
//     std::copy(data_adj_dst.begin(), data_adj_dst.end(), adj_col_ids);
//     vT *adj_vals = (vT *) aligned_alloc(64, (adj_nvals) * sizeof(vT));
// //    std::memset(adj_vals, 1, adj_nvals);

//     // adj->build(adj_nrows, adj_ncols, adj_nvals, adj_col_ids, adj_row_ids, adj_vals, CSRC_TYPE::CSR);
//     adj->build(adj_nrows, adj_ncols, adj_nvals, adj_row_ids, adj_col_ids, adj_vals, CSRC_TYPE::CSR);
//     adj->set_all(1);
//     data_adj_dst.clear();
//     data_adj_src.clear();
// }

template<class SM>
void splitByDegree(SM *adj, SM *adj_low, SM *adj_high, int degree_threshold) {
    typedef typename SM::itype iT;
    typedef typename SM::ntype nT;
    typedef typename SM::vtype vT;

    std::vector<iT> row_vec_low;
    std::vector<iT> col_vec_low;
    std::vector<vT> val_vec_low;
    std::vector<iT> row_unique_low;

    std::vector<iT> row_vec_high;
    std::vector<iT> col_vec_high; 
    std::vector<vT> val_vec_high; 
    std::vector<iT> row_unique_high;

    iT i_nrows = adj->nrows();

    for (iT ri = 0; ri < i_nrows; ri++) {
        nT ei = adj->offset_ptr()[ri];
        nT ej = adj->offset_ptr()[ri + 1];

        if ((ej - ei) <= degree_threshold) {
            row_unique_low.push_back(ri);
            for (nT e = ei; e < ej; e++) {  
                row_vec_low.push_back(ri);
                col_vec_low.push_back(adj->ids_ptr()[e]);
                val_vec_low.push_back(adj->vals_ptr()[e]);
            }
        } else {
            row_unique_high.push_back(ri);
            for (nT e = ei; e < ej; e++) {  
                row_vec_high.push_back(ri);
                col_vec_high.push_back(adj->ids_ptr()[e]);
                val_vec_high.push_back(adj->vals_ptr()[e]);
            }
        }
    }

    int low_nrows = row_unique_low.size();
    int high_nrows = row_unique_high.size();
    int low_vals = val_vec_low.size();
    int high_vals = val_vec_high.size();

    iT *row_low = (iT *) aligned_alloc(64, (low_vals) * sizeof(iT));
    std::copy(row_vec_low.begin(), row_vec_low.end(), row_low);
    iT *col_low = (iT *) aligned_alloc(64, (low_vals) * sizeof(iT));
    std::copy(col_vec_low.begin(), col_vec_low.end(), col_low);
    vT *val_low = (vT *) aligned_alloc(64, (low_vals) * sizeof(vT));
    std::copy(val_vec_low.begin(), val_vec_low.end(), val_low);
    iT *rowids_low = (iT *) aligned_alloc(64, (low_nrows) * sizeof(iT));
    std::copy(row_unique_low.begin(), row_unique_low.end(), rowids_low);

    iT *row_high = (iT *) aligned_alloc(64, (high_vals) * sizeof(iT));
    std::copy(row_vec_high.begin(), row_vec_high.end(), row_high);
    iT *col_high = (iT *) aligned_alloc(64, (high_vals) * sizeof(iT));
    std::copy(col_vec_high.begin(), col_vec_high.end(), col_high);
    vT *val_high = (vT *) aligned_alloc(64, (high_vals) * sizeof(vT));
    std::copy(val_vec_high.begin(), val_vec_high.end(), val_high);
    iT *rowids_high = (iT *) aligned_alloc(64, (high_nrows) * sizeof(iT));
    std::copy(row_unique_high.begin(), row_unique_high.end(), rowids_high);

    adj_low->build(i_nrows, i_nrows, low_vals, row_low, col_low, val_low, CSRC_TYPE::CSR);
    adj_low->set_row_ids(rowids_low);
    adj_low->set_urows(low_nrows);

    adj_high->build(i_nrows, i_nrows, high_vals, row_high, col_high, val_high, CSRC_TYPE::CSR);
    adj_high->set_row_ids(rowids_high);
    adj_high->set_urows(high_nrows);
}


#endif //COBRA_SPMM_GRAPHGEN_H