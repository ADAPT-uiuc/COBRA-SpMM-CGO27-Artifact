#ifndef _BLOCK_MATRIX_H
#define _BLOCK_MATRIX_H

#include "csrc_matrix.h"

class BlockBase {
public:
    // Coordinates in the matrix representation
    int ix_; 
    int iy_; 

    int blockSize_;
    float* data_;

    BlockBase(int ix, int iy, int blockSize){
        ix_ = ix;
        iy_ = iy;
        blockSize_ = blockSize;
    }

    // Return x coordinates
    int x(){
        return ix_;
    }
    // Return y coordinates
    int y(){
        return iy_;
    }
    // Return block size
    int size(){
        return blockSize_;
    }
    float* data(){
        return data_;
    }

    virtual void initSimple(){}
};

class TCBlock: public BlockBase {
public:
    TCBlock(int ix, int iy, int blockSize): BlockBase(ix, iy, blockSize){
        data_ = (float *) aligned_alloc(64, (blockSize * blockSize) * sizeof(float));
    }

    void initSimple(){
        data_ = std::fill_n(data_, blockSize_* blockSize_, 1);
    }
};

class SpTCBlock: public BlockBase {
public:
    // Non-zero positions of the block
    int* ids_;
    // Each row contains multiple metadata vals to make up the row, then more of that to make up the full matrix
    uint32_t* metadata_;

    // TODO: Assume an even blocksize for now
    SpTCBlock(int ix, int iy, int blockSize): BlockBase(ix, iy, blockSize){
        data_ = (float *) aligned_alloc(64, ((blockSize/2) * blockSize) * sizeof(float));
        ids_ = (int *) aligned_alloc(64, ((blockSize/2) * blockSize) * sizeof(int));
        // The number of elements should be number of (16 value sub-blocks to make up a full blockSize dim) * rows (i.e. blockSize)
        metadata_ = (uint32_t *) aligned_alloc(64, ((blockSize/16) * blockSize) * sizeof(uint32_t));
    }

    void initSimple(){  
        data_ = std::fill_n(data_, blockSize_ / 2, 1);
        // i for iterating rows
        // j for iterating cols
        int miniBlcoks =  blockSize_ / 16;
        #pragma omp parallel for
        for (int i = 0; i < blockSize_; i++){
            int i_mod = i % 2;
            for (int j = 0; j < blockSize_ / 2; j++){
                ids_[i * (blockSize_/2) + j] = iy_ + (2 * j + i_mod);
            }
            // Add by row
            for (int k = 0; k < miniBlcoks; k++){
                if (i%2 == 0){
                    // 1110 1110 1110 1110 1110 1110 1110 1110
                    metadata_[i * miniBlcoks + k] = 4008636142;
                } else {
                    // 0100  0100 0100 0100 0100 0100 0100 0100
                    metadata_[i * miniBlcoks + k] = 1145324612;
                }
            } 
        }
    }

    uint32_t getMetadata(int i_row, int j_block){
        return metadata_[i_row * (blockSize_/16) + j_block];
    }
};

class CSRBlock: public BlockBase {
public:
    int* ids_;
    int* offsets_;

    CSRBlock(int ix, int iy, int blockSize): BlockBase(ix, iy, blockSize){}
};


// TODO: Need to change this class to accept any CSR, not just the simple
class CSRSimpleBlock: public CSRBlock {
public:
    // Non-zero positions of the block
    int skipBlockVals_;

    // TODO: Assume an even blocksize for now
    // TODO: Eventually move skipBlockVals to somewhere else
    CSRSimpleBlock(int ix, int iy, int blockSize, int skipBlockVals): CSRBlock(ix, iy, blockSize){
        data_ = (float *) aligned_alloc(64, ((blockSize - 1 + skipBlockVals) / skipBlockVals) * sizeof(float));
        ids_ = (int *) aligned_alloc(64, ((blockSize - 1 + skipBlockVals) / skipBlockVals) * sizeof(int));
        offsets_ = (int *) aligned_alloc(64, (blockSize + 1) * sizeof(int));
        offsets_[0] = 0;
        skipBlockVals_ = skipBlockVals;
    }

    void initSimple(){  
        data_ = std::fill_n(data_, ((blockSize_ - 1 + skipBlockVals_) / skipBlockVals_), 1);
        // Initialize nnz values for the first half of the 
        int valsAdded = 0;
        for (int i = 0; i < blockSize_; i++){
            if (i%skipBlockVals_ != 0){
                continue;
            }
            ids_[valsAdded] = iy_ + i;
            valsAdded += 1;
            offsets_[i + 1] = valsAdded;
        }
    }
};

// TODO: Need to change this class to accept any CSR, not just the simple
class CSRSimpleLongBlock: public CSRBlock {
public:
    // Non-zero positions of the block
    int skipBlockVals_;
    int mergedYBlocks_;

    // TODO: Assume an even blocksize for now
    CSRSimpleLongBlock(int ix, int iy, int blockSize, int skipBlockVals, int mergedYBlocks): CSRBlock(ix, iy, blockSize){
        data_ = (float *) aligned_alloc(64, ((blockSize - 1 + skipBlockVals) / skipBlockVals) * mergedYBlocks * sizeof(float));
        ids_ = (int *) aligned_alloc(64, ((blockSize - 1 + skipBlockVals) / skipBlockVals) * mergedYBlocks * sizeof(int));
        offsets_ = (int *) aligned_alloc(64, (blockSize + 1) * sizeof(int));
        offsets_[0] = 0;
        skipBlockVals_ = skipBlockVals;
        mergedYBlocks_ = mergedYBlocks;
    }

    void initSimple(){  
        data_ = std::fill_n(data_, ((blockSize_ - 1 + skipBlockVals_) / skipBlockVals_) * mergedYBlocks_, 1);
        // Initialize nnz values for the first half of the 
        int valsAdded = 0;
        for (int i = 0; i < blockSize_; i++){
            if (i%skipBlockVals_ != 0){
                continue;
            }

            for (int j = 0; j < mergedYBlocks_; j++){
                ids_[valsAdded] = iy_ + j*blockSize_ + i;
                valsAdded += 1;
            }
            offsets_[i + 1] = valsAdded;
        }
    }
};

#endif // _BLOCK_MATRIX_H