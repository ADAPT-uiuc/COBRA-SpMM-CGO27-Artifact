#ifndef _GROUP_BLOCK_H
#define _GROUP_BLOCK_H

#include "csrc_matrix.h"
#include <cuda_bf16.h>

// ============================================================================
// NOTE (2026-07-23, 64-bit materialization sizing) -- NEW ADDITION.
// The materialized dense-TC block storage size is (blockSizeX * blockSizeY *
// numBlocks) cells. For dense-heavy / low-threshold allocations this exceeds
// INT_MAX (2.147e9), which used to overflow the 32-bit `int dataSize()` and the
// int-typed host allocations -> segfault BEFORE reaching a real GPU OOM (seen
// on Reddit at block_density>=~110, threshold~1/110). dataSize()/metaSize() and
// the host block buffers are now `long long` / 64-bit so the true GPU-memory
// OOM boundary (Reddit ~block_density 1830, ~94GB) is reachable & testable.
// If you are debugging a materialization-size / OOM issue, this widening is the
// relevant change. Mirror in group_block_bf16.h and preprocessing.h (vals_tc).
// TODO: SpTCGroup::initSimple per-block index arithmetic below is still int;
//       audit it too if the 2:4 SpTC path is exercised at this scale.
// ============================================================================

class GroupBase {
public:
    int blockSizeX_;
    int blockSizeY_;
    int numBlocks_;
    int numBlockGroups_;

    ///  The sizes of these arrays are going to be determined 
    // Coordinates in the matrix representation
    int* ix_; 
    int* iy_;
    int* offsets_;
    float* data_;

    GroupBase(){}

    /// @brief 
    /// @param ix - Starting Xs 
    /// @param iy - Starting Ys
    /// @param offsets - Offsets of the group blocks
    /// @param blockSizeX 
    /// @param blockSizeY 
    /// @param numBlocks - Total number of blocks
    /// @param numBlockGroups - Number of row groups
    GroupBase(int* ix, int* iy, int* offsets, int blockSizeX, int blockSizeY, int numBlocks, int numBlockGroups){
        this->blockSizeX_ = blockSizeX;
        this->blockSizeY_ = blockSizeY;
        this->offsets_ = offsets;
        this->numBlocks_ = numBlocks;
        this->numBlockGroups_ = numBlockGroups;

        ix_ = ix;
        iy_ = iy;
    }

   void setX(int blockNum, int lx){
        ix_[blockNum] = lx;
    }
    void setY(int blockNum, int ly){
        iy_[blockNum] = ly;
    }
    int getX(int blockNum){
        return ix_[blockNum];
    }
    int getY(int blockNum){
        return iy_[blockNum];
    }
    int* x_ptr(){
        return ix_;
    }
    int* y_ptr(){
        return iy_;
    }
    int* offset_ptr(){
        return offsets_;
    }
    

    // Return the total number of blocks
    int nblocks(){
        return numBlocks_;
    }
    int ngroups(){
        return numBlockGroups_;
    }
    // Return block size
    int xSize(){
        return blockSizeX_;
    }
    int ySize(){
        return blockSizeY_;
    }
    float* data(){
        return data_;
    }

    virtual void initSimple(){}
    virtual long long dataSize(){ return 0; }  // 64-bit: see NOTE at top
};

class TCGroup: public GroupBase {
public:
    TCGroup(int* ix, int* iy, int* offsets, int blockSizeX, int blockSizeY, int numBlocks, int numBlockGroups): GroupBase(ix, iy, offsets, blockSizeX, blockSizeY, numBlocks, numBlockGroups){
        data_ = (float *) aligned_alloc(64, ((long long)blockSizeX * blockSizeY * numBlocks) * sizeof(float));  // 64-bit: see NOTE
    }
    TCGroup(int* ix, int* iy, int* offsets, int blockSizeX, int blockSizeY, int numBlocks, int numBlockGroups, float* data): GroupBase(ix, iy, offsets, blockSizeX, blockSizeY, numBlocks, numBlockGroups){
        data_ = data;
    }


    TCGroup(){}

    void initSimple(){
        std::fill_n(data_, (long long)blockSizeX_ * blockSizeY_ * numBlocks_, 1);
    }

    long long dataSize(){  // 64-bit: see NOTE at top
        return (long long)blockSizeX_ * blockSizeY_ * numBlocks_;
    }
};

class SpTCGroup: public GroupBase {
public:
    // Non-zero positions of the block
    int* ids_;
    // Each row contains multiple metadata vals to make up the row, then more of that to make up the full matrix
    uint32_t* metadata_;

    // TODO: Assume an even blocksize for now
    SpTCGroup(int* ix, int* iy, int* offsets, int blockSizeX, int blockSizeY, int numBlocks, int numBlockGroups): GroupBase(ix, iy, offsets, blockSizeX, blockSizeY, numBlocks, numBlockGroups){
        data_ = (float *) aligned_alloc(64, ((long long)(blockSizeY/2) * blockSizeX * numBlocks) * sizeof(float));      // 64-bit: see NOTE
        ids_ = (int *) aligned_alloc(64, ((long long)(blockSizeY/2) * blockSizeX * numBlocks) * sizeof(int));
        // The number of elements should be number of (16 value sub-blocks to make up a full blockSize dim) * rows (i.e. blockSize)
        metadata_ = (uint32_t *) aligned_alloc(64, ((long long)(blockSizeY/16) * blockSizeX * numBlocks) * sizeof(uint32_t));
    }

    SpTCGroup(){}

    long long dataSize(){  // 64-bit: see NOTE at top
        return (long long)(blockSizeY_/2) * blockSizeX_ * numBlocks_;
    }
    long long metaSize(){  // 64-bit: see NOTE at top
        return (long long)(blockSizeY_/16) * blockSizeX_ * numBlocks_;
    }

    void initSimple(){  
        std::fill_n(data_, (blockSizeY_/2) * blockSizeX_ * numBlocks_, 1);
        // i for iterating rows
        // j for iterating cols
        int miniBlockSize =  blockSizeY_/16;
        int blockOffsetIds = (blockSizeY_/2) * blockSizeX_ ;
        int blockOffsetMeta = (blockSizeY_/16) * blockSizeX_;
        #pragma omp parallel for
        for (int bi = 0; bi < numBlocks_; bi++){
            int lx = ix_[bi];
            int ly = iy_[bi];

            for (int i = 0; i < blockSizeX_; i++){
                int i_mod = i % 2;
                for (int j = 0; j < blockSizeY_ / 2; j++){
                    ids_[blockOffsetIds * bi + i * (blockSizeY_/2) + j] = ly + (2 * j + i_mod);
                }
                // Add by row
                for (int k = 0; k < miniBlockSize; k++){
                    if (i%2 == 0){
                        // 1110 1110 1110 1110 1110 1110 1110 1110
                        metadata_[blockOffsetMeta * bi + i * miniBlockSize + k] = 4008636142;
                    } else {
                        // 0100  0100 0100 0100 0100 0100 0100 0100
                        metadata_[blockOffsetMeta * bi + i * miniBlockSize + k] = 1145324612;
                    }
                } 
            }
        }
        
    }

    uint32_t getMetadata(int blockNum, int i_row, int j_block){
        return metadata_[blockNum * (blockSizeY_/16) * blockSizeX_ + i_row * (blockSizeY_/16) + j_block];
    }
};


#endif // _GROUP_BLOCK_H