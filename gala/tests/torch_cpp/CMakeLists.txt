cmake_minimum_required(VERSION 3.24 FATAL_ERROR)
project(gala_cobra LANGUAGES CUDA CXX)

# GALA's GCN (Section 6.4): the fp32 GALA baseline and the GCN with per-layer COBRA error
# budgets (bf16 and fp16). Built against libtorch 2.11.0+cu130 (Torch_DIR / CMAKE_PREFIX_PATH).
find_package(Torch REQUIRED)
# libtorch ignores CMAKE_CUDA_ARCHITECTURES (Caffe2/public/cuda.cmake) and auto-detects the
# H100 as plain 9.0, injecting "-gencode arch=compute_90,code=sm_90". That extra pass rejects
# wgmma (the Tensor-Core kernels need sm_90a), so drop it from both places the flag can live.
list(REMOVE_ITEM CUDA_NVCC_FLAGS "-gencode" "arch=compute_90,code=sm_90")
string(REPLACE "-gencode arch=compute_90,code=sm_90" "" CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}")

find_package(OpenMP REQUIRED)
set(COBRA_ARCH "90a" CACHE STRING "CUDA architecture")
set(CMAKE_CUDA_ARCHITECTURES ${COBRA_ARCH})
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)

link_libraries("${TORCH_LIBRARIES}" cudart cusparse cublas cuda OpenMP::OpenMP_CXX pthread m dl)
add_compile_options(--expt-relaxed-constexpr --expt-extended-lambda --use_fast_math
                    -Xcompiler=-fopenmp -w -O3 -Xcompiler=-fPIE
                    -Xcompiler=-Wno-psabi -Xcompiler=-fno-strict-aliasing)
add_compile_definitions(GALA_TORCH GN_1 PT_0 ST_0 A_ALLOC)

# fp32 GALA baseline, SpMM kernels launched on the current PyTorch stream. (The original
# gala_tile_tir_op launches on unsynchronised private streams, and the consumer can read a
# partially aggregated result.)
add_executable(gala_tile_tir_op_sync npy_gcn_model_col_tile_tir_op_sync.cu)
# GCN with per-layer COBRA error budgets: bf16 kernels, and the same source with fp16 kernels.
add_executable(gala_cobra_gcn npy_gcn_model_cobra.cu)
add_executable(gala_cobra_gcn_fp16 npy_gcn_model_cobra.cu)
target_compile_definitions(gala_cobra_gcn_fp16 PRIVATE COBRA_FP16)
