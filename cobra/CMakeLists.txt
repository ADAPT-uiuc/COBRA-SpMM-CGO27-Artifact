cmake_minimum_required(VERSION 3.24 FATAL_ERROR)
project(cobra_spmm LANGUAGES CUDA CXX)

# H100: 90a (wgmma/TMA kernels need the arch-specific target).
# A100: 80. Builds the wmma TC kernel (src/tc_wmma.cuh) in place of the wgmma/TMA one;
# everything else is the same source.
set(COBRA_ARCH "90a" CACHE STRING "CUDA architecture (90a = H100, 80 = A100)")
set(CMAKE_CUDA_ARCHITECTURES ${COBRA_ARCH})
if(COBRA_ARCH MATCHES "^9")
  set(COBRA_HOPPER ON)
else()
  set(COBRA_HOPPER OFF)
  add_compile_definitions(COBRA_TC_WMMA)
endif()
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)

find_package(OpenMP REQUIRED)
find_package(CUDAToolkit REQUIRED)

# Same device and host flags as the builds behind the paper's numbers.
add_compile_options(--expt-relaxed-constexpr --expt-extended-lambda --use_fast_math
                    -Xcompiler=-fopenmp -w -O3 -Xcompiler=-fPIE
                    -Xcompiler=-Wno-psabi -Xcompiler=-fno-strict-aliasing)
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
link_libraries(CUDA::cudart CUDA::cusparse CUDA::cublas CUDA::cuda_driver
               OpenMP::OpenMP_CXX pthread m dl)

# COBRA kernels: one executable per (precision, TC block size, TC accumulator).
# Arguments: <matrix_dir/> <iters> <cols_per_tile> <degree_threshold> <block_density> <block_skip>
add_executable(e_cobra_FP16          eval_cuda_param_FP16.cu)
add_executable(e_cobra_FP16_B64      eval_cuda_param_FP16_B64.cu)
add_executable(e_cobra_A16_FP16      eval_cuda_param_A16_FP16.cu)
add_executable(e_cobra_A16_FP16_B64  eval_cuda_param_A16_FP16_B64.cu)
add_executable(e_cobra_BF16          eval_cuda_param_BF16.cu)
add_executable(e_cobra_BF16_B64      eval_cuda_param_BF16_B64.cu)

# cuSPARSE baselines (CSR SpMM, ALG2 and ALG3).
add_executable(e_cusparse_a2_FP16 eval_cusparse_param_A2_FP16.cu)
add_executable(e_cusparse_a3_FP16 eval_cusparse_param_A3_FP16.cu)
add_executable(e_cusparse_a2_BF16 eval_cusparse_param_A2_BF16.cu)
add_executable(e_cusparse_a3_BF16 eval_cusparse_param_A3_BF16.cu)

# Calibration (Sec. 4.2.2) and the tuner (Algorithms 1 and 2).
add_executable(cobra_calib cobra_calibration.cu)
add_executable(cobra_tune  cobra_tune.cu)

# Approximate GPU Louvain reordering: writes Adj_src/Adj_dst/perm.npy.
add_executable(reorder_native reorder_native.cu)

# Exhaustive search space for the Pareto frontier (Fig. 9). H100 only: its kernels are
# wgmma/TMA, and Fig. 9 is an H100 experiment.
if(COBRA_HOPPER)
  add_executable(pareto_sweep pareto_sweep.cu)
endif()

# Ablations: CSR vs COO/ELL (Sec. 6.6), per-row check of Eq. 2, and the fp32 CSR iteration
# time used for the preprocessing-cost comparison.
add_executable(e_csr_formats  eval_csr_formats.cu)
add_executable(eq2_perrow     eq2_perrow.cu)
add_executable(csr_f32_graph  csr_f32_graph.cu)
