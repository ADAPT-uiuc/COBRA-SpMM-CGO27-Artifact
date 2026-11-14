// GCN with per-layer COBRA error budgets, CUDA-core + Tensor-Core, bf16 or fp16.
//
// Seeded from npy_gcn_model_col_tile_tir_op_z16.cu, preserving its 2-layer
// fc1 -> SpMM -> relu -> SpMM -> fc2 structure so results stay comparable to
// Section 6.4 / Figure 8. Differences from the seed:
//
//   1. The 16-bit CSR SpMM accumulates into C with += instead of overwriting,
//      so the per-column-segment launches sum. The seed stored, which meant
//      that with segments > 1 only the last column segment survived.
//
//   2. COBRA's error knob is exposed: rows with degree < degree_threshold
//      accumulate in 16 bits, the rest in fp32 (Algorithm 2's cudaAcc, ported
//      from COBRA-SpMM/src/kernels.cu:1684 / :1838).
//
//   3. Each layer takes its own budget at run time (--budgets n1,n2).
//
//   4. The Tensor-Core path is wired in: createBlocksStripPar splits the graph
//      into dense TC blocks plus a CSR residue, the wgmma/TMA kernel runs on a
//      side stream while the CSR residue runs on the PyTorch stream, and the
//      two partials are merged.
//
//   5. Precision is chosen at compile time: bf16 by default, fp16 with
//      COBRA_FP16 (target gala_cobra_gcn_fp16). fp16 additionally has COBRA's
//      16-bit TC accumulator (tc_a16) and the numerics needed to train in a
//      format whose range tops out at 65504: loss scaling, per-layer SpMM
//      activation scales, a calibration pass, fp32 master weights, and an
//      opt-in overflow guard. With their defaults the bf16 build is unchanged.
//
//   6. Two execution plans, chosen per layer, mirroring cobra_tune's emitFor:
//      budget 0 is its error threshold 0 -- CSR only, no TCs, no column
//      partitioning, fp32 accumulation -- and budget >= 1 is the tuned plan
//      (TCs plus column partitioning) at that degree_threshold. Threshold 0 is
//      a separate plan rather than degree_threshold 1 because partitioning is
//      itself an error source: each segment's partial sum is stored in 16 bits
//      before the segments combine, and at equal width the TC path is never
//      more accurate than CSR. Full-width CSR is what reaches the exhaustive
//      sweep's error floor.
//
// Kernels launch on the current PyTorch stream rather than a privately created
// one; the TC side stream is ordered against it with events.

#include "kernels.cu"
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include <limits>
#include <cmath>
#include <cuda.h>
#include <cuda/barrier>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <sstream>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Precision selection. The TC headers are precision-generic and key off
// BFLOAT16 / PFLOAT16 and floatX, so these must precede them.
// ---------------------------------------------------------------------------
#if defined(COBRA_FP16)
#define PFLOAT16
typedef __half floatX;
typedef __half2 floatX2;
typedef at::Half atX;
static const auto kTorchX = torch::kFloat16;
static const char *kPrecName = "fp16";
static const double kXMax = 65504.0;
static const double kXMinNormal = 6.1035156e-05; // 2^-14
#define X2_ZERO() __half2half2((__half)0.0f)
#define X2_ADD(a, b) __hadd2(a, b)
#define X2_TO_F2(v) __half22float2(v)
#define F_TO_X(v) __float2half(v)
#else
#define BFLOAT16
typedef __nv_bfloat16 floatX;
typedef __nv_bfloat162 floatX2;
typedef at::BFloat16 atX;
static const auto kTorchX = torch::kBFloat16;
static const char *kPrecName = "bf16";
static const double kXMax = 3.3895313892515355e38;
static const double kXMinNormal = 1.1754944e-38;
#define X2_ZERO() __bfloat162bfloat162((__nv_bfloat16)0.0f)
#define X2_ADD(a, b) __hadd2(a, b)
#define X2_TO_F2(v) __bfloat1622float2(v)
#define F_TO_X(v) __float2bfloat16(v)
#endif

using barrier = cuda::barrier<cuda::thread_scope_block>;
namespace cde = cuda::device::experimental;

typedef int ind1_t;
typedef int ind2_t;
typedef long lab_t;
typedef float val_t;
typedef int mask_load_t;
typedef bool mask_t;

typedef DenseMatrix<ind1_t, ind2_t, val_t> DM;
typedef DenseMatrix<ind1_t, ind2_t, lab_t> DL;
typedef DenseMatrix<ind1_t, ind2_t, mask_load_t> DBL;
typedef DenseMatrix<ind1_t, ind2_t, mask_t> DB;
typedef CSRCMatrix<ind1_t, ind2_t, val_t> SM;

// wgmma / TMA machinery, SMem, tc<> (fp32 accumulator), allocate_tensorMap.
// Copied verbatim from COBRA-SpMM/src/pareto_kernels_acc32.cuh.
#include "../../src/tc/pareto_kernels_acc32.cuh"
#if defined(COBRA_FP16)
// tc_a16 (16-bit accumulator). Shares SMem / warpgroup_* with the acc32 header
// and exists only for fp16. Copied from COBRA-SpMM/src/pareto_kernels_acc16.cuh.
#include "../../src/tc/pareto_kernels_acc16.cuh"
#endif
// transpose_map_cvt, inplace_addT_map_f32 (fp32 TC-partial merge).
#include "../../src/tc/tc_merge_f32.cuh"
#include "../../src/tc/preprocessing_gpu.cuh"

int global_nrows;
bool global_is_directed;
// Number of GCN layers (== SpMMs); set from --layers before anything is sized.
int g_num_layers = 2;

// Budget 0 is cobra_tune's error threshold 0: the precise plan. Any budget
// >= 1 selects the tuned plan with that degree_threshold; 1 accumulates every
// row in fp32 there, and anything above the max per-segment row degree
// accumulates every row in 16 bits.
static const int kBudgetMostPrecise = 0;
static const int kBudgetFastest = (1 << 30);

// ---------------------------------------------------------------------------
// Numerics: SpMM activation scales, loss scaling, overflow guard
// ---------------------------------------------------------------------------

// A 16-bit SpMM stores A*x before the post-normalisation D^-1/2 shrinks it, so
// a hub row could overflow the format even though the normalised result fits.
// Layer l therefore computes z = A (x / s_l) and the model multiplies by
// (D^-1/2 * s_l) instead of D^-1/2: the product is exactly D^-1/2 A x for a
// power-of-two s_l, save for underflow of entries pushed below the format's
// smallest normal value, which is why s_l is chosen as small as possible.
// The backward of z is A^T (g_z / s_l), where the s_l cancels the one folded
// into the post-normalisation, so the gradient is unchanged too.
struct Numerics
{
    std::vector<double> scale; // per-layer SpMM activation scale
    double lossScale = 1.0;
    bool guard = false;   // detect non-finite values and skip the step
    bool dynamic = true;  // on overflow, raise s_l / lower the loss scale
    std::vector<torch::Tensor> fwdOverflow; // per-layer device-side flags
    int skipped = 0;
};
static Numerics g_num;

// Magnitudes observed by the fp32 calibration pass.
struct ProbeStats
{
    double inMax = 0, outMax = 0;         // SpMM input, SpMM output (A x)
    double gradInMax = 0, gradOutMax = 0; // upstream grad, A^T g
    double gradUnder = 0;                 // fraction of nonzero grads below min normal
};
static std::vector<ProbeStats> g_probe;

// Oversmoothing diagnostics, recorded per layer by forward_fp32 when enabled.
//   dirichlet: 1 - <X, A_hat X> / <X, X>, the Rayleigh quotient of the
//              normalised Laplacian. 0 means every node equals its neighbours
//              (fully smoothed); larger means the representation still varies
//              across edges.
//   align:     || mean of the row-normalised representations ||^2, in [0,1].
//              1 means every node points in the same direction.
//   rownorm:   mean L2 norm of a node's representation.
struct SmoothStats { double dirichlet = 0, align = 0, rownorm = 0; };
static std::vector<SmoothStats> g_smooth;
static bool g_smooth_record = false;
// The stats above cost a full-tensor max reduction plus a device sync per SpMM
// call. That is nothing for a one-off calibration pass, but it dominates an
// fp32 training loop, which reuses the same autograd node. Off during training.
static bool g_probe_record = true;
struct StageStats
{
    double fc1Max = 0, logitMax = 0, logitGradMax = 0, logitGradUnder = 0;
};
static StageStats g_stage;

static double pow2_at_least(double v)
{
    if (!(v > 1.0))
    {
        return 1.0;
    }
    return std::pow(2.0, std::ceil(std::log2(v)));
}

static double pow2_at_most(double v)
{
    if (!(v >= 1.0))
    {
        return 1.0;
    }
    return std::pow(2.0, std::floor(std::log2(v)));
}

// Fraction of nonzero entries of t whose magnitude lies below the format's
// smallest normal value, i.e. that would underflow or lose most of their
// precision if stored in the 16-bit type.
static double underflow_fraction(const torch::Tensor &t)
{
    auto a = torch::abs(t.to(torch::kFloat));
    auto nz = (a > 0).sum().item<double>();
    if (nz == 0)
    {
        return 0.0;
    }
    auto under = ((a > 0) & (a < kXMinNormal)).sum().item<double>();
    return under / nz;
}

// ---------------------------------------------------------------------------
// Helper kernels COBRA has but GALA's kernels.cu does not
// ---------------------------------------------------------------------------

// From COBRA-SpMM/src/kernels.cu:2340. Gathers the active rows of B (indexed by
// mapR) and writes them transposed into a colFact-strided buffer.
template <typename T>
__global__ void transpose_map_g(const T *in, T *out, int m, int n, int colFact,
                                int *mapR)
{
    int ri = blockIdx.x;
    int ro = mapR[ri];
    int ci = threadIdx.x;
    int idxI = ro * blockDim.x + ci;
    int idxO = ci * colFact + ri;
    if (idxO < (colFact * n))
    {
        out[idxO] = in[idxI];
    }
}

// From COBRA-SpMM/src/kernels.cu:2363/:2372. 64-bit n: the materialized TC
// block buffer can exceed INT_MAX at low TC thresholds.
__global__ void f32_to_x_kernel_g(const float *in, floatX *out, long long n)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        out[idx] = F_TO_X(in[idx]);
    }
}

// From COBRA-SpMM/src/kernels.cu:222. 16-bit merge, used with the 16-bit TC
// accumulator, whose partial gains nothing from an fp32 buffer.
template <typename T>
__global__ void __launch_bounds__(256)
    inplace_addT_map16_g(T *a, const T *b, int mA, int mB, int *mapR)
{
    int tx = blockIdx.x;
    int ty = threadIdx.x;
    if (tx < mB)
    {
        int idx = mapR[tx] * blockDim.x + ty;
        a[idx] = a[idx] + b[ty * mB + tx];
    }
}

// ---------------------------------------------------------------------------
// 16-bit CSR SpMM with a per-row accumulator split
// ---------------------------------------------------------------------------

// Ported from COBRA-SpMM/src/kernels.cu:1684 (bf16) and :1838 (fp16),
// specialised to a_val == 1: the caller does adj.set_all(1) and applies GCN
// normalisation outside the kernel, so every stored matrix value is exactly
// one. Multiplying by one is exact in both branches, so dropping the multiply
// is bit-identical to COBRA's general form.
//
// Rows shorter than colLim accumulate in 16 bits; longer rows accumulate in
// fp32 and round once on the way out. Both branches use += so that the
// caller's per-segment launches sum into C and the TC partial can be merged.
extern "C" __global__ void __launch_bounds__(256)
    default_function_kernel256_x_dyn(floatX *__restrict__ C,
                                     int *__restrict__ J_indptr_data,
                                     floatX *__restrict__ B,
                                     int *__restrict__ J_indices_data,
                                     int nrows, int dcols, int colLim)
{
    const int row = (((int)blockIdx.x) * 8) + ((int)threadIdx.y);
    if (row >= nrows)
    {
        return;
    }

    const int base = J_indptr_data[row];
    const int jlim = J_indptr_data[row + 1] - base;

    // Each thread owns 8 columns of a 256-wide strip, as 4 pairs.
    const int lane = (((int)blockIdx.y) * 256) + (((int)threadIdx.x) * 2);
    const int cbase = (row * dcols) + lane;
    const int off[4] = {0, 64, 128, 192};

    if (jlim < colLim)
    {
        floatX2 acc[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            acc[k] = X2_ZERO();
        }

        for (int j = 0; j < jlim; ++j)
        {
            const int brow = (J_indices_data[j + base] * dcols) + lane;
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const floatX2 b =
                    *reinterpret_cast<const floatX2 *>(B + brow + off[k]);
                acc[k] = X2_ADD(acc[k], b);
            }
        }

#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            C[cbase + off[k]] += acc[k].x;
            C[cbase + off[k] + 1] += acc[k].y;
        }
    }
    else
    {
        float acc[8];
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            acc[k] = 0.0f;
        }

        for (int j = 0; j < jlim; ++j)
        {
            const int brow = (J_indices_data[j + base] * dcols) + lane;
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const float2 b = X2_TO_F2(
                    *reinterpret_cast<const floatX2 *>(B + brow + off[k]));
                acc[2 * k] += b.x;
                acc[2 * k + 1] += b.y;
            }
        }

#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            C[cbase + off[k]] += F_TO_X(acc[2 * k]);
            C[cbase + off[k] + 1] += F_TO_X(acc[2 * k + 1]);
        }
    }
}

// ---------------------------------------------------------------------------
// Execution plans
// ---------------------------------------------------------------------------

// A column-tiled CSR on the device plus how to run it. The precise plan is the
// whole graph in a single full-width segment with no TCs; the tuned plan is the
// CSR residue left after TC blocking, tiled at cols_per_tile. The graph is the
// same in every layer and every direction, so each plan is built once.
struct SpmmPlan
{
    torch::Tensor offs, cols; // device
    torch::Tensor bounds;     // host: read per segment on launch
    int segments = 0;
    bool tc = false;          // merge the Tensor-Core partial
};

// Everything the TC path needs that is constant across SpMM calls.
struct TCContext
{
    bool enabled = false;
    int bm = 64; // 64 (NUM_THREADS 128) or 128 (NUM_THREADS 256)
    int compRows = 0, compCols = 0, compRowsPad = 0, numk4bl = 0;
    int numDenseBlocks = 0, numDenseGroups = 0;
    int n = 256;

    floatX *dATC = nullptr;  // materialized TC blocks
    floatX *dBT = nullptr;   // compacted + transposed B
    float *dCT32 = nullptr;  // TC partial, fp32 accumulator
    floatX *dCT16 = nullptr; // TC partial, 16-bit accumulator (fp16 only)

    int *xCoords = nullptr, *yCoords = nullptr, *tcOffsets = nullptr;
    int *mapRowsD = nullptr, *mapColsD = nullptr;

    CUtensorMap *mapA = nullptr, *mapB = nullptr;

    cudaStream_t stream = nullptr;
    cudaEvent_t readyForTC = nullptr, tcDone = nullptr;
};

static TCContext g_tc;

template <int BM, int NT>
static void tc_set_attribute()
{
    constexpr int BN = 256, BK = 64;
    constexpr int WM = 64, WN = 256, WK = 16;
    constexpr size_t sMemSize = sizeof(SMem<BM, BN, BK>);
    CUDA_CHECK(cudaFuncSetAttribute(tc<BM, BN, BK, WM, WN, WK, NT>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    sMemSize));
#if defined(COBRA_FP16)
    CUDA_CHECK(cudaFuncSetAttribute(tc_a16<BM, BN, BK, WM, WN, WK, NT>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    sMemSize));
#endif
}

template <int BM, int NT>
static void tc_launch(int acc, int groups, cudaStream_t stream)
{
    constexpr int BN = 256, BK = 64;
    constexpr int WM = 64, WN = 256, WK = 16;
    constexpr size_t sMemSize = sizeof(SMem<BM, BN, BK>);
#if defined(COBRA_FP16)
    if (acc == 16)
    {
        tc_a16<BM, BN, BK, WM, WN, WK, NT><<<groups, NT, sMemSize, stream>>>(
            g_tc.dCT16, g_tc.mapA, g_tc.mapB, g_tc.compRowsPad, g_tc.n,
            g_tc.compCols, g_tc.xCoords, g_tc.yCoords, g_tc.tcOffsets);
        return;
    }
#endif
    tc<BM, BN, BK, WM, WN, WK, NT><<<groups, NT, sMemSize, stream>>>(
        g_tc.dCT32, g_tc.mapA, g_tc.mapB, g_tc.compRowsPad, g_tc.n,
        g_tc.compCols, g_tc.xCoords, g_tc.yCoords, g_tc.tcOffsets);
}

// ---------------------------------------------------------------------------
// The 16-bit SpMM the model calls
// ---------------------------------------------------------------------------

torch::Tensor gather_forward_gcn_x(torch::Tensor input_dense,
                                   torch::Tensor offset_graph,
                                   torch::Tensor columns_graph,
                                   torch::Tensor bounds, int nrows, int segments,
                                   int degree_threshold, int tc_acc, bool use_tc)
{
    auto full_iden = input_dense.numel();
    auto dcols = full_iden / nrows;
    const bool tcOn = use_tc && g_tc.enabled;

    // The CSR kernel computes gridDim.y = dcols / 256 and has no remainder
    // path, so a width below 256 would launch an empty grid and a non-multiple
    // would silently drop the tail columns.
    TORCH_CHECK(dcols >= 256 && dcols % 256 == 0,
                "COBRA 16-bit SpMM needs a feature width that is a positive "
                "multiple of 256, got ",
                dcols);
    // transpose_map_g uses blockDim.x as B's row stride, and the TC tile width
    // BN is 256, so the TC path additionally pins the width at exactly 256.
    TORCH_CHECK(!tcOn || dcols == 256,
                "The Tensor-Core path requires a feature width of exactly 256, "
                "got ",
                dcols, "; rerun with --no-tc for other widths");

    floatX *iden_ptr =
        reinterpret_cast<floatX *>(input_dense.data_ptr<atX>());

    auto options = torch::TensorOptions()
                       .dtype(kTorchX)
                       .requires_grad(true)
                       .device(torch::kCUDA, 0);
    auto output_dense = torch::zeros({nrows, dcols}, options);
    floatX *oden_array = reinterpret_cast<floatX *>(output_dense.data_ptr<atX>());

    int *offset_ptr = offset_graph.data_ptr<int>();
    int *col_ptr = columns_graph.data_ptr<int>();
    int *bounds_ptr = bounds.data_ptr<int>();

    cudaStream_t main = at::cuda::getCurrentCUDAStream();

    // B changes on every call (unlike COBRA's benchmark, where it is static),
    // so the compacted transpose has to be redone here. The TMA maps are built
    // over dBT/dATC once and stay valid.
    //
    // The TC partials are deliberately not reset per call. Both tc and tc_a16
    // accumulate every block of a row-group into their local d and then
    // *store* (C = d, pareto_kernels_acc32.cuh:544, pareto_kernels_acc16.cuh:136),
    // with each thread writing disjoint cells that together cover the whole
    // BM x 256 row-block. So every covered row-block is fully overwritten on
    // each call, and rows no group covers are never written and keep the zeros
    // from setup. The covered set depends only on the fixed graph.
    if (tcOn)
    {
        transpose_map_g<<<g_tc.compCols, 256, 0, main>>>(
            iden_ptr, g_tc.dBT, g_tc.compCols, (int)dcols, g_tc.numk4bl,
            g_tc.mapColsD);

        // The TC stream must not start until the transpose, issued on the
        // PyTorch stream, has finished.
        CUDA_CHECK(cudaEventRecord(g_tc.readyForTC, main));
        CUDA_CHECK(cudaStreamWaitEvent(g_tc.stream, g_tc.readyForTC, 0));

        if (g_tc.bm == 64)
        {
            tc_launch<64, 128>(tc_acc, g_tc.numDenseGroups, g_tc.stream);
        }
        else
        {
            tc_launch<128, 256>(tc_acc, g_tc.numDenseGroups, g_tc.stream);
        }
    }

    // CSR, one launch per column segment, accumulating into C.
    for (int i = 0; i < segments; i++)
    {
        int start_vals = bounds_ptr[i * 2];

        dim3 gridDim(((int)(nrows - 1) / 8) + 1, (int)dcols / 256);
        dim3 blockDim(32, 8);
        default_function_kernel256_x_dyn<<<gridDim, blockDim, 0, main>>>(
            oden_array, &offset_ptr[i * (nrows + 1)], iden_ptr,
            &col_ptr[start_vals], nrows, dcols, degree_threshold);
    }

    if (tcOn)
    {
        // Merge the TC partial back in, once the TC stream has finished.
        CUDA_CHECK(cudaEventRecord(g_tc.tcDone, g_tc.stream));
        CUDA_CHECK(cudaStreamWaitEvent(main, g_tc.tcDone, 0));

#if defined(COBRA_FP16)
        if (tc_acc == 16)
        {
            inplace_addT_map16_g<<<g_tc.compRows, 256, 0, main>>>(
                oden_array, g_tc.dCT16, nrows, g_tc.compRowsPad, g_tc.mapRowsD);
        }
        else
#endif
        {
            inplace_addT_map_f32<<<g_tc.compRows, 256, 0, main>>>(
                oden_array, g_tc.dCT32, nrows, g_tc.compRowsPad, g_tc.mapRowsD);
        }
    }

    return {output_dense};
}

// ---------------------------------------------------------------------------
// fp32 SpMM over the full graph: the degree vector, and the calibration pass
// ---------------------------------------------------------------------------

torch::Tensor gather_forward_gcn(torch::Tensor input_dense,
                                 torch::Tensor offset_graph,
                                 torch::Tensor columns_graph,
                                 torch::Tensor bounds, int nrows, int segments,
                                 bool is_directed)
{
    auto full_iden = input_dense.numel();
    auto dcols = full_iden / nrows;

    float *iden_ptr = input_dense.data_ptr<float>();
    auto options = torch::TensorOptions()
                       .dtype(torch::kFloat)
                       .requires_grad(true)
                       .device(torch::kCUDA, 0);
    auto output_dense = torch::zeros({nrows, dcols}, options);
    float *oden_array = output_dense.data_ptr<float>();

    int *offset_ptr = offset_graph.data_ptr<int>();
    int *col_ptr = columns_graph.data_ptr<int>();
    int *bounds_ptr = bounds.data_ptr<int>();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    for (int i = 0; i < segments; i++)
    {
        int start_vals = bounds_ptr[i * 2];

        if ((int)dcols / 64)
        {
            dim3 gridDim(((int)(nrows - 1) / 8) + 1, (int)dcols / 64);
            dim3 blockDim(32, 8);
            default_function_kernel64_undir<<<gridDim, blockDim, 0, stream>>>(
                oden_array, &offset_ptr[i * (nrows + 1)], iden_ptr,
                &col_ptr[start_vals], nrows, dcols);

            if ((dcols % 64) > 32)
            {
                dim3 gridDim_rem(((int)(nrows - 1) / 8) + 1, 1);
                dim3 blockDim_rem(32, 8);
                default_function_kernel32_offset_undir<<<gridDim_rem, blockDim_rem,
                                                         0, stream>>>(
                    oden_array, &offset_ptr[i * (nrows + 1)], iden_ptr,
                    &col_ptr[start_vals], nrows, dcols, ((int)dcols / 64) * 64);
                if ((dcols % 32) > 0)
                {
                    dim3 gridDim_r2(((int)(nrows - 1) / 8) + 1, 1);
                    dim3 blockDim_r2(dcols % 32, 8);
                    default_function_kernel_rem_undir<<<gridDim_r2, blockDim_r2, 0,
                                                        stream>>>(
                        oden_array, &offset_ptr[i * (nrows + 1)], iden_ptr,
                        &col_ptr[start_vals], nrows, dcols,
                        (((int)dcols / 64) * 64) + 32);
                }
            }
            else if ((dcols % 64) > 0)
            {
                dim3 gridDim_rem(((int)(nrows - 1) / 8) + 1, 1);
                dim3 blockDim_rem(dcols % 64, 8);
                default_function_kernel_rem_undir<<<gridDim_rem, blockDim_rem, 0,
                                                    stream>>>(
                    oden_array, &offset_ptr[i * (nrows + 1)], iden_ptr,
                    &col_ptr[start_vals], nrows, dcols, ((int)dcols / 64) * 64);
            }
        }
        else
        {
            if ((int)dcols / 32)
            {
                dim3 gridDim_rem(((int)(nrows - 1) / 8) + 1, (int)dcols / 32);
                dim3 blockDim_rem(32, 8);
                default_function_kernel32_undir<<<gridDim_rem, blockDim_rem, 0,
                                                  stream>>>(
                    oden_array, &offset_ptr[i * (nrows + 1)], iden_ptr,
                    &col_ptr[start_vals], nrows, dcols);
                if ((dcols % 32) > 0)
                {
                    dim3 gridDim_r2(((int)(nrows - 1) / 8) + 1, 1);
                    dim3 blockDim_r2(dcols % 32, 8);
                    default_function_kernel_rem_undir<<<gridDim_r2, blockDim_r2, 0,
                                                        stream>>>(
                        oden_array, &offset_ptr[i * (nrows + 1)], iden_ptr,
                        &col_ptr[start_vals], nrows, dcols,
                        (((int)dcols / 32) * 32));
                }
            }
            else
            {
                dim3 gridDim_rem(((int)(nrows - 1) / 8) + 1, 1);
                dim3 blockDim_rem(dcols % 32, 8);
                default_function_kernel_rem_undir<<<gridDim_rem, blockDim_rem, 0,
                                                    stream>>>(
                    oden_array, &offset_ptr[i * (nrows + 1)], iden_ptr,
                    &col_ptr[start_vals], nrows, dcols, 0);
            }
        }
    }

    return {output_dense};
}

// ---------------------------------------------------------------------------
// Autograd wrappers
// ---------------------------------------------------------------------------

// The graph the plans were built from is symmetric, so the backward of each
// SpMM is another SpMM over the same plan. It reuses its layer's plan, budget
// and accumulator, so one setting governs both directions.
class GatherForwardCobra : public torch::autograd::Function<GatherForwardCobra>
{
public:
    static torch::Tensor forward(torch::autograd::AutogradContext *ctx,
                                 torch::Tensor input_dense,
                                 torch::Tensor offset_graph,
                                 torch::Tensor columns_graph,
                                 torch::Tensor bounds, int64_t degree_threshold,
                                 int64_t tc_acc, double scale, int64_t layer,
                                 int64_t segments, int64_t use_tc)
    {
        ctx->save_for_backward({offset_graph, columns_graph, bounds});
        ctx->saved_data["degree_threshold"] = degree_threshold;
        ctx->saved_data["tc_acc"] = tc_acc;
        ctx->saved_data["scale"] = scale;
        ctx->saved_data["segments"] = segments;
        ctx->saved_data["use_tc"] = use_tc;

        torch::Tensor x = (scale != 1.0) ? input_dense.div(scale) : input_dense;
        torch::Tensor z = gather_forward_gcn_x(
            x.contiguous(), offset_graph, columns_graph, bounds, global_nrows,
            (int)segments, (int)degree_threshold, (int)tc_acc, use_tc != 0);

        // Device-side only: no synchronisation until the training loop asks.
        if (g_num.guard && layer < (int64_t)g_num.fwdOverflow.size())
        {
            g_num.fwdOverflow[layer] = torch::logical_or(
                g_num.fwdOverflow[layer],
                torch::logical_not(torch::isfinite(z).all()));
        }
        return z;
    }

    static torch::autograd::tensor_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::tensor_list grad_outputs)
    {
        auto saved = ctx->get_saved_variables();
        int degree_threshold = (int)ctx->saved_data["degree_threshold"].toInt();
        int tc_acc = (int)ctx->saved_data["tc_acc"].toInt();
        double scale = ctx->saved_data["scale"].toDouble();
        int segments = (int)ctx->saved_data["segments"].toInt();
        bool use_tc = ctx->saved_data["use_tc"].toInt() != 0;

        torch::Tensor g = grad_outputs[0];
        if (scale != 1.0)
        {
            g = g.div(scale);
        }

        return {gather_forward_gcn_x(g.contiguous(), saved[0], saved[1],
                                     saved[2], global_nrows, segments,
                                     degree_threshold, tc_acc, use_tc),
                torch::Tensor(), torch::Tensor(), torch::Tensor(),
                torch::Tensor(), torch::Tensor(), torch::Tensor(),
                torch::Tensor(), torch::Tensor(), torch::Tensor()};
    }
};

// fp32 SpMM over the full graph that records magnitudes on the way through.
// Used only by the calibration pass, never timed.
class GatherFp32Probe : public torch::autograd::Function<GatherFp32Probe>
{
public:
    static torch::Tensor forward(torch::autograd::AutogradContext *ctx,
                                 torch::Tensor input, torch::Tensor offsets,
                                 torch::Tensor cols, torch::Tensor bounds,
                                 int64_t layer, int64_t segments)
    {
        ctx->save_for_backward({offsets, cols, bounds});
        ctx->saved_data["layer"] = layer;
        ctx->saved_data["segments"] = segments;

        auto x = input.contiguous();
        auto y = gather_forward_gcn(x, offsets, cols, bounds, global_nrows,
                                    (int)segments, false);
        if (g_probe_record)
        {
            g_probe[layer].inMax = torch::abs(x).max().item<double>();
            g_probe[layer].outMax = torch::abs(y).max().item<double>();
        }
        return y;
    }

    static torch::autograd::tensor_list
    backward(torch::autograd::AutogradContext *ctx,
             torch::autograd::tensor_list grad_outputs)
    {
        auto saved = ctx->get_saved_variables();
        int layer = (int)ctx->saved_data["layer"].toInt();
        int segments = (int)ctx->saved_data["segments"].toInt();

        auto g = grad_outputs[0].contiguous();
        auto r = gather_forward_gcn(g, saved[0], saved[1], saved[2],
                                    global_nrows, segments, false);
        if (g_probe_record)
        {
            g_probe[layer].gradInMax = torch::abs(g).max().item<double>();
            g_probe[layer].gradOutMax = torch::abs(r).max().item<double>();
            g_probe[layer].gradUnder = underflow_fraction(g);
        }
        return {r, torch::Tensor(), torch::Tensor(), torch::Tensor(),
                torch::Tensor(), torch::Tensor()};
    }
};

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

struct LayerCfg
{
    int budget;
    bool precise; // budget 0: full-width CSR, no TCs, fp32 accumulation
    int tcAcc;    // tuned plan only
    double scale;
};

static std::string plan_label(const LayerCfg &c)
{
    if (c.precise)
    {
        return "fullwidth-csr";
    }
    if (!g_tc.enabled)
    {
        return "csr";
    }
    return "tc" + std::to_string(c.tcAcc);
}

struct GCN : torch::nn::Module
{
    GCN(int in_size, int hidden_size, int out_size, bool dir, bool master32,
        double dropout_p = 0.0, bool bias = true, int layers = 2)
        : master32_(master32), dropout_p_(dropout_p), layers_(layers)
    {
        // fc1: in -> hidden, fc2..fc(L-1): hidden -> hidden, fcL: hidden -> out.
        // Constructed (and so randomly initialised) in that order, which for
        // layers == 2 draws exactly the weights the original two-layer model did.
        for (int l = 0; l < layers; ++l)
        {
            const int fin = (l == 0) ? in_size : hidden_size;
            const int fout = (l == layers - 1) ? out_size : hidden_size;
            fcs.push_back(register_module(
                "fc" + std::to_string(l + 1),
                torch::nn::Linear(torch::nn::LinearOptions(fin, fout).bias(bias))));
            // With fp32 master weights the parameters (and so the optimizer
            // state) stay fp32 and are cast to the 16-bit type per forward.
            fcs.back()->to(torch::kCUDA, master32 ? torch::kFloat : kTorchX);
        }
        in_feat_size = in_size;
        hidden_feat_size = hidden_size;
        out_feat_size = out_size;
        directed = dir;
        global_is_directed = dir;
    }

    torch::Tensor lin(torch::nn::Linear &fc, const torch::Tensor &x)
    {
        if (master32_)
        {
            return torch::nn::functional::linear(
                x, fc->weight.to(kTorchX),
                fc->bias.defined() ? fc->bias.to(kTorchX) : torch::Tensor());
        }
        return fc->forward(x);
    }

    // FlashSparse's GCNConv init: U(+-1/sqrt(fan_out)). libtorch's Linear
    // default is U(+-1/sqrt(fan_in)), which is narrower for fc1 (602 -> 256:
    // +-0.041 vs +-0.0625) and for fc2 (256 -> 41: +-0.0625 vs +-0.156).
    void fs_init()
    {
        torch::NoGradGuard ng;
        for (auto &fc : fcs)
        {
            const double bound = 1.0 / std::sqrt((double)fc->weight.size(0));
            fc->weight.uniform_(-bound, bound);
        }
    }

    // fp32 D^-1/2 over the whole graph. Counting ones is exact in fp32 however
    // the graph is tiled, so the full-width plan serves every layer.
    torch::Tensor inv_sqrt_degree(const SpmmPlan &fw, int nrows)
    {
        auto ones = torch::ones({nrows, 1}, torch::TensorOptions()
                                                .dtype(torch::kFloat)
                                                .requires_grad(false)
                                                .device(torch::kCUDA, 0));
        return torch::pow(gather_forward_gcn(ones, fw.offs, fw.cols, fw.bounds,
                                             nrows, fw.segments, directed),
                          -0.5);
    }

    std::vector<torch::Tensor> forward(torch::Tensor input_dense,
                                       const SpmmPlan &fw, const SpmmPlan &tuned,
                                       int nrows, const std::vector<LayerCfg> &cfg)
    {
        global_nrows = nrows;

        torch::Tensor degree32 = inv_sqrt_degree(fw, nrows);
        torch::Tensor degree = degree32.to(kTorchX);

        auto post = [&](int l) {
            return cfg[l].scale != 1.0 ? (degree32 * cfg[l].scale).to(kTorchX)
                                       : degree;
        };
        auto spmm = [&](const torch::Tensor &x, int l) {
            const SpmmPlan &p = cfg[l].precise ? fw : tuned;
            TORCH_CHECK(p.offs.defined(), "layer ", l + 1,
                        " needs the tuned plan, which was not built because "
                        "every budget given at startup was 0");
            // cudaAcc = 1 on the precise plan: every row accumulates in fp32.
            int degt = cfg[l].precise ? 1 : cfg[l].budget;
            return GatherForwardCobra::apply(x, p.offs, p.cols, p.bounds, degt,
                                             cfg[l].tcAcc, cfg[l].scale, l,
                                             p.segments, p.tc ? 1 : 0);
        };

        // FlashSparse's L-layer GCN is A.(X.W) per layer with ReLU between. A
        // hidden layer's weight must precede its aggregation (a ReLU separates
        // it from the previous one); the last layer's weight is applied after
        // the final aggregation, which without biases is the same map, since a
        // per-column linear map commutes with the per-row aggregation. For
        // layers == 2 this is exactly the original op sequence.
        torch::Tensor res = lin(fcs[0], input_dense);
        for (int l = 0; l < layers_; ++l)
        {
            res = degree * res;
            res = spmm(res, l);
            res = post(l) * res;
            if (l == layers_ - 1)
            {
                break;
            }
            res = torch::relu(res);
            // Training-only, and off in eval so the fixed-weight sensitivity
            // sweep stays deterministic. Note the inverted scaling: surviving
            // activations are multiplied by 1/(1-p), so during training the
            // values entering the next SpMM are up to 2x what the calibration
            // pass (which has no dropout) measures. The default 4x headroom
            // absorbs it.
            if (dropout_p_ > 0.0)
            {
                res = torch::dropout(res, dropout_p_, is_training());
            }
            if (l + 1 < layers_ - 1)
            {
                res = lin(fcs[l + 1], res);
            }
        }
        res = lin(fcs[layers_ - 1], res);
#if defined(COBRA_FP16)
        // log_softmax in fp32, as automatic mixed precision does: its backward
        // produces the smallest gradients in the model.
        return {torch::log_softmax(res.to(torch::kFloat), /*dim=*/1)};
#else
        return {torch::log_softmax(res, /*dim=*/1)};
#endif
    }

    // The same network entirely in fp32, with the parameters attached so that
    // it can be trained. Op-for-op identical to forward() above, on the
    // full-width plan, which is what an fp32 model would run: there is no
    // budget to spend because nothing is stored in 16 bits.
    //
    // Used by --warmup-precision fp32, to answer "train in fp32, then infer in
    // 16-bit": the parameters stay fp32 throughout training and lin() casts
    // them to the 16-bit type on each scoring forward afterwards.
    torch::Tensor forward_fp32(torch::Tensor input32, const SpmmPlan &fw,
                               int nrows)
    {
        TORCH_CHECK(master32_, "--warmup-precision fp32 needs fp32 parameters; "
                               "pass --master-fp32");
        global_nrows = nrows;
        torch::Tensor degree = inv_sqrt_degree(fw, nrows);

        auto lin32 = [](torch::nn::Linear &fc, const torch::Tensor &x) {
            return torch::nn::functional::linear(x, fc->weight, fc->bias);
        };

        torch::Tensor res = lin32(fcs[0], input32);
        for (int l = 0; l < layers_; ++l)
        {
            res = degree * res;
            res = GatherFp32Probe::apply(res, fw.offs, fw.cols, fw.bounds, l,
                                         fw.segments);
            res = degree * res;
            if (g_smooth_record)
            {
                torch::NoGradGuard ng;
                auto x = res.detach();
                // A_hat x = D^-1/2 A D^-1/2 x: one extra aggregation.
                auto ax = degree * gather_forward_gcn(degree * x, fw.offs,
                                                      fw.cols, fw.bounds, nrows,
                                                      fw.segments, false);
                double den = (x * x).sum().item<double>();
                double num = (x * ax).sum().item<double>();
                auto u = x / (x.norm(2, 1, true) + 1e-12);
                auto m = u.mean(0);
                g_smooth[l].dirichlet = den > 0 ? 1.0 - num / den : 0.0;
                g_smooth[l].align = m.dot(m).item<double>();
                g_smooth[l].rownorm = x.norm(2, 1).mean().item<double>();
            }
            if (l == layers_ - 1)
            {
                break;
            }
            res = torch::relu(res);
            if (dropout_p_ > 0.0)
            {
                res = torch::dropout(res, dropout_p_, is_training());
            }
            if (l + 1 < layers_ - 1)
            {
                res = lin32(fcs[l + 1], res);
            }
        }
        res = lin32(fcs[layers_ - 1], res);
        return torch::log_softmax(res, /*dim=*/1);
    }

    // fp32 everywhere -- weights, dense layers, ReLU, degree normalisation --
    // except the SpMM of the layers named in spmm16, which is cast to the
    // 16-bit type, run on that layer's plan and budget, and cast back.
    //
    // This isolates one layer's aggregation error: everything upstream and
    // downstream of it, including the other layer's SpMM, is exact. It is the
    // per-layer counterpart of forward_fp32, and is what `--mode layersens`
    // scores against the fp32 forward.
    //
    // Only the aggregation is 16-bit, not the whole layer, because the budget
    // and Eq. 2 govern the aggregation: 16-bit operands summed over n terms.
    torch::Tensor forward_mixed(torch::Tensor input32, const SpmmPlan &fw,
                                const SpmmPlan &tuned, int nrows,
                                const std::vector<LayerCfg> &cfg,
                                const std::vector<bool> &spmm16)
    {
        global_nrows = nrows;
        torch::Tensor degree = inv_sqrt_degree(fw, nrows);

        auto lin32 = [](torch::nn::Linear &fc, const torch::Tensor &x) {
            return torch::nn::functional::linear(x, fc->weight, fc->bias);
        };

        torch::Tensor res = lin32(fcs[0], input32);
        for (int l = 0; l < layers_; ++l)
        {
            res = degree * res;
            if (spmm16[l])
            {
                const SpmmPlan &p = cfg[l].precise ? fw : tuned;
                TORCH_CHECK(p.offs.defined(), "layer ", l + 1,
                            " needs the tuned plan, which was not built");
                TORCH_CHECK(cfg[l].scale == 1.0,
                            "layersens assumes unscaled SpMM (bf16)");
                const int degt = cfg[l].precise ? 1 : cfg[l].budget;
                res = gather_forward_gcn_x(res.to(kTorchX).contiguous(), p.offs,
                                           p.cols, p.bounds, nrows, p.segments,
                                           degt, cfg[l].tcAcc, p.tc)
                          .to(torch::kFloat);
            }
            else
            {
                res = GatherFp32Probe::apply(res, fw.offs, fw.cols, fw.bounds, l,
                                             fw.segments);
            }
            res = degree * res;
            if (l == layers_ - 1)
            {
                break;
            }
            res = torch::relu(res);
            if (dropout_p_ > 0.0)
            {
                res = torch::dropout(res, dropout_p_, is_training());
            }
            if (l + 1 < layers_ - 1)
            {
                res = lin32(fcs[l + 1], res);
            }
        }
        res = lin32(fcs[layers_ - 1], res);
        return torch::log_softmax(res, /*dim=*/1);
    }

    // The same network entirely in fp32 over the full-width graph, recording
    // the magnitude of every value a 16-bit run would have to store. Weights are
    // detached copies, so this never touches the parameters' gradients.
    torch::Tensor probe_forward(torch::Tensor input32, const SpmmPlan &fw,
                                int nrows)
    {
        global_nrows = nrows;
        torch::Tensor degree = inv_sqrt_degree(fw, nrows);

        std::vector<torch::Tensor> ws, bs;
        for (auto &fc : fcs)
        {
            ws.push_back(fc->weight.detach().to(torch::kFloat));
            // Undefined with --no-bias; F::linear accepts that.
            bs.push_back(fc->bias.defined() ? fc->bias.detach().to(torch::kFloat)
                                            : torch::Tensor());
        }

        // A leaf that requires grad, so the backward reaches every SpMM.
        torch::Tensor h =
            torch::nn::functional::linear(input32, ws[0], bs[0]).detach().requires_grad_(
                true);
        g_stage.fc1Max = torch::abs(h).max().item<double>();

        // Same op order as forward(), so calibration measures what training runs.
        torch::Tensor res = h;
        for (int l = 0; l < layers_; ++l)
        {
            res = degree * res;
            res = GatherFp32Probe::apply(res, fw.offs, fw.cols, fw.bounds, l,
                                         fw.segments);
            res = degree * res;
            if (l == layers_ - 1)
            {
                break;
            }
            res = torch::relu(res);
            if (l + 1 < layers_ - 1)
            {
                res = torch::nn::functional::linear(res, ws[l + 1], bs[l + 1]);
            }
        }
        return torch::nn::functional::linear(res, ws[layers_ - 1], bs[layers_ - 1]);
    }

    bool master32_;
    double dropout_p_;
    int layers_;
    std::vector<torch::nn::Linear> fcs;
    int in_feat_size, hidden_feat_size, out_feat_size;
    bool directed;
};

// ---------------------------------------------------------------------------
// CLI helpers
// ---------------------------------------------------------------------------

static std::vector<int> parse_budgets(const std::string &s)
{
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ','))
    {
        if (!tok.empty())
        {
            out.push_back(std::stoi(tok));
        }
    }
    return out;
}

static std::vector<double> parse_doubles(const std::string &s)
{
    std::vector<double> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ','))
    {
        if (!tok.empty())
        {
            out.push_back(std::stod(tok));
        }
    }
    return out;
}

// "0,0;1,3072;3072,0" -> three budget vectors
static std::vector<std::vector<int>> parse_sweep(const std::string &s)
{
    std::vector<std::vector<int>> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ';'))
    {
        if (!tok.empty())
        {
            out.push_back(parse_budgets(tok));
        }
    }
    return out;
}

static std::string budgets_to_string(const std::vector<int> &b)
{
    std::string s;
    for (size_t i = 0; i < b.size(); ++i)
    {
        if (i)
        {
            s += "|";
        }
        s += std::to_string(b[i]);
    }
    return s;
}

static std::string plans_to_string(const std::vector<LayerCfg> &cfg)
{
    std::string s;
    for (size_t i = 0; i < cfg.size(); ++i)
    {
        if (i)
        {
            s += "|";
        }
        s += plan_label(cfg[i]);
    }
    return s;
}

static std::string cfg_to_string(const std::vector<LayerCfg> &cfg)
{
    std::ostringstream s;
    for (size_t i = 0; i < cfg.size(); ++i)
    {
        if (i)
        {
            s << " ";
        }
        s << "L" << (i + 1) << "(n=" << cfg[i].budget << "," << plan_label(cfg[i])
          << ",s=" << cfg[i].scale << ")";
    }
    return s.str();
}

static void usage(const char *prog)
{
    std::cerr
        << "Usage: " << prog << " <dataset_dir> <num_iters> <cols_per_tile>\n"
        << "  precision (compile time): " << kPrecName << "\n"
        << "  <cols_per_tile>        column partition of the tuned plan\n"
        << "  --layers L             GCN layers / SpMMs (default 2)\n"
        << "  --budgets n1,..,nL     per-layer budget (default all 0):\n"
        << "                           0    most precise, as cobra_tune at error\n"
        << "                                threshold 0: CSR only, no TCs, full\n"
        << "                                width, fp32 accumulation\n"
        << "                           n>=1 tuned plan (TCs + column partition)\n"
        << "                                with degree_threshold n; 1 accumulates\n"
        << "                                every row in fp32\n"
        << "  --mode train|sensitivity|layersens|smoothing|calibrate\n"
        << "                         smoothing: per-layer Dirichlet energy and\n"
        << "                         node alignment + train/val/test accuracy\n"
        << "                         layersens: train in fp32, then inject the\n"
        << "                         16-bit SpMM one layer at a time and report\n"
        << "                         RMSE against the fp32 forward\n"
        << "  --ref-budgets n1,n2    sensitivity reference (default 0,0)\n"
        << "  --warmup-precision native|fp32   sensitivity: train the warmup\n"
        << "                         in the target precision (default) or\n"
        << "                         entirely in fp32, then cast for the sweep\n"
        << "  --warmup-epochs K      sensitivity/calibrate: epochs trained\n"
        << "                         before measuring (default 30)\n"
        << "  --sweep \"a,b;c,d;...\"  sensitivity: budget vectors to compare\n"
        << "  --eval-every N         sensitivity: also score the sweep every N\n"
        << "                         warmup epochs, not just at the end\n"
        << "  --reps N               sensitivity: timed forward reps (default 10)\n"
        << "  --seed S               torch manual seed (default 42)\n"
        << "  --no-bias              linear layers without bias (as FlashSparse)\n"
        << "  --init default|fs      fs = U(+-1/sqrt(fan_out)) as FlashSparse\n"
        << "  --eval-after-step      score accuracy with an eval-mode forward\n"
        << "                         after the optimizer step (as FlashSparse);\n"
        << "                         default scores the training forward\n"
        << "  --dropout P            dropout after the first ReLU (default 0 =\n"
        << "                         off; training only, disabled in eval so the\n"
        << "                         sensitivity sweep stays deterministic)\n"
        << "  --csv FILE             append machine-readable rows\n"
        << "Tensor-Core (tuned plan):\n"
        << "  --block-density D      TC block density divisor (default 64)\n"
        << "  --block-skip S         TC row/column skip threshold (default 64)\n"
        << "  --tc-block 64|128      TC block rows (default 64)\n"
        << "  --tc-acc auto|32|16    TC accumulator; auto follows COBRA's tuner:\n"
        << "                         16 iff fp16 and budget >= max aggregations\n"
        << "  --no-tc                CUDA-core CSR only\n"
        << "Numerics:\n"
        << "  --calibrate-first / --no-calibrate\n"
        << "                         measure magnitudes in fp32 at init and set\n"
        << "                         SpMM scales and the loss scale from them\n"
        << "                         (default: on for fp16, off for bf16)\n"
        << "  --overflow-guard / --no-overflow-guard\n"
        << "                         skip steps with non-finite values (default\n"
        << "                         off; costs ~2.5% of the forward pass)\n"
        << "  --no-dynamic-scale     guard only reports, never adjusts\n"
        << "  --spmm-scale s1,s2     per-layer SpMM activation scale (power of 2)\n"
        << "  --loss-scale S         loss scale\n"
        << "  --headroom H           calibration safety factor (default 4)\n"
        << "  --master-fp32 / --no-master-fp32\n"
        << "                         keep parameters/optimizer in fp32\n"
        << "                         (default: on for fp16, off for bf16)\n";
}

// ---------------------------------------------------------------------------

int main(int argc, char **argv)
{
    typedef typename SM::itype iT;
    typedef typename SM::ntype nT;

#if defined(COBRA_FP16)
    const bool is16 = true;
#else
    const bool is16 = false;
#endif

    if (argc < 4)
    {
        usage(argv[0]);
        return 1;
    }

    std::string path = argv[1];
    int num_iters = stoi(string(argv[2]));
    iT cols_per_tile = stoi(string(argv[3]));

    std::vector<int> budgets(g_num_layers, kBudgetMostPrecise);
    std::vector<int> ref_budgets(g_num_layers, kBudgetMostPrecise);
    std::vector<std::vector<int>> sweep;
    std::string mode = "train";
    std::string csv_path;
    int warmup_epochs = 30;
    int eval_every = 0;        // sensitivity: score the sweep every N epochs
    int reps = 10;
    // Fixed so that runs differing only in tiling or budget start from the same
    // weights and are therefore comparable across processes.
    int seed = 42;
    double dropout_p = 0.0;
    int num_layers = 2;
    // Budgets default to "all layers most precise" once the layer count is known.
    bool budgets_set = false, ref_budgets_set = false;
    // Model/protocol options matching FlashSparse's GCN_model_file.py. Defaults
    // keep GALA's behaviour, so every earlier result is unchanged.
    bool use_bias = true;
    std::string init_mode = "default";
    bool eval_after_step = false;
    int block_density = 64;
    int block_skip = 64;
    int tc_block = 64;
    std::string tc_acc_mode = "auto";
    bool use_tc = true;

    // The bf16 build keeps every numerics option off, which leaves it unchanged.
    bool calibrate_first = is16;
    // Off by default for both precisions: its per-SpMM isfinite scans cost
    // ~2.5% of the forward pass (the entire apparent fp16-vs-bf16 gap), and
    // Reddit never triggered it. Opt in with --overflow-guard.
    bool guard = false;
    bool dynamic = true;
    // Measured on Reddit: with fp16 parameters Adam's eps rounds to 0 and the
    // weights go non-finite by epoch 5, so fp32 masters are the fp16 default.
    // --no-master-fp32 reproduces the failure.
    bool master32 = is16;
    // sensitivity mode: "native" trains at the reference budget in the target
    // precision; "fp32" trains the identical network entirely in fp32 and only
    // then casts to 16 bits for the sweep.
    std::string warmup_precision = "native";
    double headroom = 4.0;
    std::vector<double> spmm_scale_arg;
    double loss_scale_arg = -1.0;

    for (int i = 4; i < argc; ++i)
    {
        std::string a = argv[i];
        auto next = [&](const char *what) -> std::string {
            if (i + 1 >= argc)
            {
                std::cerr << "Missing value for " << what << std::endl;
                exit(1);
            }
            return std::string(argv[++i]);
        };

        if (a == "--budgets")
        {
            budgets = parse_budgets(next("--budgets"));
            budgets_set = true;
        }
        else if (a == "--ref-budgets")
        {
            ref_budgets = parse_budgets(next("--ref-budgets"));
            ref_budgets_set = true;
        }
        else if (a == "--layers")
            num_layers = stoi(next("--layers"));
        else if (a == "--sweep")
            sweep = parse_sweep(next("--sweep"));
        else if (a == "--mode")
            mode = next("--mode");
        else if (a == "--warmup-epochs")
            warmup_epochs = stoi(next("--warmup-epochs"));
        else if (a == "--eval-every")
            eval_every = stoi(next("--eval-every"));
        else if (a == "--reps")
            reps = stoi(next("--reps"));
        else if (a == "--seed")
            seed = stoi(next("--seed"));
        else if (a == "--dropout")
            dropout_p = std::stod(next("--dropout"));
        else if (a == "--no-bias")
            use_bias = false;
        else if (a == "--init")
            init_mode = next("--init");
        else if (a == "--eval-after-step")
            eval_after_step = true;
        else if (a == "--csv")
            csv_path = next("--csv");
        else if (a == "--block-density")
            block_density = stoi(next("--block-density"));
        else if (a == "--block-skip")
            block_skip = stoi(next("--block-skip"));
        else if (a == "--tc-block")
            tc_block = stoi(next("--tc-block"));
        else if (a == "--tc-acc")
            tc_acc_mode = next("--tc-acc");
        else if (a == "--no-tc")
            use_tc = false;
        else if (a == "--calibrate-first")
            calibrate_first = true;
        else if (a == "--no-calibrate")
            calibrate_first = false;
        else if (a == "--overflow-guard")
            guard = true;
        else if (a == "--no-overflow-guard")
            guard = false;
        else if (a == "--no-dynamic-scale")
            dynamic = false;
        else if (a == "--spmm-scale")
            spmm_scale_arg = parse_doubles(next("--spmm-scale"));
        else if (a == "--loss-scale")
            loss_scale_arg = std::stod(next("--loss-scale"));
        else if (a == "--headroom")
            headroom = std::stod(next("--headroom"));
        else if (a == "--warmup-precision")
            warmup_precision = next("--warmup-precision");
        else if (a == "--master-fp32")
            master32 = true;
        else if (a == "--no-master-fp32")
            master32 = false;
        else
        {
            std::cerr << "Unknown option: " << a << std::endl;
            usage(argv[0]);
            return 1;
        }
    }

    if (num_layers < 2)
    {
        std::cerr << "--layers must be at least 2" << std::endl;
        return 1;
    }
    g_num_layers = num_layers;
    if (!budgets_set)
    {
        budgets.assign(g_num_layers, kBudgetMostPrecise);
    }
    if (!ref_budgets_set)
    {
        ref_budgets.assign(g_num_layers, kBudgetMostPrecise);
    }

    if (tc_block != 64 && tc_block != 128)
    {
        std::cerr << "--tc-block must be 64 or 128" << std::endl;
        return 1;
    }
    if (tc_acc_mode != "auto" && tc_acc_mode != "32" && tc_acc_mode != "16")
    {
        std::cerr << "--tc-acc must be auto, 32 or 16" << std::endl;
        return 1;
    }
    if (tc_acc_mode == "16" && !is16)
    {
        std::cerr << "The 16-bit TC accumulator exists only for fp16 (COBRA has "
                     "no bf16 tc_a16); use gala_cobra_gcn_fp16" << std::endl;
        return 1;
    }

    auto check_budgets = [&](const std::vector<int> &b, const char *what) {
        if ((int)b.size() != g_num_layers)
        {
            std::cerr << what << " needs " << g_num_layers << " values, got "
                      << b.size() << std::endl;
            exit(1);
        }
        for (int v : b)
        {
            if (v < 0)
            {
                std::cerr << what << ": budgets must be >= 0" << std::endl;
                exit(1);
            }
        }
    };
    check_budgets(budgets, "--budgets");
    check_budgets(ref_budgets, "--ref-budgets");

    if (warmup_precision != "native" && warmup_precision != "fp32")
    {
        std::cerr << "--warmup-precision must be native or fp32" << std::endl;
        return 1;
    }
    if (mode == "layersens" || mode == "smoothing")
    {
        // The reference is the fp32 forward, so the warmup must be fp32 too.
        warmup_precision = "fp32";
    }
    if (warmup_precision == "fp32" && mode != "sensitivity" &&
        mode != "layersens" && mode != "smoothing")
    {
        std::cerr << "--warmup-precision fp32 only applies to --mode sensitivity"
                  << std::endl;
        return 1;
    }
    if (warmup_precision == "fp32" && !master32)
    {
        // The parameters have to survive training as fp32 to be trained in fp32.
        std::cout << "--warmup-precision fp32: forcing --master-fp32"
                  << std::endl;
        master32 = true;
    }
    for (auto &v : sweep)
    {
        check_budgets(v, "--sweep entry");
    }
    if (!spmm_scale_arg.empty() && (int)spmm_scale_arg.size() != g_num_layers)
    {
        std::cerr << "--spmm-scale needs " << g_num_layers << " values"
                  << std::endl;
        return 1;
    }

    // The tuned plan (and with it the ~9 GB transient of TC preprocessing on
    // Reddit) is only needed if some layer in this run uses a nonzero budget.
    auto any_tuned = [&](const std::vector<int> &b) {
        return std::any_of(b.begin(), b.end(),
                           [](int v) { return v != kBudgetMostPrecise; });
    };
    bool need_tuned = any_tuned(budgets);
    if (mode == "sensitivity" || mode == "layersens")
    {
        need_tuned = need_tuned || any_tuned(ref_budgets);
        for (auto &v : sweep)
        {
            need_tuned = need_tuned || any_tuned(v);
        }
    }

    g_num.scale.assign(g_num_layers, 1.0);
    if (!spmm_scale_arg.empty())
    {
        g_num.scale = spmm_scale_arg;
    }
    if (loss_scale_arg > 0)
    {
        g_num.lossScale = loss_scale_arg;
    }
    g_num.guard = guard;
    g_num.dynamic = dynamic;
    g_probe.assign(g_num_layers, ProbeStats());
    g_smooth.assign(g_num_layers, SmoothStats());

    int skip_cache_warmup = 5;

    std::string filename = path;
    SM adj;
    readSM_npy32<SM>(filename, &adj);
    adj.set_all(1);

    iT nrows = adj.nrows();
    iT ncols = adj.ncols();
    nT nvals = adj.nvals();

    DM input_emb;
    readDM_npy<DM>(filename + "Feat.npy", &input_emb,
                   DenseMatrix<ind1_t, ind2_t, val_t>::DENSE_MTX_TYPE::RM);
    iT emb_size = input_emb.ncols();

    DL labels;
    readDM_npy<DL>(filename + "Lab.npy", &labels,
                   DenseMatrix<ind1_t, ind2_t, lab_t>::DENSE_MTX_TYPE::RM);

    DBL train_mask_load;
    readDM_npy<DBL>(filename + "TnMsk.npy", &train_mask_load,
                    DBL::DENSE_MTX_TYPE::RM);
    DBL valid_mask_load;
    readDM_npy<DBL>(filename + "VlMsk.npy", &valid_mask_load,
                    DBL::DENSE_MTX_TYPE::RM);
    DBL test_mask_load;
    readDM_npy<DBL>(filename + "TsMsk.npy", &test_mask_load,
                    DBL::DENSE_MTX_TYPE::RM);

    DB train_mask;
    repopulate<DBL, DB>(&train_mask_load, &train_mask);
    DB valid_mask;
    repopulate<DBL, DB>(&valid_mask_load, &valid_mask);
    DB test_mask;
    repopulate<DBL, DB>(&test_mask_load, &test_mask);

    // ---- TC preprocessing: split the graph into dense blocks + CSR residue --
    const int BK = 64;
    const bool build_tc = use_tc && need_tuned;

    // The tuned plan is formatted on the GPU: TC blocks plus the column-tiled CSR
    // residue (with --no-tc, the whole graph). The CSR is uploaded once, outside
    // the timed region; the output matches the CPU path element for element.
    int *dOff0 = nullptr, *dIds0 = nullptr;
    float *dVals0 = nullptr;
    GpuFormat fmt;
    double pre_start = 0, pre_end = 0;
    if (need_tuned)
    {
        CUDA_CHECK(cudaMalloc((void **)&dOff0, (adj.nrows() + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc((void **)&dIds0, adj.nvals() * sizeof(int)));
        CUDA_CHECK(cudaMalloc((void **)&dVals0, adj.nvals() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dOff0, adj.offset_ptr(), (adj.nrows() + 1) * sizeof(int),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dIds0, adj.ids_ptr(), adj.nvals() * sizeof(int),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dVals0, adj.vals_ptr(), adj.nvals() * sizeof(float),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
        const float blockT = 1.0f / (float)block_density;
        pre_start = get_time();
        fmt = formatOnGpu(dOff0, dIds0, dVals0, adj.nrows(), adj.nvals(), tc_block, BK,
                          (int)(tc_block * BK * blockT),
                          build_tc ? block_skip : std::numeric_limits<int>::max(),
                          cols_per_tile);
        pre_end = get_time();
    }

    // ---- Column tiling and upload ------------------------------------------
    const torch::Device cuda0(torch::kCUDA, 0);
    auto build_plan = [&](SM *m, iT width) -> SpmmPlan {
        std::vector<iT> breaks = static_ord_col_breakpoints<SM>(m, width);
        int segs = breaks.size() - 1;
        auto oi = torch::TensorOptions().dtype(torch::kInt).requires_grad(false);
        torch::Tensor offs = torch::zeros({(m->nrows() + 1) * segs}, oi);
        torch::Tensor cols = torch::zeros({std::max<nT>(m->nvals(), 1)}, oi);
        torch::Tensor vals = torch::zeros({std::max<nT>(m->nvals(), 1)},
                                          torch::TensorOptions().dtype(torch::kFloat));
        torch::Tensor bnds = torch::zeros({2 * segs}, oi);
        ord_col_tiling_torch(breaks, offs, cols, vals, bnds, m);

        SpmmPlan p;
        p.offs = offs.to(cuda0);
        p.cols = cols.to(cuda0);
        p.bounds = bnds;
        p.segments = segs;
        return p;
    };

    // Full width is a single segment: the precise plan, the degree vector and
    // the calibration probe all use it.
    SpmmPlan fw = build_plan(&adj, ncols);
    SpmmPlan tuned;
    if (need_tuned)
    {
        auto oi = torch::TensorOptions().dtype(torch::kInt).requires_grad(false);
        tuned.segments = fmt.segments;
        tuned.offs = torch::empty({(long long)(adj.nrows() + 1) * fmt.segments}, oi.device(cuda0));
        tuned.cols = torch::empty({std::max<long long>(fmt.nsvals, 1)}, oi.device(cuda0));
        CUDA_CHECK(cudaMemcpy(tuned.offs.data_ptr<int>(), fmt.offsets,
                              tuned.offs.numel() * sizeof(int), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(tuned.cols.data_ptr<int>(), fmt.cols,
                              fmt.nsvals * sizeof(int), cudaMemcpyDeviceToDevice));
        tuned.bounds = torch::from_blob(fmt.bounds.data(), {2 * fmt.segments}, oi).clone();
    }

    std::cout << adj.nrows() << " " << adj.ncols() << " " << adj.nvals()
              << std::endl;
    std::cout << "Precision: " << kPrecName << std::endl;
    std::cout << "Precise plan: CSR only, full width (" << fw.segments
              << " segment)" << std::endl;
    if (need_tuned)
    {
        std::cout << "Tuned plan: " << (build_tc ? "TC + CSR residue" : "CSR only")
                  << ", cols_per_tile " << cols_per_tile << " (" << tuned.segments
                  << " segments)" << std::endl;
    }
    else
    {
        std::cout << "Tuned plan: not built (every budget is 0)" << std::endl;
    }
    if (build_tc)
    {
        std::cout << "TC preprocessing (s): " << pre_end - pre_start << std::endl;
        std::cout << "TC blocks: " << fmt.nblocks << ", groups: "
                  << fmt.ngroups << ", residue NNZ: "
                  << fmt.nsvals << " / " << nvals << " ("
                  << (100.0 * fmt.nsvals / nvals) << "% on CUDA cores)"
                  << std::endl;
    }

    int classes =
        *std::max_element(labels.vals_ptr(), labels.vals_ptr() + labels.nvals()) +
        1;
    std::cout << "Classes: " << classes << std::endl;

    auto row_degrees = [&](const SpmmPlan &p) {
        auto o = p.offs.reshape({p.segments, nrows + 1});
        return (o.slice(1, 1, nrows + 1) - o.slice(1, 0, nrows)).to(torch::kFloat);
    };
    // COBRA's tuner switches the TC accumulator to 16 bits once cudaAcc reaches
    // the graph's maximum aggregation count (cobra_tune.cu:384).
    int max_aggrs = (int)torch::max(torch::sum(row_degrees(fw), 0)).item<float>();
    std::cout << "Max aggregations (whole graph): " << max_aggrs
              << ", graph avg degree: " << nvals / nrows << std::endl;
    if (need_tuned)
    {
        // The tuned plan's budget thresholds on the row degree within a column
        // segment, so its useful range ends at this per-segment maximum.
        std::cout << "Tuned plan max per-segment degree: "
                  << torch::max(row_degrees(tuned)).item<float>()
                  << " (budget saturates above this)" << std::endl;
    }

    auto resolve_tc_acc = [&](int budget) -> int {
        if (!is16 || tc_acc_mode == "32")
        {
            return 32;
        }
        if (tc_acc_mode == "16")
        {
            return 16;
        }
        return budget >= max_aggrs ? 16 : 32;
    };
    auto make_cfg = [&](const std::vector<int> &b) {
        std::vector<LayerCfg> cfg(g_num_layers);
        for (int l = 0; l < g_num_layers; ++l)
        {
            const bool precise = b[l] == kBudgetMostPrecise;
            cfg[l] = {b[l], precise, precise ? 32 : resolve_tc_acc(b[l]),
                      g_num.scale[l]};
        }
        return cfg;
    };

    torch::Tensor t_iden32 =
        torch::from_blob(input_emb.vals_ptr(), {nrows, emb_size}, torch::kFloat)
            .to(cuda0);
    torch::Tensor t_iden = t_iden32.to(kTorchX);
    torch::Tensor t_labs =
        torch::from_blob(labels.vals_ptr(), {nrows}, torch::kLong).to(cuda0);
    torch::Tensor t_train_mask =
        torch::from_blob(train_mask.vals_ptr(), {nrows}, torch::kBool).to(cuda0);
    torch::Tensor t_test_mask =
        torch::from_blob(test_mask.vals_ptr(), {nrows}, torch::kBool).to(cuda0);
    torch::Tensor t_val_mask =
        torch::from_blob(valid_mask.vals_ptr(), {nrows}, torch::kBool).to(cuda0);

    // ---- TC device setup ---------------------------------------------------
    const int N = 256;
    if (build_tc && fmt.nblocks > 0)
    {
        g_tc.enabled = true;
        g_tc.bm = tc_block;
        g_tc.n = N;
        g_tc.compRows = fmt.nActive;
        g_tc.compCols = fmt.nActive;
        g_tc.numDenseBlocks = fmt.nblocks;
        g_tc.numDenseGroups = fmt.ngroups;

        // The TC kernel always writes BM rows per row-block. When compRows is
        // not a multiple of BM the last row-block is partial, and since the
        // partial is column-major with the row count as the column stride, the
        // padding rows of column c would wrap into column c+1. Round it up.
        g_tc.compRowsPad = ((g_tc.compRows - 1 + tc_block) / tc_block) * tc_block;
        g_tc.numk4bl = ((g_tc.compCols - 1 + BK) / BK) * BK;

        long long tcData = (long long)fmt.nblocks * tc_block * BK;
        size_t partCells = (size_t)g_tc.compRowsPad * N;

        CUDA_CHECK(cudaMalloc((void **)&g_tc.dATC, tcData * sizeof(floatX)));
        CUDA_CHECK(cudaMalloc((void **)&g_tc.dBT,
                              (size_t)g_tc.numk4bl * N * sizeof(floatX)));
        CUDA_CHECK(cudaMalloc((void **)&g_tc.dCT32, partCells * sizeof(float)));
        CUDA_CHECK(cudaMemset(g_tc.dCT32, 0, partCells * sizeof(float)));
        if (is16)
        {
            CUDA_CHECK(cudaMalloc((void **)&g_tc.dCT16, partCells * sizeof(floatX)));
            CUDA_CHECK(cudaMemset(g_tc.dCT16, 0, partCells * sizeof(floatX)));
        }
        CUDA_CHECK(cudaMalloc((void **)&g_tc.xCoords,
                              g_tc.numDenseGroups * sizeof(int)));
        CUDA_CHECK(cudaMalloc((void **)&g_tc.yCoords,
                              g_tc.numDenseBlocks * sizeof(int)));
        CUDA_CHECK(cudaMalloc((void **)&g_tc.tcOffsets,
                              (g_tc.numDenseGroups + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc((void **)&g_tc.mapRowsD, g_tc.compRows * sizeof(int)));
        CUDA_CHECK(cudaMalloc((void **)&g_tc.mapColsD, g_tc.compCols * sizeof(int)));

        // numk4bl rounds compCols up to a multiple of BK, so dBT has padding
        // rows the transpose never writes. The B tensor map spans the full
        // width, so the last column-block pulls those lanes into shared memory;
        // the matching A lanes are zero and 0 * NaN = NaN. Zero it.
        CUDA_CHECK(cudaMemset(g_tc.dBT, 0,
                              (size_t)g_tc.numk4bl * N * sizeof(floatX)));

        CUDA_CHECK(cudaMemcpy(g_tc.xCoords, fmt.x, g_tc.numDenseGroups * sizeof(int),
                              cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(g_tc.yCoords, fmt.y, g_tc.numDenseBlocks * sizeof(int),
                              cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(g_tc.tcOffsets, fmt.tcOffsets,
                              (g_tc.numDenseGroups + 1) * sizeof(int),
                              cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(g_tc.mapRowsD, fmt.revMap, g_tc.compRows * sizeof(int),
                              cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(g_tc.mapColsD, fmt.revMap, g_tc.compCols * sizeof(int),
                              cudaMemcpyDeviceToDevice));

        f32_to_x_kernel_g<<<(tcData + 255) / 256, 256>>>(fmt.tcVals, g_tc.dATC, tcData);
        CUDA_CHECK(cudaDeviceSynchronize());

        // TMA maps are built once over dATC/dBT; dBT's contents change per call
        // but its address does not, so the maps stay valid.
        if (tc_block == 128)
        {
            g_tc.mapA =
                allocate_tensorMap<128, BK>(g_tc.dATC, g_tc.numDenseBlocks, 1);
            tc_set_attribute<128, 256>();
        }
        else
        {
            g_tc.mapA =
                allocate_tensorMap<64, BK>(g_tc.dATC, g_tc.numDenseBlocks, 1);
            tc_set_attribute<64, 128>();
        }
        g_tc.mapB = allocate_tensorMap<256, BK>(g_tc.dBT, N / 256,
                                                g_tc.numk4bl / BK);

        CUDA_CHECK(cudaStreamCreate(&g_tc.stream));
        CUDA_CHECK(cudaEventCreateWithFlags(&g_tc.readyForTC, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&g_tc.tcDone, cudaEventDisableTiming));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::cout << "TC enabled: " << g_tc.numDenseBlocks << " blocks, "
                  << g_tc.compRows << " active rows, " << g_tc.compCols
                  << " active cols, BM=" << tc_block << ", accumulator "
                  << tc_acc_mode << std::endl;
    }
    else if (need_tuned)
    {
        std::cout << "TC disabled on the tuned plan (CUDA-core CSR only)"
                  << std::endl;
    }
    tuned.tc = g_tc.enabled;
    // Everything needed was copied out of the formatter's buffers above.
    if (need_tuned)
    {
        fmt.release();
        CUDA_CHECK(cudaFree(dOff0));
        CUDA_CHECK(cudaFree(dIds0));
        CUDA_CHECK(cudaFree(dVals0));
    }

    torch::manual_seed(seed);

    double start_init, end_init;
    cudaDeviceSynchronize();
    start_init = get_time();
    if (init_mode != "default" && init_mode != "fs")
    {
        std::cerr << "--init must be default or fs" << std::endl;
        return 1;
    }
    auto net = std::make_shared<GCN>(emb_size, N, classes, false, master32,
                                     dropout_p, use_bias, g_num_layers);
    std::cout << "Layers: " << g_num_layers << std::endl;
    if (init_mode == "fs")
    {
        net->fs_init();
    }
    cudaDeviceSynchronize();
    end_init = get_time();
    std::cout << "Initialization time: " << end_init - start_init << std::endl;

    net->to(cuda0);
    std::cout << "Initial Memory Usage: " << std::endl;
    printMemoryUsage();

    torch::optim::Adam optimizer(
        net->parameters(), torch::optim::AdamOptions(1e-2).weight_decay(5e-4));

    // Sized once here, not only in the training loop: sensitivity and calibrate
    // modes can reach a forward pass without ever running an epoch (e.g.
    // --warmup-epochs 0), and the guard indexes this per layer.
    g_num.fwdOverflow.assign(g_num_layers,
                             torch::zeros({}, torch::TensorOptions()
                                                  .dtype(torch::kBool)
                                                  .device(cuda0)));

    FILE *csv = nullptr;
    if (!csv_path.empty())
    {
        csv = fopen(csv_path.c_str(), "a");
        if (!csv)
        {
            std::cerr << "Cannot open " << csv_path << std::endl;
            return 1;
        }
    }

    auto model_forward = [&](const std::vector<LayerCfg> &cfg) {
        return net->forward(t_iden, fw, tuned, nrows, cfg)[0];
    };

    // -----------------------------------------------------------------------
    // Calibration: one fp32 forward/backward over the full-width graph with the
    // current weights, recording the magnitude of everything a 16-bit run has
    // to store, and deriving the smallest safe scales from it. Magnitudes do not
    // depend on the plan, so one calibration serves both.
    // -----------------------------------------------------------------------
    auto calibrate = [&](bool apply) {
        torch::Tensor logits = net->probe_forward(t_iden32, fw, nrows);
        logits.retain_grad();
        torch::Tensor lsm = torch::log_softmax(logits, 1);
        auto criterion = torch::nn::CrossEntropyLoss();
        torch::Tensor loss = criterion(lsm.index({t_train_mask}),
                                       t_labs.index({t_train_mask}));
        loss.backward();

        g_stage.logitMax = torch::abs(logits).max().item<double>();
        g_stage.logitGradMax = torch::abs(logits.grad()).max().item<double>();
        g_stage.logitGradUnder = underflow_fraction(logits.grad());

        auto frac = [](double v) { return v / kXMax; };
        std::cout << "\n=== Calibration (fp32 reference, " << kPrecName
                  << " max " << kXMax << ", min normal " << kXMinNormal
                  << ", headroom " << headroom << "x) ===" << std::endl;
        std::printf("  %-26s %14s %12s\n", "stage", "max |value|", "of range");
        std::printf("  %-26s %14.6g %12.3g\n", "fc1 output", g_stage.fc1Max,
                    frac(g_stage.fc1Max));
        for (int l = 0; l < g_num_layers; ++l)
        {
            char name[64];
            std::snprintf(name, sizeof(name), "L%d SpMM input", l + 1);
            std::printf("  %-26s %14.6g %12.3g\n", name, g_probe[l].inMax,
                        frac(g_probe[l].inMax));
            std::snprintf(name, sizeof(name), "L%d SpMM output (A x)", l + 1);
            std::printf("  %-26s %14.6g %12.3g\n", name, g_probe[l].outMax,
                        frac(g_probe[l].outMax));
        }
        std::printf("  %-26s %14.6g %12.3g\n", "logits", g_stage.logitMax,
                    frac(g_stage.logitMax));
        std::printf("  %-26s %14.6g %12s  underflow %.2f%%\n", "grad logits",
                    g_stage.logitGradMax, "", 100.0 * g_stage.logitGradUnder);
        for (int l = g_num_layers - 1; l >= 0; --l)
        {
            char name[64];
            std::snprintf(name, sizeof(name), "L%d SpMM grad in", l + 1);
            std::printf("  %-26s %14.6g %12s  underflow %.2f%%\n", name,
                        g_probe[l].gradInMax, "", 100.0 * g_probe[l].gradUnder);
            std::snprintf(name, sizeof(name), "L%d SpMM grad out (A^T g)", l + 1);
            std::printf("  %-26s %14.6g\n", name, g_probe[l].gradOutMax);
        }

        // Smallest power-of-two activation scale that keeps A x inside the
        // range with the requested headroom.
        std::vector<double> sug(g_num_layers);
        for (int l = 0; l < g_num_layers; ++l)
        {
            sug[l] = pow2_at_least(g_probe[l].outMax * headroom / kXMax);
            if (g_probe[l].inMax * headroom > kXMax)
            {
                std::cout << "  WARNING: L" << l + 1
                          << " SpMM *input* is near the range limit; an "
                             "activation scale cannot fix that" << std::endl;
            }
        }
        if (g_stage.fc1Max * headroom > kXMax || g_stage.logitMax * headroom > kXMax)
        {
            std::cout << "  WARNING: a dense activation is near the range limit"
                      << std::endl;
        }

        // Loss scale: large enough to lift gradients out of underflow, small
        // enough that no scaled gradient overflows. The gradient entering layer
        // l's SpMM op carries that layer's activation scale (it is produced by
        // the (D^-1/2 * s_l) multiply), while the op's kernel sees it divided
        // back out.
        double cap = kXMax / (headroom * std::max(g_stage.logitGradMax, 1e-30));
        double under = g_stage.logitGradUnder;
        for (int l = 0; l < g_num_layers; ++l)
        {
            cap = std::min(cap, kXMax / (headroom *
                                         std::max(g_probe[l].gradInMax * sug[l],
                                                  1e-30)));
            cap = std::min(cap, kXMax / (headroom *
                                         std::max(g_probe[l].gradOutMax, 1e-30)));
            under = std::max(under, g_probe[l].gradUnder);
        }
        double sugLoss =
            under > 1e-3 ? std::min(65536.0, pow2_at_most(cap)) : 1.0;

        std::cout << "  suggested: --spmm-scale ";
        for (int l = 0; l < g_num_layers; ++l)
        {
            std::cout << (l ? "," : "") << sug[l];
        }
        std::cout << " --loss-scale " << sugLoss << "   (loss-scale cap " << cap
                  << ")" << std::endl;

        if (apply)
        {
            if (spmm_scale_arg.empty())
            {
                g_num.scale = sug;
            }
            if (loss_scale_arg <= 0)
            {
                g_num.lossScale = sugLoss;
            }
            std::cout << "  applied:   spmm scales ";
            for (int l = 0; l < g_num_layers; ++l)
            {
                std::cout << (l ? "," : "") << g_num.scale[l];
            }
            std::cout << ", loss scale " << g_num.lossScale
                      << (spmm_scale_arg.empty() && loss_scale_arg <= 0
                              ? ""
                              : " (explicit flags take precedence)")
                      << std::endl;
        }
        std::cout << std::endl;
    };

    std::cout << "Numerics: guard " << (g_num.guard ? "on" : "off")
              << (g_num.guard ? (g_num.dynamic ? " (dynamic)" : " (report only)")
                              : "")
              << ", calibrate-first " << (calibrate_first ? "on" : "off")
              << ", master weights " << (master32 ? "fp32" : kPrecName)
              << ", dropout " << dropout_p << std::endl;
    std::cout << "Model: bias " << (use_bias ? "on" : "off") << ", init "
              << init_mode << ", accuracy from "
              << (eval_after_step ? "eval forward after the step"
                                  : "the training forward before the step")
              << std::endl;
    if (is16 && !master32)
    {
        std::cout << "  note: Adam's eps (1e-8) is below fp16's smallest "
                     "subnormal and rounds to 0 on fp16 parameters; use "
                     "--master-fp32 if training diverges" << std::endl;
    }

    // -----------------------------------------------------------------------
    // Training: one budget vector, held fixed for the whole run.
    // -----------------------------------------------------------------------
    // on_epoch, when set, runs after each epoch's step with the weights of that
    // epoch. Sensitivity mode uses it to score the whole sweep at every epoch,
    // so each configuration's accuracy can be traced over training against one
    // shared weight trajectory.
    auto run_training = [&](const std::vector<int> &b, int epochs, bool report,
                            const std::function<void(int)> &on_epoch =
                                std::function<void(int)>()) -> float {
        net->train();
        double start, end, start_train, end_train;
        float max_acc = 0;
        float last_acc = 0;
        std::vector<double> times_arr, times_arr_train;
        int skipped_here = 0;
        bool diverged = false;
        auto params = net->parameters();
        // Doubling the activation scale past this cannot be the right answer:
        // A x would have to exceed the format's range by 2^16.
        const double kMaxScale = 65536.0;

        for (int epoch = 1; epoch <= epochs; ++epoch)
        {
            optimizer.zero_grad();
            auto cfg = make_cfg(b);
            if (g_num.guard)
            {
                g_num.fwdOverflow.assign(
                    g_num_layers,
                    torch::zeros({}, torch::TensorOptions()
                                         .dtype(torch::kBool)
                                         .device(cuda0)));
            }

            cudaDeviceSynchronize();
            start = get_time();
            torch::Tensor prediction = model_forward(cfg);
            cudaDeviceSynchronize();
            end = get_time();

            cudaDeviceSynchronize();
            start_train = get_time();

            torch::Tensor prediction_train = prediction.index({t_train_mask});
            torch::Tensor labels_train = t_labs.index({t_train_mask});

            auto criterion = torch::nn::CrossEntropyLoss();
            torch::Tensor d_loss = criterion(prediction_train, labels_train);
            if (g_num.lossScale != 1.0)
            {
                (d_loss * g_num.lossScale).backward();
            }
            else
            {
                d_loss.backward();
            }

            bool step_ok = true;
            if (g_num.guard)
            {
                // Non-finite parameters have to be tested first and separately.
                // They make every downstream value non-finite too, so without
                // this the forward-SpMM flags fire and the scales get doubled
                // chasing a symptom that scaling cannot fix.
                torch::Tensor paramBad = torch::zeros(
                    {}, torch::TensorOptions().dtype(torch::kBool).device(cuda0));
                for (auto &p : params)
                {
                    paramBad = torch::logical_or(
                        paramBad, torch::logical_not(torch::isfinite(p).all()));
                }

                // One synchronisation for the common, finite case. Every SpMM
                // backward result reaches fc1's gradient, so parameter gradients
                // cover the backward; forward SpMM outputs are checked
                // separately because a negative overflow in layer 1 would
                // otherwise be hidden by the ReLU.
                torch::Tensor bad = torch::logical_or(
                    torch::logical_not(torch::isfinite(d_loss)), paramBad);
                for (auto &f : g_num.fwdOverflow)
                {
                    bad = torch::logical_or(bad, f);
                }
                for (auto &p : params)
                {
                    if (p.grad().defined())
                    {
                        bad = torch::logical_or(
                            bad, torch::logical_not(torch::isfinite(p.grad()).all()));
                    }
                }

                if (bad.item<bool>())
                {
                    step_ok = false;
                    skipped_here++;
                    g_num.skipped++;

                    std::vector<int> fwd_layers;
                    for (int l = 0; l < g_num_layers; ++l)
                    {
                        if (g_num.fwdOverflow[l].item<bool>())
                        {
                            fwd_layers.push_back(l);
                        }
                    }

                    std::ostringstream why;
                    if (paramBad.item<bool>())
                    {
                        diverged = true;
                        why << "non-finite PARAMETERS: the optimizer has "
                               "diverged, and no scale can recover it";
                        if (!net->master32_)
                        {
                            why << " (Adam's eps=1e-8 rounds to 0 in 16 bits; "
                                   "rerun with --master-fp32)";
                        }
                    }
                    else if (!fwd_layers.empty())
                    {
                        why << "forward SpMM overflow in";
                        for (int l : fwd_layers)
                        {
                            why << " L" << l + 1;
                            if (g_num.dynamic && g_num.scale[l] < kMaxScale)
                            {
                                g_num.scale[l] *= 2.0;
                            }
                        }
                    }
                    else
                    {
                        why << "non-finite loss or gradients";
                        if (g_num.dynamic && g_num.lossScale > 1.0)
                        {
                            g_num.lossScale /= 2.0;
                        }
                    }
                    std::cout << "  [guard] epoch " << epoch << ": " << why.str()
                              << " -> step skipped"
                              << (g_num.dynamic ? ", now " : "")
                              << (g_num.dynamic ? cfg_to_string(make_cfg(b)) : "")
                              << (g_num.dynamic
                                      ? " lossScale=" +
                                            std::to_string(g_num.lossScale)
                                      : "")
                              << std::endl;
                    optimizer.zero_grad();
                }
            }

            if (step_ok)
            {
                if (g_num.lossScale != 1.0)
                {
                    torch::NoGradGuard ng;
                    for (auto &p : params)
                    {
                        if (p.grad().defined())
                        {
                            p.grad().div_(g_num.lossScale);
                        }
                    }
                }
                optimizer.step();
            }

            cudaDeviceSynchronize();
            end_train = get_time();

            // GALA scores the training forward, taken before the step and with
            // dropout active. FlashSparse instead runs a separate eval-mode
            // forward after the step. That extra forward sits outside the timed
            // region, so timings are unchanged either way.
            torch::Tensor scored = prediction;
            if (eval_after_step)
            {
                torch::NoGradGuard ng;
                net->eval();
                scored = model_forward(cfg);
                net->train();
            }
            auto mask_acc = [&](const torch::Tensor &mask) {
                auto [v, idx] = torch::max(scored.index({mask}), 1);
                return (float)(torch::sum(idx == t_labs.index({mask})).item<double>() *
                               100.0 / idx.sizes()[0]);
            };
            float acc = mask_acc(t_test_mask);
            last_acc = acc;
            if (max_acc < acc)
            {
                max_acc = acc;
            }

            if (report)
            {
                std::cout << "Epoch " << epoch << " Loss: " << d_loss.item<val_t>()
                          << " Accuracy: " << acc;
                if (eval_after_step)
                {
                    std::cout << " Val: " << mask_acc(t_val_mask);
                }
                std::cout << std::endl;
            }

            if (epoch >= skip_cache_warmup)
            {
                times_arr.push_back(end - start);
                times_arr_train.push_back(end_train - start_train);
            }

            if (on_epoch)
            {
                on_epoch(epoch);
                net->train();          // the callback scores in eval mode
            }

            if (diverged)
            {
                std::cout << "  [guard] stopping at epoch " << epoch
                          << ": every later epoch would be wasted" << std::endl;
                break;
            }
        }

        if (report)
        {
            auto cfg = make_cfg(b);
            std::cout << "Budgets: " << budgets_to_string(b) << "  "
                      << cfg_to_string(cfg) << " lossScale=" << g_num.lossScale
                      << std::endl;
            std::cout << "Skipped steps: " << skipped_here << std::endl;
            std::cout << "Inference: " << calc_mean(times_arr) << ","
                      << calc_std(times_arr) << std::endl;
            std::cout << "Train: " << calc_mean(times_arr_train) << ","
                      << calc_std(times_arr_train) << std::endl;
            std::cout << "Total: "
                      << calc_mean(times_arr) + calc_mean(times_arr_train)
                      << std::endl;
            std::cout << "Accuracy: " << max_acc << std::endl;
            std::cout << "Final accuracy: " << last_acc << std::endl;

            if (csv)
            {
                std::ostringstream scales;
                for (size_t l = 0; l < cfg.size(); ++l)
                {
                    scales << (l ? "|" : "") << cfg[l].scale;
                }
                fprintf(csv,
                        "train,%s,%d,%s,%s,%d,%s,%g,%d,%.6f,%.6f,%.6f,%.4f,%.4f\n",
                        kPrecName, g_num_layers, budgets_to_string(b).c_str(),
                        plans_to_string(cfg).c_str(), epochs,
                        scales.str().c_str(), g_num.lossScale, skipped_here,
                        calc_mean(times_arr), calc_std(times_arr),
                        calc_mean(times_arr_train), max_acc, last_acc);
                fflush(csv);
            }
        }

        return max_acc;
    };

    if (mode == "train")
    {
        if (calibrate_first)
        {
            calibrate(/*apply=*/true);
        }
        run_training(budgets, num_iters, /*report=*/true);
    }
    else if (mode == "calibrate")
    {
        // Magnitudes grow during training, so optionally calibrate after it.
        if (warmup_epochs > 0)
        {
            std::cout << "Calibrate mode: training " << warmup_epochs
                      << " epochs at budgets " << budgets_to_string(budgets)
                      << " first" << std::endl;
            if (calibrate_first)
            {
                calibrate(/*apply=*/true);
            }
            run_training(budgets, warmup_epochs, /*report=*/false);
            std::cout << "Skipped steps during warmup: " << g_num.skipped
                      << ", scales now " << cfg_to_string(make_cfg(budgets))
                      << " lossScale=" << g_num.lossScale << std::endl;
        }
        calibrate(/*apply=*/false);
    }
    else if (mode == "smoothing")
    {
        // Is the accuracy loss at depth oversmoothing?
        //
        // Train in fp32 at this depth, then report per layer:
        //   dirichlet  1 - <X,A_hat X>/<X,X>  -- 0 = every node equals its
        //              neighbours. Under oversmoothing this decays towards 0
        //              with depth, geometrically.
        //   align      ||mean row-normalised X||^2 in [0,1] -- 1 = all nodes
        //              point the same way.
        // plus TRAIN / val / test accuracy, which separates the hypotheses:
        //   oversmoothing or optimisation failure -> train accuracy also low
        //   overfitting                           -> train high, test low
        std::cout << "Smoothing mode: training " << warmup_epochs
                  << " epochs in fp32 at depth " << g_num_layers << std::endl;
        auto criterion = torch::nn::CrossEntropyLoss();
        torch::Tensor labels_train = t_labs.index({t_train_mask});
        g_probe_record = false;
        net->train();
        for (int epoch = 1; epoch <= warmup_epochs; ++epoch)
        {
            optimizer.zero_grad();
            torch::Tensor pred = net->forward_fp32(t_iden32, fw, nrows);
            criterion(pred.index({t_train_mask}), labels_train).backward();
            optimizer.step();
        }
        g_probe_record = true;

        net->eval();
        torch::NoGradGuard no_grad;
        g_smooth_record = true;
        torch::Tensor out = net->forward_fp32(t_iden32, fw, nrows);
        g_smooth_record = false;
        auto acc_on = [&](const torch::Tensor &mask) {
            auto [v, idx] = torch::max(out.index({mask}), 1);
            return torch::sum(idx == t_labs.index({mask})).item<double>() *
                   100.0 / idx.sizes()[0];
        };
        std::cout << "depth," << g_num_layers << ",train," << acc_on(t_train_mask)
                  << ",val," << acc_on(t_val_mask) << ",test,"
                  << acc_on(t_test_mask) << std::endl;
        std::cout << "layer,dirichlet,align,rownorm" << std::endl;
        for (int l = 0; l < g_num_layers; ++l)
        {
            std::cout << (l + 1) << "," << g_smooth[l].dirichlet << ","
                      << g_smooth[l].align << "," << g_smooth[l].rownorm
                      << std::endl;
            if (csv)
            {
                fprintf(csv, "smoothing,%d,%d,%.8e,%.8e,%.8e\n", g_num_layers,
                        l + 1, g_smooth[l].dirichlet, g_smooth[l].align,
                        g_smooth[l].rownorm);
                fflush(csv);
            }
        }
    }
    else if (mode == "layersens")
    {
        // Per-layer sensitivity against an fp32 reference.
        //
        // Train entirely in fp32, then for each budget vector in --sweep score
        // three variants -- the 16-bit SpMM in layer 1 only, layer 2 only, and
        // both -- with every other operation, including the other layer's SpMM,
        // left in fp32. RMSE is measured against the fp32 forward itself, not
        // against a 16-bit reference, so each row is that layer's whole
        // contribution to the error rather than a difference between plans.
        std::cout << "Layer-sensitivity mode: training " << warmup_epochs
                  << " epochs entirely in fp32, then injecting the " << kPrecName
                  << " SpMM one layer at a time" << std::endl;

        if (sweep.empty())
        {
            sweep.push_back(budgets);
        }
        torch::Tensor labels_test = t_labs.index({t_test_mask});

        auto criterion = torch::nn::CrossEntropyLoss();
        torch::Tensor labels_train = t_labs.index({t_train_mask});
        g_probe_record = false;
        net->train();
        for (int epoch = 1; epoch <= warmup_epochs; ++epoch)
        {
            optimizer.zero_grad();
            torch::Tensor pred = net->forward_fp32(t_iden32, fw, nrows);
            criterion(pred.index({t_train_mask}), labels_train).backward();
            optimizer.step();
        }
        g_probe_record = true;

        net->eval();
        torch::NoGradGuard no_grad;
        torch::Tensor ref = net->forward_fp32(t_iden32, fw, nrows);
        auto [rv, ref_idx] = torch::max(ref.index({t_test_mask}), 1);
        double ref_acc =
            torch::sum(ref_idx == labels_test).item<double>() * 100.0 /
            ref_idx.sizes()[0];
        std::cout << "fp32 reference accuracy: " << ref_acc << std::endl;
        std::cout << "layers16,budgets,plans,rmse_vs_fp32,max_abs,kl,"
                     "top1_agree_pct,test_acc_pct,nonfinite"
                  << std::endl;

        std::vector<std::vector<bool>> masks;
        for (int l = 0; l < g_num_layers; ++l)
        {
            std::vector<bool> m(g_num_layers, false);
            m[l] = true;
            masks.push_back(m);
        }
        masks.push_back(std::vector<bool>(g_num_layers, true));

        for (const auto &b : sweep)
        {
            auto cfg = make_cfg(b);
            for (const auto &m : masks)
            {
                std::string tag;
                for (int l = 0; l < g_num_layers; ++l)
                {
                    tag += m[l] ? std::to_string(l + 1) : std::string();
                }
                if (tag.empty())
                {
                    tag = "none";
                }
                torch::Tensor cand =
                    net->forward_mixed(t_iden32, fw, tuned, nrows, cfg, m)
                        .to(torch::kFloat);
                bool nonfinite = !torch::isfinite(cand).all().item<bool>();
                auto diff = ref - cand;
                double rmse = torch::sqrt(torch::mean(diff * diff)).item<double>();
                double max_abs = torch::max(torch::abs(diff)).item<double>();
                double kl =
                    torch::mean(torch::sum(torch::exp(ref) * (ref - cand), 1))
                        .item<double>();
                auto [cv, cand_idx] = torch::max(cand.index({t_test_mask}), 1);
                double agree =
                    torch::sum(cand_idx == ref_idx).item<double>() * 100.0 /
                    cand_idx.sizes()[0];
                double acc =
                    torch::sum(cand_idx == labels_test).item<double>() * 100.0 /
                    cand_idx.sizes()[0];

                // Only the masked layers' plans are meaningful; the rest ran fp32.
                std::string plans;
                for (int l = 0; l < g_num_layers; ++l)
                {
                    plans += (l ? "|" : "");
                    plans += m[l] ? plan_label(cfg[l]) : std::string("fp32");
                }
                std::cout << tag << "," << budgets_to_string(b) << "," << plans
                          << "," << rmse << "," << max_abs << "," << kl << ","
                          << agree << "," << acc << "," << (nonfinite ? 1 : 0)
                          << std::endl;
                if (csv)
                {
                    fprintf(csv,
                            "layersens,%s,%s,%s,%s,%.8e,%.8e,%.8e,%.4f,%.4f,%d\n",
                            kPrecName, tag.c_str(),
                            budgets_to_string(b).c_str(), plans.c_str(), rmse,
                            max_abs, kl, agree, acc, nonfinite ? 1 : 0);
                    fflush(csv);
                }
            }
        }
    }
    else if (mode == "sensitivity")
    {
        if (calibrate_first)
        {
            calibrate(/*apply=*/true);
        }
        // Train to a realistic weight set at the reference budget, then hold the
        // weights fixed and compare forward passes. This isolates the numerics
        // of the aggregation from anything the optimizer would otherwise absorb.
        if (warmup_precision == "fp32")
        {
            std::cout << "Sensitivity mode: training " << warmup_epochs
                      << " epochs entirely in fp32, then scoring the sweep with "
                         "those weights cast to "
                      << kPrecName << std::endl;
        }
        else
        {
            std::cout << "Sensitivity mode: training " << warmup_epochs
                      << " epochs at reference budgets "
                      << budgets_to_string(ref_budgets) << std::endl;
        }

        if (sweep.empty())
        {
            sweep.push_back(budgets);
        }

        torch::Tensor labels_test = t_labs.index({t_test_mask});

        // Score every configuration against the weights as they stand. Called
        // per epoch when --eval-every is set, and once at the end regardless,
        // so a configuration's accuracy can be followed over training with the
        // weight trajectory held common to all of them.
        auto score_sweep = [&](int epoch) {
            // Dropout off: every difference in the sweep must come from the
            // aggregation, not from a different dropout mask per forward.
            net->eval();
            torch::NoGradGuard no_grad;
            torch::Tensor ref =
                model_forward(make_cfg(ref_budgets)).to(torch::kFloat);
            auto [ref_val, ref_idx] = torch::max(ref.index({t_test_mask}), 1);

        for (const auto &b : sweep)
        {
            auto cfg = make_cfg(b);
            torch::Tensor cand = model_forward(cfg).to(torch::kFloat);
            bool nonfinite = !torch::isfinite(cand).all().item<bool>();

            auto diff = ref - cand;
            double rmse = torch::sqrt(torch::mean(diff * diff)).item<double>();
            double max_abs = torch::max(torch::abs(diff)).item<double>();
            // Outputs are log-probabilities, so KL(ref||cand) is
            // sum_c exp(ref_c) * (ref_c - cand_c), averaged over nodes.
            double kl =
                torch::mean(torch::sum(torch::exp(ref) * (ref - cand), 1))
                    .item<double>();

            auto [cand_val, cand_idx] = torch::max(cand.index({t_test_mask}), 1);
            double agree = torch::sum(cand_idx == ref_idx).item<double>() * 100.0 /
                           cand_idx.sizes()[0];
            double acc = torch::sum(cand_idx == labels_test).item<double>() *
                         100.0 / cand_idx.sizes()[0];

            std::vector<double> reps_ms;
            for (int r = 0; r < reps; ++r)
            {
                cudaDeviceSynchronize();
                double s = get_time();
                model_forward(cfg);
                cudaDeviceSynchronize();
                double e = get_time();
                if (r >= 3 || reps <= 3)
                {
                    reps_ms.push_back(e - s);
                }
            }

            std::string plans = plans_to_string(cfg);
            std::cout << epoch << "," << budgets_to_string(b) << "," << plans
                      << "," << rmse << "," << max_abs << "," << kl << ","
                      << agree << "," << acc << "," << calc_mean(reps_ms) << ","
                      << calc_std(reps_ms) << "," << (nonfinite ? 1 : 0)
                      << std::endl;

            if (csv)
            {
                fprintf(csv,
                        "sensitivity,%s,%d,%s,%s,%s,%.8e,%.8e,%.8e,%.4f,%.4f,%.6f,%.6f,%d\n",
                        kPrecName, epoch, budgets_to_string(b).c_str(),
                        budgets_to_string(ref_budgets).c_str(), plans.c_str(),
                        rmse, max_abs, kl, agree, acc, calc_mean(reps_ms),
                        calc_std(reps_ms), nonfinite ? 1 : 0);
                fflush(csv);
            }
        }
        };

        std::cout << "epoch,budgets,plans,logit_rmse,logit_max_abs,kl,"
                     "top1_agree_pct,test_acc_pct,fwd_ms_mean,fwd_ms_std,nonfinite"
                  << std::endl;

        if (warmup_precision == "fp32")
        {
            // Train the identical network entirely in fp32 -- fp32 parameters,
            // fp32 dense layers, fp32 SpMM on the full-width plan -- so the
            // weight set the sweep scores has never seen a 16-bit aggregation.
            // The sweep then casts those weights to the 16-bit type per forward
            // (lin(), master32_ branch), which is the "train fp32, infer 16-bit"
            // question rather than the in-precision one run_training answers.
            auto criterion = torch::nn::CrossEntropyLoss();
            torch::Tensor labels_train = t_labs.index({t_train_mask});
            g_probe_record = false;
            net->train();
            for (int epoch = 1; epoch <= warmup_epochs; ++epoch)
            {
                optimizer.zero_grad();
                torch::Tensor pred = net->forward_fp32(t_iden32, fw, nrows);
                torch::Tensor loss =
                    criterion(pred.index({t_train_mask}), labels_train);
                loss.backward();
                optimizer.step();
                if (eval_every > 0 && epoch % eval_every == 0)
                {
                    score_sweep(epoch);
                    net->train();
                }
            }
            g_probe_record = true;

            // The fp32 accuracy of these same weights: the baseline the sweep's
            // rows should be read against, since the 0|0 row is already a
            // 16-bit forward.
            {
                net->eval();
                torch::NoGradGuard ng;
                torch::Tensor pred = net->forward_fp32(t_iden32, fw, nrows);
                auto [v, idx] = torch::max(pred.index({t_test_mask}), 1);
                double acc = torch::sum(idx == labels_test).item<double>() *
                             100.0 / idx.sizes()[0];
                std::cout << "fp32 inference accuracy at these weights: " << acc
                          << std::endl;
            }
        }
        else if (eval_every > 0)
        {
            run_training(ref_budgets, warmup_epochs, /*report=*/false,
                         [&](int epoch) {
                             if (epoch % eval_every == 0)
                             {
                                 score_sweep(epoch);
                             }
                         });
        }
        else
        {
            run_training(ref_budgets, warmup_epochs, /*report=*/false);
        }
        score_sweep(warmup_epochs);
    }
    else
    {
        std::cerr << "Unknown mode: " << mode << std::endl;
        usage(argv[0]);
        return 1;
    }

    if (csv)
    {
        fclose(csv);
    }

    if (g_tc.enabled)
    {
        CUDA_CHECK(cudaFree(g_tc.dATC));
        CUDA_CHECK(cudaFree(g_tc.dBT));
        CUDA_CHECK(cudaFree(g_tc.dCT32));
        if (g_tc.dCT16)
        {
            CUDA_CHECK(cudaFree(g_tc.dCT16));
        }
        CUDA_CHECK(cudaFree(g_tc.xCoords));
        CUDA_CHECK(cudaFree(g_tc.yCoords));
        CUDA_CHECK(cudaFree(g_tc.tcOffsets));
        CUDA_CHECK(cudaFree(g_tc.mapRowsD));
        CUDA_CHECK(cudaFree(g_tc.mapColsD));
        CUDA_CHECK(cudaStreamDestroy(g_tc.stream));
        CUDA_CHECK(cudaEventDestroy(g_tc.readyForTC));
        CUDA_CHECK(cudaEventDestroy(g_tc.tcDone));
    }

    return 0;
}
