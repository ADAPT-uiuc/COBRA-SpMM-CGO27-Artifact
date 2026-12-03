// Writes the dense input and the fp32 reference result that every SpMM system uses for a
// matrix: hB.npy (rows x 256, std::mt19937(42), normal(0, 2), as generated inside COBRA's and
// cuSPARSE's harnesses) and hC.npy (A * hB in fp32 on the CPU, every non-zero of A set to 1).
// Both are flat float32 arrays, as in the shipped dataset.
// Usage: export_dense <matrix_dir/> [out_dir/]   (out_dir defaults to matrix_dir)
#include "src/utils/cuda_utils.h"
#include "src/utils/generate.h"
#include "src/utils/verify.h"
#include <random>

typedef int ind1_t;
typedef int ind2_t;
typedef float val_t;
typedef CSRCMatrix<ind1_t, ind2_t, val_t> SM;

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "usage: export_dense <matrix_dir/> [out_dir/]" << std::endl;
        return 2;
    }
    std::string in = argv[1], out = argc > 2 ? argv[2] : argv[1];
    if (in.back() != '/') in += '/';
    if (out.back() != '/') out += '/';

    SM adj;
    readSM_npy32<SM>(in, &adj);
    const int N = 256, M = adj.nrows(), K = adj.ncols();
    std::cout << in << ": " << M << " rows, " << adj.nvals() << " non-zeros" << std::endl;

    std::vector<float> hB((size_t)K * N), hC((size_t)M * N, 0.0f);
    std::mt19937 gen(42);
    std::normal_distribution<float> distribution(0, 2);
    for (auto &x : hB) x = distribution(gen);
    gSpMM(&adj, N, hB.data(), hC.data());

    const unsigned long shapeB[1] = {(unsigned long)hB.size()};
    const unsigned long shapeC[1] = {(unsigned long)hC.size()};
    npy::SaveArrayAsNumpy(out + "hB.npy", false, 1, shapeB, hB.data());
    npy::SaveArrayAsNumpy(out + "hC.npy", false, 1, shapeC, hC.data());
    std::cout << "wrote " << out << "hB.npy and " << out << "hC.npy" << std::endl;
    return 0;
}
