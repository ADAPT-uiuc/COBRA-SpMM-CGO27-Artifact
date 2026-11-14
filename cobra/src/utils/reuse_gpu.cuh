#pragma once
// Reuse of the dense input under a matrix's own access order: the fraction of
// non-zeros whose column was accessed within the previous `window` non-zeros in CSR
// order. Sorting (column, position) keys puts each column's accesses next to each
// other, in position order. Shared by the tuner and the calibration.

#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

struct ReuseKey {
    const int *ids;
    unsigned long long nnz;
    __host__ __device__ unsigned long long operator()(long long e) const {
        return (unsigned long long)ids[e] * nnz + (unsigned long long)e;
    }
};

struct ReuseHit {
    const unsigned long long *key;
    unsigned long long nnz, window;
    __host__ __device__ long long operator()(long long i) const {
        const unsigned long long a = key[i], b = key[i + 1];
        return (a / nnz == b / nnz && b - a <= window) ? 1 : 0;
    }
};

static double columnReuseOnDevice(const int *dIds, long long nnz, long long window) {
    if (nnz <= 0) return 0.0;
    thrust::device_vector<unsigned long long> d_key(nnz);
    thrust::counting_iterator<long long> first(0);
    thrust::transform(thrust::device, first, first + nnz, d_key.begin(),
                      ReuseKey{dIds, (unsigned long long)nnz});
    thrust::sort(thrust::device, d_key.begin(), d_key.end());
    long long hits = thrust::transform_reduce(
        thrust::device, first, first + (nnz - 1),
        ReuseHit{thrust::raw_pointer_cast(d_key.data()), (unsigned long long)nnz,
                 (unsigned long long)window},
        0LL, thrust::plus<long long>());
    return (double)hits / (double)nnz;
}
