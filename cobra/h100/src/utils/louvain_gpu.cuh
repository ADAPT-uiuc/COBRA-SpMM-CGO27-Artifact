#pragma once
// Native CUDA Louvain reordering that works directly on a CSR matrix already on
// the device. There is no separate graph build at level 0: self-loops stay in the
// CSR and are skipped by sorting them to the end of each vertex's range.
//
// Local move, per iteration:
//   1. key[e] = (row, community of column), with self-loops mapped to a sentinel.
//   2. Sort the keys. Each vertex's edges keep the range off[v]..off[v+1], and the
//      edges to one community are now adjacent.
//   3. One thread per vertex walks its range and picks the best gain.
//   4. Moves are simultaneous, so iterations alternate between moves to higher and
//      to lower community ids, which prevents pairs of vertices from swapping.
// Vertices are then merged per community and the next level starts. The result
// does not depend on scheduling, so it is deterministic on a given GPU.

#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace lgpu {

typedef unsigned long long ull;
static constexpr unsigned kSelf = 0xFFFFFFFFu;

#define LG_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "[louvain_gpu] %s at %s:%d\n", cudaGetErrorString(e_), \
                 __FILE__, __LINE__); std::abort(); } } while (0)

static inline double now() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Options {
    double threshold = 1e-2;   // stop when a level or an up+down pair gains less
    int maxIters = 20;         // iterations per level
    int maxLevels = 100;
    bool hierarchical = false; // also order by sub-communities
    int sampleCap = 0;         // level 0: use at most this many evenly spaced edges per
                               // row when choosing moves (0 = all)
    bool useModularity = true; // false: stop on moved vertices and community count,
                               // with no modularity computation or undo
    double moveFrac = 0.0;     // without modularity: stop when at most this fraction moved
    bool prune = false;        // from the third iteration, only revisit vertices
                               // with a neighbour that moved in the last two
};

// Settings per graph type. A matrix that can use Tensor Cores needs accurate
// communities, because TC blocks form from them; a matrix that cannot only needs
// locality, so sampling each row's edges is enough. The test is the tuner's own
// gate: TC non-zeros cannot reach floor(nrows * gamma) when nnz is below it.
static inline Options presetFor(long long nrows, long long nnz, double gamma) {
    Options o;
    o.hierarchical = true;
    o.useModularity = false;
    if (nnz >= (long long)((double)nrows * gamma)) {
        o.maxIters = 10;
        o.moveFrac = 0.01;
    } else {
        o.maxIters = 6;
        o.sampleCap = 128;
    }
    return o;
}

struct Stats {
    double init = 0, keys = 0, sort = 0, move = 0, quality = 0, coarsen = 0,
           order = 0, relabel = 0, total = 0;
    int levels = 0, iters = 0, communities = 0;
    double modularity = 0;
};

struct Level {
    int n = 0;
    long long nnz = 0;
    int *off = nullptr, *adj = nullptr, *row = nullptr;
    double *wt = nullptr;  // nullptr at level 0: every weight is 1
    double *k = nullptr;
    bool owned = false;
    void release() {
        if (owned) { cudaFree(off); cudaFree(adj); cudaFree(wt); }
        cudaFree(row); cudaFree(k);
        *this = Level();
    }
};

static const int T = 256;
static inline unsigned grid(long long c) { return (unsigned)((c + T - 1) / T); }

__global__ void row_of_edge(const int *off, int n, int *row) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) for (int e = off[v]; e < off[v + 1]; e++) row[e] = v;
}

// Level 0 weighted degree: entries in the row, minus a self-loop if present.
__global__ void degree0(const int *off, const int *adj, int n, double *k) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    int d = 0;
    for (int e = off[v]; e < off[v + 1]; e++) d += (adj[e] != v);
    k[v] = d;
}

// Keys for the active rows, written contiguously. `act` is null when every row is
// active, and then pos == e.
__global__ void make_keys(const int *row, const int *adj, const int *C, const int *off,
                          const int *acOff, const int *act, const double *wt, long long nnz,
                          int cap, ull *key, double *wtS) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nnz) return;
    int v = row[e], u = adj[e];
    if (act && !act[v]) return;
    long long pos = (act || cap) ? (long long)acOff[v] + e - off[v] : e;
    if (cap) {                      // keep exactly `cap` evenly spaced entries
        const long long i = e - off[v], d = off[v + 1] - off[v];
        if (d > cap) {
            const long long p = i * cap / d;
            if (i > 0 && (i - 1) * cap / d == p) return;
            pos = (long long)acOff[v] + p;
        }
    }
    key[pos] = ((ull)v << 32) | (u == v ? kSelf : (unsigned)C[u]);
    if (wt) wtS[pos] = wt[e];
}

__global__ void capped_degree(const int *off, int n, int cap, int *deg) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) { int d = off[v + 1] - off[v]; deg[v] = d > cap ? cap : d; }
}

__global__ void active_degree(const int *off, const int *act, int n, int *deg) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) deg[v] = act[v] ? off[v + 1] - off[v] : 0;
}

__global__ void mark_changed(const int *row, const int *adj, const int *a, const int *b,
                             long long nnz, int *mark) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nnz) return;
    int v = row[e];
    if (a[v] != b[v]) { mark[adj[e]] = 1; mark[v] = 1; }
}

__global__ void or_marks(const int *a, const int *b, int n, int *c) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) c[v] = a[v] | b[v];
}

__global__ void edge_flags(const ull *key, long long m, int *flag) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < m) flag[e] = (e == 0 || key[e] != key[e - 1]) ? 1 : 0;
}

__global__ void run_starts(const int *flag, const int *runIdx, long long m, int *start) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < m && flag[e]) start[runIdx[e] - 1] = (int)e;
}

// One (community, weight) entry per run. P is the prefix sum of the weights, or null
// for unit weights, where the weight is just the run length.
__global__ void run_values(const ull *key, const int *start, const double *P, int runs,
                           unsigned *runC, double *runW) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= runs) return;
    int a = start[r], b = start[r + 1];
    runC[r] = (unsigned)key[a];
    runW[r] = P ? P[b - 1] - (a ? P[a - 1] : 0.0) : (double)(b - a);
}

__global__ void copy_double(const double *a, long long n, double *b) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i];
}

__global__ void add_sigma(const int *C, const double *k, int n, double *sigma) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) atomicAdd(&sigma[C[v]], k[v]);
}

// Each vertex walks its compressed runs, which are sorted by community.
__global__ void best_move(const unsigned *runC, const double *runW, const int *runIdx,
                          const int *acOff, const int *off, const int *C, const double *k, const double *sigma,
                          int n, double m2, int up, int *next) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;
    const int cur = C[v];
    next[v] = cur;
    if (acOff[v] >= acOff[v + 1]) return;
    const int first = runIdx[acOff[v]] - 1, last = runIdx[acOff[v + 1] - 1];
    // With sampling, scale the sampled edge counts up to the full row.
    const double scale = (double)(off[v + 1] - off[v]) / (double)(acOff[v + 1] - acOff[v]);
    double eOwn = 0;
    for (int r = first; r < last; r++) {
        if ((int)runC[r] >= cur || runC[r] == kSelf) {
            if ((int)runC[r] == cur) eOwn = runW[r] * scale;
            break;
        }
    }
    double bestGain = 1e-12;
    int best = cur;
    const double sigmaOwn = sigma[cur] - k[v];
    for (int r = first; r < last; r++) {
        const unsigned c = runC[r];
        if (c == kSelf) break;
        if ((int)c == cur || (up ? (int)c < cur : (int)c > cur)) continue;
        double gain = (runW[r] * scale - eOwn) - k[v] * (sigma[c] - sigmaOwn) / m2;
        if (gain > bestGain) { bestGain = gain; best = (int)c; }
    }
    next[v] = best;
}

struct InternalWeight {
    const int *row, *adj, *C;
    const double *wt;
    bool skipSelf;
    __host__ __device__ double operator()(long long e) const {
        int v = row[e], u = adj[e];
        if (skipSelf && u == v) return 0.0;
        return C[v] == C[u] ? (wt ? wt[e] : 1.0) : 0.0;
    }
};

struct SquareOf {
    const double *a;
    __host__ __device__ double operator()(long long i) const { return a[i] * a[i]; }
};

struct CountDiff {
    const int *a, *b;
    __host__ __device__ long long operator()(long long i) const { return a[i] != b[i] ? 1 : 0; }
};

struct NotDropped {
    const ull *k;
    __host__ __device__ long long operator()(long long i) const { return k[i] != ~0ull ? 1 : 0; }
};

__global__ void mark_used(const int *C, int n, int *used) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) used[C[v]] = 1;
}

__global__ void map_dense(const int *C, const int *cum, int n, int *dense) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) dense[v] = cum[C[v]] - 1;
}

__global__ void coarse_keys(const int *row, const int *adj, const double *wt, const int *dense,
                            long long nnz, bool dropSelf, ull *key, double *w) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nnz) return;
    int v = row[e], u = adj[e];
    if (dropSelf && v == u) { key[e] = ~0ull; w[e] = 0; return; }
    key[e] = ((ull)dense[v] << 32) | (unsigned)dense[u];
    w[e] = wt ? wt[e] : 1.0;
}

__global__ void run_flags(const ull *key, long long nnz, int *flag) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < nnz) flag[e] = (e == 0 || key[e] != key[e - 1]) ? 1 : 0;
}

__global__ void gather_runs(const ull *key, const int *start, const double *P, int runs,
                            int *adj, int *row, int *cnt, double *wt) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= runs) return;
    int a = start[r], b = start[r + 1];
    adj[r] = (int)(unsigned)key[a];
    row[r] = (int)(key[a] >> 32);
    wt[r] = P ? P[b - 1] - (a ? P[a - 1] : 0.0) : (double)(b - a);
    atomicAdd(&cnt[row[r] + 1], 1);
}

__global__ void coarse_degree(const int *row, const double *wt, long long nnz, double *k) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < nnz) atomicAdd(&k[row[e]], wt[e]);
}

__global__ void compose(const int *dense, int n0, int *comp) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n0) comp[v] = dense[comp[v]];
}

__global__ void order_keys(const int *comm, const int *order, int n, ull *key) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) key[i] = ((ull)comm[order[i]] << 32) | (unsigned)i;
}

__global__ void apply_order(const ull *key, const int *prev, int n, int *order) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) order[i] = prev[(unsigned)key[i]];
}

__global__ void invert(const int *order, int n, int *newid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) newid[order[i]] = i;
}

__global__ void relabel_keys(const int *row, const int *adj, const int *newid, long long nnz, ull *key) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < nnz) key[e] = ((ull)newid[row[e]] << 32) | (unsigned)newid[adj[e]];
}

__global__ void split_keys(const ull *key, long long nnz, int *adj, int *cnt) {
    long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nnz) return;
    adj[e] = (int)(unsigned)key[e];
    atomicAdd(&cnt[(int)(key[e] >> 32) + 1], 1);
}

template <class T>
static void saveNpy(const std::string &p, const char *descr, const T *d, size_t n) {
    std::string h = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (" +
                    std::to_string(n) + ",), }";
    size_t total = 10 + h.size() + 1;
    h += std::string((64 - total % 64) % 64, ' ') + "\n";
    std::ofstream f(p, std::ios::binary);
    unsigned short len = (unsigned short)h.size();
    f.write("\x93NUMPY\x01\x00", 8);
    f.write((char *)&len, 2);
    f.write(h.data(), h.size());
    f.write((const char *)d, n * sizeof(T));
    if (!f) { std::fprintf(stderr, "[louvain_gpu] failed writing %s\n", p.c_str()); std::abort(); }
}

struct Result {
    int *order = nullptr;      // new position -> old vertex
    int *offsets = nullptr;    // reordered CSR
    int *columns = nullptr;
    void release() { cudaFree(order); cudaFree(offsets); cudaFree(columns); *this = Result(); }
};

template <class F> static void timed(double &slot, F &&f) {
    double t = now();
    f();
    LG_CHECK(cudaDeviceSynchronize());
    slot += now() - t;
}

static Result reorder(const int *dOff, const int *dIds, int n0, long long nnz0,
                      const Options &opt, Stats &st) {
    st = Stats();
    double tStart = now();
    Result res;
    Level L;
    L.n = n0; L.nnz = nnz0; L.off = const_cast<int *>(dOff); L.adj = const_cast<int *>(dIds);

    int *comp;
    std::vector<int *> levelsComm;
    LG_CHECK(cudaMalloc(&comp, n0 * sizeof(int)));
    timed(st.init, [&] {
        thrust::copy(thrust::device, thrust::counting_iterator<int>(0),
                     thrust::counting_iterator<int>(n0), comp);
        LG_CHECK(cudaMalloc(&L.row, nnz0 * sizeof(int)));
        LG_CHECK(cudaMalloc(&L.k, n0 * sizeof(double)));
        row_of_edge<<<grid(n0), T>>>(L.off, n0, L.row);
        degree0<<<grid(n0), T>>>(L.off, L.adj, n0, L.k);
    });
    const double m2 = thrust::reduce(thrust::device, L.k, L.k + n0, 0.0);
    bool level0 = true;
    double Q = -1.0;

    for (int lev = 0; lev < opt.maxLevels && L.n > 1; lev++) {
        const int n = L.n;
        const long long nnz = L.nnz;
        ull *key; double *wtS = nullptr, *sigma; int *C, *next, *saved;
        LG_CHECK(cudaMalloc(&key, nnz * sizeof(ull)));
        if (L.wt) LG_CHECK(cudaMalloc(&wtS, nnz * sizeof(double)));
        LG_CHECK(cudaMalloc(&sigma, n * sizeof(double)));
        LG_CHECK(cudaMalloc(&C, n * sizeof(int)));
        LG_CHECK(cudaMalloc(&next, n * sizeof(int)));
        LG_CHECK(cudaMalloc(&saved, n * sizeof(int)));
        thrust::copy(thrust::device, thrust::counting_iterator<int>(0),
                     thrust::counting_iterator<int>(n), C);

        auto computeSigma = [&] {
            LG_CHECK(cudaMemset(sigma, 0, n * sizeof(double)));
            add_sigma<<<grid(n), T>>>(C, L.k, n, sigma);
        };
        auto quality = [&] {
            thrust::counting_iterator<long long> f(0);
            double in = thrust::transform_reduce(thrust::device, f, f + nnz,
                InternalWeight{L.row, L.adj, C, L.wt, level0}, 0.0, thrust::plus<double>());
            double sq = thrust::transform_reduce(thrust::device, f, f + n,
                SquareOf{sigma}, 0.0, thrust::plus<double>());
            return in / m2 - sq / (m2 * m2);
        };
        timed(st.quality, [&] { computeSigma(); if (opt.useModularity) Q = quality(); });
        const double Qstart = Q;
        double Qpair = Q;

        int *flag, *runIdx, *start, *acOff, *deg = nullptr, *markA = nullptr, *markB = nullptr,
            *act = nullptr;
        unsigned *runC; double *runW, *P = nullptr;
        LG_CHECK(cudaMalloc(&flag, nnz * sizeof(int)));
        LG_CHECK(cudaMalloc(&runIdx, nnz * sizeof(int)));
        LG_CHECK(cudaMalloc(&start, (nnz + 1) * sizeof(int)));
        LG_CHECK(cudaMalloc(&runC, nnz * sizeof(unsigned)));
        LG_CHECK(cudaMalloc(&runW, nnz * sizeof(double)));
        LG_CHECK(cudaMalloc(&acOff, (n + 1) * sizeof(int)));
        if (L.wt) LG_CHECK(cudaMalloc(&P, nnz * sizeof(double)));
        int *capDeg = nullptr;
        if (level0 && opt.sampleCap > 0) LG_CHECK(cudaMalloc(&capDeg, n * sizeof(int)));
        if (opt.prune) {
            LG_CHECK(cudaMalloc(&deg, n * sizeof(int)));
            LG_CHECK(cudaMalloc(&markA, n * sizeof(int)));
            LG_CHECK(cudaMalloc(&markB, n * sizeof(int)));
            LG_CHECK(cudaMalloc(&act, n * sizeof(int)));
            LG_CHECK(cudaMemset(markA, 0, n * sizeof(int)));
            LG_CHECK(cudaMemset(markB, 0, n * sizeof(int)));
        }

        for (int it = 0; it < opt.maxIters; it++) {
            int up = (it % 2 == 0);
            const bool pruned = opt.prune && it >= 2;
            const int cap = (level0 && opt.sampleCap > 0) ? opt.sampleCap : 0;
            long long m = nnz;
            timed(st.keys, [&] {
                if (pruned) {
                    or_marks<<<grid(n), T>>>(markA, markB, n, act);
                    active_degree<<<grid(n), T>>>(L.off, act, n, deg);
                    LG_CHECK(cudaDeviceSynchronize());
                    LG_CHECK(cudaMemset(acOff, 0, sizeof(int)));
                    thrust::inclusive_scan(thrust::device, deg, deg + n, acOff + 1);
                    int total;
                    LG_CHECK(cudaMemcpy(&total, acOff + n, sizeof(int), cudaMemcpyDeviceToHost));
                    m = total;
                } else if (cap) {
                    if (it == 0) {
                        capped_degree<<<grid(n), T>>>(L.off, n, cap, capDeg);
                        LG_CHECK(cudaDeviceSynchronize());
                        LG_CHECK(cudaMemset(acOff, 0, sizeof(int)));
                        thrust::inclusive_scan(thrust::device, capDeg, capDeg + n, acOff + 1);
                    }
                    int total;
                    LG_CHECK(cudaMemcpy(&total, acOff + n, sizeof(int), cudaMemcpyDeviceToHost));
                    m = total;
                } else {
                    LG_CHECK(cudaMemcpy(acOff, L.off, (n + 1) * sizeof(int), cudaMemcpyDeviceToDevice));
                }
                if (m > 0)
                    make_keys<<<grid(nnz), T>>>(L.row, L.adj, C, L.off, acOff, pruned ? act : nullptr,
                                                L.wt, nnz, cap, key, wtS);
            });
            if (m == 0) break;
            timed(st.sort, [&] {
                if (L.wt) thrust::sort_by_key(thrust::device, key, key + m, wtS);
                else thrust::sort(thrust::device, key, key + m);
            });
            long long moved;
            timed(st.move, [&] {
                LG_CHECK(cudaMemcpy(saved, C, n * sizeof(int), cudaMemcpyDeviceToDevice));
                edge_flags<<<grid(m), T>>>(key, m, flag);
                LG_CHECK(cudaDeviceSynchronize());
                thrust::inclusive_scan(thrust::device, flag, flag + m, runIdx);
                int runs;
                LG_CHECK(cudaMemcpy(&runs, runIdx + m - 1, sizeof(int), cudaMemcpyDeviceToHost));
                run_starts<<<grid(m), T>>>(flag, runIdx, m, start);
                LG_CHECK(cudaDeviceSynchronize());
                int mi = (int)m;
                LG_CHECK(cudaMemcpy(start + runs, &mi, sizeof(int), cudaMemcpyHostToDevice));
                if (L.wt) thrust::inclusive_scan(thrust::device, wtS, wtS + m, P);
                run_values<<<grid(runs), T>>>(key, start, L.wt ? P : nullptr, runs, runC, runW);
                best_move<<<grid(n), T>>>(runC, runW, runIdx, acOff, L.off, C, L.k, sigma, n, m2, up, next);
                LG_CHECK(cudaDeviceSynchronize());
                thrust::counting_iterator<long long> f(0);
                moved = thrust::transform_reduce(thrust::device, f, f + n, CountDiff{C, next},
                                                 0LL, thrust::plus<long long>());
                std::swap(C, next);
                computeSigma();
                if (opt.prune) {
                    std::swap(markA, markB);
                    LG_CHECK(cudaMemset(markA, 0, n * sizeof(int)));
                    mark_changed<<<grid(nnz), T>>>(L.row, L.adj, saved, C, nnz, markA);
                }
            });
            st.iters++;
            if (!opt.useModularity) {
                if (moved == 0 || (it >= 1 && moved <= opt.moveFrac * n)) break;
                continue;
            }
            double Qnew;
            timed(st.quality, [&] { Qnew = quality(); });
            if (Qnew < Q) {            // simultaneous moves made it worse: undo
                std::swap(C, saved);
                timed(st.quality, [&] { computeSigma(); });
                break;
            }
            Q = Qnew;
            if (moved == 0 && it > 0) break;
            if (it % 2 == 1) {         // judge a full up+down pair
                if (Q - Qpair < opt.threshold) break;
                Qpair = Q;
            }
        }
        cudaFree(flag); cudaFree(runIdx); cudaFree(start); cudaFree(runC); cudaFree(runW);
        cudaFree(capDeg); cudaFree(acOff); cudaFree(P); cudaFree(deg); cudaFree(markA); cudaFree(markB); cudaFree(act);

        int *used, *cum, *dense;
        int ncomm;
        Level N;
        timed(st.coarsen, [&] {
            LG_CHECK(cudaMalloc(&used, n * sizeof(int)));
            LG_CHECK(cudaMalloc(&cum, n * sizeof(int)));
            LG_CHECK(cudaMalloc(&dense, n * sizeof(int)));
            LG_CHECK(cudaMemset(used, 0, n * sizeof(int)));
            mark_used<<<grid(n), T>>>(C, n, used);
            LG_CHECK(cudaDeviceSynchronize());
            thrust::inclusive_scan(thrust::device, used, used + n, cum);
            LG_CHECK(cudaMemcpy(&ncomm, cum + n - 1, sizeof(int), cudaMemcpyDeviceToHost));
            map_dense<<<grid(n), T>>>(C, cum, n, dense);
            compose<<<grid(n0), T>>>(dense, n0, comp);
            LG_CHECK(cudaDeviceSynchronize());
        });
        st.levels++;
        int *snap;
        LG_CHECK(cudaMalloc(&snap, n0 * sizeof(int)));
        LG_CHECK(cudaMemcpy(snap, comp, n0 * sizeof(int), cudaMemcpyDeviceToDevice));
        levelsComm.push_back(snap);
        st.communities = ncomm;

        bool stop = (ncomm == n) || (lev + 1 >= opt.maxLevels) ||
                    (opt.useModularity ? (Q - Qstart < opt.threshold) : (ncomm > 0.9 * n));
        if (!stop) timed(st.coarsen, [&] {
            double *w, *Pc = nullptr;
            int *flag, *runEnd, *rs;
            LG_CHECK(cudaMalloc(&w, nnz * sizeof(double)));
            LG_CHECK(cudaMalloc(&flag, nnz * sizeof(int)));
            LG_CHECK(cudaMalloc(&runEnd, nnz * sizeof(int)));
            LG_CHECK(cudaMalloc(&rs, (nnz + 1) * sizeof(int)));
            coarse_keys<<<grid(nnz), T>>>(L.row, L.adj, L.wt, dense, nnz, level0, key, w);
            LG_CHECK(cudaDeviceSynchronize());
            if (L.wt) thrust::sort_by_key(thrust::device, key, key + nnz, w);
            else thrust::sort(thrust::device, key, key + nnz);
            long long valid = nnz;
            if (level0) {
                thrust::counting_iterator<long long> f(0);
                valid = thrust::transform_reduce(thrust::device, f, f + nnz, NotDropped{key}, 0LL,
                                                 thrust::plus<long long>());
            }
            run_flags<<<grid(valid), T>>>(key, valid, flag);
            LG_CHECK(cudaDeviceSynchronize());
            thrust::inclusive_scan(thrust::device, flag, flag + valid, runEnd);
            int runs;
            LG_CHECK(cudaMemcpy(&runs, runEnd + valid - 1, sizeof(int), cudaMemcpyDeviceToHost));
            N.n = ncomm; N.nnz = runs; N.owned = true;
            LG_CHECK(cudaMalloc(&N.off, (ncomm + 1) * sizeof(int)));
            LG_CHECK(cudaMalloc(&N.adj, runs * sizeof(int)));
            LG_CHECK(cudaMalloc(&N.row, runs * sizeof(int)));
            LG_CHECK(cudaMalloc(&N.wt, runs * sizeof(double)));
            LG_CHECK(cudaMalloc(&N.k, ncomm * sizeof(double)));
            LG_CHECK(cudaMemset(N.off, 0, (ncomm + 1) * sizeof(int)));
            LG_CHECK(cudaMemset(N.wt, 0, runs * sizeof(double)));
            LG_CHECK(cudaMemset(N.k, 0, ncomm * sizeof(double)));
            run_starts<<<grid(valid), T>>>(flag, runEnd, valid, rs);
            LG_CHECK(cudaDeviceSynchronize());
            int vi = (int)valid;
            LG_CHECK(cudaMemcpy(rs + runs, &vi, sizeof(int), cudaMemcpyHostToDevice));
            if (L.wt) {
                LG_CHECK(cudaMalloc(&Pc, nnz * sizeof(double)));
                thrust::inclusive_scan(thrust::device, w, w + valid, Pc);
            }
            gather_runs<<<grid(runs), T>>>(key, rs, Pc, runs, N.adj, N.row, N.off, N.wt);
            LG_CHECK(cudaDeviceSynchronize());
            thrust::inclusive_scan(thrust::device, N.off, N.off + ncomm + 1, N.off);
            coarse_degree<<<grid(runs), T>>>(N.row, N.wt, runs, N.k);
            cudaFree(w); cudaFree(flag); cudaFree(runEnd); cudaFree(rs); cudaFree(Pc);
        });
        cudaFree(key); cudaFree(wtS); cudaFree(sigma); cudaFree(C); cudaFree(next); cudaFree(saved);
        cudaFree(used); cudaFree(cum); cudaFree(dense);
        if (stop) break;
        L.release();
        L = N;
        level0 = false;
    }
    st.modularity = Q;
    // Keep the level-0 row array for relabeling: rebuild it if it was released.
    int *row0;
    LG_CHECK(cudaMalloc(&row0, nnz0 * sizeof(int)));
    row_of_edge<<<grid(n0), T>>>(dOff, n0, row0);
    LG_CHECK(cudaDeviceSynchronize());
    L.release();

    int *prev; ull *okey;
    LG_CHECK(cudaMalloc(&res.order, n0 * sizeof(int)));
    LG_CHECK(cudaMalloc(&prev, n0 * sizeof(int)));
    LG_CHECK(cudaMalloc(&okey, n0 * sizeof(ull)));
    timed(st.order, [&] {
        thrust::copy(thrust::device, thrust::counting_iterator<int>(0),
                     thrust::counting_iterator<int>(n0), res.order);
        size_t first = opt.hierarchical ? 0 : levelsComm.size() - 1;
        for (size_t l = first; l < levelsComm.size(); l++) {
            order_keys<<<grid(n0), T>>>(levelsComm[l], res.order, n0, okey);
            LG_CHECK(cudaDeviceSynchronize());
            thrust::sort(thrust::device, okey, okey + n0);
            LG_CHECK(cudaMemcpy(prev, res.order, n0 * sizeof(int), cudaMemcpyDeviceToDevice));
            apply_order<<<grid(n0), T>>>(okey, prev, n0, res.order);
            LG_CHECK(cudaDeviceSynchronize());
        }
    });
    cudaFree(prev); cudaFree(okey); cudaFree(comp);
    for (int *p : levelsComm) cudaFree(p);

    timed(st.relabel, [&] {
        int *newid; ull *rkey;
        LG_CHECK(cudaMalloc(&newid, n0 * sizeof(int)));
        LG_CHECK(cudaMalloc(&rkey, nnz0 * sizeof(ull)));
        LG_CHECK(cudaMalloc(&res.columns, nnz0 * sizeof(int)));
        LG_CHECK(cudaMalloc(&res.offsets, (n0 + 1) * sizeof(int)));
        LG_CHECK(cudaMemset(res.offsets, 0, (n0 + 1) * sizeof(int)));
        invert<<<grid(n0), T>>>(res.order, n0, newid);
        relabel_keys<<<grid(nnz0), T>>>(row0, dIds, newid, nnz0, rkey);
        LG_CHECK(cudaDeviceSynchronize());
        thrust::sort(thrust::device, rkey, rkey + nnz0);
        split_keys<<<grid(nnz0), T>>>(rkey, nnz0, res.columns, res.offsets);
        LG_CHECK(cudaDeviceSynchronize());
        thrust::inclusive_scan(thrust::device, res.offsets, res.offsets + n0 + 1, res.offsets);
        cudaFree(newid); cudaFree(rkey);
    });
    cudaFree(row0);
    st.total = now() - tStart;
    return res;
}

}  // namespace lgpu
