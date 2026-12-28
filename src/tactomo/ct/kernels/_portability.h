#pragma once

#ifdef __CUDACC__
#define TACTOMO_GLOBAL __global__
#define TACTOMO_DEVICE __device__ __forceinline__
#define TACTOMO_LOOP(index, count)                                                \
    for (long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; \
         index < (count); index += static_cast<long long>(blockDim.x) * gridDim.x)
#define TACTOMO_CPU_PARAM
#define TACTOMO_CPU_ARG
#define TACTOMO_FOR(index, count, work, scatter, batches) TACTOMO_LOOP(index, count)
#else
#include <cmath>
#include <cstdint>
#include <cstdlib>

#define TACTOMO_GLOBAL
#define TACTOMO_DEVICE inline
#define TACTOMO_CPU_PARAM , int thread_budget
#define TACTOMO_CPU_ARG , thread_budget

#ifdef _OPENMP
#include <algorithm>
#include <omp.h>

// Each gather owns one output. Scatter writes overlap inside an image, so
// partition *only* between complete batches, preserving summation order.
struct CpuPartition {
    long long width, extra, stride;
    int workers;

    CpuPartition(long long count, int work, bool scatter, long long batches, int budget) {
        const long long tasks = scatter ? batches : count;
        stride = tasks ? count / tasks : 0;
        // Bound thread startup costs on tiny problems and avoid nested teams.
        const long long enough_work = count / std::max(1, 65536 / std::max(work, 1));
        const int limit = omp_in_parallel() ? 1 : std::min(budget, omp_get_max_threads());
        workers = int(std::max(1LL, std::min<long long>(limit, std::min(tasks, enough_work))));
        width = tasks / workers;
        extra = tasks % workers;
    }
    long long start(long long i) const { return (width * i + std::min(i, extra)) * stride; }
};

#define TACTOMO_FOR(index, count, work, scatter, batches)                           \
    const CpuPartition parts(count, work, scatter, batches, thread_budget);          \
    _Pragma("omp parallel for schedule(static) if(parts.workers > 1) num_threads(parts.workers)") \
    for (int part = 0; part < parts.workers; ++part)                               \
        for (long long index = parts.start(part), end = parts.start(part + 1); index < end; ++index)
#else
#define TACTOMO_FOR(index, count, work, scatter, batches) \
    for (long long index = 0; index < (count); ++index)
#endif

inline void atomicAdd(float* address, float value) { *address += value; }
inline int __float2int_rd(float value) { return static_cast<int>(floorf(value)); }
inline float rsqrtf(float value) { return 1.0f / sqrtf(value); }
#endif
