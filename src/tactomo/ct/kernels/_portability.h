#pragma once

#ifdef __CUDACC__
#define TACTOMO_GLOBAL __global__
#define TACTOMO_DEVICE __device__ __forceinline__
#define TACTOMO_LOOP(index, count)                                                \
    for (long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; \
         index < (count); index += static_cast<long long>(blockDim.x) * gridDim.x)
#else
#include <cmath>
#include <cstdint>
#include <cstdlib>

#define TACTOMO_GLOBAL
#define TACTOMO_DEVICE inline
#define TACTOMO_LOOP(index, count) for (long long index = 0; index < (count); ++index)

inline void atomicAdd(float* address, float value) { *address += value; }
inline int __float2int_rd(float value) { return static_cast<int>(floorf(value)); }
inline float rsqrtf(float value) { return 1.0f / sqrtf(value); }
#endif
