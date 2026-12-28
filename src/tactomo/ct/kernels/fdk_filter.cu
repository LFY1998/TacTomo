// One thread block filters one real U row. Even and odd samples form a
// complex transform of length N, half of the zero-padded real FFT length.
// Every row is independent, including rows of very different magnitudes.
namespace {

__device__ __forceinline__ int shared_slot(int index)
{
    // Spread lanes over banks when the butterfly stride falls below 32.
    return index ^ (index >> 3);
}

template<int N, int From, int To>
__device__ __forceinline__ void exchange(float2 (&x)[8], float* scratch)
{
    const int tid = threadIdx.x;
    const int src = tid % From + (tid / From) * (8 * From);
    const int dst = tid % To + (tid / To) * (8 * To);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int slot = shared_slot(src + i * From);
        scratch[slot] = x[i].x;
        scratch[slot + N] = x[i].y;
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int slot = shared_slot(dst + i * To);
        x[i] = make_float2(scratch[slot], scratch[slot + N]);
    }
}

template<int N>
__device__ __forceinline__ void convolve(
    float2 (&x)[8], float* scratch, const float2* twiddle, const float* ramp)
{
    // DIF produces bit-reversed bins. Recombine X[k] with conj(X[-k])
    // to apply the real, even responses at k and N-k. For t=-pi*k/N,
    // a=(r[k]+r[N-k])/2, b=(r[k]-r[N-k])/2, the result is
    // (a + b*sin(t))*X[k] + i*b*cos(t)*conj(X[-k]), scaled by 1/N.
    const int base = threadIdx.x * 8;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int slot = shared_slot(base + i);
        scratch[slot] = x[i].x;
        scratch[slot + N] = x[i].y;
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int index = base + i;
        const int k = __brev(index) >> (1 + __clz(N));
        // In bit-reversed order modular negation flips all bits below
        // the highest set bit. Zero pairs with itself.
        const int other = index ? index ^ ((1 << (31 - __clz(index))) - 1) : 0;
        const int slot = shared_slot(other);
        const float low = ramp[k] * (0.5f / N);
        const float high = ramp[N-k] * (0.5f / N);
        if (index == 0) {
            // Keep the small DC response separate from the Nyquist term.
            const float dc = (x[i].x + x[i].y) * low;
            const float nyquist = (x[i].x - x[i].y) * high;
            x[i] = make_float2(dc + nyquist, dc - nyquist);
            continue;
        }
        const float2 w = twiddle[k];
        const float direct = low + high + (low - high) * w.y;
        const float cross = (low - high) * w.x;
        x[i] = make_float2(direct * x[i].x + cross * scratch[slot + N],
                           direct * x[i].y + cross * scratch[slot]);
    }
}

// Three radix-2 stages per register group, then a shared-memory exchange.
// Execute the inverse DIT stages on return without a global permutation.
template<int N, int Stride, int High = 4>
__device__ __forceinline__ void filter_fft(
    float2 (&x)[8], float* scratch, const float2* twiddle, const float* ramp)
{
    const int base = threadIdx.x % Stride + (threadIdx.x / Stride) * (8 * Stride);
    #pragma unroll
    for (int h = High; h > 0; h /= 2) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = j + (j / h) * h;
            const int phase = (base + i * Stride) % (h * Stride) * (N / (h * Stride));
            const float2 w = twiddle[phase];
            const float2 a = x[i], b = x[i+h];
            const float re = a.x - b.x, im = a.y - b.y;
            x[i] = make_float2(a.x + b.x, a.y + b.y);
            x[i+h] = make_float2(re * w.x - im * w.y, re * w.y + im * w.x);
        }
    }

    if constexpr (Stride > 1) {
        constexpr int next = Stride >= 8 ? Stride / 8 : 1;
        exchange<N, Stride, next>(x, scratch);
        filter_fft<N, next, (Stride >= 8 ? 4 : Stride / 2)>(x, scratch, twiddle, ramp);
        exchange<N, next, Stride>(x, scratch);
    } else {
        convolve<N>(x, scratch, twiddle, ramp);
    }

    #pragma unroll
    for (int h = 1; h <= High; h *= 2) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = j + (j / h) * h;
            const int phase = (base + i * Stride) % (h * Stride) * (N / (h * Stride));
            const float2 w = twiddle[phase];
            const float2 a = x[i], b = x[i+h];
            const float re = b.x * w.x + b.y * w.y, im = b.y * w.x - b.x * w.y;
            x[i] = make_float2(a.x + re, a.y + im);
            x[i+h] = make_float2(a.x - re, a.y - im);
        }
    }
}

template<int N>
__device__ __forceinline__ void filter_row(
    const float* input, float* output, const float* cosine, const float* redundancy,
    const float2* twiddle, const float* ramp, int nu, int nv, int parker, int transpose)
{
    __shared__ float scratch[2*N];
    constexpr int stride = N / 8;
    const int v = blockIdx.x;
    const long long view = blockIdx.y + static_cast<long long>(blockIdx.z) * gridDim.y;
    const long long base = view * nu * nv + v;
    cosine += static_cast<long long>(v) * nu;
    if (parker)
        redundancy += static_cast<long long>(blockIdx.y) * nu;
    float2 x[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        x[i] = make_float2(0.f, 0.f);
        const int u = 2 * (threadIdx.x + i * stride);
        if (i < 4 && u < nu) {
            const long long pos = base + static_cast<long long>(u) * nv;
            x[i].x = input[pos];
            if (!transpose)
                x[i].x = x[i].x * cosine[u] * redundancy[parker ? u : 0];
            if (u + 1 < nu) {
                x[i].y = input[pos + nv];
                if (!transpose)
                    x[i].y = x[i].y * cosine[u+1] * redundancy[parker ? u+1 : 0];
            }
        }
    }
    filter_fft<N, stride>(x, scratch, twiddle, ramp);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int u = 2 * (threadIdx.x + i * stride);
        if (u < nu) {
            const long long pos = base + static_cast<long long>(u) * nv;
            output[pos] = transpose ? x[i].x * cosine[u] * redundancy[parker ? u : 0] : x[i].x;
            if (u + 1 < nu)
                output[pos + nv] = transpose ? x[i].y * cosine[u+1] * redundancy[parker ? u+1 : 0] : x[i].y;
        }
    }
}

}  // namespace

#define FDK_FILTER(N) \
extern "C" __global__ void fdk_filter_##N( \
    const float* input, float* output, const float* cosine, const float* redundancy, \
    const float2* twiddle, const float* ramp, int nu, int nv, int parker, int transpose) \
{ \
    filter_row<N>(input, output, cosine, redundancy, twiddle, ramp, nu, nv, parker, transpose); \
}

#if !defined(TACTOMO_FDK_LENGTH) || TACTOMO_FDK_LENGTH == 256
FDK_FILTER(256)
#endif
#if !defined(TACTOMO_FDK_LENGTH) || TACTOMO_FDK_LENGTH == 512
FDK_FILTER(512)
#endif
#if !defined(TACTOMO_FDK_LENGTH) || TACTOMO_FDK_LENGTH == 1024
FDK_FILTER(1024)
#endif
#if !defined(TACTOMO_FDK_LENGTH) || TACTOMO_FDK_LENGTH == 2048
FDK_FILTER(2048)
#endif
