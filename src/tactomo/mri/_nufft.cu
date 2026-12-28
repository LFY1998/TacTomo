// Separable Kaiser–Bessel gather and its transpose. Each thread owns one
// (channel, sample) pair and visits the same 6x6 footprint in both directions.
template <typename Scalar, int Components, bool Spread>
__global__ void resample(
    const Scalar* source, Scalar* destination, const long long* indices,
    const Scalar* weights, long long count, long long samples, long long grid_size,
    long long width, long long channel_stride, long long point_stride)
{
    const long long step = blockDim.x * static_cast<long long>(gridDim.x);
    for (long long index = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
         index < count; index += step) {
        const long long channel = index / samples;
        const long long point = index % samples;
        const long long stencil = point * 12;
        const Scalar* input = source + Components * channel * channel_stride;
        Scalar value[Components] = {};
        if constexpr (Spread) {
            #pragma unroll
            for (int c = 0; c < Components; ++c)
                value[c] = input[Components * point * point_stride + c];
        }
        #pragma unroll
        for (int y = 0; y < 6; ++y) {
            const long long row = indices[stencil + y] * width;
            const Scalar wy = weights[stencil + y];
            #pragma unroll
            for (int x = 0; x < 6; ++x) {
                const long long pixel = row + indices[stencil + 6 + x];
                const Scalar weight = wy * weights[stencil + 6 + x];
                #pragma unroll
                for (int c = 0; c < Components; ++c) {
                    if constexpr (Spread) {
                        // Multiple samples (including repeated trajectory points)
                        // may contribute to the same grid entry.
                        const long long out = Components * (channel * grid_size + pixel) + c;
                        atomicAdd(destination + out, weight * value[c]);
                    } else {
                        value[c] += weight * input[Components * pixel * point_stride + c];
                    }
                }
            }
        }
        if constexpr (!Spread) {
            #pragma unroll
            for (int c = 0; c < Components; ++c)
                destination[Components * index + c] = value[c];
        }
    }
}

// Place the center of the image at Fourier grid index (0, 0). Only the
// unpadded rectangle is visited. Cropping applies the exact transpose.
template <typename Scalar, bool Crop>
__global__ void center_image(
    const Scalar* source, Scalar* destination, const Scalar* factors,
    long long count, long long height, long long width)
{
    const long long step = blockDim.x * static_cast<long long>(gridDim.x);
    const long long pixels = height * width;
    for (long long index = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
         index < count; index += step) {
        const long long channel = index / pixels;
        const long long pixel = index % pixels;
        const long long y = pixel / width - height / 2;
        const long long x = pixel % width - width / 2;
        const long long row = y < 0 ? y + 2 * height : y;
        const long long column = x < 0 ? x + 2 * width : x;
        const long long grid = channel * (4 * pixels) + row * (2 * width) + column;
        const long long in = Crop ? grid : index;
        const long long out = Crop ? index : grid;
        #pragma unroll
        for (int c = 0; c < 2; ++c)
            destination[2 * out + c] = source[2 * in + c] * factors[pixel];
    }
}

// Calibration has 12 contiguous, aligned float weights per sample.
struct Stencil {
    float row[6], col[6];
};

__device__ __forceinline__ Stencil load_stencil(const float* weights) {
    const float4* w = reinterpret_cast<const float4*>(weights);
    const float4 a = w[0], b = w[1], c = w[2];
    return {{a.x, a.y, a.z, a.w, b.x, b.y}, {b.z, b.w, c.x, c.y, c.z, c.w}};
}

// The FFT grid has unit point stride. Keep channel bases in 64 bits but
// compute each grid offset once with 32-bit arithmetic, loading both components.
extern "C" __global__ void gather_complex(
    const float2* source, float2* destination, const long long* indices,
    const float* weights, int samples, int width, int channels, long long channel_stride)
{
    const int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= samples) return;
    const long long stencil = point * 12LL;
    const Stencil w = load_stencil(weights + stencil);
    int row[6], col[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        row[i] = int(indices[stencil + i]) * width;
        col[i] = int(indices[stencil + 6 + i]);
    }
    for (long long channel = blockIdx.y; channel < channels; channel += gridDim.y) {
        const float2* grid = source + channel * channel_stride;
        float2 sum = {0, 0};
        #pragma unroll
        for (int y = 0; y < 6; ++y) {
            #pragma unroll
            for (int x = 0; x < 6; ++x) {
                const float2 value = grid[row[y] + col[x]];
                const float weight = w.row[y] * w.col[x];
                sum.x += weight * value.x;
                sum.y += weight * value.y;
            }
        }
        destination[channel * samples + point] = sum;
    }
}

// Spread a block of nearby samples into one tile, then merge the tile into the
// grid. The halo covers all six stencil positions even for periodic wrap-around.
template<int Tile, int Threads>
__global__ void spread_tiles(
    const float2* source, float2* destination, const long long* indices,
    const float* weights, const int* plan, int samples, int width, int height,
    int channels, long long channel_stride, long long point_stride)
{
    constexpr int Side = Tile + 5;
    constexpr int Pixels = Side * Side;
    __shared__ float real[Pixels], imag[Pixels];

    const int tiles_x = (width + Tile - 1) / Tile;
    const int tiles_y = (height + Tile - 1) / Tile;
    const int bins = tiles_x * tiles_y;
    const int* starts = plan + samples;

    // Tile b owns blocks [b + floor(starts[b]/Threads),
    // b + 1 + floor(starts[b+1]/Threads)). The extra block covers any tail.
    // This bounds the launch size on the host without downloading bin counts.
    int low = 0, high = bins;
    while (low < high) {
        const int mid = (low + high) / 2;
        if (starts[mid + 1] / Threads + mid < blockIdx.x) low = mid + 1;
        else high = mid;
    }
    const int first = starts[low] + (blockIdx.x - low - starts[low] / Threads) * Threads;
    const int end = starts[low + 1];
    if (first >= end) return;
    const int x0 = (low % tiles_x) * Tile;
    const int y0 = (low / tiles_x) * Tile;

    for (long long channel = blockIdx.y; channel < channels; channel += gridDim.y) {
        #pragma unroll
        for (int i = threadIdx.x; i < Pixels; i += Threads) {
            real[i] = 0;
            imag[i] = 0;
        }
        __syncthreads();
        const int rank = first + threadIdx.x;
        if (rank < end) {
            const int point = plan[rank];
            const long long stencil = point * 12LL;
            const float2 value = source[channel * channel_stride + point * point_stride];
            const int base = (int(indices[stencil]) - y0) * Side + (int(indices[stencil + 6]) - x0);
            const Stencil w = load_stencil(weights + stencil);
            #pragma unroll
            for (int y = 0; y < 6; ++y) {
                #pragma unroll
                for (int x = 0; x < 6; ++x) {
                    const float weight = w.row[y] * w.col[x];
                    atomicAdd(real + base + y * Side + x, weight * value.x);
                    atomicAdd(imag + base + y * Side + x, weight * value.y);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int i = threadIdx.x; i < Pixels; i += Threads) {
            const float r = real[i], q = imag[i];
            int x = x0 + i % Side, y = y0 + i / Side;
            if (x >= width) x -= width;
            if (y >= height) y -= height;
            const long long out = (channel * height + y) * width + x;
            if (r != 0) atomicAdd(&destination[out].x, r);
            if (q != 0) atomicAdd(&destination[out].y, q);
        }
        if (channel + gridDim.y < channels) __syncthreads();
    }
}
