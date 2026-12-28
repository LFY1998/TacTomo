// Fractional delay kernels. Separable path tables are [TX, pixel], [RX, pixel].

namespace {

constexpr int warp_width = 32;
constexpr int groups = 8;

struct Sample {
    long long lower;
    float before;
    float after;
};

__device__ Sample samples_at(double delay, long long samples, float aperture) {
    if (delay <= -1.0 || delay >= samples || aperture == 0.0f) {
        return {0, 0.0f, 0.0f};
    }
    const long long lower = __double2ll_rd(delay);
    const double fraction = delay - lower;
    const float before = lower >= 0 ? static_cast<float>((1.0 - fraction) * aperture) : 0.0f;
    const float after = lower + 1 < samples ? static_cast<float>(fraction * aperture) : 0.0f;
    return {lower, before, after};
}

}  // namespace

// Build the separable tables directly, without materializing per-receiver
// coordinate differences, radii or window arguments. Match PyTorch's double
// rounding at each step so integer sample boundaries stay put.
extern "C" __global__ void ultrasound_paths(
    const double* x, const double* z, const double* sine, const double* cosine,
    const double* bias, const double* rx_x, const double* rx_z, const double* latency,
    double* paths, float* aperture,
    long long start, long long pixels, long long transmits, long long entries,
    double rate, double f_number, int window, int calibrated
) {
    const long long step = static_cast<long long>(blockDim.x) * gridDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < entries; i += step) {
        const long long channel = i / pixels;
        const long long p = start + i % pixels;
        if (channel < transmits) {
            const double out = __dmul_rn(sine[channel], x[p]) + __dmul_rn(cosine[channel], z[p]);
            paths[i] = __dmul_rn(out, rate) + bias[channel];
            continue;
        }
        const long long r = channel - transmits;
        const double dx = x[p] - rx_x[r], dz = z[p] - rx_z[r];
        const double back = __dmul_rn(hypot(dx, dz), rate);
        paths[i] = calibrated ? back + latency[r] : back;
        if (f_number == 0.0) continue;
        const double radius = 0.5 * dz / f_number;
        const bool live = dz >= 0.0 && fabs(dx) <= radius;
        double weight = live ? 1.0 : 0.0;
        if (live && radius > 0.0 && window != 0) {
            const double ratio = fabs(dx) / radius;
            const double phase = window == 1 ? ratio : fmax(0.0, 4.0 * ratio - 3.0);
            weight = 0.5 * (1.0 + cos(3.14159265358979323846 * phase));
        }
        aperture[i - transmits * pixels] = static_cast<float>(weight);
    }
}

// Valid correlation of each padded echo train with the reversed pulse.
// Its adjoint convolves a zero-extended recording with the same coefficients.
extern "C" __global__ void ultrasound_filter(
    const float* input, const float* pulse, float* output,
    long long entries, long long length, int taps, int transpose
) {
    const long long step = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < entries; index += step) {
        const long long row = index / length;
        const long long sample = index % length;
        float value = 0.0f;
        if (transpose) {
            const long long width = length - taps + 1;
            const int begin = static_cast<int>(max(0LL, sample - width + 1));
            const int end = static_cast<int>(min(static_cast<long long>(taps), sample + 1));
            const float* trace = input + row * width;
            #pragma unroll 4
            for (int j = begin; j < end; ++j)
                value = fmaf(trace[sample - j], pulse[j], value);
        } else {
            const float* trace = input + index + row * (taps - 1);
            #pragma unroll 4
            for (int j = 0; j < taps; ++j)
                value = fmaf(trace[j], pulse[j], value);
        }
        output[index] = value;
    }
}

extern "C" __global__ void ultrasound_gather(
    const float* rf, float* image, const double* tx, const double* rx, const float* weights, const float* q,
    long long batch, long long pixels, long long total_pixels, long long start,
    long long transmits, long long receivers, long long samples, int aperture, int normalize, int mass_only, int analytic
) {
    // Warps share the T/R loop for a strip of 32 adjacent pixels.
    __shared__ float partial[groups][warp_width];
    __shared__ float quadrature[groups][warp_width];
    __shared__ float support[groups][warp_width];
    const int lane = threadIdx.x % warp_width;
    const int group = threadIdx.x / warp_width;
    const long long strips = (pixels + warp_width - 1) / warp_width;
    for (long long strip = blockIdx.x; strip < batch * strips; strip += gridDim.x) {
        const long long b = strip / strips;
        const long long p = (strip % strips) * warp_width + lane;
        float sum = 0.0f;
        float q_sum = 0.0f;
        float mass = 0.0f;
        if (p < pixels) {
            for (long long t = 0; t < transmits; ++t) {
                const double transmit = tx[t * pixels + p];
                #pragma unroll 4
                for (long long r = group; r < receivers; r += groups) {
                    const float weight = aperture ? weights[r * pixels + p] : 1.0f;
                    if (weight == 0.0f) continue;
                    const Sample s = samples_at(transmit + rx[r * pixels + p], samples, weight);
                    if (normalize || mass_only) mass += s.before + s.after;
                    if (!mass_only) {
                        const long long i = ((b * transmits + t) * receivers + r) * samples + s.lower;
                        if (s.before != 0.0f) {
                            sum = fmaf(s.before, rf[i], sum);
                            if (analytic) q_sum = fmaf(s.before, q[i], q_sum);
                        }
                        if (s.after != 0.0f) {
                            sum = fmaf(s.after, rf[i + 1], sum);
                            if (analytic) q_sum = fmaf(s.after, q[i + 1], q_sum);
                        }
                    }
                }
            }
        }
        partial[group][lane] = sum;
        if (analytic) quadrature[group][lane] = q_sum;
        support[group][lane] = mass;
        __syncthreads();
        if (group == 0 && p < pixels) {
            float total = 0.0f, q_total = 0.0f, live = 0.0f;
            #pragma unroll
            for (int g = 0; g < groups; ++g) {
                total += partial[g][lane];
                if (analytic) q_total += quadrature[g][lane];
                live += support[g][lane];
            }
            const long long i = b * (1 + analytic) * total_pixels + start + p;
            image[i] = mass_only ? live : (normalize && live > 0 ? total / live : total);
            if (analytic) image[i + total_pixels] = normalize && live > 0 ? q_total / live : q_total;
        }
        __syncthreads();
    }
}

extern "C" __global__ void ultrasound_scatter(
    const float* image, float* rf, const double* tx, const double* rx, const float* weights, const float* support,
    long long batch, long long pixels, long long total_pixels, long long start,
    long long transmits, long long receivers, long long samples, int aperture, int normalize
) {
    const long long p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pixels) return;
    for (long long b = blockIdx.z; b < batch; b += gridDim.z) {
        float value = image[b * total_pixels + start + p];
        if (normalize && support[p] > 0) value /= support[p];
        for (long long r = blockIdx.y; r < receivers; r += gridDim.y) {
            const float weight = aperture ? weights[r * pixels + p] : 1.0f;
            if (weight == 0.0f) continue;
            const double receive = rx[r * pixels + p];
            #pragma unroll 4
            for (long long t = 0; t < transmits; ++t) {
                const Sample s = samples_at(tx[t * pixels + p] + receive, samples, weight);
                float* trace = rf + ((b * transmits + t) * receivers + r) * samples;
                if (s.before != 0.0f) atomicAdd(trace + s.lower, value * s.before);
                if (s.after != 0.0f) atomicAdd(trace + s.lower + 1, value * s.after);
            }
        }
    }
}
