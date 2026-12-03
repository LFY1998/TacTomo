// Fractional delay kernels. Separable path tables are [TX, pixel], [RX, pixel].

namespace {

constexpr int warp_width = 32;
constexpr int groups = 4;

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

extern "C" __global__ void ultrasound_gather(
    const float* rf, float* image, const double* tx, const double* rx, const float* weights,
    long long batch, long long pixels, long long total_pixels, long long start,
    long long pairs, long long receivers, long long samples, int aperture, int normalize, int mass_only
) {
    // Four warps share the T/R loop for a strip of 32 adjacent pixels.
    __shared__ float partial[groups][warp_width];
    __shared__ float support[groups][warp_width];
    const int lane = threadIdx.x % warp_width;
    const int group = threadIdx.x / warp_width;
    const long long strips = (pixels + warp_width - 1) / warp_width;
    for (long long strip = blockIdx.x; strip < batch * strips; strip += gridDim.x) {
        const long long b = strip / strips;
        const long long p = (strip % strips) * warp_width + lane;
        float sum = 0.0f;
        float mass = 0.0f;
        if (p < pixels) {
            const long long transmits = pairs / receivers;
            for (long long t = 0; t < transmits; ++t) {
                const double transmit = tx[t * pixels + p];
                for (long long r = group; r < receivers; r += groups) {
                    const float weight = aperture ? weights[r * pixels + p] : 1.0f;
                    if (weight == 0.0f) continue;
                    const Sample s = samples_at(transmit + rx[r * pixels + p], samples, weight);
                    if (normalize || mass_only) mass += s.before + s.after;
                    if (!mass_only) {
                        const long long pair = t * receivers + r;
                        const float* trace = rf + (b * pairs + pair) * samples;
                        if (s.before != 0.0f) sum = fmaf(s.before, trace[s.lower], sum);
                        if (s.after != 0.0f) sum = fmaf(s.after, trace[s.lower + 1], sum);
                    }
                }
            }
        }
        partial[group][lane] = sum;
        support[group][lane] = mass;
        __syncthreads();
        if (group == 0 && p < pixels) {
            const float total = partial[0][lane] + partial[1][lane] + partial[2][lane] + partial[3][lane];
            const float live = support[0][lane] + support[1][lane] + support[2][lane] + support[3][lane];
            image[b * total_pixels + start + p] = mass_only ? live : (normalize && live > 0 ? total / live : total);
        }
        __syncthreads();
    }
}

extern "C" __global__ void ultrasound_scatter(
    const float* image, float* rf, const double* tx, const double* rx, const float* weights, const float* support,
    long long batch, long long pixels, long long total_pixels, long long start,
    long long pairs, long long receivers, long long samples, int aperture, int normalize
) {
    const long long entries = batch * pairs * pixels;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < entries; index += stride) {
        const long long p = index % pixels;
        const long long pair = (index / pixels) % pairs;
        const long long b = index / (pixels * pairs);
        const long long t = pair / receivers;
        const long long r = pair % receivers;
        const float weight = aperture ? weights[r * pixels + p] : 1.0f;
        const Sample s = samples_at(tx[t * pixels + p] + rx[r * pixels + p], samples, weight);
        float value = image[b * total_pixels + start + p];
        if (normalize && support[p] > 0) value /= support[p];
        float* trace = rf + (b * pairs + pair) * samples;
        if (s.before != 0.0f) atomicAdd(trace + s.lower, value * s.before);
        if (s.after != 0.0f) atomicAdd(trace + s.lower + 1, value * s.after);
    }
}
