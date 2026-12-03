// Record and replay the realized branches of a nonnegative OS-SART update.

extern "C" __global__ void sart_pack_clamp_activity(
    const float* image, unsigned char* packed, long long pixels
) {
    const int lane = threadIdx.x % 32;
    const long long tile_count = (pixels - 1) / 32 + 1;
    const long long stride = static_cast<long long>(gridDim.x) * (blockDim.x / 32);
    for (long long tile = static_cast<long long>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
         tile < tile_count; tile += stride) {
        const long long index = 32 * tile + lane;
        const unsigned int flags = __ballot_sync(0xffffffffu, index < pixels && image[index] >= 0.0f);
        if (lane % 8 == 0 && index < pixels) {
            packed[index / 8] = static_cast<unsigned char>(flags >> lane);
        }
    }
}

extern "C" __global__ void sart_apply_clamp_activity(
    const float* gradient, const unsigned char* packed, float* output, long long pixels
) {
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < pixels; index += stride) {
        const bool active = ((packed[index / 8] >> (index % 8)) & 1) != 0;
        output[index] = active ? gradient[index] : 0.0f;
    }
}
