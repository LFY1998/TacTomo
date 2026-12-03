template <typename Real>
__device__ void prepare_fft_sample(
    const Real* data, const Real* background, const int* lower, const int* upper,
    const Real* fraction, const Real* weight, Real* output,
    long long total_values, int samples, int complex_coefficients
) {
    const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total_values) return;

    const int sample = index % samples;
    const long long row_start = index - sample;
    const int left = lower[sample];
    const int right = upper[sample];
    const Real low = data[row_start + left] - background[left];
    const Real high = data[row_start + right] - background[right];
    const Real alpha = fraction[sample];
    const Real interpolated = (Real(1) - alpha) * low + alpha * high;

    if (complex_coefficients) {
        output[2 * index] = interpolated * weight[2LL * sample];
        output[2 * index + 1] = interpolated * weight[2LL * sample + 1];
    } else {
        output[index] = interpolated * weight[sample];
    }
}

template <typename Real>
__device__ void transpose_fft_sample(
    const Real* phased, const int* offsets, const int* columns, const Real* coefficients,
    const Real* weight, Real* output,
    long long total_values, int samples, int fft_size, int complex_coefficients
) {
    const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total_values) return;

    const long long row = index / samples;
    const int sample = index - row * samples;
    const Real* row_phased = phased + (2 * row) * fft_size;
    Real sum = 0;
    for (int entry = offsets[sample]; entry < offsets[sample + 1]; ++entry) {
        const int column = columns[entry];
        const long long pair = 2LL * column;
        // The real transpose takes Re(phased * conj(weight)).
        const Real weighted = complex_coefficients
            ? row_phased[pair] * weight[pair] + row_phased[pair + 1] * weight[pair + 1]
            : row_phased[pair] * weight[column];
        sum += coefficients[entry] * weighted;
    }
    output[index] = sum;
}

extern "C" __global__ void oct_prepare_f32(
    const float* data, const float* background, const int* lower, const int* upper,
    const float* fraction, const float* weight, float* output,
    long long total_values, int samples, int complex_coefficients
) {
    prepare_fft_sample(data, background, lower, upper, fraction, weight, output,
                       total_values, samples, complex_coefficients);
}

extern "C" __global__ void oct_prepare_f64(
    const double* data, const double* background, const int* lower, const int* upper,
    const double* fraction, const double* weight, double* output,
    long long total_values, int samples, int complex_coefficients
) {
    prepare_fft_sample(data, background, lower, upper, fraction, weight, output,
                       total_values, samples, complex_coefficients);
}

extern "C" __global__ void oct_transpose_f32(
    const float* phased, const int* offsets, const int* columns, const float* coefficients,
    const float* weight, float* output,
    long long total_values, int samples, int fft_size, int complex_coefficients
) {
    transpose_fft_sample(phased, offsets, columns, coefficients, weight, output,
                         total_values, samples, fft_size, complex_coefficients);
}

extern "C" __global__ void oct_transpose_f64(
    const double* phased, const int* offsets, const int* columns, const double* coefficients,
    const double* weight, double* output,
    long long total_values, int samples, int fft_size, int complex_coefficients
) {
    transpose_fft_sample(phased, offsets, columns, coefficients, weight, output,
                         total_values, samples, fft_size, complex_coefficients);
}
