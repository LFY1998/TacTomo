#include "_portability.h"

// The host compiler and the offline builder emit all public entry points.
// On-demand NVRTC builds share the math but emit only the requested family.
#if !defined(TACTOMO_PLANAR_REGULAR) && !defined(TACTOMO_PLANAR_CALIBRATED) && \
    !defined(TACTOMO_PLANAR_FOCAL) && !defined(TACTOMO_PLANAR_FBP)
#define TACTOMO_PLANAR_REGULAR
#define TACTOMO_PLANAR_CALIBRATED
#define TACTOMO_PLANAR_FOCAL
#define TACTOMO_PLANAR_FBP
#endif

namespace {

constexpr float max_float = 3.402823466e38f;

struct Ray {
    float x, y, dx, dy;
    float entry, exit;
};

TACTOMO_DEVICE bool clip_axis(
    float origin, float direction, float lower, float upper, float &entry, float &exit
) {
    if (fabsf(direction) < 1.0e-7f) {
        return origin >= lower && origin <= upper;
    }
    const float inverse = 1.0f / direction;
    const float t0 = (lower - origin) * inverse;
    const float t1 = (upper - origin) * inverse;
    entry = fmaxf(entry, fminf(t0, t1));
    exit = fminf(exit, fmaxf(t0, t1));
    return entry < exit;
}

TACTOMO_DEVICE Ray make_ray(
    float cosine, float sine, float u, float source, float source_to_detector
) {
    if (source == 0.0f) {
        return {u * cosine, u * sine, sine, -cosine, -max_float, max_float};
    }
    // Source at -source * (cosine, sine) and detector tangent (-sine, cosine).
    const float fan = u / source_to_detector;
    const float length_scale = sqrtf(fmaf(fan, fan, 1.0f));
    return {
        -source * cosine, -source * sine,
        (cosine - fan * sine) / length_scale, (sine + fan * cosine) / length_scale,
        0.0f, source_to_detector * length_scale
    };
}

TACTOMO_DEVICE Ray make_focal_ray(
    float cosine, float sine, float u, float source, float source_to_detector,
    float focus_u, float focus_radial
) {
    // The detector stays fixed when the source moves along the tangent and radial axes.
    const float source_from_center = source - focus_radial;
    const float separation = source_to_detector - focus_radial;
    const float lateral = u - focus_u;
    const float fan = lateral / separation;
    const float scale = sqrtf(fmaf(fan, fan, 1.0f));
    const float x = fmaf(-focus_u, sine, -source_from_center * cosine);
    const float y = fmaf(focus_u, cosine, -source_from_center * sine);
    if (scale <= max_float) {
        return {x, y, (cosine - fan * sine) / scale, (sine + fan * cosine) / scale,
                0.0f, separation * scale};
    }
    // Near the detector plane the squared fan slope can overflow in float32.
    const float length = hypotf(separation, lateral);
    const float radial_fraction = separation / length;
    const float tangent_fraction = lateral / length;
    return {
        x, y, fmaf(-tangent_fraction, sine, radial_fraction * cosine),
        fmaf(tangent_fraction, cosine, radial_fraction * sine), 0.0f, length
    };
}

TACTOMO_DEVICE Ray make_calibrated_ray(
    const float *position, const float *detector, float pixel_index, bool fan
) {
    if (!fan) {
        // The last two values are signed displacements along the line normal.
        const float u = fmaf(pixel_index, position[3], position[2]);
        return {-u * position[1], u * position[0], position[0], position[1], -max_float, max_float};
    }
    const float rx = fmaf(pixel_index, detector[0], position[2]);
    const float ry = fmaf(pixel_index, detector[1], position[3]);
    const float scale = fmaxf(fabsf(rx), fabsf(ry));
    const float sx = rx / scale;
    const float sy = ry / scale;
    const float length = sqrtf(fmaf(sx, sx, sy * sy));
    const float dx = sx / length;
    const float dy = sy / length;
    const float source_distance = fmaf(position[0], dx, position[1] * dy);
    const float product = dy * position[0];
    // Use a compensated determinant to keep the normal offset accurate
    // when the source location and ray direction are nearly collinear.
    const float normal_offset = fmaf(dx, position[1], -product) + fmaf(-dy, position[0], product);
    const float detector_x = fmaf(pixel_index, detector[0], detector[2]);
    const float detector_y = fmaf(pixel_index, detector[1], detector[3]);
    // Parameterize around the point closest to the image center. Project
    // both segment endpoints onto the ray to avoid subtracting long distances.
    return {
        -dy * normal_offset, dx * normal_offset, dx, dy,
        source_distance, fmaf(detector_x, dx, detector_y * dy)
    };
}

#ifdef __CUDACC__
// Work in row-major order for Y-major rays and for staged X-major rays.
// Weight and interpolation order must match the scatter kernel exactly.
TACTOMO_DEVICE float gather_sample(
    const float *image, int major, int minor_size, float slope, float intercept, float position
) {
    const float minor = fminf(minor_size - 1.0f, fmaxf(0.0f, fmaf(slope, position, intercept)));
    const int base = static_cast<int>(minor);
    const int index = major * minor_size + base;
    const float fraction = minor - base;
    float value = image[index] * (1.0f - fraction);
    if (fraction != 0.0f) value = fmaf(image[index + 1], fraction, value);
    return value;
}

TACTOMO_DEVICE float gather_edge(
    const float *image, int major, int minor_size, float slope, float intercept,
    float low, float high, float sum
) {
    const float left = fmaxf(low, major - 0.5f);
    const float right = fminf(high, major + 0.5f);
    const float value = gather_sample(image, major, minor_size, slope, intercept, 0.5f * (left + right));
    return fmaf(value, right - left, sum);
}
#endif

template <bool transpose, bool tiled = false>
TACTOMO_DEVICE float trace(
    Ray ray, const float *image, float *image_grad, float *transposed_image, float incoming,
    int height, int width, float pixel_size, int start = 0, int end = 0, float *packed = nullptr
) {
    // The box includes the outer half-pixel on each side. Coordinates here
    // are in pixel units, with (0, 0) at the first pixel center.
    ray.x += 0.5f * (width - 1);
    ray.y += 0.5f * (height - 1);
    if (!clip_axis(ray.x, ray.dx, -0.5f, width - 0.5f, ray.entry, ray.exit)
        || !clip_axis(ray.y, ray.dy, -0.5f, height - 0.5f, ray.entry, ray.exit)) {
        return 0.0f;
    }

    // Joseph integration samples each crossed slab along the dominant axis.
    // Integrate partial first/last slabs using their true intersection lengths.
    const bool along_x = fabsf(ray.dx) >= fabsf(ray.dy);
    const float origin = along_x ? ray.x : ray.y;
    const float direction = along_x ? ray.dx : ray.dy;
    const int major_size = along_x ? width : height;
    const int minor_size = along_x ? height : width;
    // For X-major rays use the (width, height) buffer if supplied. The
    // geometry, clipping and order of samples along each ray stay unchanged.
    const bool use_transposed = along_x && transposed_image != nullptr;
    if (use_transposed) {
        if (transpose) image_grad = transposed_image;
        else image = transposed_image;
    }
    const int major_stride = use_transposed ? height : (along_x ? 1 : width);
    const int minor_stride = along_x && !use_transposed ? width : 1;
    const float entry = fmaf(direction, ray.entry, origin);
    const float exit = fmaf(direction, ray.exit, origin);
    const float low = fmaxf(-0.5f, fminf(entry, exit));
    const float high = fminf(major_size - 0.5f, fmaxf(entry, exit));
    const float slope = (along_x ? ray.dy : ray.dx) / direction;
    const float intercept = fmaf(-slope, origin, along_x ? ray.y : ray.x);
    const float scale = pixel_size / fabsf(direction);
    const int first = static_cast<int>(low + 0.5f);
    const int stop = static_cast<int>(ceilf(high + 0.5f));
    float sum = 0.0f;

#ifdef __CUDACC__
    // For large CUDA transposes, emit an optional record of the interior
    // and scatter just the boundary slabs here. The two 12-bit indices
    // fit because strip launches require height + width <= 3072.
    if (packed && stop > first + 2) {
        const int bounds = (first + 1) | ((stop - 1) << 12) | (int(along_x) << 24);
        *reinterpret_cast<float4 *>(packed) = make_float4(
            slope, intercept, incoming * scale, __int_as_float(bounds));
    }
    // The first and last intersected slabs may have fractional lengths.
    // All others are exactly one pixel thick and sampled at integer centers.
    // Bound offsets to signed 32-bit and half-integer coordinates to float32.
    if (!transpose && transposed_image && height <= (1 << 23) && width <= (1 << 23)
        && static_cast<long long>(height) * width <= 2147483647LL) {
        if (first >= stop) return 0.0f;
        sum = gather_edge(image, first, minor_size, slope, intercept, low, high, sum);
        // When adjacent detector rays enter through different side faces
        // their starting rows differ. Peel a short prefix so most lanes
        // load contiguous pixels from the same rows in the main loop.
        const int aligned = min(stop - 1, (first + 64) & ~63);
        #pragma unroll 8
        for (int major = first + 1; major < aligned; ++major) {
            sum += gather_sample(image, major, minor_size, slope, intercept, float(major));
        }
        #pragma unroll 12
        for (int major = aligned; major < stop - 1; ++major) {
            sum += gather_sample(image, major, minor_size, slope, intercept, float(major));
        }
        if (first + 1 < stop) {
            sum = gather_edge(image, stop - 1, minor_size, slope, intercept, low, high, sum);
        }
        return sum * scale;
    }
#endif

    const int begin = tiled && start > first ? start : first;
    const int limit = tiled && end < stop ? end : stop;
    const int step = packed && stop > first + 2 ? stop - first - 1 : 1;
    for (int major = begin; major < limit; major += step) {
        const float left = fmaxf(low, major - 0.5f);
        const float right = fminf(high, major + 0.5f);
        const float minor = fminf(minor_size - 1.0f, fmaxf(
            0.0f, fmaf(slope, 0.5f * (left + right), intercept)
        ));
        const int base = static_cast<int>(minor);
        const long long i = static_cast<long long>(major - start) * major_stride
            + static_cast<long long>(base) * minor_stride;
        const float fraction = minor - base;
        const float length = right - left;

        if (transpose) {
            const float value = incoming * scale * length;
            atomicAdd(image_grad + i, value * (1.0f - fraction));
            if (fraction != 0.0f) {
                atomicAdd(image_grad + i + minor_stride, value * fraction);
            }
        } else {
            float value = image[i] * (1.0f - fraction);
            if (fraction != 0.0f) {
                value = fmaf(image[i + minor_stride], fraction, value);
            }
            sum = fmaf(value, length, sum);
        }
    }

    return sum * scale;
}

TACTOMO_DEVICE void apply_ray(
    Ray ray, const float *input, float *output, float *workspace, long long index, long long image_offset,
    int height, int width, float pixel_size, int transpose
) {
#ifdef __CUDACC__
    if (transpose == 2) {
        // Misses, zero input, and rays crossing <= 2 slabs have no interior.
        float4 *record = reinterpret_cast<float4 *>(workspace) + index;
        *record = make_float4(0, 0, 0, 0);
        if (input[index] != 0.0f) {
            trace<true>(ray, nullptr, output + image_offset, nullptr, input[index],
                        height, width, pixel_size, 0, 0, reinterpret_cast<float *>(record));
        }
        return;
    }
#endif
    float *transposed_image = workspace ? workspace + image_offset : nullptr;
    if (transpose) {
        const float incoming = input[index];
        if (incoming != 0.0f) {
            trace<true>(ray, nullptr, output + image_offset, transposed_image, incoming,
                        height, width, pixel_size);
        }
    } else {
        output[index] = trace<false>(ray, input + image_offset, nullptr, transposed_image, 0.0f,
                                     height, width, pixel_size);
    }
}

TACTOMO_DEVICE float angular_weight(
    int view, int views, float step, float first_step, float last_step,
    int redundancy, float overlap
) {
    float weight = step;
    if (view == 0) {
        weight = first_step;
    } else if (view == views - 1) {
        weight = last_step;
    }
    if (redundancy == 1) {
        return 0.5f * weight;
    }
    if (redundancy == 2) {
        // The angular overlap pairs parallel rays at theta and theta + pi.
        const float beta = view * step;
        if (beta < overlap) {
            const float ramp = sinf(1.5707963267948966f * beta / overlap);
            return weight * ramp * ramp;
        }
        if (beta > 3.1415926535897932f) {
            const float ramp = sinf(1.5707963267948966f * (beta - 3.1415926535897932f) / overlap);
            return weight * (1.0f - ramp * ramp);
        }
    }
    return weight;
}

template <bool transpose, bool uniform = false>
TACTOMO_DEVICE float backproject_pixel(
    const float *sinogram, float *sinogram_grad, float incoming, float x, float y,
    const float *cosine, const float *sine, int views, int detector_count,
    float inv_spacing, float detector_origin, float source, float source_to_detector,
    float step, float first_step, float last_step, int redundancy, float overlap
) {
    float sum = 0.0f;
#ifdef __CUDACC__
    // Overlap independent detector loads while keeping the sum in view order.
    #pragma unroll (uniform ? 8 : 1)
#endif
    for (int view = 0; view < views; ++view) {
        bool valid = true;
        const float c = cosine[view];
        const float s = sine[view];
        float u = fmaf(x, c, y * s);
        float weight = uniform ? step
            : angular_weight(view, views, step, first_step, last_step, redundancy, overlap);
        if (source != 0.0f) {
            // |f| is the ramp in detector-plane units. DSO*DSD/U² compensates
            // for magnification and provides the inverse-square FBP weighting.
            float denominator = source + u;
            valid = denominator > 0.0f;
            if (!valid) denominator = 1.0f;
            const float zoom = source_to_detector / denominator;
            u = fmaf(-x, s, y * c) * zoom;
            weight *= zoom * (source / denominator);
        }
        const float position = fmaf(u, inv_spacing, detector_origin);
        valid = valid && position >= -0.5f && position <= detector_count - 0.5f;
        // The uniform forward path uses a safe clamped load and masks only
        // the accumulation. Never scatter to a masked detector in the transpose.
        if (!uniform && !valid) continue;
        const float clamped = fmaxf(0.0f, fminf(position, detector_count - 1.0f));
        const int lower = static_cast<int>(clamped);
        const float fraction = clamped - lower;
        const long long offset = static_cast<long long>(view) * detector_count + lower;
        if (transpose) {
            const float value = incoming * weight;
            atomicAdd(sinogram_grad + offset, value * (1.0f - fraction));
            if (fraction != 0.0f) {
                atomicAdd(sinogram_grad + offset + 1, value * fraction);
            }
        } else {
            float value = sinogram[offset] * (1.0f - fraction);
            if (fraction != 0.0f) {
                value = fmaf(sinogram[offset + 1], fraction, value);
            }
            if (!uniform || valid) sum = fmaf(value, weight, sum);
        }
    }
    return sum;
}

template <bool Shifted>
TACTOMO_DEVICE void project_ray(
    const float *input, float *output, const float *cosine, const float *sine, float *workspace,
    long long index, int height, int width, int views, int detectors,
    float spacing, float detector_center, float offset, float source,
    float source_to_detector, float pixel_size, int transpose,
    float focus_u = 0.0f, float focus_radial = 0.0f
) {
    const long long rays_per_batch = static_cast<long long>(views) * detectors;
    const long long pixels_per_batch = static_cast<long long>(height) * width;
    const long long batch = index / rays_per_batch;
    const long long ray_index = index - batch * rays_per_batch;
    const int view = ray_index / detectors;
    const int detector = ray_index - static_cast<long long>(view) * detectors;
    const float u = fmaf(detector - detector_center, spacing, offset);
    const Ray ray = Shifted
        ? make_focal_ray(cosine[view], sine[view], u, source, source_to_detector, focus_u, focus_radial)
        : make_ray(cosine[view], sine[view], u, source, source_to_detector);
    apply_ray(ray, input, output, workspace, index, batch * pixels_per_batch, height, width, pixel_size, transpose);
}

}  // namespace

#ifdef __CUDACC__
namespace {

// A CTA owns one group of views and two strips of the image, one per
// dominant ray direction. Rays scatter into the strips using exactly the
// same Joseph weights as the direct transpose. Only nonempty partial sums
// reach global memory. Geometry 3 reads the packed unit-length interiors
// produced by apply_ray, avoiding repeated clipping on every strip.
template <int Geometry>
TACTOMO_DEVICE void tiled_adjoint(
    const float *input, float *output, const float *a, const float *b,
    long long batches, int height, int width, int views, int detectors,
    float spacing, float detector_center, float offset, float source,
    float source_to_detector, float pixel_size, float focus_u, float focus_radial,
    int rows, int group
) {
    __shared__ float strips[6144];
    const int size = rows * (height + width);
    const int tiles = (max(height, width) + rows - 1) / rows;
    const int groups = (views + group - 1) / group;
    const int tid = threadIdx.x;
    const long long work = batches * groups * tiles;
    for (long long block = blockIdx.x; block < work; block += gridDim.x) {
        const int start = (block % tiles) * rows;
        const int view0 = (block / tiles % groups) * group;
        const long long batch = block / tiles / groups;
        const float *measurements = input + batch * views * detectors;
        float *gradient = output + batch * height * width;
        for (int i = tid; i < size; i += blockDim.x) strips[i] = 0.0f;
        __syncthreads();

        if (Geometry == 3) {
            const float4 *records = reinterpret_cast<const float4 *>(input) + batch * views * detectors;
            const int last = min(views, view0 + group) * detectors;
            for (int j = view0 * detectors + tid; j < last; j += blockDim.x) {
                const float4 ray = records[j];
                const int bounds = __float_as_int(ray.w);
                const int first = bounds & 4095;
                const int stop = (bounds >> 12) & 4095;
                if (first >= start + rows || stop <= start) continue;
                const bool along_x = bounds >> 24;
                const int minor_size = along_x ? height : width;
                float *strip = along_x ? strips + rows * width : strips;
                #pragma unroll 4
                for (int major = max(first, start); major < min(stop, start + rows); ++major) {
                    const float minor = fminf(minor_size - 1.0f, fmaxf(0.0f, fmaf(ray.x, float(major), ray.y)));
                    const int base = static_cast<int>(minor);
                    const int i = (major - start) * minor_size + base;
                    const float fraction = minor - base;
                    atomicAdd(strip + i, ray.z * (1.0f - fraction));
                    if (fraction != 0.0f) atomicAdd(strip + i + 1, ray.z * fraction);
                }
            }
        } else {
            for (int view = view0; view < min(views, view0 + group); ++view) {
                for (int det = tid; det < detectors; det += blockDim.x) {
                    const float incoming = measurements[static_cast<long long>(view) * detectors + det];
                    if (incoming == 0.0f) continue;
                    Ray ray;
                    if (Geometry == 2) {
                        ray = make_calibrated_ray(a + 4LL * view, b + 4LL * view,
                                                  det - detector_center, source != 0.0f);
                    } else {
                        const float u = fmaf(det - detector_center, spacing, offset);
                        ray = Geometry == 1
                            ? make_focal_ray(a[view], b[view], u, source, source_to_detector, focus_u, focus_radial)
                            : make_ray(a[view], b[view], u, source, source_to_detector);
                    }
                    trace<true, true>(ray, nullptr, strips, strips + rows * width, incoming,
                                      height, width, pixel_size, start, start + rows);
                }
            }
        }
        __syncthreads();
        for (int i = tid; i < size; i += blockDim.x) {
            const float sum = strips[i];
            if (sum == 0.0f) continue;
            const bool x = i >= rows * width;
            const int index = x ? i - rows * width : i;
            const int minor_size = x ? height : width;
            const int major = start + index / minor_size;
            const int minor = index % minor_size;
            atomicAdd(gradient + (x ? minor * width + major : major * width + minor), sum);
        }
        if (block + gridDim.x < work) __syncthreads();
    }
}

}  // namespace

#if defined(TACTOMO_PLANAR_REGULAR) || defined(TACTOMO_PLANAR_CALIBRATED) || defined(TACTOMO_PLANAR_FOCAL)
extern "C" __global__ void planar_packed_adjoint(
    const float *records, float *output, const float *a, const float *b,
    long long batches, int height, int width, int views, int detectors, int rows, int group
) {
    tiled_adjoint<3>(records, output, a, b, batches, height, width, views, detectors,
                     0, 0, 0, 0, 0, 0, 0, 0, rows, group);
}
#endif

#ifdef TACTOMO_PLANAR_REGULAR
extern "C" __global__ void planar_tiled_adjoint(
    const float *input, float *output, const float *cosine, const float *sine,
    long long batches, int height, int width, int views, int detectors,
    float spacing, float detector_center, float offset, float source,
    float source_to_detector, float pixel_size, int rows, int group
) {
    tiled_adjoint<0>(input, output, cosine, sine, batches, height, width, views, detectors, spacing,
                     detector_center, offset, source, source_to_detector, pixel_size, 0, 0, rows, group);
}
#endif

#ifdef TACTOMO_PLANAR_FOCAL
extern "C" __global__ void planar_focal_tiled_adjoint(
    const float *input, float *output, const float *cosine, const float *sine,
    long long batches, int height, int width, int views, int detectors,
    float spacing, float detector_center, float offset, float source, float source_to_detector,
    float pixel_size, float focus_u, float focus_radial, int rows, int group
) {
    tiled_adjoint<1>(input, output, cosine, sine, batches, height, width, views, detectors,
                     spacing, detector_center, offset, source, source_to_detector, pixel_size,
                     focus_u, focus_radial, rows, group);
}
#endif

#ifdef TACTOMO_PLANAR_CALIBRATED
extern "C" __global__ void planar_calibrated_tiled_adjoint(
    const float *input, float *output, const float *positions, const float *detector_table,
    long long batches, int height, int width, int views, int detectors,
    float pixel_size, int fan, int rows, int group
) {
    tiled_adjoint<2>(input, output, positions, detector_table, batches, height, width,
                     views, detectors, 0, 0.5f * (detectors - 1), 0, float(fan), 0, pixel_size,
                     0, 0, rows, group);
}
#endif
#endif

#ifdef TACTOMO_PLANAR_REGULAR
extern "C" TACTOMO_GLOBAL void planar_rays(
    const float *input, float *output, const float *cosine, const float *sine, float *workspace,
    long long batches, int height, int width, int views, int detectors,
    float spacing, float detector_center, float offset, float source,
    float source_to_detector, float pixel_size, int transpose TACTOMO_CPU_PARAM
) {
    TACTOMO_FOR(index, batches * views * detectors, height, transpose, batches) {
        project_ray<false>(input, output, cosine, sine, workspace, index, height, width, views, detectors,
                           spacing, detector_center, offset, source, source_to_detector, pixel_size, transpose);
    }
}
#endif

#ifdef TACTOMO_PLANAR_CALIBRATED
extern "C" TACTOMO_GLOBAL void planar_calibrated_rays(
    const float *input, float *output, const float *positions, const float *detector_table, float *workspace,
    long long batches, int height, int width, int views, int detectors,
    float pixel_size, int fan, int transpose TACTOMO_CPU_PARAM
) {
    const long long rays_per_batch = static_cast<long long>(views) * detectors;
    const long long pixels_per_batch = static_cast<long long>(height) * width;
    const float detector_center = 0.5f * (detectors - 1);
    TACTOMO_FOR(index, batches * rays_per_batch, height, transpose, batches) {
        const long long batch = index / rays_per_batch;
        const long long view = index / detectors % views;
        const float pixel_index = float(index % detectors) - detector_center;
        const Ray ray = make_calibrated_ray(positions + 4 * view, detector_table + 4 * view, pixel_index, fan);
        apply_ray(ray, input, output, workspace, index, batch * pixels_per_batch, height, width, pixel_size, transpose);
    }
}
#endif

#ifdef TACTOMO_PLANAR_FOCAL
extern "C" TACTOMO_GLOBAL void planar_focal_rays(
    const float *input, float *output, const float *cosine, const float *sine, float *workspace,
    long long batches, int height, int width, int views, int detectors,
    float spacing, float detector_center, float offset, float source,
    float source_to_detector, float pixel_size, float focus_u, float focus_radial, int transpose TACTOMO_CPU_PARAM
) {
    TACTOMO_FOR(index, batches * views * detectors, height, transpose, batches) {
        project_ray<true>(input, output, cosine, sine, workspace, index, height, width, views, detectors,
                          spacing, detector_center, offset, source, source_to_detector, pixel_size,
                          transpose, focus_u, focus_radial);
    }
}
#endif

#ifdef TACTOMO_PLANAR_FBP
extern "C" TACTOMO_GLOBAL void planar_pixels(
    const float *input, float *output, const float *cosine, const float *sine,
    long long batches, int height, int width, int views, int detectors, float inv_spacing,
    float detector_origin, float source, float source_to_detector, float pixel_size,
    float step, float first_step, float last_step, int redundancy, float overlap, int transpose TACTOMO_CPU_PARAM
) {
    const long long pixels_per_batch = static_cast<long long>(height) * width;
    const long long rays_per_batch = static_cast<long long>(views) * detectors;
    TACTOMO_FOR(index, batches * pixels_per_batch, views, transpose, batches) {
        const long long batch = index / pixels_per_batch;
        const long long pixel_index = index - batch * pixels_per_batch;
        const int row = pixel_index / width;
        const int column = pixel_index - static_cast<long long>(row) * width;
        const float x = (column - 0.5f * (width - 1)) * pixel_size;
        const float y = (row - 0.5f * (height - 1)) * pixel_size;
        if (transpose) {
            const float incoming = input[index];
            if (incoming != 0.0f) {
                backproject_pixel<true>(
                    nullptr, output + batch * rays_per_batch, incoming, x, y, cosine, sine,
                    views, detectors, inv_spacing, detector_origin, source, source_to_detector,
                    step, first_step, last_step, redundancy, overlap);
            }
        } else if (redundancy != 2 && first_step == step && last_step == step) {
            output[index] = backproject_pixel<false, true>(
                input + batch * rays_per_batch, nullptr, 0.0f, x, y, cosine, sine,
                views, detectors, inv_spacing, detector_origin, source, source_to_detector,
                redundancy == 1 ? 0.5f * step : step, first_step, last_step, redundancy, overlap);
        } else {
            output[index] = backproject_pixel<false>(
                input + batch * rays_per_batch, nullptr, 0.0f, x, y, cosine, sine,
                views, detectors, inv_spacing, detector_origin, source, source_to_detector,
                step, first_step, last_step, redundancy, overlap);
        }
    }
}
#endif
