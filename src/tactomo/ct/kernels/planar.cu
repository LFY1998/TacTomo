#include "_portability.h"

namespace {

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
        constexpr float limit = 3.402823466e38f;
        return {u * cosine, u * sine, sine, -cosine, -limit, limit};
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

template <bool transpose>
TACTOMO_DEVICE float trace(
    Ray ray, const float *image, float *image_grad, float incoming,
    int height, int width, float pixel_size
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
    const int major_stride = along_x ? 1 : width;
    const int minor_stride = along_x ? width : 1;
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

    for (int major = first; major < stop; ++major) {
        const float left = fmaxf(low, major - 0.5f);
        const float right = fminf(high, major + 0.5f);
        const float minor = fminf(minor_size - 1.0f, fmaxf(
            0.0f, fmaf(slope, 0.5f * (left + right), intercept)
        ));
        const int base = static_cast<int>(minor);
        const long long i = static_cast<long long>(major) * major_stride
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

template <bool transpose>
TACTOMO_DEVICE float backproject_pixel(
    const float *sinogram, float *sinogram_grad, float incoming, float x, float y,
    const float *cosine, const float *sine, int views, int detector_count,
    float inv_spacing, float detector_origin, float source, float source_to_detector,
    float step, float first_step, float last_step, int redundancy, float overlap
) {
    float sum = 0.0f;
    for (int view = 0; view < views; ++view) {
        const float c = cosine[view];
        const float s = sine[view];
        float u = fmaf(x, c, y * s);
        float weight = angular_weight(view, views, step, first_step, last_step, redundancy, overlap);
        if (source != 0.0f) {
            // |f| is the ramp in detector-plane units. DSO*DSD/U² compensates
            // for magnification and provides the inverse-square FBP weighting.
            const float denominator = source + u;
            if (denominator <= 0.0f) {
                continue;
            }
            const float zoom = source_to_detector / denominator;
            u = fmaf(-x, s, y * c) * zoom;
            weight *= zoom * (source / denominator);
        }
        const float position = fmaf(u, inv_spacing, detector_origin);
        if (position < -0.5f || position > detector_count - 0.5f) {
            continue;
        }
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
            sum = fmaf(value, weight, sum);
        }
    }
    return sum;
}

}  // namespace

extern "C" TACTOMO_GLOBAL void planar_rays(
    const float *input, float *output, const float *cosine, const float *sine,
    long long batches, int height, int width, int views, int detectors,
    float spacing, float detector_center, float offset, float source,
    float source_to_detector, float pixel_size, int transpose
) {
    const long long rays_per_batch = static_cast<long long>(views) * detectors;
    const long long pixels_per_batch = static_cast<long long>(height) * width;
    TACTOMO_LOOP(index, batches * rays_per_batch) {
        const long long batch = index / rays_per_batch;
        const long long ray_index = index - batch * rays_per_batch;
        const int view = ray_index / detectors;
        const int detector = ray_index - static_cast<long long>(view) * detectors;
        const float u = fmaf(detector - detector_center, spacing, offset);
        const Ray ray = make_ray(cosine[view], sine[view], u, source, source_to_detector);
        if (transpose) {
            const float incoming = input[index];
            if (incoming != 0.0f) {
                trace<true>(ray, nullptr, output + batch * pixels_per_batch,
                    incoming, height, width, pixel_size);
            }
        } else {
            output[index] = trace<false>(
                ray, input + batch * pixels_per_batch, nullptr, 0.0f, height, width, pixel_size);
        }
    }
}

extern "C" TACTOMO_GLOBAL void planar_pixels(
    const float *input, float *output, const float *cosine, const float *sine,
    long long batches, int height, int width, int views, int detectors, float inv_spacing,
    float detector_origin, float source, float source_to_detector, float pixel_size,
    float step, float first_step, float last_step, int redundancy, float overlap, int transpose
) {
    const long long pixels_per_batch = static_cast<long long>(height) * width;
    const long long rays_per_batch = static_cast<long long>(views) * detectors;
    TACTOMO_LOOP(index, batches * pixels_per_batch) {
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
        } else {
            output[index] = backproject_pixel<false>(
                input + batch * rays_per_batch, nullptr, 0.0f, x, y, cosine, sine,
                views, detectors, inv_spacing, detector_origin, source, source_to_detector,
                step, first_step, last_step, redundancy, overlap);
        }
    }
}
