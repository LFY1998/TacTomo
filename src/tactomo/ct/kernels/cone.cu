#include "_portability.h"

namespace {

struct Axis {
    float origin;
    float direction;
    int size;
    long long stride;
};

struct Interpolation {
    int lower;
    int upper;
    float fraction;
};

TACTOMO_DEVICE Interpolation neighbors(float position, int size)
{
    position = fmaxf(0.f, fminf(position, float(size - 1)));
    const int lower = int(position);
    const int upper = lower + (lower < size - 1);
    return {lower, upper, position - lower};
}

TACTOMO_DEVICE float interpolate(float lower, float upper, float fraction)
{
    return fmaf(fraction, upper - lower, lower);
}

TACTOMO_DEVICE float gather_bilinear(
    const float* values, long long stride_u, long long stride_v,
    Interpolation u, Interpolation v)
{
    const long long left = u.lower * stride_u;
    const long long right = u.upper * stride_u;
    const long long bottom = v.lower * stride_v;
    const long long top = v.upper * stride_v;
    const float low = interpolate(values[left + bottom], values[left + top], v.fraction);
    const float high = interpolate(values[right + bottom], values[right + top], v.fraction);
    return interpolate(low, high, u.fraction);
}

TACTOMO_DEVICE void scatter_bilinear(
    float* values, long long stride_u, long long stride_v,
    Interpolation u, Interpolation v, float value)
{
    const long long left = u.lower * stride_u;
    const long long right = u.upper * stride_u;
    const long long bottom = v.lower * stride_v;
    const long long top = v.upper * stride_v;
    const float low = value * (1.f - u.fraction);
    const float high = value * u.fraction;
    atomicAdd(values + left + bottom, low * (1.f - v.fraction));
    if (v.fraction > 0.f)
        atomicAdd(values + left + top, low * v.fraction);
    if (u.fraction > 0.f) {
        atomicAdd(values + right + bottom, high * (1.f - v.fraction));
        if (v.fraction > 0.f)
            atomicAdd(values + right + top, high * v.fraction);
    }
}

TACTOMO_DEVICE bool clip(Axis axis, float& enter, float& exit)
{
    const float half_extent = .5f * axis.size;
    if (axis.direction == 0.f)
        return fabsf(axis.origin) <= half_extent;
    const float inverse = 1.f / axis.direction;
    const float a = (-half_extent - axis.origin) * inverse;
    const float b = (half_extent - axis.origin) * inverse;
    enter = fmaxf(enter, fminf(a, b));
    exit = fminf(exit, fmaxf(a, b));
    return enter < exit;
}

template <bool Adjoint>
TACTOMO_DEVICE void trace_ray(
    const float* input, float* output, long long index,
    const float* cosine, const float* sine, int views, int nu, int nv,
    int nx, int ny, int nz, float du, float dv, float u0, float v0,
    float source, float detector, float dx, float dy, float dz)
{
    const long long pixels = static_cast<long long>(nu) * nv;
    const long long ray = index % pixels;
    const long long frame = index / pixels;
    const int angle = frame % views;
    const long long batch = frame / views;
    const long long yz = static_cast<long long>(ny) * nz;
    const long long volume_offset = batch * nx * yz;
    const float cos_a = cosine[angle];
    const float sin_a = sine[angle];
    const float inverse_sdd = 1.f / (source + detector);
    const float u = fmaf(float(ray / nv), du, u0) * inverse_sdd;
    const float v = fmaf(float(ray % nv), dv, v0) * inverse_sdd;
    const float inv_x = 1.f / dx;
    const float inv_y = 1.f / dy;
    const float inv_z = 1.f / dz;

    // Parameterize t around the isocenter plane to avoid cancellation near the volume.
    Axis x{-source * u * sin_a * inv_x, fmaf(-u, sin_a, cos_a) * inv_x, nx, yz};
    Axis y{source * u * cos_a * inv_y, fmaf(u, cos_a, sin_a) * inv_y, ny, nz};
    Axis z{source * v * inv_z, v * inv_z, nz, 1};
    float enter = -source;
    float exit = detector;
    if (!clip(x, enter, exit) || !clip(y, enter, exit) || !clip(z, enter, exit)) {
        if (!Adjoint)
            output[index] = 0.f;
        return;
    }

    // Joseph integration advances from cell to cell on the fastest-changing index.
    // The other two axes are bilinearly interpolated at each segment midpoint.
    if (fabsf(y.direction) > fabsf(x.direction)) {
        const Axis tmp = x;
        x = y;
        y = tmp;
    }
    if (fabsf(z.direction) > fabsf(x.direction)) {
        const Axis tmp = x;
        x = z;
        z = tmp;
    }
    const bool reverse = x.direction < 0.f;
    const float direction = fabsf(x.direction);
    const float first_boundary = .5f * x.size + (reverse ? -x.origin : x.origin);
    const float step = 1.f / direction;
    const float position = fmaf(enter, direction, first_boundary);
    const int first = int(fmaxf(0.f, fminf(position, float(x.size - 1))));
    const float end_position = fmaf(exit, direction, first_boundary);
    const int last = int(fmaxf(0.f, fminf(ceilf(end_position), float(x.size))));
    const float distance_scale = sqrtf(fmaf(u, u, fmaf(v, v, 1.f)));
    const float y_origin = y.origin + .5f * (y.size - 1);
    const float z_origin = z.origin + .5f * (z.size - 1);

    const float ray_value = Adjoint ? input[index] : 0.f;
    float value = 0.f;
    float segment_start = enter;
    for (int cell = first; cell < last; ++cell) {
        const float next_boundary = (float(cell + 1) - first_boundary) * step;
        const float segment_end = fminf(exit, next_boundary);
        const float length = fmaxf(0.f, segment_end - segment_start) * distance_scale;
        const float midpoint = .5f * (segment_start + segment_end);
        const Interpolation iy = neighbors(fmaf(midpoint, y.direction, y_origin), y.size);
        const Interpolation iz = neighbors(fmaf(midpoint, z.direction, z_origin), z.size);
        const int i = reverse ? x.size - 1 - cell : cell;
        const long long offset = volume_offset + i * x.stride;

        if (Adjoint) {
            scatter_bilinear(output + offset, y.stride, z.stride, iy, iz, length * ray_value);
        } else {
            value = fmaf(gather_bilinear(input + offset, y.stride, z.stride, iy, iz), length, value);
        }
        segment_start = fmaxf(segment_start, segment_end);
    }
    if (!Adjoint)
        output[index] = value;
}

template <bool Adjoint>
TACTOMO_DEVICE void fdk_voxel(
    const float* input, float* output, long long index,
    const float* cosine, const float* sine, int views, int nu, int nv,
    int nx, int ny, int nz, float inv_du, float inv_dv, float u_center, float v_center,
    float source, float sdd, float dx, float dy, float dz,
    float first_weight, float inner_weight, float last_weight,
    int z_start, int total_z, bool accumulate)
{
    const long long yz = static_cast<long long>(ny) * nz;
    const long long xyz = nx * yz;
    const long long local = index % xyz;
    const long long batch = index / xyz;
    const long long pixels = static_cast<long long>(nu) * nv;
    const float x = (float(local / yz) - .5f * (nx - 1)) * dx;
    const float y = (float(local / nz % ny) - .5f * (ny - 1)) * dy;
    const float z = (float(local % nz + z_start) - .5f * (total_z - 1)) * dz;
    const float axial_v = z * inv_dv;
    const float voxel_value = Adjoint ? input[index] : 0.f;
    float sum = !Adjoint && accumulate ? output[index] : 0.f;

    for (int angle = 0; angle < views; ++angle) {
        const float cos_a = cosine[angle];
        const float sin_a = sine[angle];
        const float axial = fmaf(x, cos_a, fmaf(y, sin_a, source));
        if (axial <= 0.f || axial >= sdd)
            continue;
        const float inv_axial = 1.f / axial;
        const float magnification = sdd * inv_axial;
        const float tangent = fmaf(-x, sin_a, y * cos_a);
        const float u = fmaf(tangent * inv_du, magnification, u_center);
        const float v = fmaf(axial_v, magnification, v_center);
        if (u < -.5f || u > nu - .5f || v < -.5f || v > nv - .5f)
            continue;

        const Interpolation iu = neighbors(u, nu);
        const Interpolation iv = neighbors(v, nv);
        const float angular_weight =
            angle == 0 ? first_weight : (angle == views - 1 ? last_weight : inner_weight);
        const float distance_weight = source * inv_axial;
        const float weight = angular_weight * distance_weight * distance_weight;
        const long long offset = (batch * views + angle) * pixels;
        if (Adjoint) {
            scatter_bilinear(output + offset, nv, 1, iu, iv, weight * voxel_value);
        } else {
            sum = fmaf(weight, gather_bilinear(input + offset, nv, 1, iu, iv), sum);
        }
    }
    if (!Adjoint)
        output[index] = sum;
}

}  // namespace

extern "C" TACTOMO_GLOBAL void cone_project(
    const float* volume, float* projections, const float* cosine, const float* sine,
    int batch, int views, int nu, int nv, int nx, int ny, int nz,
    float du, float dv, float u0, float v0, float source, float detector,
    float dx, float dy, float dz)
{
    const long long count = static_cast<long long>(batch) * views * nu * nv;
    TACTOMO_LOOP(index, count) {
        trace_ray<false>(volume, projections, index, cosine, sine, views, nu, nv,
                        nx, ny, nz, du, dv, u0, v0, source, detector, dx, dy, dz);
    }
}

extern "C" TACTOMO_GLOBAL void cone_project_transpose(
    const float* projections, float* volume, const float* cosine, const float* sine,
    int batch, int views, int nu, int nv, int nx, int ny, int nz,
    float du, float dv, float u0, float v0, float source, float detector,
    float dx, float dy, float dz)
{
    const long long count = static_cast<long long>(batch) * views * nu * nv;
    TACTOMO_LOOP(index, count) {
        trace_ray<true>(projections, volume, index, cosine, sine, views, nu, nv,
                       nx, ny, nz, du, dv, u0, v0, source, detector, dx, dy, dz);
    }
}

extern "C" TACTOMO_GLOBAL void cone_fdk(
    const float* projections, float* volume, const float* cosine, const float* sine,
    int batch, int views, int nu, int nv, int nx, int ny, int nz,
    float inv_du, float inv_dv, float u_center, float v_center, float source, float sdd,
    float dx, float dy, float dz, float first_weight, float inner_weight, float last_weight)
{
    const long long count = static_cast<long long>(batch) * nx * ny * nz;
    TACTOMO_LOOP(index, count) {
        fdk_voxel<false>(projections, volume, index, cosine, sine, views, nu, nv, nx, ny, nz,
                         inv_du, inv_dv, u_center, v_center, source, sdd, dx, dy, dz,
                         first_weight, inner_weight, last_weight, 0, nz, false);
    }
}

extern "C" TACTOMO_GLOBAL void cone_fdk_transpose(
    const float* volume, float* projections, const float* cosine, const float* sine,
    int batch, int views, int nu, int nv, int nx, int ny, int nz,
    float inv_du, float inv_dv, float u_center, float v_center, float source, float sdd,
    float dx, float dy, float dz, float first_weight, float inner_weight, float last_weight)
{
    const long long count = static_cast<long long>(batch) * nx * ny * nz;
    TACTOMO_LOOP(index, count) {
        fdk_voxel<true>(volume, projections, index, cosine, sine, views, nu, nv, nx, ny, nz,
                        inv_du, inv_dv, u_center, v_center, source, sdd, dx, dy, dz,
                        first_weight, inner_weight, last_weight, 0, nz, false);
    }
}

extern "C" TACTOMO_GLOBAL void cone_fdk_slab(
    const float* projections, float* volume, const float* cosine, const float* sine,
    int batch, int views, int nu, int nv, int nx, int ny, int nz,
    float inv_du, float inv_dv, float u_center, float v_center, float source, float sdd,
    float dx, float dy, float dz, float first_weight, float inner_weight, float last_weight,
    int z_start, int total_z, int accumulate)
{
    const long long count = static_cast<long long>(batch) * nx * ny * nz;
    TACTOMO_LOOP(index, count) {
        fdk_voxel<false>(projections, volume, index, cosine, sine, views, nu, nv, nx, ny, nz,
                         inv_du, inv_dv, u_center, v_center, source, sdd, dx, dy, dz,
                         first_weight, inner_weight, last_weight, z_start, total_z, accumulate != 0);
    }
}

extern "C" TACTOMO_GLOBAL void cone_fdk_slab_transpose(
    const float* volume, float* projections, const float* cosine, const float* sine,
    int batch, int views, int nu, int nv, int nx, int ny, int nz,
    float inv_du, float inv_dv, float u_center, float v_center, float source, float sdd,
    float dx, float dy, float dz, float first_weight, float inner_weight, float last_weight,
    int z_start, int total_z)
{
    const long long count = static_cast<long long>(batch) * nx * ny * nz;
    TACTOMO_LOOP(index, count) {
        fdk_voxel<true>(volume, projections, index, cosine, sine, views, nu, nv, nx, ny, nz,
                        inv_du, inv_dv, u_center, v_center, source, sdd, dx, dy, dz,
                        first_weight, inner_weight, last_weight, z_start, total_z, false);
    }
}
