#include "_portability.h"

namespace {

constexpr float max_float = 3.402823466e38f;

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
TACTOMO_DEVICE void integrate_joseph(
    const float* input, float* output, long long index, long long volume_offset,
    Axis x, Axis y, Axis z, float enter, float exit, float distance_scale)
{
    if (!clip(x, enter, exit) || !clip(y, enter, exit) || !clip(z, enter, exit)) {
        if (!Adjoint)
            output[index] = 0.f;
        return;
    }

    // Advance along the fastest-changing index and interpolate the other two axes.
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

template <bool Adjoint, bool Shifted = false>
TACTOMO_DEVICE void trace_ray(
    const float* input, float* output, long long index,
    const float* cosine, const float* sine, int views, int nu, int nv,
    int nx, int ny, int nz, float du, float dv, float u0, float v0,
    float source, float detector, float dx, float dy, float dz,
    float focus_u = 0.f, float focus_v = 0.f, float focus_radial = 0.f)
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
    const float source_radius = Shifted ? source - focus_radial : source;
    const float separation = source_radius + detector;
    const float inverse_sdd = 1.f / separation;
    const float u_detector = fmaf(float(ray / nv), du, u0);
    const float v_detector = fmaf(float(ray % nv), dv, v0);
    const float delta_u = Shifted ? u_detector - focus_u : u_detector;
    const float delta_v = Shifted ? v_detector - focus_v : v_detector;
    const float u = delta_u * inverse_sdd;
    const float v = delta_v * inverse_sdd;
    const float inv_x = 1.f / dx;
    const float inv_y = 1.f / dy;
    const float inv_z = 1.f / dz;

    // Parameterize t around the isocenter plane to avoid cancellation near the volume.
    const float u_center = Shifted ? fmaf(source_radius, u, focus_u) : source * u;
    const float v_center = Shifted ? fmaf(source_radius, v, focus_v) : source * v;
    Axis x{-u_center * sin_a * inv_x, fmaf(-u, sin_a, cos_a) * inv_x, nx, yz};
    Axis y{u_center * cos_a * inv_y, fmaf(u, cos_a, sin_a) * inv_y, ny, nz};
    Axis z{v_center * inv_z, v * inv_z, nz, 1};
    float enter = -source_radius;
    float exit = detector;
    float distance_scale = sqrtf(fmaf(u, u, fmaf(v, v, 1.f)));
    if (Shifted && !(distance_scale <= max_float)) {
        // Near the detector plane, squared lateral slopes can overflow. Measure t
        // from the source and scale by the largest displacement component.
        const float scale = fmaxf(separation, fmaxf(fabsf(delta_u), fabsf(delta_v)));
        const float radial = separation / scale;
        const float tangent = delta_u / scale;
        const float axial = delta_v / scale;
        x.origin = fmaf(-focus_u, sin_a, -source_radius * cos_a) * inv_x;
        y.origin = fmaf(focus_u, cos_a, -source_radius * sin_a) * inv_y;
        z.origin = focus_v * inv_z;
        x.direction = fmaf(-tangent, sin_a, radial * cos_a) * inv_x;
        y.direction = fmaf(tangent, cos_a, radial * sin_a) * inv_y;
        z.direction = axial * inv_z;
        enter = 0.f;
        exit = scale;
        distance_scale = sqrtf(fmaf(radial, radial, fmaf(tangent, tangent, axial * axial)));
    }
    integrate_joseph<Adjoint>(input, output, index, volume_offset, x, y, z, enter, exit, distance_scale);
}

template <bool Adjoint>
TACTOMO_DEVICE void trace_calibrated_ray(
    const float* input, float* output, long long index,
    const float* positions, const float* detector_steps, int views, int nu, int nv,
    int nx, int ny, int nz, float dx, float dy, float dz)
{
    const long long pixels = static_cast<long long>(nu) * nv;
    const long long ray = index % pixels;
    const long long frame = index / pixels;
    const long long view_offset = (frame % views) * 6;
    const float* source = positions + view_offset;
    const float* center_ray = source + 3;
    const float* step_u = detector_steps + view_offset;
    const float* step_v = step_u + 3;
    const float u = float(ray / nv) - .5f * (nu - 1);
    const float v = float(ray % nv) - .5f * (nv - 1);
    const float delta_x = fmaf(u, step_u[0], fmaf(v, step_v[0], center_ray[0]));
    const float delta_y = fmaf(u, step_u[1], fmaf(v, step_v[1], center_ray[1]));
    const float delta_z = fmaf(u, step_u[2], fmaf(v, step_v[2], center_ray[2]));
    const float scale = fmaxf(fabsf(delta_x), fmaxf(fabsf(delta_y), fabsf(delta_z)));
    const float sx = delta_x / scale;
    const float sy = delta_y / scale;
    const float sz = delta_z / scale;
    const float norm = sqrtf(fmaf(sx, sx, fmaf(sy, sy, sz * sz)));
    const float inverse_norm = 1.f / norm;
    const float rx = sx * inverse_norm;
    const float ry = sy * inverse_norm;
    const float rz = sz * inverse_norm;

    // Use the closest point to the volume center as the parameter origin.
    const float shift = -fmaf(source[0], rx, fmaf(source[1], ry, source[2] * rz));
    const long long yz = static_cast<long long>(ny) * nz;
    Axis x{fmaf(shift, rx, source[0]) / dx, rx / dx, nx, yz};
    Axis y{fmaf(shift, ry, source[1]) / dy, ry / dy, ny, nz};
    Axis z{fmaf(shift, rz, source[2]) / dz, rz / dz, nz, 1};
    const long long volume_offset = (frame / views) * nx * yz;
    integrate_joseph<Adjoint>(
        input, output, index, volume_offset, x, y, z, -shift, fmaf(scale, norm, -shift), 1.f);
}

template <bool Adjoint, bool CropDetectorV, int Depth = 1, int Step = 1>
TACTOMO_DEVICE void fdk_column(
    const float* input, float* output, long long batch, int ix, int iy, int iz,
    const float* cosine, const float* sine, int views, int nu, int nv,
    int nx, int ny, int nz, float inv_du, float inv_dv, float u_center, float v_center,
    float source, float sdd, float dx, float dy, float dz,
    float first_weight, float inner_weight, float last_weight,
    int z_start, int total_z, bool accumulate, int v_start, int cropped_nv)
{
    const int stored_nv = CropDetectorV ? cropped_nv : nv;
    const long long pixels = static_cast<long long>(nu) * stored_nv;
    const long long index = ((batch * nx + ix) * ny + iy) * nz + iz;
    const float x = (float(ix) - .5f * (nx - 1)) * dx;
    const float y = (float(iy) - .5f * (ny - 1)) * dy;

    float axial_v[Depth], values[Depth];
    #pragma unroll
    for (int i = 0; i < Depth; ++i) {
        const long long local_z = static_cast<long long>(iz) + i * Step;
        const float z = (float(local_z + z_start) - .5f * (total_z - 1)) * dz;
        axial_v[i] = z * inv_dv;
        values[i] = 0.f;
        if (local_z < nz) {
            if (Adjoint)
                values[i] = input[index + i * Step];
            else if (accumulate)
                values[i] = output[index + i * Step];
        }
    }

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
        if (u < -.5f || u > nu - .5f)
            continue;
        const Interpolation iu = neighbors(u, nu);
        const float angular_weight =
            angle == 0 ? first_weight : (angle == views - 1 ? last_weight : inner_weight);
        const float distance_weight = source * inv_axial;
        const float weight = angular_weight * distance_weight * distance_weight;
        const long long offset = (batch * views + angle) * pixels;

        #pragma unroll
        for (int i = 0; i < Depth; ++i) {
            const float v = fmaf(axial_v[i], magnification, v_center);
            const bool inside = v >= -.5f && v <= nv - .5f;
            if ((Depth == 1 || Adjoint) && !inside)
                continue;
            Interpolation iv = neighbors(v, nv);
            if (CropDetectorV) {
                // Keep fractions in the coordinates of the original detector.
                iv.lower -= v_start;
                iv.upper -= v_start;
                if (iv.lower < 0 || iv.upper >= stored_nv)
                    continue;
            }
            if (Adjoint) {
                if (i * Step < nz - iz)
                    scatter_bilinear(output + offset, stored_nv, 1, iu, iv, weight * values[i]);
            } else {
                // Clamped neighbors are safe even for unused lanes. Keep the
                // multiply-add predicated to avoid splitting warps at a V edge.
                const float sample = gather_bilinear(input + offset, stored_nv, 1, iu, iv);
                if (inside)
                    values[i] = fmaf(weight, sample, values[i]);
            }
        }
    }
    if (!Adjoint) {
        #pragma unroll
        for (int i = 0; i < Depth; ++i)
            if (i * Step < nz - iz)
                output[index + i * Step] = values[i];
    }
}

template <bool Adjoint, bool CropDetectorV = false>
TACTOMO_DEVICE void fdk_backproject(
    const float* input, float* output, int batch,
    const float* cosine, const float* sine, int views, int nu, int nv,
    int nx, int ny, int nz, float inv_du, float inv_dv, float u_center, float v_center,
    float source, float sdd, float dx, float dy, float dz,
    float first_weight, float inner_weight, float last_weight,
    int z_start, int total_z, bool accumulate TACTOMO_CPU_PARAM, int v_start = 0, int cropped_nv = 0)
{
#ifdef __CUDACC__
    // Consecutive blocks cover a narrow Z range so adjacent XY tiles
    // read nearby areas of the current projection. All depths handled by
    // one thread share the U coordinate, scale and angular weight. Spread
    // adjacent scatter lanes over more V rows to reduce atomic contention.
    constexpr int tx = Adjoint ? 2 : 8, ty = 4, tz = Adjoint ? 16 : 4;
    constexpr int depth = Adjoint ? 2 : 4;
    // Keep small volumes and thin streaming slabs on the scalar path.
    constexpr int min_voxels = Adjoint ? (1 << 21) : (1 << 18);
    if (nz >= tz * depth && static_cast<long long>(nx) * ny * nz >= min_voxels) {
        constexpr int threads = tx * ty * tz;
        const long long tiles_x = 1 + (nx - 1) / tx;
        const long long tiles_y = 1 + (ny - 1) / ty;
        const long long tiles_z = 1 + (nz - 1) / (tz * depth);
        const long long count = batch * tiles_x * tiles_y * tiles_z * threads;
        TACTOMO_LOOP(index, count) {
            const long long tile = index / threads;
            const int ix = (tile / tiles_y % tiles_x) * tx + (index / tz / ty % tx);
            const int iy = (tile % tiles_y) * ty + (index / tz % ty);
            const int iz = (tile / tiles_y / tiles_x % tiles_z) * tz * depth + index % tz;
            if (ix >= nx || iy >= ny || iz >= nz)
                continue;
            const long long b = tile / tiles_y / tiles_x / tiles_z;
            fdk_column<Adjoint, CropDetectorV, depth, tz>(
                input, output, b, ix, iy, iz, cosine, sine, views, nu, nv, nx, ny, nz,
                inv_du, inv_dv, u_center, v_center, source, sdd, dx, dy, dz,
                first_weight, inner_weight, last_weight, z_start, total_z, accumulate, v_start, cropped_nv);
        }
        return;
    }
#endif
    const long long count = static_cast<long long>(batch) * nx * ny * nz;
    TACTOMO_FOR(index, count, views, Adjoint, batch) {
        const long long column = index / nz;
        fdk_column<Adjoint, CropDetectorV>(
            input, output, column / ny / nx, column / ny % nx, column % ny, index % nz,
            cosine, sine, views, nu, nv, nx, ny, nz,
            inv_du, inv_dv, u_center, v_center, source, sdd, dx, dy, dz,
            first_weight, inner_weight, last_weight, z_start, total_z, accumulate, v_start, cropped_nv);
    }
}

}  // namespace

extern "C" TACTOMO_GLOBAL void cone_project(
    const float* volume, float* projections, const float* cosine, const float* sine,
    int batch, int views, int nu, int nv, int nx, int ny, int nz,
    float du, float dv, float u0, float v0, float source, float detector,
    float dx, float dy, float dz TACTOMO_CPU_PARAM)
{
    const long long count = static_cast<long long>(batch) * views * nu * nv;
    TACTOMO_FOR(index, count, nx, false, batch) {
        trace_ray<false>(volume, projections, index, cosine, sine, views, nu, nv,
                        nx, ny, nz, du, dv, u0, v0, source, detector, dx, dy, dz);
    }
}

extern "C" TACTOMO_GLOBAL void cone_project_transpose(
    const float* projections, float* volume, const float* cosine, const float* sine,
    int batch, int views, int nu, int nv, int nx, int ny, int nz,
    float du, float dv, float u0, float v0, float source, float detector,
    float dx, float dy, float dz TACTOMO_CPU_PARAM)
{
    const long long count = static_cast<long long>(batch) * views * nu * nv;
    TACTOMO_FOR(index, count, nx, true, batch) {
        trace_ray<true>(projections, volume, index, cosine, sine, views, nu, nv,
                       nx, ny, nz, du, dv, u0, v0, source, detector, dx, dy, dz);
    }
}

extern "C" TACTOMO_GLOBAL void cone_focal_rays(
    const float* input, float* output, const float* cosine, const float* sine,
    int batch, int views, int nu, int nv, int nx, int ny, int nz,
    float du, float dv, float u0, float v0, float source, float detector,
    float dx, float dy, float dz, float focus_u, float focus_v, float focus_radial,
    int transpose TACTOMO_CPU_PARAM)
{
    const long long count = static_cast<long long>(batch) * views * nu * nv;
    TACTOMO_FOR(index, count, nx, transpose, batch) {
        if (transpose) {
            trace_ray<true, true>(input, output, index, cosine, sine, views, nu, nv,
                                  nx, ny, nz, du, dv, u0, v0, source, detector,
                                  dx, dy, dz, focus_u, focus_v, focus_radial);
        } else {
            trace_ray<false, true>(input, output, index, cosine, sine, views, nu, nv,
                                   nx, ny, nz, du, dv, u0, v0, source, detector,
                                   dx, dy, dz, focus_u, focus_v, focus_radial);
        }
    }
}

extern "C" TACTOMO_GLOBAL void cone_calibrated_rays(
    const float* input, float* output, const float* positions, const float* detector_steps,
    int batch, int views, int nu, int nv, int nx, int ny, int nz,
    float dx, float dy, float dz, int transpose TACTOMO_CPU_PARAM)
{
    const long long count = static_cast<long long>(batch) * views * nu * nv;
    TACTOMO_FOR(index, count, nx, transpose, batch) {
        if (transpose) {
            trace_calibrated_ray<true>(
                input, output, index, positions, detector_steps, views, nu, nv, nx, ny, nz, dx, dy, dz);
        } else {
            trace_calibrated_ray<false>(
                input, output, index, positions, detector_steps, views, nu, nv, nx, ny, nz, dx, dy, dz);
        }
    }
}

extern "C" TACTOMO_GLOBAL void cone_fdk(
    const float* projections, float* volume, const float* cosine, const float* sine,
    int batch, int views, int nu, int nv, int nx, int ny, int nz,
    float inv_du, float inv_dv, float u_center, float v_center, float source, float sdd,
    float dx, float dy, float dz, float first_weight, float inner_weight, float last_weight TACTOMO_CPU_PARAM)
{
    fdk_backproject<false>(projections, volume, batch, cosine, sine, views, nu, nv, nx, ny, nz,
        inv_du, inv_dv, u_center, v_center, source, sdd, dx, dy, dz,
        first_weight, inner_weight, last_weight, 0, nz, false TACTOMO_CPU_ARG);
}

extern "C" TACTOMO_GLOBAL void cone_fdk_transpose(
    const float* volume, float* projections, const float* cosine, const float* sine,
    int batch, int views, int nu, int nv, int nx, int ny, int nz,
    float inv_du, float inv_dv, float u_center, float v_center, float source, float sdd,
    float dx, float dy, float dz, float first_weight, float inner_weight, float last_weight TACTOMO_CPU_PARAM)
{
    fdk_backproject<true>(volume, projections, batch, cosine, sine, views, nu, nv, nx, ny, nz,
        inv_du, inv_dv, u_center, v_center, source, sdd, dx, dy, dz,
        first_weight, inner_weight, last_weight, 0, nz, false TACTOMO_CPU_ARG);
}

extern "C" TACTOMO_GLOBAL void cone_fdk_slab(
    const float* projections, float* volume, const float* cosine, const float* sine,
    int batch, int views, int nu, int nv, int nx, int ny, int nz,
    float inv_du, float inv_dv, float u_center, float v_center, float source, float sdd,
    float dx, float dy, float dz, float first_weight, float inner_weight, float last_weight,
    int z_start, int total_z, int accumulate TACTOMO_CPU_PARAM)
{
    fdk_backproject<false>(projections, volume, batch, cosine, sine, views, nu, nv, nx, ny, nz,
        inv_du, inv_dv, u_center, v_center, source, sdd, dx, dy, dz,
        first_weight, inner_weight, last_weight, z_start, total_z, accumulate != 0 TACTOMO_CPU_ARG);
}

extern "C" TACTOMO_GLOBAL void cone_fdk_slab_transpose(
    const float* volume, float* projections, const float* cosine, const float* sine,
    int batch, int views, int nu, int nv, int nx, int ny, int nz,
    float inv_du, float inv_dv, float u_center, float v_center, float source, float sdd,
    float dx, float dy, float dz, float first_weight, float inner_weight, float last_weight,
    int z_start, int total_z TACTOMO_CPU_PARAM)
{
    fdk_backproject<true>(volume, projections, batch, cosine, sine, views, nu, nv, nx, ny, nz,
        inv_du, inv_dv, u_center, v_center, source, sdd, dx, dy, dz,
        first_weight, inner_weight, last_weight, z_start, total_z, false TACTOMO_CPU_ARG);
}

extern "C" TACTOMO_GLOBAL void cone_fdk_cropped_slab(
    const float* projections, float* volume, const float* cosine, const float* sine,
    int batch, int views, int nu, int nv, int nx, int ny, int nz,
    float inv_du, float inv_dv, float u_center, float v_center, float source, float sdd,
    float dx, float dy, float dz, float first_weight, float inner_weight, float last_weight,
    int z_start, int total_z, int accumulate, int v_start, int cropped_nv TACTOMO_CPU_PARAM)
{
    fdk_backproject<false, true>(projections, volume, batch, cosine, sine, views, nu, nv, nx, ny, nz,
        inv_du, inv_dv, u_center, v_center, source, sdd, dx, dy, dz,
        first_weight, inner_weight, last_weight, z_start, total_z,
        accumulate != 0 TACTOMO_CPU_ARG, v_start, cropped_nv);
}
