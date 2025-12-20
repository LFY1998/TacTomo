"""Common Taichi helper functions (interpolation, Joseph integration, etc.)."""

import taichi as ti
from ..taichi_runtime import ensure_taichi_initialized

ensure_taichi_initialized()


@ti.func
def bilinear_interpolate_linear(image: ti.template(), x: ti.f32, y: ti.f32) -> ti.f32:
    """标准双线性插值"""
    height, width = image.shape[0], image.shape[1]

    # 使用 width - 1.001 确保 floor 后最大索引为 width - 1
    x = ti.max(0.0, ti.min(ti.f32(width - 1.001), x))
    y = ti.max(0.0, ti.min(ti.f32(height - 1.001), y))

    x0 = int(ti.floor(x))
    y0 = int(ti.floor(y))

    fx = x - x0
    fy = y - y0

    v00 = image[y0, x0]
    v10 = image[y0, x0 + 1]
    v01 = image[y0 + 1, x0]
    v11 = image[y0 + 1, x0 + 1]

    # 分离轴计算，减少乘法次数
    v0 = v00 * (1.0 - fx) + v10 * fx
    v1 = v01 * (1.0 - fx) + v11 * fx

    return v0 * (1.0 - fy) + v1 * fy


@ti.func
def bilinear_splat_linear(grad_grid: ti.template(), x: ti.f32, y: ti.f32, v: ti.f32):
    """双线性插值的伴随算子 (Splat)"""
    height, width = grad_grid.shape[0], grad_grid.shape[1]

    x = ti.max(0.0, ti.min(ti.f32(width - 1.001), x))
    y = ti.max(0.0, ti.min(ti.f32(height - 1.001), y))

    x0 = int(ti.floor(x))
    y0 = int(ti.floor(y))

    fx = x - x0
    fy = y - y0

    w_x0 = 1.0 - fx
    w_x1 = fx
    w_y0 = 1.0 - fy
    w_y1 = fy

    # 显式使用 atomic_add 增加代码语义清晰度（虽然 Global Field += 默认也是原子的）
    ti.atomic_add(grad_grid[y0, x0], v * (w_y0 * w_x0))
    ti.atomic_add(grad_grid[y0, x0 + 1], v * (w_y0 * w_x1))
    ti.atomic_add(grad_grid[y0 + 1, x0], v * (w_y1 * w_x0))
    ti.atomic_add(grad_grid[y0 + 1, x0 + 1], v * (w_y1 * w_x1))


@ti.func
def trilinear_interpolate(
    volume: ti.template(), x: ti.f32, y: ti.f32, z: ti.f32
) -> ti.f32:
    """三线性插值"""
    nx, ny, nz = volume.shape[0], volume.shape[1], volume.shape[2]

    x = ti.max(0.0, ti.min(ti.f32(nx - 1.001), x))
    y = ti.max(0.0, ti.min(ti.f32(ny - 1.001), y))
    z = ti.max(0.0, ti.min(ti.f32(nz - 1.001), z))

    x0 = int(x)  # floor implicit in int cast for positive numbers
    y0 = int(y)
    z0 = int(z)

    # 只需要计算小数部分
    fx = x - x0
    fy = y - y0
    fz = z - z0

    # 提取8个点的值
    c000 = volume[x0, y0, z0]
    c100 = volume[x0 + 1, y0, z0]
    c010 = volume[x0, y0 + 1, z0]
    c110 = volume[x0 + 1, y0 + 1, z0]

    c001 = volume[x0, y0, z0 + 1]
    c101 = volume[x0 + 1, y0, z0 + 1]
    c011 = volume[x0, y0 + 1, z0 + 1]
    c111 = volume[x0 + 1, y0 + 1, z0 + 1]

    # 插值 x 轴
    cx00 = c000 * (1.0 - fx) + c100 * fx
    cx10 = c010 * (1.0 - fx) + c110 * fx
    cx01 = c001 * (1.0 - fx) + c101 * fx
    cx11 = c011 * (1.0 - fx) + c111 * fx

    # 插值 y 轴
    cxy0 = cx00 * (1.0 - fy) + cx10 * fy
    cxy1 = cx01 * (1.0 - fy) + cx11 * fy

    # 插值 z 轴
    return cxy0 * (1.0 - fz) + cxy1 * fz


@ti.func
def joseph_integrate_2d(
    image: ti.template(),
    pixel_size: ti.f32,
    center_offset: ti.f32,
    start_x: ti.f32,
    start_y: ti.f32,
    dir_x: ti.f32,
    dir_y: ti.f32,
    t_min: ti.f32,
    t_max: ti.f32,
) -> ti.f32:
    """Joseph 2D 线积分"""
    height, width = image.shape[0], image.shape[1]

    # 预计算逆元，避免循环内除法
    inv_pixel_size = 1.0 / pixel_size

    scaled_x = ti.abs(dir_x) * inv_pixel_size
    scaled_y = ti.abs(dir_y) * inv_pixel_size
    dominant = ti.max(scaled_x, scaled_y)

    sum_val = 0.0
    if dominant >= 1e-6:
        segment = 1.0 / dominant
        n_segments = int(ti.ceil((t_max - t_min) / segment))

        for seg in range(n_segments):
            t_start = t_min + ti.f32(seg) * segment
            if t_start >= t_max:
                break
            t_end = ti.min(t_start + segment, t_max)
            t_mid = 0.5 * (t_start + t_end)

            x_mid = start_x + t_mid * dir_x
            y_mid = start_y + t_mid * dir_y

            # 乘法代替除法
            x_idx = x_mid * inv_pixel_size + center_offset
            y_idx = y_mid * inv_pixel_size + center_offset

            if 0 <= x_idx < width - 1 and 0 <= y_idx < height - 1:
                sum_val += bilinear_interpolate_linear(image, x_idx, y_idx) * (
                    t_end - t_start
                )

    return sum_val


@ti.func
def joseph_splat_2d(
    grad_grid: ti.template(),
    grad_v: ti.f32,
    pixel_size: ti.f32,
    center_offset: ti.f32,
    start_x: ti.f32,
    start_y: ti.f32,
    dir_x: ti.f32,
    dir_y: ti.f32,
    t_min: ti.f32,
    t_max: ti.f32,
):
    """Joseph 2D 线积分 Adjoint"""
    height, width = grad_grid.shape[0], grad_grid.shape[1]
    inv_pixel_size = 1.0 / pixel_size

    scaled_x = ti.abs(dir_x) * inv_pixel_size
    scaled_y = ti.abs(dir_y) * inv_pixel_size
    dominant = ti.max(scaled_x, scaled_y)

    if dominant >= 1e-6:
        segment = 1.0 / dominant
        n_segments = int(ti.ceil((t_max - t_min) / segment))

        for seg in range(n_segments):
            t_start = t_min + ti.f32(seg) * segment
            if t_start >= t_max:
                break
            t_end = ti.min(t_start + segment, t_max)
            t_mid = 0.5 * (t_start + t_end)

            x_mid = start_x + t_mid * dir_x
            y_mid = start_y + t_mid * dir_y

            x_idx = x_mid * inv_pixel_size + center_offset
            y_idx = y_mid * inv_pixel_size + center_offset

            if 0 <= x_idx < width - 1 and 0 <= y_idx < height - 1:
                dt = t_end - t_start
                weighted_grad = grad_v * dt
                bilinear_splat_linear(grad_grid, x_idx, y_idx, weighted_grad)


@ti.func
def joseph_integrate_3d(
    volume: ti.template(),
    voxel_size_x: ti.f32,
    voxel_size_y: ti.f32,
    voxel_size_z: ti.f32,
    center_x: ti.f32,
    center_y: ti.f32,
    center_z: ti.f32,
    start_x: ti.f32,
    start_y: ti.f32,
    start_z: ti.f32,
    dir_x: ti.f32,
    dir_y: ti.f32,
    dir_z: ti.f32,
    t_min: ti.f32,
    t_max: ti.f32,
) -> ti.f32:
    """Joseph 3D 线积分"""
    nx, ny, nz = volume.shape[0], volume.shape[1], volume.shape[2]

    # 预计算逆元
    inv_vx = 1.0 / voxel_size_x
    inv_vy = 1.0 / voxel_size_y
    inv_vz = 1.0 / voxel_size_z

    scaled_x = ti.abs(dir_x) * inv_vx
    scaled_y = ti.abs(dir_y) * inv_vy
    scaled_z = ti.abs(dir_z) * inv_vz
    dominant = ti.max(scaled_x, ti.max(scaled_y, scaled_z))

    length = ti.max(t_max - t_min, 0.0)
    valid = (dominant >= 1e-6) & (length > 0.0)

    # 避免分支
    sum_val = 0.0

    if valid:
        segment = 1.0 / dominant
        n_segments = int(ti.ceil(length / segment))

        for seg in range(n_segments):
            t_start = t_min + ti.f32(seg) * segment
            if t_start < t_max:
                t_end = ti.min(t_start + segment, t_max)
                t_mid = 0.5 * (t_start + t_end)

                x_mid = start_x + t_mid * dir_x
                y_mid = start_y + t_mid * dir_y
                z_mid = start_z + t_mid * dir_z

                x_idx = x_mid * inv_vx + center_x
                y_idx = y_mid * inv_vy + center_y
                z_idx = z_mid * inv_vz + center_z

                if 0 <= x_idx < nx - 1 and 0 <= y_idx < ny - 1 and 0 <= z_idx < nz - 1:
                    sample = trilinear_interpolate(volume, x_idx, y_idx, z_idx)
                    sum_val += sample * (t_end - t_start)

    return sum_val


@ti.func
def lanczos2_interpolate_1d(
    data: ti.template(), angle_idx: ti.i32, pos: ti.f32, n: ti.i32
) -> ti.f32:
    """Lanczos-2 插值"""
    pos_safe = ti.max(0.0, ti.min(ti.f32(n - 1.001), pos))
    idx = int(ti.floor(pos_safe))
    x = pos_safe - idx

    i1 = ti.max(0, idx - 1)
    i2 = idx
    i3 = ti.min(n - 1, idx + 1)
    i4 = ti.min(n - 1, idx + 2)

    inv_denom_scale = 0.20264236728467558
    px_2 = x * 1.5707963267948966
    s = ti.sin(px_2)
    c = ti.cos(px_2)

    s2 = s * s
    c2 = c * c
    term2 = 2.0 * s2 * c
    term3 = 2.0 * s * c2

    t1 = x + 1.0
    w1 = -term3 / (t1 * t1) * inv_denom_scale
    w2 = ti.select(x < 1e-6, 1.0, term2 / (x * x) * inv_denom_scale)
    t3 = x - 1.0
    w3 = ti.select(1.0 - x < 1e-6, 1.0, term3 / (t3 * t3) * inv_denom_scale)
    t4 = x - 2.0
    w4 = -term2 / (t4 * t4) * inv_denom_scale

    return (
        data[angle_idx, i1] * w1
        + data[angle_idx, i2] * w2
        + data[angle_idx, i3] * w3
        + data[angle_idx, i4] * w4
    )


@ti.func
def lanczos2_splat_1d(
    grad: ti.template(), angle_idx: ti.i32, pos: ti.f32, n: ti.i32, val: ti.f32
) -> None:
    """Lanczos-2 Splat"""
    pos_safe = ti.max(0.0, ti.min(ti.f32(n - 1.001), pos))
    idx = int(ti.floor(pos_safe))
    x = pos_safe - idx

    i1 = ti.max(0, idx - 1)
    i2 = idx
    i3 = ti.min(n - 1, idx + 1)
    i4 = ti.min(n - 1, idx + 2)

    inv_denom_scale = 0.20264236728467558
    px_2 = x * 1.5707963267948966
    s = ti.sin(px_2)
    c = ti.cos(px_2)

    s2 = s * s
    c2 = c * c
    term2 = 2.0 * s2 * c
    term3 = 2.0 * s * c2

    t1 = x + 1.0
    w1 = -term3 / (t1 * t1) * inv_denom_scale
    w2 = ti.select(x < 1e-6, 1.0, term2 / (x * x) * inv_denom_scale)
    t3 = x - 1.0
    w3 = ti.select(1.0 - x < 1e-6, 1.0, term3 / (t3 * t3) * inv_denom_scale)
    t4 = x - 2.0
    w4 = -term2 / (t4 * t4) * inv_denom_scale

    ti.atomic_add(grad[angle_idx, i1], w1 * val)
    ti.atomic_add(grad[angle_idx, i2], w2 * val)
    ti.atomic_add(grad[angle_idx, i3], w3 * val)
    ti.atomic_add(grad[angle_idx, i4], w4 * val)
