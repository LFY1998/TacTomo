"""Common Taichi helper functions (interpolation, Joseph integration, etc.).

This module depends only on Taichi.
"""

import taichi as ti

from ..taichi_runtime import ensure_taichi_initialized

ensure_taichi_initialized()

@ti.func
def bilinear_interpolate_linear(image: ti.template(), x: ti.f32, y: ti.f32) -> ti.f32:
    """
    标准双线性插值 (Linear Interpolation)：
    直接使用坐标小数部分作为权重，物理意义更明确，符合 Radon 变换特性。
    """
    height, width = image.shape[0], image.shape[1]

    # === 1. NaN/Inf 清洗 ===
    if not (x > -1e10 and x < 1e10): x = 0.0
    if not (y > -1e10 and y < 1e10): y = 0.0

    # === 2. 计算基础整数索引 ===
    x0_f = ti.floor(x)
    y0_f = ti.floor(y)
    x0 = int(x0_f)
    y0 = int(y0_f)

    # === 3. 计算权重 (标准线性) ===
    # fx, fy 范围在 [0, 1)
    fx = x - x0_f
    fy = y - y0_f
    
    # 【关键修改】这里不再使用 fx*fx*(3-2fx)，而是直接用线性距离
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy

    # === 4. 安全采样 (Safe Gather) ===
    val = 0.0

    if x0 >= 0 and x0 < width and y0 >= 0 and y0 < height:
        val += image[y0, x0] * w00
        
    if (x0 + 1) >= 0 and (x0 + 1) < width and y0 >= 0 and y0 < height:
        val += image[y0, x0 + 1] * w10
        
    if x0 >= 0 and x0 < width and (y0 + 1) >= 0 and (y0 + 1) < height:
        val += image[y0 + 1, x0] * w01
        
    if (x0 + 1) >= 0 and (x0 + 1) < width and (y0 + 1) >= 0 and (y0 + 1) < height:
        val += image[y0 + 1, x0 + 1] * w11

    return val


@ti.func
def bilinear_splat_linear(
    image_grad: ti.template(), x: ti.f32, y: ti.f32, val: ti.f32
) -> None:
    """
    bilinear_interpolate_linear 的伴随算子 (Splat)：
    将梯度按完全相同的线性权重散射回 image_grad。
    """
    height, width = image_grad.shape[0], image_grad.shape[1]

    # === 1. NaN/Inf 清洗 ===
    if not (x > -1e10 and x < 1e10): x = 0.0
    if not (y > -1e10 and y < 1e10): y = 0.0

    # === 2. 计算基础整数索引 ===
    x0_f = ti.floor(x)
    y0_f = ti.floor(y)
    x0 = int(x0_f)
    y0 = int(y0_f)

    # === 3. 计算权重 (标准线性) ===
    # 必须与前向完全一致，保证共轭性
    fx = x - x0_f
    fy = y - y0_f
    
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy

    # === 4. 安全散射 (Safe Scatter / Atomic Add) ===
    
    if x0 >= 0 and x0 < width and y0 >= 0 and y0 < height:
        ti.atomic_add(image_grad[y0, x0], w00 * val)
        
    if (x0 + 1) >= 0 and (x0 + 1) < width and y0 >= 0 and y0 < height:
        ti.atomic_add(image_grad[y0, x0 + 1], w10 * val)
        
    if x0 >= 0 and x0 < width and (y0 + 1) >= 0 and (y0 + 1) < height:
        ti.atomic_add(image_grad[y0 + 1, x0], w01 * val)
        
    if (x0 + 1) >= 0 and (x0 + 1) < width and (y0 + 1) >= 0 and (y0 + 1) < height:
        ti.atomic_add(image_grad[y0 + 1, x0 + 1], w11 * val)

@ti.func
def trilinear_interpolate(
    volume: ti.template(), x: ti.f32, y: ti.f32, z: ti.f32
) -> ti.f32:
    """三线性插值，供 Joseph 锥束积分调用"""
    nx, ny, nz = volume.shape[0], volume.shape[1], volume.shape[2]

    x = ti.max(0.0, ti.min(ti.f32(nx - 1.001), x))
    y = ti.max(0.0, ti.min(ti.f32(ny - 1.001), y))
    z = ti.max(0.0, ti.min(ti.f32(nz - 1.001), z))

    x0 = int(ti.floor(x))
    y0 = int(ti.floor(y))
    z0 = int(ti.floor(z))

    x0 = ti.max(0, ti.min(nx - 2, x0))
    y0 = ti.max(0, ti.min(ny - 2, y0))
    z0 = ti.max(0, ti.min(nz - 2, z0))

    fx = x - x0
    fy = y - y0
    fz = z - z0

    c000 = volume[x0, y0, z0]
    c100 = volume[x0 + 1, y0, z0]
    c010 = volume[x0, y0 + 1, z0]
    c001 = volume[x0, y0, z0 + 1]
    c110 = volume[x0 + 1, y0 + 1, z0]
    c101 = volume[x0 + 1, y0, z0 + 1]
    c011 = volume[x0, y0 + 1, z0 + 1]
    c111 = volume[x0 + 1, y0 + 1, z0 + 1]

    c00 = c000 * (1.0 - fx) + c100 * fx
    c01 = c001 * (1.0 - fx) + c101 * fx
    c10 = c010 * (1.0 - fx) + c110 * fx
    c11 = c011 * (1.0 - fx) + c111 * fx

    c0 = c00 * (1.0 - fy) + c10 * fy
    c1 = c01 * (1.0 - fy) + c11 * fy

    return c0 * (1.0 - fz) + c1 * fz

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
    """
    Joseph 2D 线积分（主轴自适应步长 + 双线性采样）。
    """
    scaled_x = ti.abs(dir_x) / pixel_size
    scaled_y = ti.abs(dir_y) / pixel_size
    dominant = ti.max(scaled_x, scaled_y)

    raw_length = t_max - t_min
    
    # 1. 基础有效性检查
    valid = (dominant >= 1e-6) & (raw_length > 0.0)
    length = ti.select(valid, raw_length, 0.0)
    safe_dominant = ti.max(dominant, 1e-6)
    segment = 1.0 / safe_dominant
    
    # 2. 计算步数 (浮点)
    n_seg_f = length / segment

    n_seg_clamped = n_seg_f
    n_seg_clamped = ti.max(n_seg_clamped, 0.0) # 防止负数

    n_segments = int(ti.ceil(n_seg_clamped))

    sum_val = 0.0
    
    # 4. 循环
    # 即使 length=0，range(0) 也会自动跳过，安全。
    for seg in range(n_segments):
        t_start = t_min + ti.f32(seg) * segment
        
        # 二次检查，防止浮点误差导致最后一步轻微越界
        if t_start < t_max:
            t_end = ti.min(t_start + segment, t_max)
            t_mid = t_start + 0.5 * (t_end - t_start)

            x_mid = start_x + t_mid * dir_x
            y_mid = start_y + t_mid * dir_y
            x_idx = x_mid / pixel_size + center_offset
            y_idx = y_mid / pixel_size + center_offset

            # 调用那个“绝对安全”的 bilinear_interpolate
            # 权重乘以步长
            val = bilinear_interpolate_linear(image, x_idx, y_idx)
            sum_val += val * (t_end - t_start)

    return sum_val


@ti.func
def joseph_splat_2d(
    image_grad: ti.template(),
    incoming: ti.f32,
    pixel_size: ti.f32,
    center_offset: ti.f32,
    start_x: ti.f32,
    start_y: ti.f32,
    dir_x: ti.f32,
    dir_y: ti.f32,
    t_min: ti.f32,
    t_max: ti.f32,
) -> None:
    """`joseph_integrate_2d` 的伴随：将单条射线的 incoming 梯度散射回 image_grad。"""
    scaled_x = ti.abs(dir_x) / pixel_size
    scaled_y = ti.abs(dir_y) / pixel_size
    dominant = ti.max(scaled_x, scaled_y)

    raw_length = t_max - t_min
    valid = (dominant >= 1e-6) & (raw_length > 0.0)
    length = ti.select(valid, raw_length, 0.0)
    safe_dominant = ti.max(dominant, 1e-6)
    segment = 1.0 / safe_dominant

    n_seg_f = length / segment
    n_seg_clamped = n_seg_f
    n_seg_clamped = ti.max(n_seg_clamped, 0.0)
    n_segments = int(ti.ceil(n_seg_clamped))

    for seg in range(n_segments):
        t_start = t_min + ti.f32(seg) * segment
        if t_start < t_max:
            t_end = ti.min(t_start + segment, t_max)
            t_mid = t_start + 0.5 * (t_end - t_start)

            x_mid = start_x + t_mid * dir_x
            y_mid = start_y + t_mid * dir_y
            x_idx = x_mid / pixel_size + center_offset
            y_idx = y_mid / pixel_size + center_offset

            bilinear_splat_linear(
                image_grad, x_idx, y_idx, incoming * (t_end - t_start)
            )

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
    """Joseph 3D 线积分（主轴自适应步长 + 三线性插值）"""
    nx, ny, nz = volume.shape[0], volume.shape[1], volume.shape[2]

    scaled_x = ti.abs(dir_x) / voxel_size_x
    scaled_y = ti.abs(dir_y) / voxel_size_y
    scaled_z = ti.abs(dir_z) / voxel_size_z
    dominant = ti.max(scaled_x, ti.max(scaled_y, scaled_z))

    length = ti.max(t_max - t_min, 0.0)
    valid = (dominant >= 1e-6) & (length > 0.0)
    length = length * ti.cast(valid, ti.f32)
    segment = 1.0 / ti.max(dominant, 1e-6)
    n_segments = int(ti.ceil(length / segment))

    sum_val = 0.0
    for seg in range(n_segments):
        t_start = t_min + ti.f32(seg) * segment
        if t_start < t_max:
            t_end = ti.min(t_start + segment, t_max)
            t_mid = 0.5 * (t_start + t_end)

            x_mid = start_x + t_mid * dir_x
            y_mid = start_y + t_mid * dir_y
            z_mid = start_z + t_mid * dir_z

            x_idx = x_mid / voxel_size_x + center_x
            y_idx = y_mid / voxel_size_y + center_y
            z_idx = z_mid / voxel_size_z + center_z

            if (
                0 <= x_idx < nx - 1
                and 0 <= y_idx < ny - 1
                and 0 <= z_idx < nz - 1
            ):
                sample = trilinear_interpolate(volume, x_idx, y_idx, z_idx)
                sum_val += sample * (t_end - t_start)

    return sum_val


@ti.func
def lanczos2_interpolate_1d(
    data: ti.template(), angle_idx: ti.i32, pos: ti.f32, n: ti.i32
) -> ti.f32:
    """Lanczos-2 插值（优化版：移除恒为0的w0，保持边界安全）"""
    # 1. 范围限制 (保留你的写法，非常安全)
    pos_safe = ti.max(0.0, ti.min(ti.f32(n - 1.001), pos))

    idx = int(ti.floor(pos_safe))
    x = pos_safe - idx  # x range [0, 1)

    # 2. 只需要计算 idx-1, idx, idx+1, idx+2 这四个点
    # 使用 Clamp-to-Edge 策略防止越界
    i1 = ti.max(0, idx - 1)
    i2 = idx
    i3 = ti.min(n - 1, idx + 1)
    i4 = ti.min(n - 1, idx + 2)

    p1 = data[angle_idx, i1]
    p2 = data[angle_idx, i2]
    p3 = data[angle_idx, i3]
    p4 = data[angle_idx, i4]

    pi = 3.141592653589793

    # --- 计算权重 (移除 w0) ---

    # Point 1 (idx-1): dist = x + 1.0
    # range: [1.0, 2.0), always valid
    t1 = x + 1.0
    pi_t1 = pi * t1
    val1 = ti.sin(pi_t1) * ti.sin(pi_t1 * 0.5) / (pi_t1 * pi_t1 * 0.5)
    w1 = ti.select(
        t1 < 1e-6, 1.0, val1
    )  # 只有当x=-1时才触发近似，实际x>=0这里其实不需要select

    # Point 2 (idx): dist = x
    # range: [0.0, 1.0)
    pi_x = pi * x
    val2 = ti.sin(pi_x) * ti.sin(pi_x * 0.5) / (pi_x * pi_x * 0.5)
    w2 = ti.select(x < 1e-6, 1.0, val2)

    # Point 3 (idx+1): dist = x - 1.0
    # range: [-1.0, 0.0)
    t3 = x - 1.0
    pi_t3 = pi * t3
    val3 = ti.sin(pi_t3) * ti.sin(pi_t3 * 0.5) / (pi_t3 * pi_t3 * 0.5)
    w3 = ti.select(ti.abs(t3) < 1e-6, 1.0, val3)

    # Point 4 (idx+2): dist = x - 2.0
    # range: [-2.0, -1.0)
    t4 = x - 2.0
    pi_t4 = pi * t4
    val4 = ti.sin(pi_t4) * ti.sin(pi_t4 * 0.5) / (pi_t4 * pi_t4 * 0.5)
    w4 = ti.select(ti.abs(t4) < 1e-6, 1.0, val4)

    return p1 * w1 + p2 * w2 + p3 * w3 + p4 * w4


@ti.func
def lanczos2_splat_1d(
    grad: ti.template(), angle_idx: ti.i32, pos: ti.f32, n: ti.i32, val: ti.f32
) -> None:
    """`lanczos2_interpolate_1d` 的伴随：将 val 按同样权重散射回 grad[angle_idx, :]（atomic_add）。"""
    pos_safe = ti.max(0.0, ti.min(ti.f32(n - 1.001), pos))
    idx = int(ti.floor(pos_safe))
    x = pos_safe - idx  # x range [0, 1)

    i1 = ti.max(0, idx - 1)
    i2 = idx
    i3 = ti.min(n - 1, idx + 1)
    i4 = ti.min(n - 1, idx + 2)

    pi = 3.141592653589793

    t1 = x + 1.0
    pi_t1 = pi * t1
    val1 = ti.sin(pi_t1) * ti.sin(pi_t1 * 0.5) / (pi_t1 * pi_t1 * 0.5)
    w1 = ti.select(t1 < 1e-6, 1.0, val1)

    pi_x = pi * x
    val2 = ti.sin(pi_x) * ti.sin(pi_x * 0.5) / (pi_x * pi_x * 0.5)
    w2 = ti.select(x < 1e-6, 1.0, val2)

    t3 = x - 1.0
    pi_t3 = pi * t3
    val3 = ti.sin(pi_t3) * ti.sin(pi_t3 * 0.5) / (pi_t3 * pi_t3 * 0.5)
    w3 = ti.select(ti.abs(t3) < 1e-6, 1.0, val3)

    t4 = x - 2.0
    pi_t4 = pi * t4
    val4 = ti.sin(pi_t4) * ti.sin(pi_t4 * 0.5) / (pi_t4 * pi_t4 * 0.5)
    w4 = ti.select(ti.abs(t4) < 1e-6, 1.0, val4)

    ti.atomic_add(grad[angle_idx, i1], w1 * val)
    ti.atomic_add(grad[angle_idx, i2], w2 * val)
    ti.atomic_add(grad[angle_idx, i3], w3 * val)
    ti.atomic_add(grad[angle_idx, i4], w4 * val)




@ti.func
def cubic_weight(x: ti.f32) -> ti.math.vec4:
    """计算 Catmull-Rom 样条权重 (纯多项式，超快)"""
    x2 = x * x
    x3 = x2 * x
    # Catmull-Rom 矩阵形式展开
    w0 = -0.5 * x3 + x2 - 0.5 * x
    w1 = 1.5 * x3 - 2.5 * x2 + 1.0
    w2 = -1.5 * x3 + 2.0 * x2 + 0.5 * x
    w3 = 0.5 * x3 - 0.5 * x2
    return ti.math.vec4(w0, w1, w2, w3)


@ti.func
def cubic_interp_1d(
    data: ti.template(), angle_idx: ti.i32, pos: ti.f32, size: ti.i32
) -> ti.f32:
    """
    1D 三次插值 (用于平行束/扇形束)
    读取 pos 附近的 4 个点 (p0, p1, p2, p3)
    """
    # 限制范围，保证能取到左边一个和右边两个
    pos = ti.max(1.0, ti.min(ti.f32(size) - 2.001, pos))

    idx = int(ti.floor(pos))
    t = pos - idx

    weights = cubic_weight(t)

    # 读取相邻4个点
    p0 = data[angle_idx, idx - 1]
    p1 = data[angle_idx, idx]
    p2 = data[angle_idx, idx + 1]
    p3 = data[angle_idx, idx + 2]

    return p0 * weights[0] + p1 * weights[1] + p2 * weights[2] + p3 * weights[3]


@ti.func
def bicubic_interp_2d(
    data: ti.template(),
    angle_idx: ti.i32,
    u_pos: ti.f32,
    v_pos: ti.f32,
    nu: ti.i32,
    nv: ti.i32,
) -> ti.f32:
    """
    2D 双三次插值 (用于锥束)
    分离轴计算：先在U方向做4次1D插值，再在V方向做1次1D插值
    """
    # 边界保护
    u_pos = ti.max(1.0, ti.min(ti.f32(nu) - 2.001, u_pos))
    v_pos = ti.max(1.0, ti.min(ti.f32(nv) - 2.001, v_pos))

    u_idx = int(ti.floor(u_pos))
    v_idx = int(ti.floor(v_pos))

    tu = u_pos - u_idx
    tv = v_pos - v_idx

    wu = cubic_weight(tu)
    wv = cubic_weight(tv)

    # 优化：不显式写16次读取，而是按行插值
    # 行0 (v_idx - 1)
    r0 = (
        data[angle_idx, u_idx - 1, v_idx - 1] * wu[0]
        + data[angle_idx, u_idx, v_idx - 1] * wu[1]
        + data[angle_idx, u_idx + 1, v_idx - 1] * wu[2]
        + data[angle_idx, u_idx + 2, v_idx - 1] * wu[3]
    )

    # 行1 (v_idx)
    r1 = (
        data[angle_idx, u_idx - 1, v_idx] * wu[0]
        + data[angle_idx, u_idx, v_idx] * wu[1]
        + data[angle_idx, u_idx + 1, v_idx] * wu[2]
        + data[angle_idx, u_idx + 2, v_idx] * wu[3]
    )

    # 行2 (v_idx + 1)
    r2 = (
        data[angle_idx, u_idx - 1, v_idx + 1] * wu[0]
        + data[angle_idx, u_idx, v_idx + 1] * wu[1]
        + data[angle_idx, u_idx + 1, v_idx + 1] * wu[2]
        + data[angle_idx, u_idx + 2, v_idx + 1] * wu[3]
    )

    # 行3 (v_idx + 2)
    r3 = (
        data[angle_idx, u_idx - 1, v_idx + 2] * wu[0]
        + data[angle_idx, u_idx, v_idx + 2] * wu[1]
        + data[angle_idx, u_idx + 1, v_idx + 2] * wu[2]
        + data[angle_idx, u_idx + 2, v_idx + 2] * wu[3]
    )

    return r0 * wv[0] + r1 * wv[1] + r2 * wv[2] + r3 * wv[3]


