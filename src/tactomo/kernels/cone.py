"""Cone-beam Taichi kernels (Joseph tracing and backprojection variants)."""

import taichi as ti

from ..constants import INF
from ..taichi_runtime import ensure_taichi_initialized
from .common import joseph_integrate_3d

ensure_taichi_initialized()

@ti.kernel
def conebeam_forward_joseph_kernel(
    volume: ti.types.ndarray(dtype=ti.f32, ndim=3),
    projection: ti.types.ndarray(dtype=ti.f32, ndim=3),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing_u: ti.f32,
    det_spacing_v: ti.f32,
    det_center_u: ti.f32,
    det_center_v: ti.f32,
    det_offset_u: ti.f32,
    det_offset_v: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    voxel_size_x: ti.f32,
    voxel_size_y: ti.f32,
    voxel_size_z: ti.f32,
):
    """锥束前向投影（Joseph），torch CUDA 张量直连 Taichi ndarray。"""
    n_angles = cos_angles.shape[0]
    nu, nv = projection.shape[1], projection.shape[2]
    nx, ny, nz = volume.shape[0], volume.shape[1], volume.shape[2]
    half_x = (nx - 1) * voxel_size_x * 0.5
    half_y = (ny - 1) * voxel_size_y * 0.5
    half_z = (nz - 1) * voxel_size_z * 0.5
    center_x = (nx - 1) * 0.5
    center_y = (ny - 1) * 0.5
    center_z = (nz - 1) * 0.5

    ti.loop_config(block_dim=256)
    for angle_idx, u_idx, v_idx in ti.ndrange(n_angles, nu, nv):
        cos_a = cos_angles[angle_idx]
        sin_a = sin_angles[angle_idx]

        source_x = -source_dist * cos_a
        source_y = -source_dist * sin_a
        source_z = 0.0

        u_offset = (u_idx - det_center_u) * det_spacing_u + det_offset_u
        v_offset = (v_idx - det_center_v) * det_spacing_v + det_offset_v

        det_x = detector_dist * cos_a - u_offset * sin_a
        det_y = detector_dist * sin_a + u_offset * cos_a
        det_z = v_offset

        dir_x = det_x - source_x
        dir_y = det_y - source_y
        dir_z = det_z - source_z
        ray_len = ti.sqrt(dir_x * dir_x + dir_y * dir_y + dir_z * dir_z)
        inv_ray_len = 1.0 / ray_len
        dir_x *= inv_ray_len
        dir_y *= inv_ray_len
        dir_z *= inv_ray_len

        t_min = 0.0
        t_max = ray_len

        if ti.abs(dir_x) > 1e-6:
            tx1 = (-half_x - source_x) / dir_x
            tx2 = (half_x - source_x) / dir_x
            t_min = ti.max(t_min, ti.min(tx1, tx2))
            t_max = ti.min(t_max, ti.max(tx1, tx2))
        else:
            if ti.abs(source_x) > half_x:
                t_min, t_max = INF, -INF

        if ti.abs(dir_y) > 1e-6:
            ty1 = (-half_y - source_y) / dir_y
            ty2 = (half_y - source_y) / dir_y
            t_min = ti.max(t_min, ti.min(ty1, ty2))
            t_max = ti.min(t_max, ti.max(ty1, ty2))
        else:
            if ti.abs(source_y) > half_y:
                t_min, t_max = INF, -INF

        if ti.abs(dir_z) > 1e-6:
            tz1 = (-half_z - source_z) / dir_z
            tz2 = (half_z - source_z) / dir_z
            t_min = ti.max(t_min, ti.min(tz1, tz2))
            t_max = ti.min(t_max, ti.max(tz1, tz2))
        else:
            if ti.abs(source_z) > half_z:
                t_min, t_max = INF, -INF

        sum_val = 0.0
        if t_min < t_max:
            sum_val = joseph_integrate_3d(
                volume,
                voxel_size_x,
                voxel_size_y,
                voxel_size_z,
                center_x,
                center_y,
                center_z,
                source_x,
                source_y,
                source_z,
                dir_x,
                dir_y,
                dir_z,
                t_min,
                t_max,
            )

        projection[angle_idx, u_idx, v_idx] = sum_val


@ti.kernel
def conebeam_backward_kernel(
    projection: ti.types.ndarray(dtype=ti.f32, ndim=3),
    volume: ti.types.ndarray(dtype=ti.f32, ndim=3),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing_u: ti.f32,
    det_spacing_v: ti.f32,
    det_center_u: ti.f32,
    det_center_v: ti.f32,
    det_offset_u: ti.f32,
    det_offset_v: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    voxel_size_x: ti.f32,
    voxel_size_y: ti.f32,
    voxel_size_z: ti.f32,
    normalization_factor: ti.f32,
):
    """
    锥束后向投影（高速版，直接写入/累加外部 ndarray）。

    设计目标：
    - 避免 Ti field / FieldsBuilder 的反复创建与销毁
    - 避免 torch<->numpy 往返拷贝
    - 使用圆轨迹几何的闭式映射，减少每角度计算量
    """
    n_angles = cos_angles.shape[0]
    nu, nv = projection.shape[1], projection.shape[2]
    nx, ny, nz = volume.shape[0], volume.shape[1], volume.shape[2]
    center_x = (nx - 1) * 0.5
    center_y = (ny - 1) * 0.5
    center_z = (nz - 1) * 0.5

    SID = source_dist + detector_dist
    inv_det_spacing_u = 1.0 / det_spacing_u
    inv_det_spacing_v = 1.0 / det_spacing_v

    # GPU: 用较大的 block_dim 提升吞吐（Taichi 会自行做线性化映射）
    ti.loop_config(block_dim=256)
    for x, y, z in ti.ndrange(nx, ny, nz):
        voxel_x = (x - center_x) * voxel_size_x
        voxel_y = (y - center_y) * voxel_size_y
        voxel_z = (z - center_z) * voxel_size_z

        sum_val = 0.0
        for angle_idx in range(n_angles):
            cos_a = cos_angles[angle_idx]
            sin_a = sin_angles[angle_idx]

            Xr = voxel_x * cos_a + voxel_y * sin_a
            Yr = -voxel_x * sin_a + voxel_y * cos_a

            U = source_dist + Xr
            if U > 1e-6:
                s = SID / U
                u_phys = Yr * s
                v_phys = voxel_z * s

                u_pos = (u_phys - det_offset_u) * inv_det_spacing_u + det_center_u
                v_pos = (v_phys - det_offset_v) * inv_det_spacing_v + det_center_v

                if 0 <= u_pos < nu - 1 and 0 <= v_pos < nv - 1:
                    u0, v0 = int(ti.floor(u_pos)), int(ti.floor(v_pos))
                    fu, fv = u_pos - u0, v_pos - v0

                    p = (
                        projection[angle_idx, u0, v0] * (1 - fu) * (1 - fv)
                        + projection[angle_idx, u0 + 1, v0] * fu * (1 - fv)
                        + projection[angle_idx, u0, v0 + 1] * (1 - fu) * fv
                        + projection[angle_idx, u0 + 1, v0 + 1] * fu * fv
                    )
                    sum_val += p * (s * s)

        # 直接累加到外部 volume（用于分块角度时多次调用）
        volume[x, y, z] += sum_val * normalization_factor


@ti.kernel
def conebeam_backward_set_kernel(
    projection: ti.types.ndarray(dtype=ti.f32, ndim=3),
    volume: ti.types.ndarray(dtype=ti.f32, ndim=3),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing_u: ti.f32,
    det_spacing_v: ti.f32,
    det_center_u: ti.f32,
    det_center_v: ti.f32,
    det_offset_u: ti.f32,
    det_offset_v: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    voxel_size_x: ti.f32,
    voxel_size_y: ti.f32,
    voxel_size_z: ti.f32,
    normalization_factor: ti.f32,
):
    """Cone-beam backprojection (set): volume = sum(...)."""
    n_angles = cos_angles.shape[0]
    nu, nv = projection.shape[1], projection.shape[2]
    nx, ny, nz = volume.shape[0], volume.shape[1], volume.shape[2]
    center_x = (nx - 1) * 0.5
    center_y = (ny - 1) * 0.5
    center_z = (nz - 1) * 0.5

    SID = source_dist + detector_dist
    inv_det_spacing_u = 1.0 / det_spacing_u
    inv_det_spacing_v = 1.0 / det_spacing_v

    ti.loop_config(block_dim=256)
    for x, y, z in ti.ndrange(nx, ny, nz):
        voxel_x = (x - center_x) * voxel_size_x
        voxel_y = (y - center_y) * voxel_size_y
        voxel_z = (z - center_z) * voxel_size_z

        sum_val = 0.0
        for angle_idx in range(n_angles):
            cos_a = cos_angles[angle_idx]
            sin_a = sin_angles[angle_idx]

            Xr = voxel_x * cos_a + voxel_y * sin_a
            Yr = -voxel_x * sin_a + voxel_y * cos_a

            U = source_dist + Xr
            if U > 1e-6:
                s = SID / U
                u_phys = Yr * s
                v_phys = voxel_z * s

                u_pos = (u_phys - det_offset_u) * inv_det_spacing_u + det_center_u
                v_pos = (v_phys - det_offset_v) * inv_det_spacing_v + det_center_v

                if 0 <= u_pos < nu - 1 and 0 <= v_pos < nv - 1:
                    u0, v0 = int(ti.floor(u_pos)), int(ti.floor(v_pos))
                    fu, fv = u_pos - u0, v_pos - v0

                    p = (
                        projection[angle_idx, u0, v0] * (1 - fu) * (1 - fv)
                        + projection[angle_idx, u0 + 1, v0] * fu * (1 - fv)
                        + projection[angle_idx, u0, v0 + 1] * (1 - fu) * fv
                        + projection[angle_idx, u0 + 1, v0 + 1] * fu * fv
                    )
                    sum_val += p * (s * s)

        volume[x, y, z] = sum_val * normalization_factor


@ti.kernel
def conebeam_backward_zslab_kernel(
    projection: ti.types.ndarray(dtype=ti.f32, ndim=3),
    volume: ti.types.ndarray(dtype=ti.f32, ndim=3),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing_u: ti.f32,
    det_spacing_v: ti.f32,
    det_center_u: ti.f32,
    det_center_v: ti.f32,
    det_offset_u: ti.f32,
    det_offset_v: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    voxel_size_x: ti.f32,
    voxel_size_y: ti.f32,
    voxel_size_z: ti.f32,
    normalization_factor: ti.f32,
    z_offset: ti.i32,
    nz_total: ti.i32,
):
    """Cone-beam backprojection (add) on a Z-slab with global z indexing."""
    n_angles = cos_angles.shape[0]
    nu, nv = projection.shape[1], projection.shape[2]
    nx, ny, nz = volume.shape[0], volume.shape[1], volume.shape[2]
    center_x = (nx - 1) * 0.5
    center_y = (ny - 1) * 0.5
    center_z = (nz_total - 1) * 0.5

    SID = source_dist + detector_dist
    inv_det_spacing_u = 1.0 / det_spacing_u
    inv_det_spacing_v = 1.0 / det_spacing_v

    ti.loop_config(block_dim=256)
    for x, y, z in ti.ndrange(nx, ny, nz):
        voxel_x = (x - center_x) * voxel_size_x
        voxel_y = (y - center_y) * voxel_size_y
        z_global = ti.cast(z_offset, ti.f32) + ti.cast(z, ti.f32)
        voxel_z = (z_global - center_z) * voxel_size_z

        sum_val = 0.0
        for angle_idx in range(n_angles):
            cos_a = cos_angles[angle_idx]
            sin_a = sin_angles[angle_idx]

            Xr = voxel_x * cos_a + voxel_y * sin_a
            Yr = -voxel_x * sin_a + voxel_y * cos_a

            U = source_dist + Xr
            if U > 1e-6:
                s = SID / U
                u_phys = Yr * s
                v_phys = voxel_z * s

                u_pos = (u_phys - det_offset_u) * inv_det_spacing_u + det_center_u
                v_pos = (v_phys - det_offset_v) * inv_det_spacing_v + det_center_v

                if 0 <= u_pos < nu - 1 and 0 <= v_pos < nv - 1:
                    u0, v0 = int(ti.floor(u_pos)), int(ti.floor(v_pos))
                    fu, fv = u_pos - u0, v_pos - v0

                    p = (
                        projection[angle_idx, u0, v0] * (1 - fu) * (1 - fv)
                        + projection[angle_idx, u0 + 1, v0] * fu * (1 - fv)
                        + projection[angle_idx, u0, v0 + 1] * (1 - fu) * fv
                        + projection[angle_idx, u0 + 1, v0 + 1] * fu * fv
                    )
                    sum_val += p * (s * s)

        volume[x, y, z] += sum_val * normalization_factor


@ti.kernel
def conebeam_backward_set_zslab_kernel(
    projection: ti.types.ndarray(dtype=ti.f32, ndim=3),
    volume: ti.types.ndarray(dtype=ti.f32, ndim=3),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing_u: ti.f32,
    det_spacing_v: ti.f32,
    det_center_u: ti.f32,
    det_center_v: ti.f32,
    det_offset_u: ti.f32,
    det_offset_v: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    voxel_size_x: ti.f32,
    voxel_size_y: ti.f32,
    voxel_size_z: ti.f32,
    normalization_factor: ti.f32,
    z_offset: ti.i32,
    nz_total: ti.i32,
):
    """Cone-beam backprojection (set) on a Z-slab with global z indexing."""
    n_angles = cos_angles.shape[0]
    nu, nv = projection.shape[1], projection.shape[2]
    nx, ny, nz = volume.shape[0], volume.shape[1], volume.shape[2]
    center_x = (nx - 1) * 0.5
    center_y = (ny - 1) * 0.5
    center_z = (nz_total - 1) * 0.5

    SID = source_dist + detector_dist
    inv_det_spacing_u = 1.0 / det_spacing_u
    inv_det_spacing_v = 1.0 / det_spacing_v

    ti.loop_config(block_dim=256)
    for x, y, z in ti.ndrange(nx, ny, nz):
        voxel_x = (x - center_x) * voxel_size_x
        voxel_y = (y - center_y) * voxel_size_y
        z_global = ti.cast(z_offset, ti.f32) + ti.cast(z, ti.f32)
        voxel_z = (z_global - center_z) * voxel_size_z

        sum_val = 0.0
        for angle_idx in range(n_angles):
            cos_a = cos_angles[angle_idx]
            sin_a = sin_angles[angle_idx]

            Xr = voxel_x * cos_a + voxel_y * sin_a
            Yr = -voxel_x * sin_a + voxel_y * cos_a

            U = source_dist + Xr
            if U > 1e-6:
                s = SID / U
                u_phys = Yr * s
                v_phys = voxel_z * s

                u_pos = (u_phys - det_offset_u) * inv_det_spacing_u + det_center_u
                v_pos = (v_phys - det_offset_v) * inv_det_spacing_v + det_center_v

                if 0 <= u_pos < nu - 1 and 0 <= v_pos < nv - 1:
                    u0, v0 = int(ti.floor(u_pos)), int(ti.floor(v_pos))
                    fu, fv = u_pos - u0, v_pos - v0

                    p = (
                        projection[angle_idx, u0, v0] * (1 - fu) * (1 - fv)
                        + projection[angle_idx, u0 + 1, v0] * fu * (1 - fv)
                        + projection[angle_idx, u0, v0 + 1] * (1 - fu) * fv
                        + projection[angle_idx, u0 + 1, v0 + 1] * fu * fv
                    )
                    sum_val += p * (s * s)

        volume[x, y, z] = sum_val * normalization_factor


# ==================== Legacy Taichi Field Manager (Deprecated) ====================

