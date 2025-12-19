"""Fan-beam Taichi kernels (Joseph tracing, pixel-driven backprojection, etc.)."""

import taichi as ti

from ..constants import INF
from ..taichi_runtime import ensure_taichi_initialized
from .common import (
    joseph_integrate_2d,
    joseph_splat_2d,
    lanczos2_interpolate_1d,
    lanczos2_splat_1d,
)

ensure_taichi_initialized()

@ti.kernel
def fanbeam_forward_joseph_kernel(
    image: ti.types.ndarray(dtype=ti.f32, ndim=2),
    sinogram: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    pixel_size: ti.f32,
):
    """扇形束前向投影（Joseph），torch CUDA 张量直连 Taichi ndarray。"""
    # ti.loop_config(block_dim=256)
    for angle_idx, det_idx in ti.ndrange(sinogram.shape[0], sinogram.shape[1]):
        img_size = image.shape[0]
        half_extent = (img_size - 1) * pixel_size * 0.5
        center = (img_size - 1) * 0.5
        cos_a = cos_angles[angle_idx]
        sin_a = sin_angles[angle_idx]

        source_x = -source_dist * cos_a
        source_y = -source_dist * sin_a

        det_u_phys = (det_idx - det_center) * det_spacing + det_offset
        det_x = detector_dist * cos_a - det_u_phys * sin_a
        det_y = detector_dist * sin_a + det_u_phys * cos_a

        dir_x = det_x - source_x
        dir_y = det_y - source_y
        ray_len = ti.sqrt(dir_x * dir_x + dir_y * dir_y)
        inv_ray_len = 1.0 / ray_len
        dir_x *= inv_ray_len
        dir_y *= inv_ray_len

        t_min = 0.0
        t_max = ray_len

        if ti.abs(dir_x) > 1e-6:
            tx1 = (-half_extent - source_x) / dir_x
            tx2 = (half_extent - source_x) / dir_x
            t_min = ti.max(t_min, ti.min(tx1, tx2))
            t_max = ti.min(t_max, ti.max(tx1, tx2))
        else:
            if ti.abs(source_x) > half_extent:
                t_min, t_max = INF, -INF

        if ti.abs(dir_y) > 1e-6:
            ty1 = (-half_extent - source_y) / dir_y
            ty2 = (half_extent - source_y) / dir_y
            t_min = ti.max(t_min, ti.min(ty1, ty2))
            t_max = ti.min(t_max, ti.max(ty1, ty2))
        else:
            if ti.abs(source_y) > half_extent:
                t_min, t_max = INF, -INF

        sum_val = joseph_integrate_2d(
            image,
            pixel_size,
            center,
            source_x,
            source_y,
            dir_x,
            dir_y,
            t_min,
            t_max,
        )

        sinogram[angle_idx, det_idx] = sum_val


@ti.kernel
def fanbeam_forward_joseph_kernel_grad(
    image_grad: ti.types.ndarray(dtype=ti.f32, ndim=2),
    sinogram_grad: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    pixel_size: ti.f32,
):
    """Fan-beam forward (Joseph) 的梯度核：image_grad += A^T(sinogram_grad)。"""
    for angle_idx, det_idx in ti.ndrange(sinogram_grad.shape[0], sinogram_grad.shape[1]):
        incoming = sinogram_grad[angle_idx, det_idx]
        if ti.abs(incoming) > 1e-12:
            img_size = image_grad.shape[0]
            half_extent = (img_size - 1) * pixel_size * 0.5
            center = (img_size - 1) * 0.5
            cos_a = cos_angles[angle_idx]
            sin_a = sin_angles[angle_idx]

            source_x = -source_dist * cos_a
            source_y = -source_dist * sin_a

            det_u_phys = (det_idx - det_center) * det_spacing + det_offset
            det_x = detector_dist * cos_a - det_u_phys * sin_a
            det_y = detector_dist * sin_a + det_u_phys * cos_a

            dir_x = det_x - source_x
            dir_y = det_y - source_y
            ray_len = ti.sqrt(dir_x * dir_x + dir_y * dir_y)
            inv_ray_len = 1.0 / ray_len
            dir_x *= inv_ray_len
            dir_y *= inv_ray_len

            t_min = 0.0
            t_max = ray_len

            if ti.abs(dir_x) > 1e-6:
                tx1 = (-half_extent - source_x) / dir_x
                tx2 = (half_extent - source_x) / dir_x
                t_min = ti.max(t_min, ti.min(tx1, tx2))
                t_max = ti.min(t_max, ti.max(tx1, tx2))
            else:
                if ti.abs(source_x) > half_extent:
                    t_min, t_max = INF, -INF

            if ti.abs(dir_y) > 1e-6:
                ty1 = (-half_extent - source_y) / dir_y
                ty2 = (half_extent - source_y) / dir_y
                t_min = ti.max(t_min, ti.min(ty1, ty2))
                t_max = ti.min(t_max, ti.max(ty1, ty2))
            else:
                if ti.abs(source_y) > half_extent:
                    t_min, t_max = INF, -INF

            joseph_splat_2d(
                image_grad,
                incoming,
                pixel_size,
                center,
                source_x,
                source_y,
                dir_x,
                dir_y,
                t_min,
                t_max,
            )


@ti.kernel
def fanbeam_ossart_subset_correction_kernel(
    image: ti.types.ndarray(dtype=ti.f32, ndim=2),
    sinogram_measured: ti.types.ndarray(dtype=ti.f32, ndim=2),
    inv_ray_weight: ti.types.ndarray(dtype=ti.f32, ndim=2),
    image_correction: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    pixel_size: ti.f32,
):
    """OS-SART 子集修正项（含行归一化 R，扇形束）：

    image_correction += A^T ( R (b - A(image)) )

    其中 R_i = 1 / A(1)_i，A 为 Joseph 离散前向算子。
    """
    # ti.loop_config(block_dim=256)
    for angle_idx, det_idx in ti.ndrange(
        sinogram_measured.shape[0], sinogram_measured.shape[1]
    ):
        img_size = image.shape[0]
        half_extent = (img_size - 1) * pixel_size * 0.5
        center = (img_size - 1) * 0.5
        cos_a = cos_angles[angle_idx]
        sin_a = sin_angles[angle_idx]

        source_x = -source_dist * cos_a
        source_y = -source_dist * sin_a

        det_u_phys = (det_idx - det_center) * det_spacing + det_offset
        det_x = detector_dist * cos_a - det_u_phys * sin_a
        det_y = detector_dist * sin_a + det_u_phys * cos_a

        dir_x = det_x - source_x
        dir_y = det_y - source_y
        ray_len = ti.sqrt(dir_x * dir_x + dir_y * dir_y)
        inv_ray_len = 1.0 / ray_len
        dir_x *= inv_ray_len
        dir_y *= inv_ray_len

        t_min = 0.0
        t_max = ray_len

        if ti.abs(dir_x) > 1e-6:
            tx1 = (-half_extent - source_x) / dir_x
            tx2 = (half_extent - source_x) / dir_x
            t_min = ti.max(t_min, ti.min(tx1, tx2))
            t_max = ti.min(t_max, ti.max(tx1, tx2))
        else:
            if ti.abs(source_x) > half_extent:
                t_min, t_max = INF, -INF

        if ti.abs(dir_y) > 1e-6:
            ty1 = (-half_extent - source_y) / dir_y
            ty2 = (half_extent - source_y) / dir_y
            t_min = ti.max(t_min, ti.min(ty1, ty2))
            t_max = ti.min(t_max, ti.max(ty1, ty2))
        else:
            if ti.abs(source_y) > half_extent:
                t_min, t_max = INF, -INF

        pred = joseph_integrate_2d(
            image, pixel_size, center, source_x, source_y, dir_x, dir_y, t_min, t_max
        )
        err = (sinogram_measured[angle_idx, det_idx] - pred) * inv_ray_weight[
            angle_idx, det_idx
        ]
        if ti.abs(err) > 1e-12:
            joseph_splat_2d(
                image_correction,
                err,
                pixel_size,
                center,
                source_x,
                source_y,
                dir_x,
                dir_y,
                t_min,
                t_max,
            )




@ti.kernel
def fanbeam_backward_pixel_driven_kernel(
    sinogram: ti.types.ndarray(dtype=ti.f32, ndim=2),
    image: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    pixel_size: ti.f32,
    angle_increment: ti.f32,
):
    """Fan-beam backprojection (pixel-driven with geometric weighting)."""
    ti.loop_config(block_dim=256)
    for x, y in ti.ndrange(image.shape[0], image.shape[1]):
        center_offset = (image.shape[0] - 1) * 0.5
        SID = source_dist + detector_dist
        inv_det_spacing = 1.0 / det_spacing
        pixel_x = (x - center_offset) * pixel_size
        pixel_y = (y - center_offset) * pixel_size
        sum_val = 0.0

        n_angles = cos_angles.shape[0]
        n_det = sinogram.shape[1]
        for angle_idx in range(n_angles):
            cos_a = cos_angles[angle_idx]
            sin_a = sin_angles[angle_idx]
            Xr = pixel_x * cos_a + pixel_y * sin_a
            Yr = -pixel_x * sin_a + pixel_y * cos_a
            U = source_dist + Xr

            if U > 1e-4:
                scale = SID / U
                u_phys = Yr * scale
                det_pos = (u_phys - det_offset) * inv_det_spacing + det_center

                # ✅ 替换为 Cubic 插值
                if 0 <= det_pos < n_det:
                    # val = cubic_interp_1d(sinogram, angle_idx, det_pos, n_det)
                    val = lanczos2_interpolate_1d(sinogram, angle_idx, det_pos, n_det)
                    sum_val += val * (scale * scale)

        image[y, x] = sum_val * angle_increment


@ti.kernel
def fanbeam_backward_pixel_driven_kernel_grad(
    sinogram_grad: ti.types.ndarray(dtype=ti.f32, ndim=2),
    image_grad: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    pixel_size: ti.f32,
    angle_increment: ti.f32,
):
    """Fan-beam backprojection (pixel-driven) 的梯度核：sinogram_grad += B^T(image_grad)。"""
    ti.loop_config(block_dim=256)
    for x, y in ti.ndrange(image_grad.shape[0], image_grad.shape[1]):
        incoming_base = image_grad[y, x] * angle_increment
        if ti.abs(incoming_base) > 1e-12:
            center_offset = (image_grad.shape[0] - 1) * 0.5
            SID = source_dist + detector_dist
            inv_det_spacing = 1.0 / det_spacing
            pixel_x = (x - center_offset) * pixel_size
            pixel_y = (y - center_offset) * pixel_size

            n_angles = cos_angles.shape[0]
            n_det = sinogram_grad.shape[1]
            for angle_idx in range(n_angles):
                cos_a = cos_angles[angle_idx]
                sin_a = sin_angles[angle_idx]
                Xr = pixel_x * cos_a + pixel_y * sin_a
                Yr = -pixel_x * sin_a + pixel_y * cos_a
                U = source_dist + Xr
                if U > 1e-4:
                    scale = SID / U
                    u_phys = Yr * scale
                    det_pos = (u_phys - det_offset) * inv_det_spacing + det_center
                    if 0 <= det_pos < n_det:
                        incoming = incoming_base * (scale * scale)
                        lanczos2_splat_1d(sinogram_grad, angle_idx, det_pos, n_det, incoming)


# ==================== ConeBeam Taichi Kernels (ti.types.ndarray) ====================


