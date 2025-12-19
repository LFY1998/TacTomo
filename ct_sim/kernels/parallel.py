"""Parallel-beam Taichi kernels (Joseph tracing, pixel-driven backprojection, etc.)."""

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
def parallel_forward_joseph_kernel(
    image: ti.types.ndarray(dtype=ti.f32, ndim=2),
    sinogram: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    pixel_size: ti.f32,
):
    """平行束前向投影（Joseph），torch CUDA 张量直连 Taichi ndarray。"""
    # ti.loop_config(block_dim=256)
    for angle_idx, det_idx in ti.ndrange(sinogram.shape[0], sinogram.shape[1]):
        img_size = image.shape[0]
        half_extent = (img_size - 1) * pixel_size * 0.5
        center = (img_size - 1) * 0.5
        cos_a = cos_angles[angle_idx]
        sin_a = sin_angles[angle_idx]

        dir_x, dir_y = sin_a, -cos_a
        t = (det_idx - det_center) * det_spacing + det_offset
        start_x, start_y = t * cos_a, t * sin_a

        t_min = -INF
        t_max = INF

        if ti.abs(dir_x) > 1e-6:
            tx1 = (-half_extent - start_x) / dir_x
            tx2 = (half_extent - start_x) / dir_x
            t_min = ti.max(t_min, ti.min(tx1, tx2))
            t_max = ti.min(t_max, ti.max(tx1, tx2))
        else:
            if ti.abs(start_x) > half_extent:
                t_min, t_max = INF, -INF

        if ti.abs(dir_y) > 1e-6:
            ty1 = (-half_extent - start_y) / dir_y
            ty2 = (half_extent - start_y) / dir_y
            t_min = ti.max(t_min, ti.min(ty1, ty2))
            t_max = ti.min(t_max, ti.max(ty1, ty2))
        else:
            if ti.abs(start_y) > half_extent:
                t_min, t_max = INF, -INF

        sum_val = joseph_integrate_2d(
            image, pixel_size, center, start_x, start_y, dir_x, dir_y, t_min, t_max
        )

        sinogram[angle_idx, det_idx] = sum_val


@ti.kernel
def parallel_forward_joseph_kernel_grad(
    image_grad: ti.types.ndarray(dtype=ti.f32, ndim=2),
    sinogram_grad: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    pixel_size: ti.f32,
):
    """Parallel-beam forward (Joseph) 的梯度核：image_grad += A^T(sinogram_grad)。"""
    for angle_idx, det_idx in ti.ndrange(sinogram_grad.shape[0], sinogram_grad.shape[1]):
        incoming = sinogram_grad[angle_idx, det_idx]
        if ti.abs(incoming) > 1e-12:
            img_size = image_grad.shape[0]
            half_extent = (img_size - 1) * pixel_size * 0.5
            center = (img_size - 1) * 0.5
            cos_a = cos_angles[angle_idx]
            sin_a = sin_angles[angle_idx]

            dir_x, dir_y = sin_a, -cos_a
            t = (det_idx - det_center) * det_spacing + det_offset
            start_x, start_y = t * cos_a, t * sin_a

            t_min = -INF
            t_max = INF

            if ti.abs(dir_x) > 1e-6:
                tx1 = (-half_extent - start_x) / dir_x
                tx2 = (half_extent - start_x) / dir_x
                t_min = ti.max(t_min, ti.min(tx1, tx2))
                t_max = ti.min(t_max, ti.max(tx1, tx2))
            else:
                if ti.abs(start_x) > half_extent:
                    t_min, t_max = INF, -INF

            if ti.abs(dir_y) > 1e-6:
                ty1 = (-half_extent - start_y) / dir_y
                ty2 = (half_extent - start_y) / dir_y
                t_min = ti.max(t_min, ti.min(ty1, ty2))
                t_max = ti.min(t_max, ti.max(ty1, ty2))
            else:
                if ti.abs(start_y) > half_extent:
                    t_min, t_max = INF, -INF

            joseph_splat_2d(
                image_grad,
                incoming,
                pixel_size,
                center,
                start_x,
                start_y,
                dir_x,
                dir_y,
                t_min,
                t_max,
            )


@ti.kernel
def parallel_ossart_subset_correction_kernel(
    image: ti.types.ndarray(dtype=ti.f32, ndim=2),
    sinogram_measured: ti.types.ndarray(dtype=ti.f32, ndim=2),
    inv_ray_weight: ti.types.ndarray(dtype=ti.f32, ndim=2),
    image_correction: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    pixel_size: ti.f32,
):
    """OS-SART 子集修正项（含行归一化 R）：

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

        dir_x, dir_y = sin_a, -cos_a
        t = (det_idx - det_center) * det_spacing + det_offset
        start_x, start_y = t * cos_a, t * sin_a

        t_min = -INF
        t_max = INF

        if ti.abs(dir_x) > 1e-6:
            tx1 = (-half_extent - start_x) / dir_x
            tx2 = (half_extent - start_x) / dir_x
            t_min = ti.max(t_min, ti.min(tx1, tx2))
            t_max = ti.min(t_max, ti.max(tx1, tx2))
        else:
            if ti.abs(start_x) > half_extent:
                t_min, t_max = INF, -INF

        if ti.abs(dir_y) > 1e-6:
            ty1 = (-half_extent - start_y) / dir_y
            ty2 = (half_extent - start_y) / dir_y
            t_min = ti.max(t_min, ti.min(ty1, ty2))
            t_max = ti.min(t_max, ti.max(ty1, ty2))
        else:
            if ti.abs(start_y) > half_extent:
                t_min, t_max = INF, -INF

        pred = joseph_integrate_2d(
            image, pixel_size, center, start_x, start_y, dir_x, dir_y, t_min, t_max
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
                start_x,
                start_y,
                dir_x,
                dir_y,
                t_min,
                t_max,
            )


@ti.kernel
def parallel_backward_pixel_driven_kernel(
    sinogram: ti.types.ndarray(dtype=ti.f32, ndim=2),
    image: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    pixel_size: ti.f32,
    angle_increment: ti.f32,
):
    """Parallel-beam backprojection (pixel-driven, cubic interpolation)."""
    ti.loop_config(block_dim=256)
    for x, y in ti.ndrange(image.shape[0], image.shape[1]):
        center_offset = (image.shape[0] - 1) * 0.5
        inv_det_spacing = 1.0 / det_spacing
        pixel_x = (x - center_offset) * pixel_size
        pixel_y = (y - center_offset) * pixel_size
        sum_val = 0.0

        n_angles = cos_angles.shape[0]
        n_det = sinogram.shape[1]
        for angle_idx in range(n_angles):
            cos_a = cos_angles[angle_idx]
            sin_a = sin_angles[angle_idx]
            t = pixel_x * cos_a + pixel_y * sin_a
            det_pos = (t - det_offset) * inv_det_spacing + det_center

            # ✅ 替换为 Cubic 插值
            if 0 <= det_pos < n_det:
                sum_val += lanczos2_interpolate_1d(sinogram, angle_idx, det_pos, n_det)

        image[y, x] = sum_val * angle_increment


@ti.kernel
def parallel_backward_pixel_driven_kernel_grad(
    sinogram_grad: ti.types.ndarray(dtype=ti.f32, ndim=2),
    image_grad: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    pixel_size: ti.f32,
    angle_increment: ti.f32,
):
    """Parallel-beam backprojection (pixel-driven) 的梯度核：sinogram_grad += B^T(image_grad)。"""
    ti.loop_config(block_dim=256)
    for x, y in ti.ndrange(image_grad.shape[0], image_grad.shape[1]):
        incoming = image_grad[y, x] * angle_increment
        if ti.abs(incoming) > 1e-12:
            center_offset = (image_grad.shape[0] - 1) * 0.5
            inv_det_spacing = 1.0 / det_spacing
            pixel_x = (x - center_offset) * pixel_size
            pixel_y = (y - center_offset) * pixel_size

            n_angles = cos_angles.shape[0]
            n_det = sinogram_grad.shape[1]
            for angle_idx in range(n_angles):
                cos_a = cos_angles[angle_idx]
                sin_a = sin_angles[angle_idx]
                t = pixel_x * cos_a + pixel_y * sin_a
                det_pos = (t - det_offset) * inv_det_spacing + det_center
                if 0 <= det_pos < n_det:
                    lanczos2_splat_1d(sinogram_grad, angle_idx, det_pos, n_det, incoming)


