"""PyTorch autograd bridge for parallel-beam projectors."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.autograd import Function

from ..components.utils import TaichiMainThreadExecutor
from ..kernels.parallel import (
    parallel_backward_pixel_driven_kernel,
    parallel_backward_pixel_driven_kernel_grad,
    parallel_forward_joseph_kernel,
    parallel_forward_joseph_kernel_grad,
)

class ParallelForwardFunction(Function):
    """Parallel-beam forward projection (Joseph ray tracing, 手写梯度核)."""

    @staticmethod
    def forward(ctx, image, angles, geometry):
        """Compute sinogram = A(image)"""
        ctx.geometry = geometry
        ctx.original_shape = tuple(image.shape)

        # === 1. 数据预处理 ===
        img_t = image.detach()
        if img_t.ndim == 2:
            img_t = img_t.unsqueeze(0).unsqueeze(0)
        elif img_t.ndim == 3:
            img_t = img_t.unsqueeze(1)
        elif img_t.ndim != 4:
            raise ValueError(
                f"ParallelForwardFunction expects 2D/3D/4D input, got shape {tuple(img_t.shape)}"
            )

        if img_t.dtype != torch.float32:
            img_t = img_t.float()
        if not img_t.is_contiguous():
            img_t = img_t.contiguous()

        angles_t = angles.detach()
        if angles_t.device != img_t.device:
            angles_t = angles_t.to(img_t.device)
        cos_angles = torch.cos(angles_t).float().contiguous()
        sin_angles = torch.sin(angles_t).float().contiguous()

        B = int(img_t.shape[0])
        n_angles = int(cos_angles.shape[0])
        n_det = int(geometry.n_detectors)

        sino_list: List[torch.Tensor] = []
        for b in range(B):
            sino_au = torch.empty(
                (n_angles, n_det), device=img_t.device, dtype=torch.float32
            )
            # [Safe Fix] Forward 阶段强制 contiguous
            curr_img = img_t[b, 0].contiguous()

            TaichiMainThreadExecutor.execute(
                parallel_forward_joseph_kernel,
                curr_img,
                sino_au,
                cos_angles,
                sin_angles,
                float(geometry.detector_spacing),
                float(geometry.detector_center),
                float(geometry.detector_offset),
                float(geometry.pixel_size),
            )
            sino_list.append(sino_au)

        sino_bau = torch.stack(sino_list, dim=0)  # [B, A, U]
        ctx.save_for_backward(img_t, cos_angles, sin_angles)

        if len(ctx.original_shape) == 2:
            return sino_bau[0]
        if len(ctx.original_shape) == 3:
            return sino_bau
        return sino_bau.unsqueeze(1)

    @staticmethod
    def backward(ctx, grad_output):
        image_t, cos_angles, sin_angles = ctx.saved_tensors
        geometry = ctx.geometry

        grad_t = grad_output.detach()
        if grad_t.ndim == 2:
            grad_t = grad_t.unsqueeze(0).unsqueeze(0)
        elif grad_t.ndim == 3:
            grad_t = grad_t.unsqueeze(1)
        elif grad_t.ndim != 4:
            raise ValueError(
                f"ParallelForwardFunction backward expects 2D/3D/4D input, got shape {tuple(grad_t.shape)}"
            )

        if grad_t.dtype != torch.float32:
            grad_t = grad_t.float()
        if not grad_t.is_contiguous():
            grad_t = grad_t.contiguous()

        grad_img = torch.zeros_like(image_t)  # 最终返回的大梯度

        B = int(grad_t.shape[0])
        for b in range(B):
            TaichiMainThreadExecutor.execute(
                parallel_forward_joseph_kernel_grad,
                grad_img[b, 0],
                grad_t[b, 0],
                cos_angles,
                sin_angles,
                float(geometry.detector_spacing),
                float(geometry.detector_center),
                float(geometry.detector_offset),
                float(geometry.pixel_size),
            )

        if len(ctx.original_shape) == 2:
            grad_image_t = grad_img[0, 0]
        elif len(ctx.original_shape) == 3:
            grad_image_t = grad_img[:, 0]
        elif len(ctx.original_shape) == 4:
            grad_image_t = grad_img
        else:
            raise ValueError(f"Unexpected original shape: {ctx.original_shape}")

        return grad_image_t, None, None


class ParallelBackwardFunction(Function):
    """Parallel-beam backprojection (pixel-driven, 手写梯度核)."""

    @staticmethod
    def forward(ctx, sinogram, angles, geometry):
        """Compute image = B(sinogram)"""
        ctx.geometry = geometry
        ctx.original_shape = tuple(sinogram.shape)

        # === 1. 数据预处理 ===
        sino_t = sinogram.detach()
        if sino_t.ndim == 2:
            sino_t = sino_t.unsqueeze(0).unsqueeze(0)
        elif sino_t.ndim == 3:
            sino_t = sino_t.unsqueeze(1)
        elif sino_t.ndim != 4:
            raise ValueError(
                f"ParallelBackwardFunction expects 2D/3D/4D sinogram, got shape {tuple(sino_t.shape)}"
            )

        if sino_t.dtype != torch.float32:
            sino_t = sino_t.float()
        if not sino_t.is_contiguous():
            sino_t = sino_t.contiguous()

        angles_t = angles.detach()
        if angles_t.device != sino_t.device:
            angles_t = angles_t.to(sino_t.device)
        cos_angles = torch.cos(angles_t).float().contiguous()
        sin_angles = torch.sin(angles_t).float().contiguous()

        angles_np = geometry.angles
        if len(angles_np) >= 2:
            ctx.angle_increment = float(
                abs(angles_np[-1] - angles_np[0]) / (len(angles_np) - 1)
            )
        else:
            ctx.angle_increment = 0.0

        B = int(sino_t.shape[0])
        img_size = int(geometry.img_size_2d[0])
        angle_increment = float(getattr(ctx, "angle_increment", 0.0))

        img_list: List[torch.Tensor] = []
        for b in range(B):
            img_yx = torch.empty(
                (img_size, img_size), device=sino_t.device, dtype=torch.float32
            )
            # [Safe Fix] Forward 强制 contiguous
            curr_sino = sino_t[b, 0].contiguous()

            TaichiMainThreadExecutor.execute(
                parallel_backward_pixel_driven_kernel,
                curr_sino,
                img_yx,
                cos_angles,
                sin_angles,
                float(geometry.detector_spacing),
                float(geometry.detector_center),
                float(geometry.detector_offset),
                float(geometry.pixel_size),
                float(angle_increment),
            )
            img_list.append(img_yx)

        img_bhw = torch.stack(img_list, dim=0)  # [B, H, W]
        ctx.save_for_backward(sino_t, cos_angles, sin_angles)

        if len(ctx.original_shape) == 2:
            return img_bhw[0]
        if len(ctx.original_shape) == 3:
            return img_bhw
        return img_bhw.unsqueeze(1)

    @staticmethod
    def backward(ctx, grad_output):
        sino_t, cos_angles, sin_angles = ctx.saved_tensors
        geometry = ctx.geometry
        angle_increment = float(getattr(ctx, "angle_increment", 0.0))

        grad_t = grad_output.detach()
        if grad_t.ndim == 2:
            grad_t = grad_t.unsqueeze(0).unsqueeze(0)
        elif grad_t.ndim == 3:
            grad_t = grad_t.unsqueeze(1)
        elif grad_t.ndim != 4:
            raise ValueError(
                f"ParallelBackwardFunction backward expects 2D/3D/4D image, got shape {tuple(grad_t.shape)}"
            )

        if grad_t.dtype != torch.float32:
            grad_t = grad_t.float()
        if not grad_t.is_contiguous():
            grad_t = grad_t.contiguous()

        grad_sino = torch.zeros_like(sino_t)  # 最终梯度

        B = int(grad_t.shape[0])
        for b in range(B):
            TaichiMainThreadExecutor.execute(
                parallel_backward_pixel_driven_kernel_grad,
                grad_sino[b, 0],
                grad_t[b, 0],
                cos_angles,
                sin_angles,
                float(geometry.detector_spacing),
                float(geometry.detector_center),
                float(geometry.detector_offset),
                float(geometry.pixel_size),
                float(angle_increment),
            )

        if len(ctx.original_shape) == 2:
            grad_sino_t = grad_sino[0, 0]
        elif len(ctx.original_shape) == 3:
            grad_sino_t = grad_sino[:, 0]
        else:
            grad_sino_t = grad_sino

        return grad_sino_t, None, None


