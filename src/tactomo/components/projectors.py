"""Projector components (forward/backprojection operators)."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import numpy as np
import taichi as ti
import torch
import torch.nn as nn

from ..geometry import CTGeometry, ConeBeamGeometry, FanBeamGeometry
from ..kernels.cone import (
    conebeam_backward_kernel,
    conebeam_backward_set_kernel,
    conebeam_backward_set_zslab_kernel,
    conebeam_backward_zslab_kernel,
    conebeam_forward_joseph_kernel,
)
from ..kernels.fan import fanbeam_backward_pixel_driven_kernel, fanbeam_forward_joseph_kernel
from ..kernels.parallel import (
    parallel_backward_pixel_driven_kernel,
    parallel_forward_joseph_kernel,
)
from ..ops.fan_ops import FanBeamBackwardFunction, FanBeamForwardFunction
from ..ops.parallel_ops import ParallelBackwardFunction, ParallelForwardFunction
from ..types import Backend, TensorType

class ProjectionOperator(ABC, nn.Module):
    """投影算子基类"""

    def __init__(
        self,
        geometry: CTGeometry,
        backend: Backend = "torch",
        grad_enabled: bool = False,
        device: Optional[torch.device] = None,
        inplace: bool = True,
    ):  # ✅ 新增参数
        super().__init__()
        self.geometry = geometry
        self.backend = backend
        self.grad_enabled = grad_enabled
        self.inplace = inplace

        # ✅ 设置 device（优先使用传入的，否则使用 CUDA/CPU）
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        # angles：torch backend 下放到 self.device（便于 Taichi ndarray 直连 / 避免频繁 H2D）
        angles_np = geometry.angles
        angles_t = torch.from_numpy(angles_np).float()
        angles_t = angles_t.to(self.device)
        self.register_buffer("angles", angles_t)

        # 预存 sin/cos：避免 kernel 内部重复三角函数（Parallel/Fan 的 backprojection 同样受益）
        self.register_buffer("angles_cos", torch.cos(self.angles))
        self.register_buffer("angles_sin", torch.sin(self.angles))

        # 预计算角度采样间隔（避免在高频 forward/backward 中反复构造 geometry.angles）
        # - 统一用 (angles[-1]-angles[0])/(n-1) 计算：即使 full-circle 用 endpoint=False，也能得到正确 Δθ=2π/n
        if len(angles_np) >= 2:
            self._angle_increment = float(
                abs(angles_np[-1] - angles_np[0]) / (len(angles_np) - 1)
            )
        else:
            self._angle_increment = 0.0
        self._angle_increment_divergent: Optional[float] = None
        if isinstance(geometry, (FanBeamGeometry, ConeBeamGeometry)):
            SID = float(geometry.source_distance + geometry.detector_distance)
            magnification = SID / float(geometry.source_distance)
            self._angle_increment_divergent = self._angle_increment / magnification

        # 注意：step ray-marching 路径已移除，仅保留 Joseph 路径。

    @abstractmethod
    def forward(self, image: TensorType) -> TensorType:
        """前向投影"""
        pass

    @abstractmethod
    def backward_project(self, sinogram: TensorType) -> TensorType:
        """后向投影"""
        pass

    def _to_torch(self, data: TensorType) -> torch.Tensor:
        """将输入安全地转换为 torch.Tensor（不改变 numpy/torch backend 的外部语义）"""
        if isinstance(data, torch.Tensor):
            return data if self.inplace else data.clone()
        if isinstance(data, np.ndarray):
            return torch.from_numpy(data if self.inplace else data.copy())
        raise TypeError(f"Unsupported input type: {type(data)}")

    def _prepare_image_input(self, data: TensorType) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        严格准备图像/体数据。

        支持形状（与你的约定一致）：
        - Parallel/Fan: [H,W], [B,H,W], [B,1,H,W]
        - Cone: [H,W,L], [B,H,W,L], [B,1,H,W,L]

        Returns:
            tensor: 规范化为 [B,1,...] 的 torch.Tensor
            meta: 原始维度/设备信息，用于恢复输出
        """
        t = self._to_torch(data)
        original_ndim = t.ndim
        input_device = t.device if isinstance(data, torch.Tensor) else self.device

        # 内部统一用 torch 张量计算（numpy backend 仅影响 I/O 类型）
        # - torch 输入：仍记录原始 device，用于输出恢复；内部计算使用 self.device
        # - numpy 输入：转 torch 并放到 self.device
        if t.device != self.device:
            t = t.to(self.device)

        if isinstance(self.geometry, ConeBeamGeometry):
            # 3D volume
            if t.ndim == 3:  # [H,W,L]
                t = t.unsqueeze(0).unsqueeze(0)
            elif t.ndim == 4:  # [B,H,W,L]
                t = t.unsqueeze(1)
            elif t.ndim == 5:  # [B,1,H,W,L]
                if t.shape[1] != 1:
                    raise ValueError("Cone-beam volume only supports single channel [B,1,H,W,L].")
            else:
                raise ValueError(
                    f"Cone-beam volume expects 3D/4D/5D input, got shape {tuple(t.shape)}"
                )

            exp_h, exp_w, exp_l = self.geometry.volume_size
            if tuple(t.shape[-3:]) != (exp_h, exp_w, exp_l):
                raise ValueError(
                    f"Volume spatial size mismatch: got {tuple(t.shape[-3:])}, expected {(exp_h, exp_w, exp_l)}"
                )
        else:
            # 2D image
            if t.ndim == 2:  # [H,W]
                t = t.unsqueeze(0).unsqueeze(0)
            elif t.ndim == 3:  # [B,H,W]
                t = t.unsqueeze(1)
            elif t.ndim == 4:  # [B,1,H,W]
                if t.shape[1] != 1:
                    raise ValueError("2D CT only supports single channel [B,1,H,W].")
            else:
                raise ValueError(
                    f"2D CT image expects 2D/3D/4D input, got shape {tuple(t.shape)}"
                )

            exp_h, exp_w = self.geometry.img_size_2d
            if tuple(t.shape[-2:]) != (exp_h, exp_w):
                raise ValueError(
                    f"Image spatial size mismatch: got {tuple(t.shape[-2:])}, expected {(exp_h, exp_w)}"
                )

        return t.contiguous().float(), {
            "original_ndim": original_ndim,
            "device": input_device,
        }

    def _prepare_sinogram_input(self, data: TensorType) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        严格准备投影/正弦图数据。

        支持形状：
        - Parallel/Fan sino: [A,U], [B,A,U], [B,1,A,U]
        - Cone proj: [A,U,V], [B,A,U,V], [B,1,A,U,V]
        """
        t = self._to_torch(data)
        original_ndim = t.ndim
        input_device = t.device if isinstance(data, torch.Tensor) else self.device

        # 内部统一用 torch 张量计算（numpy backend 仅影响 I/O 类型）
        if t.device != self.device:
            t = t.to(self.device)

        if isinstance(self.geometry, ConeBeamGeometry):
            if t.ndim == 3:  # [A,U,V]
                t = t.unsqueeze(0).unsqueeze(0)
            elif t.ndim == 4:  # [B,A,U,V]
                t = t.unsqueeze(1)
            elif t.ndim == 5:  # [B,1,A,U,V]
                if t.shape[1] != 1:
                    raise ValueError("Cone-beam projection only supports single channel [B,1,A,U,V].")
            else:
                raise ValueError(
                    f"Cone-beam projection expects 3D/4D/5D input, got shape {tuple(t.shape)}"
                )

            exp_a = self.geometry.n_angles
            exp_u, exp_v = self.geometry.detector_size
            if tuple(t.shape[-3:]) != (exp_a, exp_u, exp_v):
                raise ValueError(
                    f"Projection size mismatch: got {tuple(t.shape[-3:])}, expected {(exp_a, exp_u, exp_v)}"
                )
        else:
            if t.ndim == 2:  # [A,U]
                t = t.unsqueeze(0).unsqueeze(0)
            elif t.ndim == 3:  # [B,A,U]
                t = t.unsqueeze(1)
            elif t.ndim == 4:  # [B,1,A,U]
                if t.shape[1] != 1:
                    raise ValueError("Sinogram only supports single channel [B,1,A,U].")
            else:
                raise ValueError(
                    f"Sinogram expects 2D/3D/4D input, got shape {tuple(t.shape)}"
                )

            exp_a = self.geometry.n_angles
            exp_u = self.geometry.n_detectors
            if tuple(t.shape[-2:]) != (exp_a, exp_u):
                raise ValueError(
                    f"Sinogram size mismatch: got {tuple(t.shape[-2:])}, expected {(exp_a, exp_u)}"
                )

        return t.contiguous().float(), {
            "original_ndim": original_ndim,
            "device": input_device,
        }

    def _restore_output(self, data: torch.Tensor, meta: Dict[str, Any]) -> TensorType:
        """根据 meta 恢复到用户期望的维度与 backend 类型。"""
        orig_ndim = meta["original_ndim"]
        # internal data is [B,1,...]
        if orig_ndim == data.ndim - 2:
            out = data[0, 0]
        elif orig_ndim == data.ndim - 1:
            out = data[:, 0]
        elif orig_ndim == data.ndim:
            out = data
        else:
            raise RuntimeError(
                f"Cannot restore output: original_ndim={orig_ndim}, internal_ndim={data.ndim}"
            )

        if self.backend == "numpy":
            return out.detach().cpu().numpy()
        # torch backend: 保持原设备
        target_device = meta.get("force_output_device", meta["device"])
        return out.to(target_device)

    def _forward_no_grad(self, image: torch.Tensor) -> torch.Tensor:
        """无梯度前向投影（torch-only 内核）"""
        raise NotImplementedError

    def _backward_no_grad(self, sino: torch.Tensor) -> torch.Tensor:
        """无梯度后向投影（torch-only 内核）"""
        raise NotImplementedError


class ParallelBeamProjector(ProjectionOperator):
    '''Parallel-beam projector (Joseph ray tracing only).'''

    def __init__(
        self,
        geometry: CTGeometry,
        backend: Backend = 'torch',
        grad_enabled: bool = False,
        device: Optional[torch.device] = None,
        inplace: bool = True,
        **kwargs,
    ):
        if 'ray_mode' in kwargs or 'step_size' in kwargs:
            raise TypeError(
                "ParallelBeamProjector only supports Joseph tracing now; "
                "please remove `ray_mode`/`step_size` arguments."
            )
        if kwargs:
            raise TypeError(f"Unexpected kwargs for ParallelBeamProjector: {list(kwargs.keys())}")

        super().__init__(
            geometry=geometry,
            backend=backend,
            grad_enabled=grad_enabled,
            device=device,
            inplace=inplace,
        )

    def forward(self, image: TensorType) -> TensorType:
        '''Forward projection with strict shape checks and batch support.'''
        image_t, meta = self._prepare_image_input(image)  # [B,1,H,W]
        B = image_t.shape[0]

        if self.grad_enabled and image_t.requires_grad:
            sinogram_t = ParallelForwardFunction.apply(
                image_t, self.angles, self.geometry
            )  # [B,1,A,U]
        else:
            sino_list = [self._forward_no_grad(image_t[b, 0]) for b in range(B)]
            sinogram_t = torch.stack(sino_list, dim=0).unsqueeze(1)  # [B,1,A,U]

        return self._restore_output(sinogram_t, meta)

    def backward_project(self, sinogram: TensorType) -> TensorType:
        '''Backprojection with strict shape checks and batch support.'''
        sino_t, meta = self._prepare_sinogram_input(sinogram)  # [B,1,A,U]
        B = sino_t.shape[0]

        if self.grad_enabled and sino_t.requires_grad:
            image_t = ParallelBackwardFunction.apply(
                sino_t, self.angles, self.geometry
            )  # [B,1,H,W]
        else:
            img_list = [self._backward_no_grad(sino_t[b, 0]) for b in range(B)]
            image_t = torch.stack(img_list, dim=0).unsqueeze(1)  # [B,1,H,W]

        return self._restore_output(image_t, meta)

    def _forward_no_grad(self, image: torch.Tensor) -> torch.Tensor:
        '''Forward projection without autograd (Taichi ndarray direct).'''
        if not isinstance(image, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(image)}")

        img = image
        if img.device != self.device:
            img = img.to(self.device)
        if img.dtype != torch.float32:
            img = img.float()
        if not img.is_contiguous():
            img = img.contiguous()

        n_angles = int(self.geometry.n_angles)
        n_det = int(self.geometry.n_detectors)
        sino_au = torch.empty((n_angles, n_det), device=img.device, dtype=torch.float32)

        cos_angles = self.angles_cos
        sin_angles = self.angles_sin
        if cos_angles.device != img.device:
            cos_angles = cos_angles.to(img.device)
        if sin_angles.device != img.device:
            sin_angles = sin_angles.to(img.device)

        parallel_forward_joseph_kernel(
            img,
            sino_au,
            cos_angles,
            sin_angles,
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.pixel_size),
        )
        ti.sync()
        return sino_au

    def _backward_no_grad(self, sino: torch.Tensor) -> torch.Tensor:
        '''Backprojection without autograd (Taichi ndarray direct).'''
        if not isinstance(sino, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(sino)}")

        s = sino
        if s.device != self.device:
            s = s.to(self.device)
        if s.dtype != torch.float32:
            s = s.float()
        if not s.is_contiguous():
            s = s.contiguous()

        img_size = int(self.geometry.img_size_2d[0])
        img_yx = torch.empty((img_size, img_size), device=s.device, dtype=torch.float32)

        cos_angles = self.angles_cos
        sin_angles = self.angles_sin
        if cos_angles.device != s.device:
            cos_angles = cos_angles.to(s.device)
        if sin_angles.device != s.device:
            sin_angles = sin_angles.to(s.device)

        parallel_backward_pixel_driven_kernel(
            s,
            img_yx,
            cos_angles,
            sin_angles,
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.pixel_size),
            float(self._angle_increment),
        )
        ti.sync()
        return img_yx


class FanBeamProjector(ProjectionOperator):
    '''Fan-beam projector (Joseph ray tracing only).'''

    def __init__(
        self,
        geometry: CTGeometry,
        backend: Backend = 'torch',
        grad_enabled: bool = False,
        device: Optional[torch.device] = None,
        inplace: bool = True,
        **kwargs,
    ):
        if 'ray_mode' in kwargs or 'step_size' in kwargs:
            raise TypeError(
                "FanBeamProjector only supports Joseph tracing now; "
                "please remove `ray_mode`/`step_size` arguments."
            )
        if kwargs:
            raise TypeError(f"Unexpected kwargs for FanBeamProjector: {list(kwargs.keys())}")

        super().__init__(
            geometry=geometry,
            backend=backend,
            grad_enabled=grad_enabled,
            device=device,
            inplace=inplace,
        )

    def forward(self, image: TensorType) -> TensorType:
        '''Forward projection with strict shape checks and batch support.'''
        image_t, meta = self._prepare_image_input(image)  # [B,1,H,W]
        B = image_t.shape[0]

        if self.grad_enabled and image_t.requires_grad:
            sinogram_t = FanBeamForwardFunction.apply(
                image_t, self.angles, self.geometry
            )  # [B,1,A,U]
        else:
            sino_list = [self._forward_no_grad(image_t[b, 0]) for b in range(B)]
            sinogram_t = torch.stack(sino_list, dim=0).unsqueeze(1)  # [B,1,A,U]

        return self._restore_output(sinogram_t, meta)

    def backward_project(self, sinogram: TensorType) -> TensorType:
        '''Backprojection with strict shape checks and batch support.'''
        sino_t, meta = self._prepare_sinogram_input(sinogram)  # [B,1,A,U]
        B = sino_t.shape[0]

        if self.grad_enabled and sino_t.requires_grad:
            image_t = FanBeamBackwardFunction.apply(
                sino_t, self.angles, self.geometry
            )  # [B,1,H,W]
        else:
            img_list = [self._backward_no_grad(sino_t[b, 0]) for b in range(B)]
            image_t = torch.stack(img_list, dim=0).unsqueeze(1)  # [B,1,H,W]

        return self._restore_output(image_t, meta)

    def _forward_no_grad(self, image: torch.Tensor) -> torch.Tensor:
        '''Forward projection without autograd (Taichi ndarray direct).'''
        if not isinstance(image, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(image)}")

        img = image
        if img.device != self.device:
            img = img.to(self.device)
        if img.dtype != torch.float32:
            img = img.float()
        if not img.is_contiguous():
            img = img.contiguous()

        n_angles = int(self.geometry.n_angles)
        n_det = int(self.geometry.n_detectors)
        sino_au = torch.empty((n_angles, n_det), device=img.device, dtype=torch.float32)

        cos_angles = self.angles_cos
        sin_angles = self.angles_sin
        if cos_angles.device != img.device:
            cos_angles = cos_angles.to(img.device)
        if sin_angles.device != img.device:
            sin_angles = sin_angles.to(img.device)

        fanbeam_forward_joseph_kernel(
            img,
            sino_au,
            cos_angles,
            sin_angles,
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.source_distance),
            float(self.geometry.detector_distance),
            float(self.geometry.pixel_size),
        )
        ti.sync()
        return sino_au

    def _backward_no_grad(self, sino: torch.Tensor) -> torch.Tensor:
        '''Backprojection without autograd (Taichi ndarray direct).'''
        if not isinstance(sino, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(sino)}")

        s = sino
        if s.device != self.device:
            s = s.to(self.device)
        if s.dtype != torch.float32:
            s = s.float()
        if not s.is_contiguous():
            s = s.contiguous()

        img_size = int(self.geometry.img_size_2d[0])
        img_yx = torch.empty((img_size, img_size), device=s.device, dtype=torch.float32)

        cos_angles = self.angles_cos
        sin_angles = self.angles_sin
        if cos_angles.device != s.device:
            cos_angles = cos_angles.to(s.device)
        if sin_angles.device != s.device:
            sin_angles = sin_angles.to(s.device)

        angle_increment = float(
            self._angle_increment_divergent
            if self._angle_increment_divergent is not None
            else self._angle_increment
        )

        fanbeam_backward_pixel_driven_kernel(
            s,
            img_yx,
            cos_angles,
            sin_angles,
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.source_distance),
            float(self.geometry.detector_distance),
            float(self.geometry.pixel_size),
            float(angle_increment),
        )
        ti.sync()
        return img_yx


class ConeBeamProjector(ProjectionOperator):
    """锥束投影算子（自动使用物理单位）"""

    def forward(self, volume: TensorType) -> TensorType:
        """前向投影（严格维度约定 + 支持 batch）"""
        volume_t, meta = self._prepare_image_input(volume)  # [B,1,H,W,L]
        B = volume_t.shape[0]

        if self.grad_enabled and volume_t.requires_grad:
            raise NotImplementedError(
                "Cone-beam differentiable forward is not supported (step ray-marching removed). "
                "Please run cone-beam projection in no-grad mode."
            )

        proj_list = [self._forward_no_grad(volume_t[b, 0]) for b in range(B)]
        projection_t = torch.stack(proj_list, dim=0).unsqueeze(1)  # [B,1,A,U,V]

        return self._restore_output(projection_t, meta)

    def backward_project(self, projection: TensorType) -> TensorType:
        """后向投影（严格维度约定 + 支持 batch）。

        性能关键点（ConeBeam/FDK 常用路径）：
        - torch CUDA 张量 -> Taichi kernel 直连（ti.ndarray），避免 CPU<->GPU 往返与重复显存占用
        - 使用闭式几何映射 + 预存 sin/cos，减少每角度开销
        """
        projection_t, meta = self._prepare_sinogram_input(projection)  # [B,1,A,U,V]
        B = projection_t.shape[0]

        if self.grad_enabled and projection_t.requires_grad:
            raise NotImplementedError(
                "Cone-beam differentiable backprojection is not supported (step ray-marching removed). "
                "Please run FDK/backprojection in no-grad mode."
            )

        vol_list = [self._backward_no_grad(projection_t[b, 0]) for b in range(B)]
        volume_t = torch.stack(vol_list, dim=0).unsqueeze(1)  # [B,1,nx,ny,nz]

        if self.device.type == "cuda" and isinstance(volume_t, torch.Tensor):
            if volume_t.device.type == "cpu" and meta.get("device", None) is not None:
                meta["force_output_device"] = torch.device("cpu")
        return self._restore_output(volume_t, meta)

    def _compute_backprojection_normalization_factor(self) -> float:
        """计算 ConeBeam FDK 后向投影的全局归一化系数（与 kernel 内实现一致）。"""
        if self._angle_increment_divergent is not None:
            return float(self._angle_increment_divergent)
        angles = self.geometry.angles
        n_angles = int(len(angles))
        if n_angles < 2:
            return 0.0
        angle_range = float(abs(angles[-1] - angles[0]))
        SID = float(self.geometry.source_distance + self.geometry.detector_distance)
        magnification = SID / float(self.geometry.source_distance)
        return angle_range / (magnification * (n_angles - 1))

    # 注：旧版 ConeBeam 的 ti.field 分块后向投影已移除（torch+CUDA 张量直连 ti.ndarray 为主路径）

    def _forward_no_grad(self, volume: torch.Tensor) -> torch.Tensor:
        """无梯度前向投影（Taichi ndarray 直连，torch-only）。"""
        if not isinstance(volume, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(volume)}")

        vol = volume
        if vol.device != self.device:
            vol = vol.to(self.device)
        if vol.dtype != torch.float32:
            vol = vol.float()
        if not vol.is_contiguous():
            vol = vol.contiguous()

        n_angles = int(self.geometry.n_angles)
        nu, nv = self.geometry.detector_size
        proj_auv = torch.empty((n_angles, nu, nv), device=vol.device, dtype=torch.float32)

        cos_angles = self.angles_cos
        sin_angles = self.angles_sin
        if cos_angles.device != vol.device:
            cos_angles = cos_angles.to(vol.device)
        if sin_angles.device != vol.device:
            sin_angles = sin_angles.to(vol.device)

        conebeam_forward_joseph_kernel(
            vol,
            proj_auv,
            cos_angles,
            sin_angles,
            float(self.geometry.detector_spacing[0]),
            float(self.geometry.detector_spacing[1]),
            float(self.geometry.detector_center[0]),
            float(self.geometry.detector_center[1]),
            float(self.geometry.detector_offset[0]),
            float(self.geometry.detector_offset[1]),
            float(self.geometry.source_distance),
            float(self.geometry.detector_distance),
            float(self.geometry.voxel_size[0]),
            float(self.geometry.voxel_size[1]),
            float(self.geometry.voxel_size[2]),
        )

        ti.sync()
        return proj_auv

    def _backward_no_grad(self, proj_auv: torch.Tensor) -> torch.Tensor:
        """无梯度后向投影（FDK backprojection，Taichi ndarray 直连，torch-only）。"""
        if not isinstance(proj_auv, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(proj_auv)}")

        device_obj = self.device if isinstance(self.device, torch.device) else torch.device(self.device)

        proj = proj_auv
        if proj.device != device_obj:
            try:
                proj = proj.to(device_obj)
            except RuntimeError as e:
                if device_obj.type == "cuda" and "out of memory" in str(e).lower():
                    warnings.warn(
                        "Cone-beam backprojection: projection too large for GPU; "
                        "falling back to angle-chunked CPU->GPU streaming.",
                        UserWarning,
                    )
                else:
                    raise
        if proj.dtype != torch.float32:
            proj = proj.float()
        if not proj.is_contiguous():
            proj = proj.contiguous()

        nx, ny, nz = self.geometry.volume_size

        cos_angles = self.angles_cos
        sin_angles = self.angles_sin
        if cos_angles.device != device_obj:
            cos_angles = cos_angles.to(device_obj)
        if sin_angles.device != device_obj:
            sin_angles = sin_angles.to(device_obj)

        norm = float(self._compute_backprojection_normalization_factor())
        recon_mode: Optional[str] = None
        warned_full = False
        warned_angle = False
        warned_z = False
        warned_z_angle = False

        try:
            volume_xyz = torch.empty(
                (nx, ny, nz), device=device_obj, dtype=torch.float32
            )
        except RuntimeError as e:
            if device_obj.type == "cuda" and "out of memory" in str(e).lower():
                warnings.warn(
                    "Cone-beam backprojection: output volume too large for GPU; "
                    "falling back to z-slab reconstruction with CPU output.",
                    UserWarning,
                )
                torch.cuda.empty_cache()

                # Allocate CPU output and compute Z-slabs on GPU (maximize chunk sizes by available VRAM).
                volume_cpu = torch.empty((nx, ny, nz), device="cpu", dtype=torch.float32)

                A = int(proj.shape[0])
                U = int(proj.shape[1])
                V = int(proj.shape[2])

                def _available_cuda_bytes() -> int:
                    dev_for_mem = device_obj if device_obj.index is not None else None
                    try:
                        free_mem, _ = torch.cuda.mem_get_info(dev_for_mem)
                    except TypeError:
                        free_mem, _ = torch.cuda.mem_get_info()
                    try:
                        reserved = torch.cuda.memory_reserved(dev_for_mem)
                        allocated = torch.cuda.memory_allocated(dev_for_mem)
                    except TypeError:
                        reserved = torch.cuda.memory_reserved()
                        allocated = torch.cuda.memory_allocated()
                    return int(free_mem + max(0, reserved - allocated))

                bytes_per_z = max(1, int(nx) * int(ny) * 4)  # float32
                bytes_per_angle = max(1, U * V * 4)  # float32

                available = _available_cuda_bytes()
                target_bytes = int(available * 0.8)

                if proj.device == device_obj:
                    chunk_a = A
                    chunk_z = int(max(1, min(int(nz), target_bytes // bytes_per_z)))
                else:
                    z_min = min(int(nz), 16)
                    max_a_for_zmin = (target_bytes - z_min * bytes_per_z) // bytes_per_angle
                    chunk_a = int(max(1, min(A, max_a_for_zmin)))
                    remaining = target_bytes - chunk_a * bytes_per_angle
                    if remaining < bytes_per_z:
                        remaining = max(bytes_per_z, target_bytes // 2)
                    chunk_z = int(max(1, min(int(nz), remaining // bytes_per_z)))

                z_start = 0
                while z_start < int(nz):
                    z_end = min(z_start + chunk_z, int(nz))
                    slab_depth = int(z_end - z_start)

                    try:
                        slab_xyz = torch.empty((int(nx), int(ny), slab_depth), device=device_obj, dtype=torch.float32)
                    except RuntimeError as e2:
                        if device_obj.type == "cuda" and "out of memory" in str(e2).lower():
                            torch.cuda.empty_cache()
                            if slab_depth == 1 and proj.device == device_obj:
                                warnings.warn(
                                    "Cone-beam backprojection: insufficient GPU memory even for z-slab; "
                                    "moving projection to CPU and enabling angle-chunked streaming.",
                                    UserWarning,
                                )
                                proj = proj.detach().cpu().contiguous()
                                available = _available_cuda_bytes()
                                target_bytes = int(available * 0.8)
                                z_min = min(int(nz), 16)
                                max_a_for_zmin = (
                                    target_bytes - z_min * bytes_per_z
                                ) // bytes_per_angle
                                chunk_a = int(max(1, min(A, max_a_for_zmin)))
                                remaining = target_bytes - chunk_a * bytes_per_angle
                                chunk_z = int(max(1, min(int(nz), remaining // bytes_per_z)))
                                continue

                            new_chunk_z = max(1, chunk_z // 2)
                            if new_chunk_z == chunk_z:
                                raise
                            chunk_z = new_chunk_z
                            continue
                        raise

                    if proj.device == device_obj:
                        if recon_mode is None:
                            recon_mode = "z_slab_gpu_cpu_output"
                        if not warned_z:
                            warned_z = True
                            warnings.warn(
                                "Cone-beam backprojection path: Z-slab on GPU, volume stored on CPU.",
                                UserWarning,
                            )
                        conebeam_backward_set_zslab_kernel(
                            proj,
                            slab_xyz,
                            cos_angles,
                            sin_angles,
                            float(self.geometry.detector_spacing[0]),
                            float(self.geometry.detector_spacing[1]),
                            float(self.geometry.detector_center[0]),
                            float(self.geometry.detector_center[1]),
                            float(self.geometry.detector_offset[0]),
                            float(self.geometry.detector_offset[1]),
                            float(self.geometry.source_distance),
                            float(self.geometry.detector_distance),
                            float(self.geometry.voxel_size[0]),
                            float(self.geometry.voxel_size[1]),
                            float(self.geometry.voxel_size[2]),
                            norm,
                            int(z_start),
                            int(nz),
                        )
                        ti.sync()
                    else:
                        a_start = 0
                        first = True
                        while a_start < A:
                            a_end = min(a_start + chunk_a, A)
                            try:
                                proj_chunk = proj[a_start:a_end].to(device_obj).contiguous()
                                cos_chunk = cos_angles[a_start:a_end].contiguous()
                                sin_chunk = sin_angles[a_start:a_end].contiguous()

                                if first:
                                    if recon_mode is None:
                                        recon_mode = "z_slab_angle_chunk"
                                    if not warned_z_angle:
                                        warned_z_angle = True
                                        warnings.warn(
                                            "Cone-beam backprojection path: Z-slab on GPU + angle-chunked projection streaming.",
                                            UserWarning,
                                        )
                                    conebeam_backward_set_zslab_kernel(
                                        proj_chunk,
                                        slab_xyz,
                                        cos_chunk,
                                        sin_chunk,
                                        float(self.geometry.detector_spacing[0]),
                                        float(self.geometry.detector_spacing[1]),
                                        float(self.geometry.detector_center[0]),
                                        float(self.geometry.detector_center[1]),
                                        float(self.geometry.detector_offset[0]),
                                        float(self.geometry.detector_offset[1]),
                                        float(self.geometry.source_distance),
                                        float(self.geometry.detector_distance),
                                        float(self.geometry.voxel_size[0]),
                                        float(self.geometry.voxel_size[1]),
                                        float(self.geometry.voxel_size[2]),
                                        norm,
                                        int(z_start),
                                        int(nz),
                                    )
                                    first = False
                                else:
                                    conebeam_backward_zslab_kernel(
                                        proj_chunk,
                                        slab_xyz,
                                        cos_chunk,
                                        sin_chunk,
                                        float(self.geometry.detector_spacing[0]),
                                        float(self.geometry.detector_spacing[1]),
                                        float(self.geometry.detector_center[0]),
                                        float(self.geometry.detector_center[1]),
                                        float(self.geometry.detector_offset[0]),
                                        float(self.geometry.detector_offset[1]),
                                        float(self.geometry.source_distance),
                                        float(self.geometry.detector_distance),
                                        float(self.geometry.voxel_size[0]),
                                        float(self.geometry.voxel_size[1]),
                                        float(self.geometry.voxel_size[2]),
                                        norm,
                                        int(z_start),
                                        int(nz),
                                    )

                                ti.sync()
                                del proj_chunk
                                a_start = a_end
                            except RuntimeError as e3:
                                if "out of memory" in str(e3).lower():
                                    torch.cuda.empty_cache()
                                    chunk_a = max(1, chunk_a // 2)
                                    if chunk_a == 1 and (a_end - a_start) == 1:
                                        raise
                                else:
                                    raise

                    volume_cpu[:, :, z_start:z_end].copy_(slab_xyz)
                    del slab_xyz
                    z_start = z_end

                return volume_cpu
            raise
        if proj.device == device_obj or device_obj == torch.device("cuda"):
            # 一次性重建：用 set-kernel 避免 volume 的读-改-写
            conebeam_backward_set_kernel(
                proj,
                volume_xyz,
                cos_angles,
                sin_angles,
                float(self.geometry.detector_spacing[0]),
                float(self.geometry.detector_spacing[1]),
                float(self.geometry.detector_center[0]),
                float(self.geometry.detector_center[1]),
                float(self.geometry.detector_offset[0]),
                float(self.geometry.detector_offset[1]),
                float(self.geometry.source_distance),
                float(self.geometry.detector_distance),
                float(self.geometry.voxel_size[0]),
                float(self.geometry.voxel_size[1]),
                float(self.geometry.voxel_size[2]),
                norm,
            )
            ti.sync()
            if not warned_full:
                warned_full = True
                warnings.warn(
                    "Cone-beam backprojection path: full GPU (no chunk, set-kernel).",
                    UserWarning,
                )
            return volume_xyz

        # OOM 回退：projection 在 CPU，按角度流式搬运并累加
        if device_obj.type != "cuda":
            raise RuntimeError(
                f"Cone-beam backprojection fallback expects CUDA device, got {device_obj}."
            )

        A = int(proj.shape[0])
        U = int(proj.shape[1])
        V = int(proj.shape[2])

        dev_for_mem = device_obj if device_obj.index is not None else None
        try:
            free_mem, _ = torch.cuda.mem_get_info(dev_for_mem)
        except TypeError:
            free_mem, _ = torch.cuda.mem_get_info()

        bytes_per_angle = max(1, U * V * 4)  # float32
        target_bytes = int(free_mem * 0.5)
        chunk_a = int(max(1, min(A, target_bytes // bytes_per_angle)))

        first = True
        a_start = 0
        while a_start < A:
            a_end = min(a_start + chunk_a, A)
            try:
                proj_chunk = proj[a_start:a_end].to(device_obj).contiguous()
                cos_chunk = cos_angles[a_start:a_end].contiguous()
                sin_chunk = sin_angles[a_start:a_end].contiguous()

                if first:
                    if not warned_angle:
                        warned_angle = True
                        warnings.warn(
                            "Cone-beam backprojection path: angle-chunked projection streaming on GPU.",
                            UserWarning,
                        )
                    conebeam_backward_set_kernel(
                        proj_chunk,
                        volume_xyz,
                        cos_chunk,
                        sin_chunk,
                        float(self.geometry.detector_spacing[0]),
                        float(self.geometry.detector_spacing[1]),
                        float(self.geometry.detector_center[0]),
                        float(self.geometry.detector_center[1]),
                        float(self.geometry.detector_offset[0]),
                        float(self.geometry.detector_offset[1]),
                        float(self.geometry.source_distance),
                        float(self.geometry.detector_distance),
                        float(self.geometry.voxel_size[0]),
                        float(self.geometry.voxel_size[1]),
                        float(self.geometry.voxel_size[2]),
                        norm,
                    )
                    first = False
                else:
                    conebeam_backward_kernel(
                        proj_chunk,
                        volume_xyz,
                        cos_chunk,
                        sin_chunk,
                        float(self.geometry.detector_spacing[0]),
                        float(self.geometry.detector_spacing[1]),
                        float(self.geometry.detector_center[0]),
                        float(self.geometry.detector_center[1]),
                        float(self.geometry.detector_offset[0]),
                        float(self.geometry.detector_offset[1]),
                        float(self.geometry.source_distance),
                        float(self.geometry.detector_distance),
                        float(self.geometry.voxel_size[0]),
                        float(self.geometry.voxel_size[1]),
                        float(self.geometry.voxel_size[2]),
                        norm,
                    )

                ti.sync()
                del proj_chunk
                a_start = a_end
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
                    chunk_a = max(1, chunk_a // 2)
                    if chunk_a == 1 and (a_end - a_start) == 1:
                        raise
                else:
                    raise

        return volume_xyz


# ==================== Filters ====================
