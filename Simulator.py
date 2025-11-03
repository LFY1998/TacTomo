"""
CT Simulation Framework with Full Automatic Differentiation
===========================================================
A production-ready CT simulation system with PyTorch autograd support.

Author: CT Research Team
License: MIT
"""

import taichi as ti
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Function
from dataclasses import dataclass
from typing import Optional, Tuple, Union, List, Dict, Literal
from enum import Enum
from abc import ABC, abstractmethod
import warnings


# ==================== Type Definitions ====================

TensorType = Union[np.ndarray, torch.Tensor]
Backend = Literal['numpy', 'torch']


# ==================== Enumerations ====================

class GeometryType(Enum):
    """CT成像几何类型"""
    PARALLEL = "parallel"
    FANBEAM = "fanbeam"
    CONEBEAM = "conebeam"


class ReconstructionMethod(Enum):
    """重建算法类型"""
    FBP = "fbp"
    FDK = "fdk"
    SART = "sart"
    OSEM = "osem"
    ADMM = "admm"


class FilterType(Enum):
    """滤波器类型"""
    RAMP = "ramp"
    SHEPP_LOGAN = "shepp-logan"
    COSINE = "cosine"
    HAMMING = "hamming"
    HANN = "hann"


# ==================== Geometry Configurations ====================

@dataclass(frozen=True)
class CTGeometry(ABC):
    """CT几何基类"""

    @abstractmethod
    def get_type(self) -> GeometryType:
        """返回几何类型"""
        pass

    @abstractmethod
    def validate(self) -> None:
        """验证几何参数有效性"""
        pass

    @abstractmethod
    def get_compatible_methods(self) -> List[ReconstructionMethod]:
        """返回兼容的重建方法"""
        pass


@dataclass(frozen=True)
class ParallelBeamGeometry(CTGeometry):
    """平行束几何参数"""
    image_size: Union[int, Tuple[int, int]]
    n_angles: int
    n_detectors: int
    detector_spacing: float = 1.0
    angle_range: Tuple[float, float] = (0.0, np.pi)

    def __post_init__(self):
        self.validate()

    def get_type(self) -> GeometryType:
        return GeometryType.PARALLEL

    def validate(self) -> None:
        assert self.n_angles > 0, "n_angles must be positive"
        assert self.n_detectors > 0, "n_detectors must be positive"
        assert self.detector_spacing > 0, "detector_spacing must be positive"
        assert self.angle_range[1] > self.angle_range[0], "Invalid angle range"

    def get_compatible_methods(self) -> List[ReconstructionMethod]:
        return [ReconstructionMethod.FBP, ReconstructionMethod.SART,
                ReconstructionMethod.OSEM, ReconstructionMethod.ADMM]

    @property
    def img_size_2d(self) -> Tuple[int, int]:
        if isinstance(self.image_size, int):
            return (self.image_size, self.image_size)
        return self.image_size

    @property
    def detector_center(self) -> float:
        return (self.n_detectors - 1) * 0.5

    @property
    def angles(self) -> np.ndarray:
        return np.linspace(
            self.angle_range[0],
            self.angle_range[1] - (self.angle_range[1] - self.angle_range[0]) / self.n_angles,
            self.n_angles,
            dtype=np.float32
        )


@dataclass(frozen=True)
class FanBeamGeometry(CTGeometry):
    """扇形束几何参数"""
    image_size: Union[int, Tuple[int, int]]
    n_angles: int
    n_detectors: int
    source_distance: float
    detector_distance: float
    detector_spacing: float = 1.0
    angle_range: Tuple[float, float] = (0.0, 2 * np.pi)

    def __post_init__(self):
        self.validate()

    def get_type(self) -> GeometryType:
        return GeometryType.FANBEAM

    def validate(self) -> None:
        assert self.n_angles > 0, "n_angles must be positive"
        assert self.n_detectors > 0, "n_detectors must be positive"
        assert self.source_distance > 0, "source_distance must be positive"
        assert self.detector_distance > 0, "detector_distance must be positive"
        assert self.detector_spacing > 0, "detector_spacing must be positive"

    def get_compatible_methods(self) -> List[ReconstructionMethod]:
        return [ReconstructionMethod.FBP, ReconstructionMethod.SART,
                ReconstructionMethod.OSEM]

    @property
    def img_size_2d(self) -> Tuple[int, int]:
        if isinstance(self.image_size, int):
            return (self.image_size, self.image_size)
        return self.image_size

    @property
    def detector_center(self) -> float:
        return (self.n_detectors - 1) * 0.5

    @property
    def angles(self) -> np.ndarray:
        return np.linspace(
            self.angle_range[0],
            self.angle_range[1] - (self.angle_range[1] - self.angle_range[0]) / self.n_angles,
            self.n_angles,
            dtype=np.float32
        )

    @property
    def magnification(self) -> float:
        return (self.source_distance + self.detector_distance) / self.source_distance


@dataclass(frozen=True)
class ConeBeamGeometry(CTGeometry):
    """锥束几何参数"""
    volume_size: Tuple[int, int, int]
    n_angles: int
    detector_size: Tuple[int, int]
    detector_spacing: Tuple[float, float]
    source_distance: float
    detector_distance: float
    angle_range: Tuple[float, float] = (0.0, 2 * np.pi)

    def __post_init__(self):
        self.validate()

    def get_type(self) -> GeometryType:
        return GeometryType.CONEBEAM

    def validate(self) -> None:
        assert all(s > 0 for s in self.volume_size), "volume_size must be positive"
        assert self.n_angles > 0, "n_angles must be positive"
        assert all(s > 0 for s in self.detector_size), "detector_size must be positive"
        assert all(s > 0 for s in self.detector_spacing), "detector_spacing must be positive"
        assert self.source_distance > 0, "source_distance must be positive"
        assert self.detector_distance > 0, "detector_distance must be positive"

    def get_compatible_methods(self) -> List[ReconstructionMethod]:
        return [ReconstructionMethod.FDK, ReconstructionMethod.SART]

    @property
    def detector_center(self) -> Tuple[float, float]:
        return ((self.detector_size[0] - 1) * 0.5,
                (self.detector_size[1] - 1) * 0.5)

    @property
    def angles(self) -> np.ndarray:
        return np.linspace(
            self.angle_range[0],
            self.angle_range[1] - (self.angle_range[1] - self.angle_range[0]) / self.n_angles,
            self.n_angles,
            dtype=np.float32
        )

    @property
    def magnification(self) -> float:
        return (self.source_distance + self.detector_distance) / self.source_distance


# ==================== Utility Functions ====================

class TensorUtils:
    """张量工具类"""

    @staticmethod
    def to_backend(data: TensorType, backend: Backend,
                   device: Optional[torch.device] = None) -> TensorType:
        """转换到指定后端"""
        if backend == 'torch':
            if isinstance(data, torch.Tensor):
                return data.to(device) if device else data
            else:
                tensor = torch.from_numpy(data)
                return tensor.to(device) if device else tensor
        else:
            if isinstance(data, torch.Tensor):
                return data.detach().cpu().numpy()
            else:
                return data

    @staticmethod
    def validate_shape(data: TensorType, expected_ndim: int,
                       name: str = "tensor") -> None:
        """验证张量维度"""
        actual_ndim = data.ndim
        if actual_ndim != expected_ndim:
            raise ValueError(
                f"{name} expected {expected_ndim}D, got {actual_ndim}D with shape {data.shape}"
            )

    @staticmethod
    def ensure_batch(data: TensorType, backend: Backend) -> TensorType:
        """确保有batch维度 - 修复版本"""
        if isinstance(data, torch.Tensor):
            ndim = data.ndim
            if ndim == 2:  # (H, W) -> (1, 1, H, W)
                return data.unsqueeze(0).unsqueeze(0)
            elif ndim == 3:
                # 判断是2D图像还是3D体数据
                # 如果是3D体数据，假设形状为 (D, H, W)
                # 需要根据上下文判断，这里简化为：小于100的第一维认为是通道
                if data.shape[0] < 10:  # (C, H, W) -> (1, C, H, W)
                    return data.unsqueeze(0)
                else:  # (D, H, W) -> (1, 1, D, H, W)
                    return data.unsqueeze(0).unsqueeze(0)
            elif ndim == 4:  # (B, C, H, W) or (D, H, W, 1)
                return data
            return data
        else:
            ndim = data.ndim
            if ndim == 2:
                return data[np.newaxis, np.newaxis, ...]
            elif ndim == 3:
                if data.shape[0] < 10:
                    return data[np.newaxis, ...]
                else:
                    return data[np.newaxis, np.newaxis, ...]
            elif ndim == 4:
                return data
            return data

    @staticmethod
    def remove_batch(data: TensorType, original_ndim: int) -> TensorType:
        """移除batch维度 - 修复版本"""
        if isinstance(data, torch.Tensor):
            if original_ndim == 2:
                return data.squeeze(0).squeeze(0)
            elif original_ndim == 3:
                # 检查当前维度
                if data.ndim == 5:  # (1, 1, D, H, W) -> (D, H, W)
                    return data.squeeze(0).squeeze(0)
                elif data.ndim == 4:  # (1, C, H, W) -> (C, H, W)
                    return data.squeeze(0)
            return data
        else:
            if original_ndim == 2:
                return data.squeeze(0).squeeze(0)
            elif original_ndim == 3:
                if data.ndim == 5:
                    return data.squeeze(0).squeeze(0)
                elif data.ndim == 4:
                    return data.squeeze(0)
            return data


# ==================== Taichi Kernels ====================

# 初始化Taichi
ti.init(arch=ti.cuda, default_fp=ti.f32)


@ti.kernel
def parallel_forward_kernel(
    image: ti.template(),
    sinogram: ti.template(),
    angles: ti.template(),
    det_spacing: ti.f32,
    det_center: ti.f32,
    step_size: ti.f32
):
    """平行束前向投影"""
    n_angles = angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    half_size = img_size * 0.5

    for angle_idx, det_idx in ti.ndrange(n_angles, n_det):
        angle = angles[angle_idx]
        cos_a, sin_a = ti.cos(angle), ti.sin(angle)

        ray_dir_x, ray_dir_y = sin_a, -cos_a
        t = (det_idx - det_center) * det_spacing
        start_x, start_y = t * cos_a, t * sin_a

        t_min, t_max = -half_size * 2.0, half_size * 2.0

        if ti.abs(ray_dir_x) > 1e-6:
            t1 = (-half_size - start_x) / ray_dir_x
            t2 = (half_size - start_x) / ray_dir_x
            t_min = ti.max(t_min, ti.min(t1, t2))
            t_max = ti.min(t_max, ti.max(t1, t2))

        if ti.abs(ray_dir_y) > 1e-6:
            t1 = (-half_size - start_y) / ray_dir_y
            t2 = (half_size - start_y) / ray_dir_y
            t_min = ti.max(t_min, ti.min(t1, t2))
            t_max = ti.min(t_max, ti.max(t1, t2))

        sum_val = 0.0
        if t_min < t_max:
            n_steps = int(ti.ceil((t_max - t_min) / step_size))
            for step in range(n_steps):
                s = t_min + (step + 0.5) * step_size
                if s >= t_max:
                    break

                x = start_x + s * ray_dir_x + half_size
                y = start_y + s * ray_dir_y + half_size

                if 0 <= x < img_size - 1 and 0 <= y < img_size - 1:
                    x0, y0 = int(ti.floor(x)), int(ti.floor(y))
                    fx, fy = x - x0, y - y0

                    v = (image[y0, x0] * (1 - fx) * (1 - fy) +
                         image[y0, x0 + 1] * fx * (1 - fy) +
                         image[y0 + 1, x0] * (1 - fx) * fy +
                         image[y0 + 1, x0 + 1] * fx * fy)
                    sum_val += v

        sinogram[angle_idx, det_idx] = sum_val * step_size


@ti.kernel
def parallel_backward_kernel(
    sinogram: ti.template(),
    image: ti.template(),
    angles: ti.template(),
    det_spacing: ti.f32,
    det_center: ti.f32
):
    """平行束后向投影"""
    n_angles = angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    half_size = img_size * 0.5

    for x, y in ti.ndrange(img_size, img_size):
        pixel_x = x - half_size
        pixel_y = y - half_size
        sum_val = 0.0

        for angle_idx in range(n_angles):
            angle = angles[angle_idx]
            t = pixel_x * ti.cos(angle) + pixel_y * ti.sin(angle)
            det_pos = t / det_spacing + det_center

            if 0 <= det_pos < n_det - 1:
                det_idx0 = int(ti.floor(det_pos))
                frac = det_pos - det_idx0
                sum_val += (sinogram[angle_idx, det_idx0] * (1 - frac) +
                           sinogram[angle_idx, det_idx0 + 1] * frac)

        angle_increment = (angles[n_angles - 1] - angles[0]) / (n_angles - 1)
        image[y, x] = sum_val * angle_increment


@ti.kernel
def fanbeam_forward_kernel(
    image: ti.template(),
    sinogram: ti.template(),
    angles: ti.template(),
    det_spacing: ti.f32,
    det_center: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    step_size: ti.f32
):
    """扇形束前向投影"""
    n_angles = angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    half_size = img_size * 0.5

    for angle_idx, det_idx in ti.ndrange(n_angles, n_det):
        angle = angles[angle_idx]
        cos_a, sin_a = ti.cos(angle), ti.sin(angle)

        source_x = -source_dist * cos_a
        source_y = -source_dist * sin_a

        det_offset = (det_idx - det_center) * det_spacing
        det_x = detector_dist * cos_a - det_offset * sin_a
        det_y = detector_dist * sin_a + det_offset * cos_a

        ray_dir_x = det_x - source_x
        ray_dir_y = det_y - source_y
        ray_length = ti.sqrt(ray_dir_x**2 + ray_dir_y**2)
        ray_dir_x /= ray_length
        ray_dir_y /= ray_length

        t_min, t_max = 0.0, ray_length

        if ti.abs(ray_dir_x) > 1e-6:
            t1 = (-half_size - source_x) / ray_dir_x
            t2 = (half_size - source_x) / ray_dir_x
            t_min = ti.max(t_min, ti.min(t1, t2))
            t_max = ti.min(t_max, ti.max(t1, t2))

        if ti.abs(ray_dir_y) > 1e-6:
            t1 = (-half_size - source_y) / ray_dir_y
            t2 = (half_size - source_y) / ray_dir_y
            t_min = ti.max(t_min, ti.min(t1, t2))
            t_max = ti.min(t_max, ti.max(t1, t2))

        sum_val = 0.0
        if t_min < t_max:
            n_steps = int(ti.ceil((t_max - t_min) / step_size))
            for step in range(n_steps):
                s = t_min + (step + 0.5) * step_size
                if s >= t_max:
                    break

                x = source_x + s * ray_dir_x + half_size
                y = source_y + s * ray_dir_y + half_size

                if 0 <= x < img_size - 1 and 0 <= y < img_size - 1:
                    x0, y0 = int(ti.floor(x)), int(ti.floor(y))
                    fx, fy = x - x0, y - y0

                    v = (image[y0, x0] * (1 - fx) * (1 - fy) +
                         image[y0, x0 + 1] * fx * (1 - fy) +
                         image[y0 + 1, x0] * (1 - fx) * fy +
                         image[y0 + 1, x0 + 1] * fx * fy)
                    sum_val += v

        sinogram[angle_idx, det_idx] = sum_val * step_size


@ti.kernel
def fanbeam_backward_kernel(
    sinogram: ti.template(),
    image: ti.template(),
    angles: ti.template(),
    det_spacing: ti.f32,
    det_center: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32
):
    """扇形束后向投影"""
    n_angles = angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    half_size = img_size * 0.5

    for x, y in ti.ndrange(img_size, img_size):
        pixel_x = x - half_size
        pixel_y = y - half_size
        sum_val = 0.0

        for angle_idx in range(n_angles):
            angle = angles[angle_idx]
            cos_a, sin_a = ti.cos(angle), ti.sin(angle)

            source_x = -source_dist * cos_a
            source_y = -source_dist * sin_a

            dx = pixel_x - source_x
            dy = pixel_y - source_y

            det_center_x = detector_dist * cos_a
            det_center_y = detector_dist * sin_a

            numerator = (det_center_x - source_x) * cos_a + (det_center_y - source_y) * sin_a
            denominator = dx * cos_a + dy * sin_a

            if ti.abs(denominator) > 1e-6:
                t = numerator / denominator
                if t > 0:
                    intersect_x = source_x + t * dx
                    intersect_y = source_y + t * dy

                    offset_x = intersect_x - det_center_x
                    offset_y = intersect_y - det_center_y

                    det_pos = (-offset_x * sin_a + offset_y * cos_a) / det_spacing + det_center

                    if 0 <= det_pos < n_det - 1:
                        det_idx0 = int(ti.floor(det_pos))
                        frac = det_pos - det_idx0

                        v = (sinogram[angle_idx, det_idx0] * (1 - frac) +
                             sinogram[angle_idx, det_idx0 + 1] * frac)

                        weight = (source_dist / ti.sqrt(dx**2 + dy**2))**2
                        sum_val += v * weight

        angle_increment = (angles[n_angles - 1] - angles[0]) / (n_angles - 1)
        image[y, x] = sum_val * angle_increment


@ti.kernel
def conebeam_forward_kernel(
    volume: ti.template(),
    projection: ti.template(),
    angles: ti.template(),
    det_spacing_u: ti.f32,
    det_spacing_v: ti.f32,
    det_center_u: ti.f32,
    det_center_v: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    step_size: ti.f32
):
    """锥束前向投影"""
    n_angles = angles.shape[0]
    nu, nv = projection.shape[1], projection.shape[2]
    nx, ny, nz = volume.shape
    half_x, half_y, half_z = nx * 0.5, ny * 0.5, nz * 0.5

    for angle_idx, u_idx, v_idx in ti.ndrange(n_angles, nu, nv):
        angle = angles[angle_idx]
        cos_a, sin_a = ti.cos(angle), ti.sin(angle)

        source_x = -source_dist * cos_a
        source_y = -source_dist * sin_a
        source_z = 0.0

        u_offset = (u_idx - det_center_u) * det_spacing_u
        v_offset = (v_idx - det_center_v) * det_spacing_v

        det_x = detector_dist * cos_a - u_offset * sin_a
        det_y = detector_dist * sin_a + u_offset * cos_a
        det_z = v_offset

        ray_dir_x = det_x - source_x
        ray_dir_y = det_y - source_y
        ray_dir_z = det_z - source_z
        ray_length = ti.sqrt(ray_dir_x**2 + ray_dir_y**2 + ray_dir_z**2)
        ray_dir_x /= ray_length
        ray_dir_y /= ray_length
        ray_dir_z /= ray_length

        t_min, t_max = 0.0, ray_length

        # 修复：直接使用条件判断，避免静态循环的作用域问题
        if ti.abs(ray_dir_x) > 1e-6:
            t1 = (-half_x - source_x) / ray_dir_x
            t2 = (half_x - source_x) / ray_dir_x
            t_min = ti.max(t_min, ti.min(t1, t2))
            t_max = ti.min(t_max, ti.max(t1, t2))

        if ti.abs(ray_dir_y) > 1e-6:
            t1 = (-half_y - source_y) / ray_dir_y
            t2 = (half_y - source_y) / ray_dir_y
            t_min = ti.max(t_min, ti.min(t1, t2))
            t_max = ti.min(t_max, ti.max(t1, t2))

        if ti.abs(ray_dir_z) > 1e-6:
            t1 = (-half_z - source_z) / ray_dir_z
            t2 = (half_z - source_z) / ray_dir_z
            t_min = ti.max(t_min, ti.min(t1, t2))
            t_max = ti.min(t_max, ti.max(t1, t2))

        sum_val = 0.0
        if t_min < t_max:
            n_steps = int(ti.ceil((t_max - t_min) / step_size))
            for step in range(n_steps):
                s = t_min + (step + 0.5) * step_size
                if s >= t_max:
                    break

                x = source_x + s * ray_dir_x + half_x
                y = source_y + s * ray_dir_y + half_y
                z = source_z + s * ray_dir_z + half_z

                if 0 <= x < nx - 1 and 0 <= y < ny - 1 and 0 <= z < nz - 1:
                    x0, y0, z0 = int(ti.floor(x)), int(ti.floor(y)), int(ti.floor(z))
                    fx, fy, fz = x - x0, y - y0, z - z0

                    v = (volume[x0, y0, z0] * (1 - fx) * (1 - fy) * (1 - fz) +
                         volume[x0 + 1, y0, z0] * fx * (1 - fy) * (1 - fz) +
                         volume[x0, y0 + 1, z0] * (1 - fx) * fy * (1 - fz) +
                         volume[x0, y0, z0 + 1] * (1 - fx) * (1 - fy) * fz +
                         volume[x0 + 1, y0 + 1, z0] * fx * fy * (1 - fz) +
                         volume[x0 + 1, y0, z0 + 1] * fx * (1 - fy) * fz +
                         volume[x0, y0 + 1, z0 + 1] * (1 - fx) * fy * fz +
                         volume[x0 + 1, y0 + 1, z0 + 1] * fx * fy * fz)
                    sum_val += v

        projection[angle_idx, u_idx, v_idx] = sum_val * step_size



@ti.kernel
def conebeam_backward_kernel(
    projection: ti.template(),
    volume: ti.template(),
    angles: ti.template(),
    det_spacing_u: ti.f32,
    det_spacing_v: ti.f32,
    det_center_u: ti.f32,
    det_center_v: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32
):
    """锥束后向投影"""
    n_angles = angles.shape[0]
    nu, nv = projection.shape[1], projection.shape[2]
    nx, ny, nz = volume.shape
    half_x, half_y, half_z = nx * 0.5, ny * 0.5, nz * 0.5

    for x, y, z in ti.ndrange(nx, ny, nz):
        voxel_x = x - half_x
        voxel_y = y - half_y
        voxel_z = z - half_z
        sum_val = 0.0

        for angle_idx in range(n_angles):
            angle = angles[angle_idx]
            cos_a, sin_a = ti.cos(angle), ti.sin(angle)

            source_x = -source_dist * cos_a
            source_y = -source_dist * sin_a
            source_z = 0.0

            dx = voxel_x - source_x
            dy = voxel_y - source_y
            dz = voxel_z - source_z

            det_center_x = detector_dist * cos_a
            det_center_y = detector_dist * sin_a

            numerator = (det_center_x - source_x) * cos_a + (det_center_y - source_y) * sin_a
            denominator = dx * cos_a + dy * sin_a

            if ti.abs(denominator) > 1e-6:
                t = numerator / denominator
                if t > 0:
                    intersect_x = source_x + t * dx
                    intersect_y = source_y + t * dy
                    intersect_z = source_z + t * dz

                    offset_x = intersect_x - det_center_x
                    offset_y = intersect_y - det_center_y

                    u_pos = (-offset_x * sin_a + offset_y * cos_a) / det_spacing_u + det_center_u
                    v_pos = intersect_z / det_spacing_v + det_center_v

                    if 0 <= u_pos < nu - 1 and 0 <= v_pos < nv - 1:
                        u0, v0 = int(ti.floor(u_pos)), int(ti.floor(v_pos))
                        fu, fv = u_pos - u0, v_pos - v0

                        p = (projection[angle_idx, u0, v0] * (1 - fu) * (1 - fv) +
                             projection[angle_idx, u0 + 1, v0] * fu * (1 - fv) +
                             projection[angle_idx, u0, v0 + 1] * (1 - fu) * fv +
                             projection[angle_idx, u0 + 1, v0 + 1] * fu * fv)

                        dist_to_source = ti.sqrt(dx**2 + dy**2 + dz**2)
                        U = (u_pos - det_center_u) * det_spacing_u
                        weight = source_dist / ti.sqrt(source_dist**2 + U**2) * (source_dist / dist_to_source)**2

                        sum_val += p * weight

        angle_increment = (angles[n_angles - 1] - angles[0]) / (n_angles - 1)
        volume[x, y, z] = sum_val * angle_increment


# ==================== PyTorch Autograd Functions ====================
import threading


class TaichiFieldManager:
    """Taichi Field 管理器 - 使用 FieldsBuilder"""
    _fields_cache: Dict[Tuple, ti.Field] = {}
    _builder = None
    _lock = threading.Lock()
    _finalized = False

    @staticmethod
    def _init_builder():
        """初始化 FieldsBuilder"""
        if TaichiFieldManager._builder is None or TaichiFieldManager._finalized:
            TaichiFieldManager._builder = ti.FieldsBuilder()
            TaichiFieldManager._finalized = False

    @staticmethod
    def get_field(shape: tuple, dtype=ti.f32, key_prefix: str = "field"):
        """获取或创建 field"""
        with TaichiFieldManager._lock:
            cache_key = (key_prefix, shape, dtype)

            if cache_key not in TaichiFieldManager._fields_cache:
                # 创建新 builder
                TaichiFieldManager._init_builder()

                # 创建 field
                field = ti.field(dtype=dtype)
                TaichiFieldManager._builder.dense(
                    ti.axes(*range(len(shape))),
                    shape
                ).place(field)

                # Finalize
                snode_tree = TaichiFieldManager._builder.finalize()
                TaichiFieldManager._finalized = True

                TaichiFieldManager._fields_cache[cache_key] = field

            return TaichiFieldManager._fields_cache[cache_key]

    @staticmethod
    def clear_cache():
        """清空缓存"""
        with TaichiFieldManager._lock:
            # 销毁所有 SNode trees
            for field in TaichiFieldManager._fields_cache.values():
                try:
                    # Taichi 1.7+ 支持销毁
                    if hasattr(field, 'snode'):
                        field.snode.parent().destroy()
                except:
                    pass

            TaichiFieldManager._fields_cache.clear()
            TaichiFieldManager._builder = None
            TaichiFieldManager._finalized = False


class TaichiThreadSafeWrapper:
    """线程安全的Taichi调用包装器"""
    _lock = threading.Lock()

    @staticmethod
    def safe_call(kernel_func, *args):
        """线程安全地调用Taichi核函数"""
        with TaichiThreadSafeWrapper._lock:
            result = kernel_func(*args)
            ti.sync()
        return result


# 修改所有的自动微分函数，使用线程锁

class ParallelForwardFunction(Function):
    """平行束前向投影（可微分）"""

    @staticmethod
    def forward(ctx, image, angles, geometry, step_size):
        ctx.save_for_backward(angles)
        ctx.geometry = geometry
        ctx.step_size = step_size

        img_np = image.detach().cpu().numpy().squeeze()
        img_size = img_np.shape[0]
        n_angles = len(angles)
        n_det = geometry.n_detectors

        with TaichiThreadSafeWrapper._lock:
            # 使用 FieldsBuilder
            builder = ti.FieldsBuilder()

            image_field = ti.field(dtype=ti.f32)
            sinogram_field = ti.field(dtype=ti.f32)
            angles_field = ti.field(dtype=ti.f32)

            builder.dense(ti.ij, (img_size, img_size)).place(image_field)
            builder.dense(ti.ij, (n_angles, n_det)).place(sinogram_field)
            builder.dense(ti.i, n_angles).place(angles_field)

            snode_tree = builder.finalize()

            image_field.from_numpy(img_np)
            angles_field.from_numpy(angles.detach().cpu().numpy())

            parallel_forward_kernel(
                image_field, sinogram_field, angles_field,
                geometry.detector_spacing, geometry.detector_center, step_size
            )
            ti.sync()

            sinogram_np = sinogram_field.to_numpy()
            snode_tree.destroy()

        sinogram = torch.from_numpy(sinogram_np).to(image.device)
        return sinogram.unsqueeze(0).unsqueeze(0)

    @staticmethod
    def backward(ctx, grad_output):
        angles, = ctx.saved_tensors
        geometry = ctx.geometry

        grad_np = grad_output.detach().cpu().numpy().squeeze()
        n_angles, n_det = grad_np.shape
        img_size = geometry.img_size_2d[0]

        with TaichiThreadSafeWrapper._lock:
            builder = ti.FieldsBuilder()

            sinogram_field = ti.field(dtype=ti.f32)
            image_field = ti.field(dtype=ti.f32)
            angles_field = ti.field(dtype=ti.f32)

            builder.dense(ti.ij, (n_angles, n_det)).place(sinogram_field)
            builder.dense(ti.ij, (img_size, img_size)).place(image_field)
            builder.dense(ti.i, n_angles).place(angles_field)

            snode_tree = builder.finalize()

            sinogram_field.from_numpy(grad_np)
            angles_field.from_numpy(angles.detach().cpu().numpy())

            parallel_backward_kernel(
                sinogram_field, image_field, angles_field,
                geometry.detector_spacing, geometry.detector_center
            )
            ti.sync()

            grad_image_np = image_field.to_numpy()
            snode_tree.destroy()

        grad_image = torch.from_numpy(grad_image_np).to(grad_output.device)
        return grad_image.unsqueeze(0).unsqueeze(0), None, None, None


class ParallelBackwardFunction(Function):
    """平行束后向投影（可微分，线程安全）- FieldsBuilder 版本"""

    @staticmethod
    def forward(ctx, sinogram, angles, geometry):
        """
        后向投影的前向传播

        Args:
            sinogram: (H, W) or (B, C, H, W) 投影数据
            angles: (n_angles,) 角度数组
            geometry: ParallelBeamGeometry 几何参数

        Returns:
            image: (H, W) or (B, C, H, W) 重建图像
        """
        ctx.save_for_backward(angles)
        ctx.geometry = geometry

        # 转换为 numpy
        sino_np = sinogram.detach().cpu().numpy().squeeze()
        n_angles, n_det = sino_np.shape
        img_size = geometry.img_size_2d[0]

        with TaichiThreadSafeWrapper._lock:
            # 创建 FieldsBuilder
            builder = ti.FieldsBuilder()

            # 定义 fields
            sinogram_field = ti.field(dtype=ti.f32)
            image_field = ti.field(dtype=ti.f32)
            angles_field = ti.field(dtype=ti.f32)

            # 分配空间
            builder.dense(ti.ij, (n_angles, n_det)).place(sinogram_field)
            builder.dense(ti.ij, (img_size, img_size)).place(image_field)
            builder.dense(ti.i, n_angles).place(angles_field)

            # Finalize
            snode_tree = builder.finalize()

            # 填充数据
            sinogram_field.from_numpy(sino_np)
            angles_field.from_numpy(angles.cpu().numpy())

            # 调用后向投影 kernel
            parallel_backward_kernel(
                sinogram_field, image_field, angles_field,
                geometry.detector_spacing, geometry.detector_center
            )
            ti.sync()

            # 提取结果
            image_np = image_field.to_numpy()

            # 清理资源
            snode_tree.destroy()

        # 转回 torch
        image = torch.from_numpy(image_np).to(sinogram.device)
        return image.unsqueeze(0).unsqueeze(0)

    @staticmethod
    def backward(ctx, grad_output):
        """
        后向投影的反向传播（使用前向投影计算梯度）

        Args:
            grad_output: 对输出图像的梯度

        Returns:
            grad_sinogram: 对输入投影的梯度
        """
        angles, = ctx.saved_tensors
        geometry = ctx.geometry

        # 转换为 numpy
        grad_np = grad_output.detach().cpu().numpy().squeeze()
        img_size = grad_np.shape[0]
        n_angles = len(angles)
        n_det = geometry.n_detectors

        with TaichiThreadSafeWrapper._lock:
            # 创建 FieldsBuilder
            builder = ti.FieldsBuilder()

            # 定义 fields
            image_field = ti.field(dtype=ti.f32)
            sinogram_field = ti.field(dtype=ti.f32)
            angles_field = ti.field(dtype=ti.f32)

            # 分配空间
            builder.dense(ti.ij, (img_size, img_size)).place(image_field)
            builder.dense(ti.ij, (n_angles, n_det)).place(sinogram_field)
            builder.dense(ti.i, n_angles).place(angles_field)

            # Finalize
            snode_tree = builder.finalize()

            # 填充数据
            image_field.from_numpy(grad_np)
            angles_field.from_numpy(angles.cpu().numpy())

            # 使用前向投影计算梯度
            parallel_forward_kernel(
                image_field, sinogram_field, angles_field,
                geometry.detector_spacing, geometry.detector_center,
                0.3  # step_size
            )
            ti.sync()

            # 提取结果
            grad_sino_np = sinogram_field.to_numpy()

            # 清理资源
            snode_tree.destroy()

        # 转回 torch
        grad_sino = torch.from_numpy(grad_sino_np).to(grad_output.device)
        return grad_sino.unsqueeze(0).unsqueeze(0), None, None


class FanBeamForwardFunction(Function):
    """扇形束前向投影（可微分）"""

    @staticmethod
    def forward(ctx, image, angles, geometry, step_size):
        ctx.save_for_backward(angles)
        ctx.geometry = geometry
        ctx.step_size = step_size
        with TaichiThreadSafeWrapper._lock:
            img_np = image.detach().cpu().numpy().squeeze()
            img_size = img_np.shape[0]
            n_angles = len(angles)
            n_det = geometry.n_detectors

            image_field = ti.field(dtype=ti.f32, shape=(img_size, img_size))
            sinogram_field = ti.field(dtype=ti.f32, shape=(n_angles, n_det))
            angles_field = ti.field(dtype=ti.f32, shape=n_angles)

            image_field.from_numpy(img_np)
            angles_field.from_numpy(angles.detach().cpu().numpy())

            fanbeam_forward_kernel(
                image_field, sinogram_field, angles_field,
                geometry.detector_spacing, geometry.detector_center,
                geometry.source_distance, geometry.detector_distance, step_size
            )
            ti.sync()

            sinogram = torch.from_numpy(sinogram_field.to_numpy()).to(image.device)
        return sinogram.unsqueeze(0).unsqueeze(0)

    @staticmethod
    def backward(ctx, grad_output):
        angles, = ctx.saved_tensors
        geometry = ctx.geometry
        with TaichiThreadSafeWrapper._lock:
            grad_np = grad_output.detach().cpu().numpy().squeeze()
            n_angles, n_det = grad_np.shape
            img_size = geometry.img_size_2d[0]

            sinogram_field = ti.field(dtype=ti.f32, shape=(n_angles, n_det))
            image_field = ti.field(dtype=ti.f32, shape=(img_size, img_size))
            angles_field = ti.field(dtype=ti.f32, shape=n_angles)

            sinogram_field.from_numpy(grad_np)
            angles_field.from_numpy(angles.detach().cpu().numpy())

            fanbeam_backward_kernel(
                sinogram_field, image_field, angles_field,
                geometry.detector_spacing, geometry.detector_center,
                geometry.source_distance, geometry.detector_distance
            )
            ti.sync()

            grad_image = torch.from_numpy(image_field.to_numpy()).to(grad_output.device)
        return grad_image.unsqueeze(0).unsqueeze(0), None, None, None


class FanBeamBackwardFunction(Function):
    """扇形束后向投影（可微分）"""

    @staticmethod
    def forward(ctx, sinogram, angles, geometry):
        ctx.save_for_backward(angles)
        ctx.geometry = geometry
        with TaichiThreadSafeWrapper._lock:
            sino_np = sinogram.detach().cpu().numpy().squeeze()
            n_angles, n_det = sino_np.shape
            img_size = geometry.img_size_2d[0]

            sinogram_field = ti.field(dtype=ti.f32, shape=(n_angles, n_det))
            image_field = ti.field(dtype=ti.f32, shape=(img_size, img_size))
            angles_field = ti.field(dtype=ti.f32, shape=n_angles)

            sinogram_field.from_numpy(sino_np)
            angles_field.from_numpy(angles.cpu().numpy())

            fanbeam_backward_kernel(
                sinogram_field, image_field, angles_field,
                geometry.detector_spacing, geometry.detector_center,
                geometry.source_distance, geometry.detector_distance
            )
            ti.sync()

            image = torch.from_numpy(image_field.to_numpy()).to(sinogram.device)
        return image.unsqueeze(0).unsqueeze(0)

    @staticmethod
    def backward(ctx, grad_output):
        angles, = ctx.saved_tensors
        geometry = ctx.geometry
        with TaichiThreadSafeWrapper._lock:
            grad_np = grad_output.detach().cpu().numpy().squeeze()
            img_size = grad_np.shape[0]
            n_angles = len(angles)
            n_det = geometry.n_detectors

            image_field = ti.field(dtype=ti.f32, shape=(img_size, img_size))
            sinogram_field = ti.field(dtype=ti.f32, shape=(n_angles, n_det))
            angles_field = ti.field(dtype=ti.f32, shape=n_angles)

            image_field.from_numpy(grad_np)
            angles_field.from_numpy(angles.cpu().numpy())

            fanbeam_forward_kernel(
                image_field, sinogram_field, angles_field,
                geometry.detector_spacing, geometry.detector_center,
                geometry.source_distance, geometry.detector_distance, 0.3
            )
            ti.sync()

            grad_sino = torch.from_numpy(sinogram_field.to_numpy()).to(grad_output.device)
        return grad_sino.unsqueeze(0).unsqueeze(0), None, None


class ConeBeamForwardFunction(Function):
    """锥束前向投影（可微分）"""

    @staticmethod
    def forward(ctx, volume, angles, geometry, step_size):
        ctx.save_for_backward(angles)
        ctx.geometry = geometry
        ctx.step_size = step_size
        with TaichiThreadSafeWrapper._lock:
            vol_np = volume.detach().cpu().numpy().squeeze()
            nx, ny, nz = vol_np.shape
            n_angles = len(angles)
            nu, nv = geometry.detector_size

            volume_field = ti.field(dtype=ti.f32, shape=(nx, ny, nz))
            projection_field = ti.field(dtype=ti.f32, shape=(n_angles, nu, nv))
            angles_field = ti.field(dtype=ti.f32, shape=n_angles)

            volume_field.from_numpy(vol_np)
            angles_field.from_numpy(angles.detach().cpu().numpy())

            conebeam_forward_kernel(
                volume_field, projection_field, angles_field,
                geometry.detector_spacing[0], geometry.detector_spacing[1],
                geometry.detector_center[0], geometry.detector_center[1],
                geometry.source_distance, geometry.detector_distance, step_size
            )
            ti.sync()

            projection = torch.from_numpy(projection_field.to_numpy()).to(volume.device)
        return projection.unsqueeze(0).unsqueeze(0)

    @staticmethod
    def backward(ctx, grad_output):
        angles, = ctx.saved_tensors
        geometry = ctx.geometry
        with TaichiThreadSafeWrapper._lock:
            grad_np = grad_output.detach().cpu().numpy().squeeze()
            n_angles, nu, nv = grad_np.shape
            nx, ny, nz = geometry.volume_size

            projection_field = ti.field(dtype=ti.f32, shape=(n_angles, nu, nv))
            volume_field = ti.field(dtype=ti.f32, shape=(nx, ny, nz))
            angles_field = ti.field(dtype=ti.f32, shape=n_angles)

            projection_field.from_numpy(grad_np)
            angles_field.from_numpy(angles.detach().cpu().numpy())

            conebeam_backward_kernel(
                projection_field, volume_field, angles_field,
                geometry.detector_spacing[0], geometry.detector_spacing[1],
                geometry.detector_center[0], geometry.detector_center[1],
                geometry.source_distance, geometry.detector_distance
            )
            ti.sync()

            grad_volume = torch.from_numpy(volume_field.to_numpy()).to(grad_output.device)
        return grad_volume.unsqueeze(0).unsqueeze(0), None, None, None


class ConeBeamBackwardFunction(Function):
    """锥束后向投影（可微分）"""

    @staticmethod
    def forward(ctx, projection, angles, geometry):
        ctx.save_for_backward(angles)
        ctx.geometry = geometry
        with TaichiThreadSafeWrapper._lock:
            proj_np = projection.detach().cpu().numpy().squeeze()
            n_angles, nu, nv = proj_np.shape
            nx, ny, nz = geometry.volume_size

            projection_field = ti.field(dtype=ti.f32, shape=(n_angles, nu, nv))
            volume_field = ti.field(dtype=ti.f32, shape=(nx, ny, nz))
            angles_field = ti.field(dtype=ti.f32, shape=n_angles)

            projection_field.from_numpy(proj_np)
            angles_field.from_numpy(angles.cpu().numpy())

            conebeam_backward_kernel(
                projection_field, volume_field, angles_field,
                geometry.detector_spacing[0], geometry.detector_spacing[1],
                geometry.detector_center[0], geometry.detector_center[1],
                geometry.source_distance, geometry.detector_distance
            )
            ti.sync()

            volume = torch.from_numpy(volume_field.to_numpy()).to(projection.device)
        return volume.unsqueeze(0).unsqueeze(0)

    @staticmethod
    def backward(ctx, grad_output):
        angles, = ctx.saved_tensors
        geometry = ctx.geometry
        with TaichiThreadSafeWrapper._lock:
            grad_np = grad_output.detach().cpu().numpy().squeeze()
            nx, ny, nz = grad_np.shape
            n_angles = len(angles)
            nu, nv = geometry.detector_size

            volume_field = ti.field(dtype=ti.f32, shape=(nx, ny, nz))
            projection_field = ti.field(dtype=ti.f32, shape=(n_angles, nu, nv))
            angles_field = ti.field(dtype=ti.f32, shape=n_angles)

            volume_field.from_numpy(grad_np)
            angles_field.from_numpy(angles.cpu().numpy())

            conebeam_forward_kernel(
                volume_field, projection_field, angles_field,
                geometry.detector_spacing[0], geometry.detector_spacing[1],
                geometry.detector_center[0], geometry.detector_center[1],
                geometry.source_distance, geometry.detector_distance, 0.3
            )
            ti.sync()

            grad_proj = torch.from_numpy(projection_field.to_numpy()).to(grad_output.device)
        return grad_proj.unsqueeze(0).unsqueeze(0), None, None


# ==================== Projection Operators ====================

class ProjectionOperator(ABC, nn.Module):
    """投影算子基类"""

    def __init__(self, geometry: CTGeometry, step_size: float = 0.3,
                 backend: Backend = 'torch'):
        super().__init__()
        self.geometry = geometry
        self.step_size = step_size
        self.backend = backend
        self.register_buffer('angles', torch.from_numpy(geometry.angles))

    @abstractmethod
    def forward(self, image: TensorType) -> TensorType:
        """前向投影"""
        pass

    @abstractmethod
    def backward_project(self, sinogram: TensorType) -> TensorType:
        """后向投影"""
        pass

    def _prepare_input(self, data: TensorType) -> torch.Tensor:
        """准备输入数据"""
        if self.backend == 'numpy':
            data = torch.from_numpy(data)
        data = TensorUtils.ensure_batch(data, 'torch')
        return data.float()

    def _prepare_output(self, data: torch.Tensor, original_ndim: int) -> TensorType:
        """准备输出数据"""
        data = TensorUtils.remove_batch(data, original_ndim)
        if self.backend == 'numpy':
            data = data.detach().cpu().numpy()
        return data


class ParallelBeamProjector(ProjectionOperator):
    """平行束投影算子（完全可微分）"""

    def forward(self, image: TensorType) -> TensorType:
        """前向投影"""
        original_ndim = image.ndim if isinstance(image, torch.Tensor) else image.ndim
        image_tensor = self._prepare_input(image)

        TensorUtils.validate_shape(image_tensor, 4, "image")

        sinogram = ParallelForwardFunction.apply(
            image_tensor, self.angles, self.geometry, self.step_size
        )

        return self._prepare_output(sinogram, original_ndim)

    def backward_project(self, sinogram: TensorType) -> TensorType:
        """后向投影（可微分）"""
        original_ndim = sinogram.ndim if isinstance(sinogram, torch.Tensor) else sinogram.ndim
        sino_tensor = self._prepare_input(sinogram)

        TensorUtils.validate_shape(sino_tensor, 4, "sinogram")

        image = ParallelBackwardFunction.apply(
            sino_tensor, self.angles, self.geometry
        )

        return self._prepare_output(image, original_ndim)


class FanBeamProjector(ProjectionOperator):
    """扇形束投影算子（完全可微分）"""

    def forward(self, image: TensorType) -> TensorType:
        original_ndim = image.ndim if isinstance(image, torch.Tensor) else image.ndim
        image_tensor = self._prepare_input(image)

        sinogram = FanBeamForwardFunction.apply(
            image_tensor, self.angles, self.geometry, self.step_size
        )

        return self._prepare_output(sinogram, original_ndim)

    def backward_project(self, sinogram: TensorType) -> TensorType:
        original_ndim = sinogram.ndim if isinstance(sinogram, torch.Tensor) else sinogram.ndim
        sino_tensor = self._prepare_input(sinogram)

        image = FanBeamBackwardFunction.apply(
            sino_tensor, self.angles, self.geometry
        )

        return self._prepare_output(image, original_ndim)


class ConeBeamProjector(ProjectionOperator):
    """锥束投影算子（完全可微分）"""

    def forward(self, volume: TensorType) -> TensorType:
        original_ndim = volume.ndim if isinstance(volume, torch.Tensor) else volume.ndim
        volume_tensor = self._prepare_input(volume)

        # 修复：确保是5D张量 (B, C, D, H, W)
        if volume_tensor.ndim == 4:  # (B, D, H, W) or (D, H, W, C)
            if volume_tensor.shape[0] == 1:  # (1, D, H, W) -> (1, 1, D, H, W)
                volume_tensor = volume_tensor.unsqueeze(1)
            else:  # (D, H, W, C) -> (1, C, D, H, W)
                volume_tensor = volume_tensor.permute(3, 0, 1, 2).unsqueeze(0)

        TensorUtils.validate_shape(volume_tensor, 5, "volume")

        projection = ConeBeamForwardFunction.apply(
            volume_tensor, self.angles, self.geometry, self.step_size
        )

        return self._prepare_output(projection, original_ndim)

    def backward_project(self, projection: TensorType) -> TensorType:
        original_ndim = projection.ndim if isinstance(projection, torch.Tensor) else projection.ndim
        proj_tensor = self._prepare_input(projection)

        volume = ConeBeamBackwardFunction.apply(
            proj_tensor, self.angles, self.geometry
        )

        return self._prepare_output(volume, original_ndim)


# ==================== Filters ====================

class CTFilter(nn.Module):
    """CT滤波器（GPU加速）"""

    def __init__(self, filter_type: FilterType = FilterType.RAMP,
                 backend: Backend = 'torch'):
        super().__init__()
        self.filter_type = filter_type
        self.backend = backend
        self._cache = {}

    def _create_filter_kernel(self, n_det: int, det_spacing: float,
                             padded_size: int, device: torch.device) -> torch.Tensor:
        """创建滤波器核"""
        cache_key = (n_det, det_spacing, padded_size, self.filter_type, device)
        if cache_key in self._cache:
            return self._cache[cache_key]

        freq = torch.fft.fftfreq(padded_size, d=det_spacing, device=device)
        omega = 2 * np.pi * freq

        H = torch.abs(freq)

        if self.filter_type == FilterType.SHEPP_LOGAN:
            H *= torch.sinc(freq / (2 * torch.max(torch.abs(freq))))
        elif self.filter_type == FilterType.COSINE:
            H *= torch.cos(omega / (2 * torch.max(torch.abs(freq))))
        elif self.filter_type == FilterType.HAMMING:
            H *= 0.54 + 0.46 * torch.cos(omega / torch.max(torch.abs(freq)))
        elif self.filter_type == FilterType.HANN:
            H *= (1 + torch.cos(omega / torch.max(torch.abs(freq)))) / 2

        self._cache[cache_key] = H
        return H

    def forward(self, sinogram: TensorType, det_spacing: float) -> TensorType:
        """应用滤波器"""
        if self.backend == 'numpy':
            sino_torch = torch.from_numpy(sinogram)
        else:
            sino_torch = sinogram

        original_shape = sino_torch.shape
        sino_torch = TensorUtils.ensure_batch(sino_torch, 'torch')

        B, C, n_angles, n_det = sino_torch.shape
        padded_size = 2 ** int(np.ceil(np.log2(2 * n_det)))

        padded = torch.zeros(B, C, n_angles, padded_size,
                            dtype=sino_torch.dtype, device=sino_torch.device)
        padded[..., :n_det] = sino_torch

        filter_kernel = self._create_filter_kernel(
            n_det, det_spacing, padded_size, sino_torch.device
        )

        fft_sino = torch.fft.fft(padded, dim=-1)
        fft_sino = fft_sino * filter_kernel
        filtered = torch.fft.ifft(fft_sino, dim=-1).real

        result = filtered[..., :n_det]
        result = TensorUtils.remove_batch(result, len(original_shape))

        if self.backend == 'numpy':
            result = result.detach().cpu().numpy()

        return result


# ==================== Reconstruction Algorithms ====================

class ReconstructionAlgorithm(ABC, nn.Module):
    """重建算法基类"""

    def __init__(self, projector: ProjectionOperator):
        super().__init__()
        self.projector = projector
        self.geometry = projector.geometry

    @abstractmethod
    def reconstruct(self, sinogram: TensorType) -> TensorType:
        """重建"""
        pass

    def validate_compatibility(self, method: ReconstructionMethod):
        """验证算法与几何的兼容性"""
        compatible_methods = self.geometry.get_compatible_methods()
        if method not in compatible_methods:
            raise ValueError(
                f"{method.value} is not compatible with {self.geometry.get_type().value} geometry. "
                f"Compatible methods: {[m.value for m in compatible_methods]}"
            )


class AnalyticalReconstruction(ReconstructionAlgorithm):
    """解析重建基类"""

    def __init__(self, projector: ProjectionOperator,
                 filter_type: FilterType = FilterType.RAMP):
        super().__init__(projector)
        self.filter = CTFilter(filter_type, projector.backend)


class FBPReconstructor(AnalyticalReconstruction):
    """FBP重建器（2D，完全可微分）"""

    def __init__(self, projector: ProjectionOperator,
                 filter_type: FilterType = FilterType.RAMP):
        super().__init__(projector, filter_type)
        self.validate_compatibility(ReconstructionMethod.FBP)

    def reconstruct(self, sinogram: TensorType) -> TensorType:
        """FBP重建"""
        det_spacing = self.geometry.detector_spacing
        filtered_sino = self.filter(sinogram, det_spacing)
        reconstruction = self.projector.backward_project(filtered_sino)
        return reconstruction


class FDKReconstructor(AnalyticalReconstruction):
    """FDK重建器（3D锥束，完全可微分）"""

    def __init__(self, projector: ConeBeamProjector,
                 filter_type: FilterType = FilterType.RAMP):
        super().__init__(projector, filter_type)
        self.validate_compatibility(ReconstructionMethod.FDK)

    def _apply_cosine_weight(self, projection: TensorType) -> TensorType:
        """应用余弦权重"""
        if isinstance(projection, torch.Tensor):
            device = projection.device
            nu, nv = self.geometry.detector_size
            u_coords = torch.arange(nu, device=device) - self.geometry.detector_center[0]
            v_coords = torch.arange(nv, device=device) - self.geometry.detector_center[1]

            u_grid, v_grid = torch.meshgrid(u_coords, v_coords, indexing='ij')
            u_grid = u_grid * self.geometry.detector_spacing[0]
            v_grid = v_grid * self.geometry.detector_spacing[1]

            D = self.geometry.source_distance
            weight = D / torch.sqrt(D**2 + u_grid**2 + v_grid**2)

            return projection * weight.unsqueeze(0).unsqueeze(0)
        else:
            nu, nv = self.geometry.detector_size
            u_coords = np.arange(nu) - self.geometry.detector_center[0]
            v_coords = np.arange(nv) - self.geometry.detector_center[1]

            u_grid, v_grid = np.meshgrid(u_coords, v_coords, indexing='ij')
            u_grid = u_grid * self.geometry.detector_spacing[0]
            v_grid = v_grid * self.geometry.detector_spacing[1]

            D = self.geometry.source_distance
            weight = D / np.sqrt(D**2 + u_grid**2 + v_grid**2)

            return projection * weight[np.newaxis, np.newaxis, ...]

    def reconstruct(self, projection: TensorType) -> TensorType:
        """FDK重建"""
        weighted_proj = self._apply_cosine_weight(projection)
        det_spacing_u = self.geometry.detector_spacing[0]
        filtered_proj = self.filter(weighted_proj, det_spacing_u)
        reconstruction = self.projector.backward_project(filtered_proj)
        return reconstruction


class IterativeReconstruction(ReconstructionAlgorithm):
    """迭代重建基类"""

    def __init__(self, projector: ProjectionOperator, max_iterations: int = 50,
                 tolerance: float = 1e-6):
        super().__init__(projector)
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.convergence_history = []

    def _compute_data_fidelity(self, current_recon: TensorType,
                               measured_sino: TensorType) -> float:
        """计算数据保真项"""
        forward_sino = self.projector.forward(current_recon)

        if isinstance(forward_sino, torch.Tensor):
            return torch.mean((forward_sino - measured_sino) ** 2).item()
        else:
            return np.mean((forward_sino - measured_sino) ** 2)


class SARTReconstructor(IterativeReconstruction):
    """SART重建器（可微分）"""

    def __init__(self, projector: ProjectionOperator, max_iterations: int = 50,
                 relaxation: float = 1.0):
        super().__init__(projector, max_iterations)
        self.validate_compatibility(ReconstructionMethod.SART)
        self.relaxation = relaxation

    def reconstruct(self, sinogram: TensorType) -> TensorType:
        """SART重建"""
        backend = self.projector.backend

        if isinstance(self.geometry, ConeBeamGeometry):
            shape = (1, 1, *self.geometry.volume_size)
        else:
            shape = (1, 1, *self.geometry.img_size_2d)

        if backend == 'torch':
            device = sinogram.device if isinstance(sinogram, torch.Tensor) else torch.device('cpu')
            reconstruction = torch.zeros(shape, device=device)
            sinogram = TensorUtils.ensure_batch(sinogram, 'torch')
        else:
            reconstruction = np.zeros(shape, dtype=np.float32)
            sinogram = TensorUtils.ensure_batch(sinogram, 'numpy')

        n_angles = self.geometry.n_angles

        for iteration in range(self.max_iterations):
            for angle_idx in range(n_angles):
                sino_slice = sinogram[:, :, angle_idx:angle_idx+1, :]
                forward_proj = self.projector.forward(reconstruction)
                forward_slice = forward_proj[:, :, angle_idx:angle_idx+1, :]

                error = sino_slice - forward_slice
                correction = self.projector.backward_project(error)
                reconstruction += self.relaxation * correction / n_angles

            fidelity = self._compute_data_fidelity(reconstruction, sinogram)
            self.convergence_history.append(fidelity)

            if iteration > 0 and abs(self.convergence_history[-2] - fidelity) < self.tolerance:
                print(f"SART converged at iteration {iteration}")
                break

        return TensorUtils.remove_batch(reconstruction, 2)


# ==================== Main CT Simulator ====================

class CTSimulator:
    """现代化CT仿真器（完全可微分）"""

    def __init__(self,
                 geometry: CTGeometry,
                 reconstruction_method: ReconstructionMethod = ReconstructionMethod.FBP,
                 filter_type: FilterType = FilterType.RAMP,
                 step_size: float = 0.3,
                 backend: Backend = 'torch',
                 device: Optional[torch.device] = None):
        """
        Args:
            geometry: CT几何配置
            reconstruction_method: 重建方法
            filter_type: 滤波器类型
            step_size: 射线追踪步长
            backend: 计算后端
            device: PyTorch设备
        """
        self.geometry = geometry
        self.reconstruction_method = reconstruction_method
        self.backend = backend
        self.device = device or (torch.device('cuda') if torch.cuda.is_available()
                                 else torch.device('cpu'))

        self.projector = self._create_projector(step_size)
        self.reconstructor = self._create_reconstructor(filter_type)
        self.timing = {}

    def _create_projector(self, step_size: float) -> ProjectionOperator:
        """创建投影算子"""
        if isinstance(self.geometry, ParallelBeamGeometry):
            return ParallelBeamProjector(self.geometry, step_size, self.backend)
        elif isinstance(self.geometry, FanBeamGeometry):
            return FanBeamProjector(self.geometry, step_size, self.backend)
        elif isinstance(self.geometry, ConeBeamGeometry):
            return ConeBeamProjector(self.geometry, step_size, self.backend)
        else:
            raise ValueError(f"Unsupported geometry type: {type(self.geometry)}")

    def _create_reconstructor(self, filter_type: FilterType) -> ReconstructionAlgorithm:
        """创建重建器"""
        if self.reconstruction_method == ReconstructionMethod.FBP:
            if isinstance(self.geometry, ConeBeamGeometry):
                raise ValueError("FBP is not compatible with cone-beam geometry. Use FDK instead.")
            return FBPReconstructor(self.projector, filter_type)

        elif self.reconstruction_method == ReconstructionMethod.FDK:
            if not isinstance(self.geometry, ConeBeamGeometry):
                raise ValueError("FDK is only compatible with cone-beam geometry")
            return FDKReconstructor(self.projector, filter_type)

        elif self.reconstruction_method == ReconstructionMethod.SART:
            return SARTReconstructor(self.projector)

        elif self.reconstruction_method == ReconstructionMethod.OSEM:
            raise NotImplementedError("OSEM not yet implemented")

        else:
            raise ValueError(f"Unknown reconstruction method: {self.reconstruction_method}")

    def forward_project(self, image: TensorType) -> TensorType:
        """前向投影（可微分）"""
        import time
        t0 = time.time()
        sinogram = self.projector.forward(image)
        self.timing['forward_projection'] = time.time() - t0
        return sinogram

    def backward_project(self, sinogram: TensorType) -> TensorType:
        """后向投影（可微分）"""
        import time
        t0 = time.time()
        image = self.projector.backward_project(sinogram)
        self.timing['backward_projection'] = time.time() - t0
        return image

    def reconstruct(self, sinogram: TensorType) -> TensorType:
        """重建（可微分）"""
        import time
        t0 = time.time()
        reconstruction = self.reconstructor.reconstruct(sinogram)
        self.timing['reconstruction'] = time.time() - t0
        return reconstruction

    def full_pipeline(self, phantom: TensorType) -> Dict[str, TensorType]:
        """完整流程"""
        sinogram = self.forward_project(phantom)
        reconstruction = self.reconstruct(sinogram)

        return {
            'sinogram': sinogram,
            'reconstruction': reconstruction,
            'timing': self.timing
        }

    def print_timing(self):
        """打印性能统计"""
        print("\n" + "="*60)
        print("Performance Timing")
        print("="*60)
        for key, value in self.timing.items():
            print(f"{key:.<50} {value*1000:>8.2f} ms")
        print("="*60)


# ==================== Export ====================

__all__ = [
    'GeometryType', 'ReconstructionMethod', 'FilterType',
    'ParallelBeamGeometry', 'FanBeamGeometry', 'ConeBeamGeometry',
    'ParallelBeamProjector', 'FanBeamProjector', 'ConeBeamProjector',
    'FBPReconstructor', 'FDKReconstructor', 'SARTReconstructor',
    'CTSimulator', 'CTFilter', 'TensorUtils'
]
