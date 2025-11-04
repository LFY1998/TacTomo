"""
CT Simulation Framework with Optional Automatic Differentiation
===============================================================
Author: F.Liao
License: MIT
"""

import taichi as ti
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Function
from dataclasses import dataclass
from typing import Optional, Tuple, Union, List, Dict, Literal, Any
from enum import Enum
from abc import ABC, abstractmethod
import threading
import warnings

# ==================== Type Definitions ====================

TensorType = Union[np.ndarray, torch.Tensor]
Backend = Literal['numpy', 'torch']
PhysicalUnit = Literal['mm', 'cm', 'normalized']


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


# ==================== ParallelBeamGeometry ====================

@dataclass(frozen=True)
class ParallelBeamGeometry(CTGeometry):
    """平行束几何参数（向后兼容的物理单位支持）"""
    image_size: Union[int, Tuple[int, int]]
    n_angles: int
    n_detectors: int
    detector_spacing: float = 1.0
    angle_range: Tuple[float, float] = (0.0, np.pi)
    # ✅ 新增参数（有默认值，不破坏现有代码）
    pixel_size: float = 1.0  # 像素物理尺寸
    unit: PhysicalUnit = 'mm'  # 物理单位

    def __post_init__(self):
        self.validate()
        if self.pixel_size != 1.0 or self.unit != 'normalized':
            self._check_physical_consistency()

    def get_type(self) -> GeometryType:
        return GeometryType.PARALLEL

    def validate(self) -> None:
        assert self.n_angles > 0, "n_angles must be positive"
        assert self.n_detectors > 0, "n_detectors must be positive"
        assert self.detector_spacing > 0, "detector_spacing must be positive"
        assert self.angle_range[1] > self.angle_range[0], "Invalid angle range"
        assert self.pixel_size > 0, "pixel_size must be positive"

    def get_compatible_methods(self) -> List[ReconstructionMethod]:
        return [ReconstructionMethod.FBP, ReconstructionMethod.SART,
                ReconstructionMethod.OSEM, ReconstructionMethod.ADMM]

    def _check_physical_consistency(self) -> None:
        """检查物理一致性（仅在非默认参数时执行）"""
        fov = self.fov
        detector_coverage = self.n_detectors * self.detector_spacing
        max_ray_length = fov * np.sqrt(2)

        if detector_coverage < max_ray_length * 0.95:
            warnings.warn(
                f"[Physical Check] Detector coverage ({detector_coverage:.2f}{self.unit}) "
                f"< FOV diagonal ({max_ray_length:.2f}{self.unit}). "
                f"Coverage ratio: {detector_coverage / max_ray_length:.1%}.",
                UserWarning
            )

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

    # ✅ 新增物理属性（不影响现有代码）
    @property
    def fov(self) -> float:
        """视野（物理单位）"""
        if isinstance(self.image_size, int):
            return self.image_size * self.pixel_size
        return max(self.image_size) * self.pixel_size

    @property
    def fov_2d(self) -> Tuple[float, float]:
        """2D视野"""
        img_h, img_w = self.img_size_2d
        return (img_h * self.pixel_size, img_w * self.pixel_size)

    @property
    def physical_info(self) -> Dict[str, Any]:
        """物理信息摘要"""
        fov_h, fov_w = self.fov_2d
        return {
            'unit': self.unit,
            'pixel_size': f"{self.pixel_size} {self.unit}",
            'fov': f"{fov_h:.2f} × {fov_w:.2f} {self.unit}",
            'detector_spacing': f"{self.detector_spacing} {self.unit}",
            'detector_coverage': f"{self.n_detectors * self.detector_spacing:.2f} {self.unit}",
            'resolution': f"{1.0 / self.pixel_size:.2f} pixels/{self.unit}",
        }

    def print_physical_info(self) -> None:
        """打印物理信息（新增方法）"""
        info = self.physical_info
        print("\n" + "=" * 70)
        print(f"Parallel Beam Geometry - Physical Parameters")
        print("=" * 70)
        print(f"Physical Unit       : {info['unit']}")
        print(f"Image Size          : {self.img_size_2d[0]} × {self.img_size_2d[1]} pixels")
        print(f"Pixel Size          : {info['pixel_size']}")
        print(f"Field of View       : {info['fov']}")
        print(f"Resolution          : {info['resolution']}")
        print(f"Detector Elements   : {self.n_detectors}")
        print(f"Detector Spacing    : {info['detector_spacing']}")
        print(f"Detector Coverage   : {info['detector_coverage']}")
        print(f"Number of Angles    : {self.n_angles}")
        print(f"Angular Range       : {np.rad2deg(self.angle_range[0]):.1f}° - {np.rad2deg(self.angle_range[1]):.1f}°")
        print("=" * 70)


# ==================== FanBeamGeometry ====================

@dataclass(frozen=True)
class FanBeamGeometry(CTGeometry):
    """扇形束几何参数（向后兼容的物理单位支持）"""
    image_size: Union[int, Tuple[int, int]]
    n_angles: int
    n_detectors: int
    source_distance: float
    detector_distance: float
    detector_spacing: float = 1.0
    angle_range: Tuple[float, float] = (0.0, 2 * np.pi)
    # ✅ 新增参数
    pixel_size: float = 1.0
    unit: PhysicalUnit = 'mm'

    def __post_init__(self):
        self.validate()
        if self.pixel_size != 1.0 or self.unit != 'normalized':
            self._check_physical_consistency()

    def get_type(self) -> GeometryType:
        return GeometryType.FANBEAM

    def validate(self) -> None:
        assert self.n_angles > 0, "n_angles must be positive"
        assert self.n_detectors > 0, "n_detectors must be positive"
        assert self.source_distance > 0, "source_distance must be positive"
        assert self.detector_distance > 0, "detector_distance must be positive"
        assert self.detector_spacing > 0, "detector_spacing must be positive"
        assert self.pixel_size > 0, "pixel_size must be positive"

    def get_compatible_methods(self) -> List[ReconstructionMethod]:
        return [ReconstructionMethod.FBP, ReconstructionMethod.SART,
                ReconstructionMethod.OSEM]

    def _check_physical_consistency(self) -> None:
        fov = self.fov
        max_fan_angle = np.arctan(
            (self.n_detectors * self.detector_spacing / 2) /
            (self.source_distance + self.detector_distance)
        )
        max_inscribed_fov = 2 * self.source_distance * np.sin(max_fan_angle)

        if fov > max_inscribed_fov * 0.95:
            warnings.warn(
                f"[Physical Check] FOV ({fov:.2f}{self.unit}) exceeds inscribed circle "
                f"({max_inscribed_fov:.2f}{self.unit}).",
                UserWarning
            )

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

    @property
    def fov(self) -> float:
        if isinstance(self.image_size, int):
            return self.image_size * self.pixel_size
        return max(self.image_size) * self.pixel_size

    @property
    def fov_2d(self) -> Tuple[float, float]:
        img_h, img_w = self.img_size_2d
        return (img_h * self.pixel_size, img_w * self.pixel_size)

    @property
    def fan_angle(self) -> float:
        """扇角（弧度）"""
        return 2 * np.arctan(
            (self.n_detectors * self.detector_spacing / 2) /
            (self.source_distance + self.detector_distance)
        )

    @property
    def physical_info(self) -> Dict[str, Any]:
        fov_h, fov_w = self.fov_2d
        return {
            'unit': self.unit,
            'pixel_size': f"{self.pixel_size} {self.unit}",
            'fov': f"{fov_h:.2f} × {fov_w:.2f} {self.unit}",
            'source_distance': f"{self.source_distance} {self.unit}",
            'detector_distance': f"{self.detector_distance} {self.unit}",
            'sid': f"{self.source_distance + self.detector_distance} {self.unit}",
            'magnification': f"{self.magnification:.3f}",
            'fan_angle': f"{np.rad2deg(self.fan_angle):.2f}°",
        }

    def print_physical_info(self) -> None:
        info = self.physical_info
        print("\n" + "=" * 70)
        print(f"Fan Beam Geometry - Physical Parameters")
        print("=" * 70)
        print(f"Physical Unit       : {info['unit']}")
        print(f"Image Size          : {self.img_size_2d[0]} × {self.img_size_2d[1]} pixels")
        print(f"Pixel Size          : {info['pixel_size']}")
        print(f"Field of View       : {info['fov']}")
        print(f"Source Distance     : {info['source_distance']}")
        print(f"Detector Distance   : {info['detector_distance']}")
        print(f"SID                 : {info['sid']}")
        print(f"Magnification       : {info['magnification']}")
        print(f"Fan Angle           : {info['fan_angle']}")
        print(f"Detector Elements   : {self.n_detectors}")
        print(f"Detector Spacing    : {self.detector_spacing} {self.unit}")
        print("=" * 70)


# ==================== ConeBeamGeometry ====================

@dataclass(frozen=True)
class ConeBeamGeometry(CTGeometry):
    """锥束几何参数（向后兼容的物理单位支持）"""
    volume_size: Tuple[int, int, int]
    n_angles: int
    detector_size: Tuple[int, int]
    detector_spacing: Tuple[float, float]
    source_distance: float
    detector_distance: float
    angle_range: Tuple[float, float] = (0.0, 2 * np.pi)
    # ✅ 新增参数
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    unit: PhysicalUnit = 'mm'

    def __post_init__(self):
        self.validate()
        if any(v != 1.0 for v in self.voxel_size) or self.unit != 'normalized':
            self._check_physical_consistency()

    def get_type(self) -> GeometryType:
        return GeometryType.CONEBEAM

    def validate(self) -> None:
        assert all(s > 0 for s in self.volume_size), "volume_size must be positive"
        assert self.n_angles > 0, "n_angles must be positive"
        assert all(s > 0 for s in self.detector_size), "detector_size must be positive"
        assert all(s > 0 for s in self.detector_spacing), "detector_spacing must be positive"
        assert self.source_distance > 0, "source_distance must be positive"
        assert self.detector_distance > 0, "detector_distance must be positive"
        assert all(v > 0 for v in self.voxel_size), "voxel_size must be positive"

    def get_compatible_methods(self) -> List[ReconstructionMethod]:
        return [ReconstructionMethod.FDK, ReconstructionMethod.SART]

    def _check_physical_consistency(self) -> None:
        fov = self.fov
        det_coverage_u = self.detector_size[0] * self.detector_spacing[0]
        max_inscribed = 2 * self.source_distance * np.tan(
            np.arctan(det_coverage_u / (2 * (self.source_distance + self.detector_distance)))
        )

        if fov[0] > max_inscribed * 0.95 or fov[1] > max_inscribed * 0.95:
            warnings.warn(
                f"[Physical Check] FOV ({fov[0]:.1f}×{fov[1]:.1f}{self.unit}) "
                f"may exceed coverage (max: {max_inscribed:.1f}{self.unit}).",
                UserWarning
            )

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

    @property
    def fov(self) -> Tuple[float, float, float]:
        """3D视野"""
        return (
            self.volume_size[0] * self.voxel_size[0],
            self.volume_size[1] * self.voxel_size[1],
            self.volume_size[2] * self.voxel_size[2]
        )

    @property
    def cone_angle(self) -> Tuple[float, float]:
        """锥角 (u, v) 弧度"""
        angle_u = 2 * np.arctan(
            (self.detector_size[0] * self.detector_spacing[0] / 2) /
            (self.source_distance + self.detector_distance)
        )
        angle_v = 2 * np.arctan(
            (self.detector_size[1] * self.detector_spacing[1] / 2) /
            (self.source_distance + self.detector_distance)
        )
        return (angle_u, angle_v)

    @property
    def physical_info(self) -> Dict[str, Any]:
        fov = self.fov
        cone_u, cone_v = self.cone_angle
        return {
            'unit': self.unit,
            'voxel_size': f"{self.voxel_size[0]}×{self.voxel_size[1]}×{self.voxel_size[2]} {self.unit}³",
            'fov': f"{fov[0]:.1f}×{fov[1]:.1f}×{fov[2]:.1f} {self.unit}³",
            'cone_angle': f"{np.rad2deg(cone_u):.2f}° × {np.rad2deg(cone_v):.2f}°",
            'sid': f"{self.source_distance + self.detector_distance} {self.unit}",
        }

    def print_physical_info(self) -> None:
        info = self.physical_info
        print("\n" + "=" * 70)
        print(f"Cone Beam Geometry - Physical Parameters")
        print("=" * 70)
        print(f"Physical Unit       : {info['unit']}")
        print(f"Volume Size         : {self.volume_size[0]}×{self.volume_size[1]}×{self.volume_size[2]} voxels")
        print(f"Voxel Size          : {info['voxel_size']}")
        print(f"Field of View       : {info['fov']}")
        print(f"SID                 : {info['sid']}")
        print(f"Cone Angle          : {info['cone_angle']}")
        print(f"Detector Size       : {self.detector_size[0]}×{self.detector_size[1]}")
        print(f"Detector Spacing    : {self.detector_spacing[0]}×{self.detector_spacing[1]} {self.unit}²")
        print("=" * 70)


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
        """确保有batch维度"""
        if isinstance(data, torch.Tensor):
            ndim = data.ndim
            if ndim == 2:
                return data.unsqueeze(0).unsqueeze(0)
            elif ndim == 3:
                if data.shape[0] < 10:
                    return data.unsqueeze(0)
                else:
                    return data.unsqueeze(0).unsqueeze(0)
            elif ndim == 4:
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
        """移除batch维度"""
        if isinstance(data, torch.Tensor):
            if original_ndim == 2:
                return data.squeeze(0).squeeze(0)
            elif original_ndim == 3:
                if data.ndim == 5:
                    return data.squeeze(0).squeeze(0)
                elif data.ndim == 4:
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

ti.init(arch=ti.cuda, default_fp=ti.f32)


# ==================== 完全替换 parallel_forward_kernel ====================

@ti.kernel
def parallel_forward_kernel(
        image: ti.template(),
        sinogram: ti.template(),
        angles: ti.template(),
        det_spacing: ti.f32,
        det_center: ti.f32,
        step_size: ti.f32,
        pixel_size: ti.f32  # ✅ 新增（默认值保持兼容）
):
    """平行束前向投影 - 支持物理单位"""
    n_angles = angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    half_size = img_size * pixel_size * 0.5  # ✅ 使用物理尺寸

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

                # ✅ 物理坐标转像素坐标
                x_phys = start_x + s * ray_dir_x
                y_phys = start_y + s * ray_dir_y
                x = (x_phys + half_size) / pixel_size
                y = (y_phys + half_size) / pixel_size

                if 0 <= x < img_size - 1 and 0 <= y < img_size - 1:
                    x0, y0 = int(ti.floor(x)), int(ti.floor(y))
                    fx, fy = x - x0, y - y0

                    v = (image[y0, x0] * (1 - fx) * (1 - fy) +
                         image[y0, x0 + 1] * fx * (1 - fy) +
                         image[y0 + 1, x0] * (1 - fx) * fy +
                         image[y0 + 1, x0 + 1] * fx * fy)
                    sum_val += v

        sinogram[angle_idx, det_idx] = sum_val * step_size


# ==================== 完全替换 parallel_backward_kernel ====================

@ti.kernel
def parallel_backward_kernel(
        sinogram: ti.template(),
        image: ti.template(),
        angles: ti.template(),
        det_spacing: ti.f32,
        det_center: ti.f32,
        pixel_size: ti.f32  # ✅ 新增
):
    """平行束后向投影 - 支持物理单位"""
    n_angles = angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    half_size = img_size * pixel_size * 0.5

    for x, y in ti.ndrange(img_size, img_size):
        # ✅ 像素坐标转物理坐标
        pixel_x = (x - img_size * 0.5) * pixel_size
        pixel_y = (y - img_size * 0.5) * pixel_size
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


# ==================== 完全替换 fanbeam_forward_kernel ====================

@ti.kernel
def fanbeam_forward_kernel(
        image: ti.template(),
        sinogram: ti.template(),
        angles: ti.template(),
        det_spacing: ti.f32,
        det_center: ti.f32,
        source_dist: ti.f32,
        detector_dist: ti.f32,
        step_size: ti.f32,
        pixel_size: ti.f32  # ✅ 新增
):
    """扇形束前向投影 - 支持物理单位"""
    n_angles = angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    half_size = img_size * pixel_size * 0.5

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
        ray_length = ti.sqrt(ray_dir_x ** 2 + ray_dir_y ** 2)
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

                x_phys = source_x + s * ray_dir_x
                y_phys = source_y + s * ray_dir_y
                x = (x_phys + half_size) / pixel_size
                y = (y_phys + half_size) / pixel_size

                if 0 <= x < img_size - 1 and 0 <= y < img_size - 1:
                    x0, y0 = int(ti.floor(x)), int(ti.floor(y))
                    fx, fy = x - x0, y - y0

                    v = (image[y0, x0] * (1 - fx) * (1 - fy) +
                         image[y0, x0 + 1] * fx * (1 - fy) +
                         image[y0 + 1, x0] * (1 - fx) * fy +
                         image[y0 + 1, x0 + 1] * fx * fy)
                    sum_val += v

        sinogram[angle_idx, det_idx] = sum_val * step_size


# ==================== 完全替换 fanbeam_backward_kernel ====================

@ti.kernel
def fanbeam_backward_kernel(
        sinogram: ti.template(),
        image: ti.template(),
        angles: ti.template(),
        det_spacing: ti.f32,
        det_center: ti.f32,
        source_dist: ti.f32,
        detector_dist: ti.f32,
        pixel_size: ti.f32  # ✅ 新增
):
    """扇形束后向投影 - 支持物理单位"""
    n_angles = angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    half_size = img_size * pixel_size * 0.5

    for x, y in ti.ndrange(img_size, img_size):
        pixel_x = (x - img_size * 0.5) * pixel_size
        pixel_y = (y - img_size * 0.5) * pixel_size
        sum_val = 0.0

        for angle_idx in range(n_angles):
            angle = angles[angle_idx]
            cos_a, sin_a = ti.cos(angle), ti.sin(angle)

            source_x = -source_dist * cos_a
            source_y = -source_dist * sin_a

            dx = pixel_x - source_x
            dy = pixel_y - source_y

            ray_length = ti.sqrt(dx ** 2 + dy ** 2)
            ray_dir_x = dx / ray_length
            ray_dir_y = dy / ray_length

            det_center_x = detector_dist * cos_a
            det_center_y = detector_dist * sin_a

            numerator = (det_center_x - source_x) * cos_a + (det_center_y - source_y) * sin_a
            denominator = ray_dir_x * cos_a + ray_dir_y * sin_a

            if ti.abs(denominator) > 1e-6:
                t = numerator / denominator
                if t > 0:
                    intersect_x = source_x + t * ray_dir_x
                    intersect_y = source_y + t * ray_dir_y

                    offset_x = intersect_x - det_center_x
                    offset_y = intersect_y - det_center_y

                    det_pos = (-offset_x * sin_a + offset_y * cos_a) / det_spacing + det_center

                    if 0 <= det_pos < n_det - 1:
                        det_idx0 = int(ti.floor(det_pos))
                        frac = det_pos - det_idx0

                        v = (sinogram[angle_idx, det_idx0] * (1 - frac) +
                             sinogram[angle_idx, det_idx0 + 1] * frac)

                        weight = (source_dist / ray_length) ** 2
                        sum_val += v * weight

        angle_increment = (angles[n_angles - 1] - angles[0]) / (n_angles - 1)
        image[y, x] = sum_val * angle_increment


# ==================== 完全替换 conebeam_forward_kernel ====================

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
        step_size: ti.f32,
        voxel_size_x: ti.f32,  # ✅ 新增
        voxel_size_y: ti.f32,
        voxel_size_z: ti.f32
):
    """锥束前向投影 - 支持物理单位"""
    n_angles = angles.shape[0]
    nu, nv = projection.shape[1], projection.shape[2]
    nx, ny, nz = volume.shape
    half_x = nx * voxel_size_x * 0.5
    half_y = ny * voxel_size_y * 0.5
    half_z = nz * voxel_size_z * 0.5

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
        ray_length = ti.sqrt(ray_dir_x ** 2 + ray_dir_y ** 2 + ray_dir_z ** 2)
        ray_dir_x /= ray_length
        ray_dir_y /= ray_length
        ray_dir_z /= ray_length

        t_min, t_max = 0.0, ray_length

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

                x_phys = source_x + s * ray_dir_x
                y_phys = source_y + s * ray_dir_y
                z_phys = source_z + s * ray_dir_z

                x = (x_phys + half_x) / voxel_size_x
                y = (y_phys + half_y) / voxel_size_y
                z = (z_phys + half_z) / voxel_size_z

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


# ==================== 完全替换 conebeam_backward_kernel ====================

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
        detector_dist: ti.f32,
        voxel_size_x: ti.f32,
        voxel_size_y: ti.f32,
        voxel_size_z: ti.f32
):
    """锥束后向投影 - 支持物理单位（FDK 标准）"""
    n_angles = angles.shape[0]
    nu, nv = projection.shape[1], projection.shape[2]
    nx, ny, nz = volume.shape
    half_x = nx * voxel_size_x * 0.5
    half_y = ny * voxel_size_y * 0.5
    half_z = nz * voxel_size_z * 0.5

    SID = source_dist + detector_dist  # ✅ 使用 SID

    for x, y, z in ti.ndrange(nx, ny, nz):
        sum_val = 0.0

        voxel_x = (x - nx * 0.5) * voxel_size_x
        voxel_y = (y - ny * 0.5) * voxel_size_y
        voxel_z = (z - nz * 0.5) * voxel_size_z

        for angle_idx in range(n_angles):
            angle = angles[angle_idx]
            cos_a, sin_a = ti.cos(angle), ti.sin(angle)

            source_x = -source_dist * cos_a
            source_y = -source_dist * sin_a
            source_z = 0.0

            dx = voxel_x - source_x
            dy = voxel_y - source_y
            dz = voxel_z - source_z

            ray_length = ti.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

            if ray_length > 1e-6:
                ray_dir_x = dx / ray_length
                ray_dir_y = dy / ray_length
                ray_dir_z = dz / ray_length

                det_center_x = detector_dist * cos_a
                det_center_y = detector_dist * sin_a

                numerator = (det_center_x - source_x) * cos_a + (det_center_y - source_y) * sin_a
                denominator = ray_dir_x * cos_a + ray_dir_y * sin_a

                if ti.abs(denominator) > 1e-6:
                    t = numerator / denominator
                    if t > 0:
                        intersect_x = source_x + t * ray_dir_x
                        intersect_y = source_y + t * ray_dir_y
                        intersect_z = source_z + t * ray_dir_z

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

                            # ✅ FDK 标准权重
                            U = (u_pos - det_center_u) * det_spacing_u

                            # 余弦权重（只在 U 方向）
                            cosine_weight = SID / ti.sqrt(SID ** 2 + U ** 2)

                            # 距离加权
                            distance_weight = (SID / ray_length) ** 2

                            # 组合权重
                            weight = cosine_weight * distance_weight

                            sum_val += p * weight

        angle_increment = (angles[n_angles - 1] - angles[0]) / (n_angles - 1)
        volume[x, y, z] = sum_val * angle_increment


# ==================== Field Manager (With Caching) ====================

from typing import Dict, Tuple, Any  # ✓ 添加 Any


class TaichiFieldManager:
    """Taichi Field 管理器 - 支持缓存"""
    _fields_cache: Dict[Tuple, Tuple[ti.Field, Any]] = {}
    _lock = threading.Lock()
    _enable_cache: bool = True

    @staticmethod
    def set_cache_mode(enable: bool):
        """设置缓存模式"""
        TaichiFieldManager._enable_cache = enable
        if not enable:
            TaichiFieldManager.clear_cache()

    @staticmethod
    def get_field(shape: tuple, dtype=ti.f32, key_prefix: str = "field"):
        """获取或创建 field - 修复版"""
        with TaichiFieldManager._lock:
            cache_key = (key_prefix, shape, dtype)

            if TaichiFieldManager._enable_cache and cache_key in TaichiFieldManager._fields_cache:
                return TaichiFieldManager._fields_cache[cache_key][0]  # ✅ 返回 field

            # 创建新 field
            builder = ti.FieldsBuilder()
            field = ti.field(dtype=dtype)
            builder.dense(ti.axes(*range(len(shape))), shape).place(field)
            snode_tree = builder.finalize()

            if TaichiFieldManager._enable_cache:
                TaichiFieldManager._fields_cache[cache_key] = (field, snode_tree)

            # ✅ 始终返回 field（不是 tuple）
            return field

    @staticmethod
    def clear_cache():
        """清空缓存"""
        with TaichiFieldManager._lock:
            for field, snode_tree in TaichiFieldManager._fields_cache.values():
                try:
                    snode_tree.destroy()
                except:
                    pass
            TaichiFieldManager._fields_cache.clear()


class TaichiMainThreadExecutor:
    """确保 Taichi 在主线程执行（仅梯度模式需要）"""
    _main_thread_id = threading.current_thread().ident
    _lock = threading.Lock()

    @staticmethod
    def is_main_thread():
        return threading.current_thread().ident == TaichiMainThreadExecutor._main_thread_id

    @staticmethod
    def execute(func, *args, **kwargs):
        """执行 Taichi 函数（梯度模式下检查线程）"""
        if not TaichiMainThreadExecutor.is_main_thread():
            raise RuntimeError(
                "Taichi kernels must be called from the main thread during gradient computation. "
                "This is a PyTorch autograd limitation."
            )

        with TaichiMainThreadExecutor._lock:
            result = func(*args, **kwargs)
            ti.sync()
        return result

    # ==================== PyTorch Autograd Functions (Gradient Mode) ====================


class ParallelForwardFunction(Function):
    """平行束前向投影（可微分）- 修复版"""

    @staticmethod
    def forward(ctx, image, angles, geometry, step_size):
        ctx.save_for_backward(angles)
        ctx.geometry = geometry
        ctx.step_size = step_size
        ctx.original_shape = image.shape

        img_np = image.detach().cpu().numpy().squeeze()
        img_size = img_np.shape[0]
        n_angles = len(angles)
        n_det = geometry.n_detectors

        # ✓ 使用非缓存模式（梯度计算时）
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

        TaichiMainThreadExecutor.execute(
            parallel_forward_kernel,
            image_field, sinogram_field, angles_field,
            geometry.detector_spacing, geometry.detector_center,
            step_size, geometry.pixel_size  # ✅ 添加
        )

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

        TaichiMainThreadExecutor.execute(
            parallel_backward_kernel,
            sinogram_field, image_field, angles_field,
            geometry.detector_spacing, geometry.detector_center, geometry.pixel_size
        )

        grad_image_np = image_field.to_numpy()
        snode_tree.destroy()

        grad_image = torch.from_numpy(grad_image_np).to(grad_output.device)

        # ✓ 修复：根据原始形状返回
        if len(ctx.original_shape) == 2:
            return grad_image, None, None, None
        else:
            return grad_image.unsqueeze(0).unsqueeze(0), None, None, None


class ParallelBackwardFunction(Function):
    """平行束后向投影（可微分）- 修复版"""

    @staticmethod
    def forward(ctx, sinogram, angles, geometry, step_size):  # ✅ 新增 step_size 参数
        ctx.save_for_backward(angles)
        ctx.geometry = geometry
        ctx.step_size = step_size  # ✅ 保存 step_size
        ctx.original_shape = sinogram.shape

        sino_np = sinogram.detach().cpu().numpy().squeeze()
        n_angles, n_det = sino_np.shape
        img_size = geometry.img_size_2d[0]

        builder = ti.FieldsBuilder()
        sinogram_field = ti.field(dtype=ti.f32)
        image_field = ti.field(dtype=ti.f32)
        angles_field = ti.field(dtype=ti.f32)

        builder.dense(ti.ij, (n_angles, n_det)).place(sinogram_field)
        builder.dense(ti.ij, (img_size, img_size)).place(image_field)
        builder.dense(ti.i, n_angles).place(angles_field)

        snode_tree = builder.finalize()

        sinogram_field.from_numpy(sino_np)
        angles_field.from_numpy(angles.cpu().numpy())

        TaichiMainThreadExecutor.execute(
            parallel_backward_kernel,
            sinogram_field, image_field, angles_field,
            geometry.detector_spacing, geometry.detector_center, geometry.pixel_size
        )

        image_np = image_field.to_numpy()
        snode_tree.destroy()

        image = torch.from_numpy(image_np).to(sinogram.device)
        return image.unsqueeze(0).unsqueeze(0)

    @staticmethod
    def backward(ctx, grad_output):
        angles, = ctx.saved_tensors
        geometry = ctx.geometry
        step_size = ctx.step_size  # ✅ 取出 step_size

        grad_np = grad_output.detach().cpu().numpy().squeeze()
        img_size = grad_np.shape[0]
        n_angles = len(angles)
        n_det = geometry.n_detectors

        builder = ti.FieldsBuilder()
        image_field = ti.field(dtype=ti.f32)
        sinogram_field = ti.field(dtype=ti.f32)
        angles_field = ti.field(dtype=ti.f32)

        builder.dense(ti.ij, (img_size, img_size)).place(image_field)
        builder.dense(ti.ij, (n_angles, n_det)).place(sinogram_field)
        builder.dense(ti.i, n_angles).place(angles_field)

        snode_tree = builder.finalize()

        image_field.from_numpy(grad_np)
        angles_field.from_numpy(angles.cpu().numpy())

        TaichiMainThreadExecutor.execute(
            parallel_forward_kernel,
            image_field, sinogram_field, angles_field,
            geometry.detector_spacing, geometry.detector_center,
            step_size, geometry.pixel_size  # ✅ 使用正确的 step_size
        )

        grad_sino_np = sinogram_field.to_numpy()
        snode_tree.destroy()

        grad_sino = torch.from_numpy(grad_sino_np).to(grad_output.device)

        if len(ctx.original_shape) == 2:
            return grad_sino, None, None, None  # ✅ 新增第4个 None（对应 step_size）
        else:
            return grad_sino.unsqueeze(0).unsqueeze(0), None, None, None


class FanBeamForwardFunction(Function):
    """扇形束前向投影（可微分）- 修复版"""

    @staticmethod
    def forward(ctx, image, angles, geometry, step_size):
        ctx.save_for_backward(angles)
        ctx.geometry = geometry
        ctx.step_size = step_size
        ctx.original_shape = image.shape

        img_np = image.detach().cpu().numpy().squeeze()
        img_size = img_np.shape[0]
        n_angles = len(angles)
        n_det = geometry.n_detectors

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

        TaichiMainThreadExecutor.execute(
            fanbeam_forward_kernel,
            image_field, sinogram_field, angles_field,
            geometry.detector_spacing, geometry.detector_center,
            geometry.source_distance, geometry.detector_distance, step_size, geometry.pixel_size
        )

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

        TaichiMainThreadExecutor.execute(
            fanbeam_backward_kernel,
            sinogram_field, image_field, angles_field,
            geometry.detector_spacing, geometry.detector_center,
            geometry.source_distance, geometry.detector_distance, geometry.pixel_size
        )

        grad_image_np = image_field.to_numpy()
        snode_tree.destroy()

        grad_image = torch.from_numpy(grad_image_np).to(grad_output.device)

        if len(ctx.original_shape) == 2:
            return grad_image, None, None, None
        else:
            return grad_image.unsqueeze(0).unsqueeze(0), None, None, None


class FanBeamBackwardFunction(Function):
    """扇形束后向投影（可微分）- 修复版"""

    @staticmethod
    def forward(ctx, sinogram, angles, geometry, step_size):  # ✅ 新增 step_size
        ctx.save_for_backward(angles)
        ctx.geometry = geometry
        ctx.step_size = step_size  # ✅ 保存
        ctx.original_shape = sinogram.shape

        sino_np = sinogram.detach().cpu().numpy().squeeze()
        n_angles, n_det = sino_np.shape
        img_size = geometry.img_size_2d[0]

        builder = ti.FieldsBuilder()
        sinogram_field = ti.field(dtype=ti.f32)
        image_field = ti.field(dtype=ti.f32)
        angles_field = ti.field(dtype=ti.f32)

        builder.dense(ti.ij, (n_angles, n_det)).place(sinogram_field)
        builder.dense(ti.ij, (img_size, img_size)).place(image_field)
        builder.dense(ti.i, n_angles).place(angles_field)

        snode_tree = builder.finalize()

        sinogram_field.from_numpy(sino_np)
        angles_field.from_numpy(angles.cpu().numpy())

        TaichiMainThreadExecutor.execute(
            fanbeam_backward_kernel,
            sinogram_field, image_field, angles_field,
            geometry.detector_spacing, geometry.detector_center,
            geometry.source_distance, geometry.detector_distance, geometry.pixel_size
        )

        image_np = image_field.to_numpy()
        snode_tree.destroy()

        image = torch.from_numpy(image_np).to(sinogram.device)
        return image.unsqueeze(0).unsqueeze(0)

    @staticmethod
    def backward(ctx, grad_output):
        angles, = ctx.saved_tensors
        geometry = ctx.geometry
        step_size = ctx.step_size  # ✅ 取出

        grad_np = grad_output.detach().cpu().numpy().squeeze()
        img_size = grad_np.shape[0]
        n_angles = len(angles)
        n_det = geometry.n_detectors

        builder = ti.FieldsBuilder()
        image_field = ti.field(dtype=ti.f32)
        sinogram_field = ti.field(dtype=ti.f32)
        angles_field = ti.field(dtype=ti.f32)

        builder.dense(ti.ij, (img_size, img_size)).place(image_field)
        builder.dense(ti.ij, (n_angles, n_det)).place(sinogram_field)
        builder.dense(ti.i, n_angles).place(angles_field)

        snode_tree = builder.finalize()

        image_field.from_numpy(grad_np)
        angles_field.from_numpy(angles.cpu().numpy())

        TaichiMainThreadExecutor.execute(
            fanbeam_forward_kernel,
            image_field, sinogram_field, angles_field,
            geometry.detector_spacing, geometry.detector_center,
            geometry.source_distance, geometry.detector_distance,
            step_size, geometry.pixel_size  # ✅ 使用正确的 step_size
        )

        grad_sino_np = sinogram_field.to_numpy()
        snode_tree.destroy()

        grad_sino = torch.from_numpy(grad_sino_np).to(grad_output.device)

        if len(ctx.original_shape) == 2:
            return grad_sino, None, None, None  # ✅ 4个返回值
        else:
            return grad_sino.unsqueeze(0).unsqueeze(0), None, None, None


class ConeBeamForwardFunction(Function):
    """锥束前向投影（可微分）- 修复版"""

    @staticmethod
    def forward(ctx, volume, angles, geometry, step_size):
        ctx.save_for_backward(angles)
        ctx.geometry = geometry
        ctx.step_size = step_size
        ctx.original_shape = volume.shape

        vol_np = volume.detach().cpu().numpy().squeeze()
        nx, ny, nz = vol_np.shape
        n_angles = len(angles)
        nu, nv = geometry.detector_size

        builder = ti.FieldsBuilder()
        volume_field = ti.field(dtype=ti.f32)
        projection_field = ti.field(dtype=ti.f32)
        angles_field = ti.field(dtype=ti.f32)

        builder.dense(ti.ijk, (nx, ny, nz)).place(volume_field)
        builder.dense(ti.ijk, (n_angles, nu, nv)).place(projection_field)
        builder.dense(ti.i, n_angles).place(angles_field)

        snode_tree = builder.finalize()

        volume_field.from_numpy(vol_np)
        angles_field.from_numpy(angles.detach().cpu().numpy())

        TaichiMainThreadExecutor.execute(
            conebeam_forward_kernel,
            volume_field, projection_field, angles_field,
            geometry.detector_spacing[0], geometry.detector_spacing[1],
            geometry.detector_center[0], geometry.detector_center[1],
            geometry.source_distance, geometry.detector_distance, step_size,
            geometry.voxel_size[0], geometry.voxel_size[1], geometry.voxel_size[2]
        )

        projection_np = projection_field.to_numpy()
        snode_tree.destroy()

        projection = torch.from_numpy(projection_np).to(volume.device)
        return projection.unsqueeze(0).unsqueeze(0)

    @staticmethod
    def backward(ctx, grad_output):
        angles, = ctx.saved_tensors
        geometry = ctx.geometry

        grad_np = grad_output.detach().cpu().numpy().squeeze()
        n_angles, nu, nv = grad_np.shape
        nx, ny, nz = geometry.volume_size

        builder = ti.FieldsBuilder()
        projection_field = ti.field(dtype=ti.f32)
        volume_field = ti.field(dtype=ti.f32)
        angles_field = ti.field(dtype=ti.f32)

        builder.dense(ti.ijk, (n_angles, nu, nv)).place(projection_field)
        builder.dense(ti.ijk, (nx, ny, nz)).place(volume_field)
        builder.dense(ti.i, n_angles).place(angles_field)

        snode_tree = builder.finalize()

        projection_field.from_numpy(grad_np)
        angles_field.from_numpy(angles.detach().cpu().numpy())

        TaichiMainThreadExecutor.execute(
            conebeam_backward_kernel,
            projection_field, volume_field, angles_field,
            geometry.detector_spacing[0], geometry.detector_spacing[1],
            geometry.detector_center[0], geometry.detector_center[1],
            geometry.source_distance, geometry.detector_distance,
            geometry.voxel_size[0], geometry.voxel_size[1], geometry.voxel_size[2]
        )

        grad_volume_np = volume_field.to_numpy()
        snode_tree.destroy()

        grad_volume = torch.from_numpy(grad_volume_np).to(grad_output.device)

        if len(ctx.original_shape) == 3:
            return grad_volume, None, None, None
        else:
            return grad_volume.unsqueeze(0).unsqueeze(0), None, None, None


class ConeBeamBackwardFunction(Function):
    """锥束后向投影（可微分）- 修复版"""

    @staticmethod
    def forward(ctx, projection, angles, geometry, step_size):  # ✅ 新增 step_size
        ctx.save_for_backward(angles)
        ctx.geometry = geometry
        ctx.step_size = step_size  # ✅ 保存
        ctx.original_shape = projection.shape

        proj_np = projection.detach().cpu().numpy().squeeze()
        n_angles, nu, nv = proj_np.shape
        nx, ny, nz = geometry.volume_size

        builder = ti.FieldsBuilder()
        projection_field = ti.field(dtype=ti.f32)
        volume_field = ti.field(dtype=ti.f32)
        angles_field = ti.field(dtype=ti.f32)

        builder.dense(ti.ijk, (n_angles, nu, nv)).place(projection_field)
        builder.dense(ti.ijk, (nx, ny, nz)).place(volume_field)
        builder.dense(ti.i, n_angles).place(angles_field)

        snode_tree = builder.finalize()

        projection_field.from_numpy(proj_np)
        angles_field.from_numpy(angles.cpu().numpy())

        TaichiMainThreadExecutor.execute(
            conebeam_backward_kernel,
            projection_field, volume_field, angles_field,
            geometry.detector_spacing[0], geometry.detector_spacing[1],
            geometry.detector_center[0], geometry.detector_center[1],
            geometry.source_distance, geometry.detector_distance,
            geometry.voxel_size[0], geometry.voxel_size[1], geometry.voxel_size[2]
        )

        volume_np = volume_field.to_numpy()
        snode_tree.destroy()

        volume = torch.from_numpy(volume_np).to(projection.device)
        return volume.unsqueeze(0).unsqueeze(0)

    @staticmethod
    def backward(ctx, grad_output):
        angles, = ctx.saved_tensors
        geometry = ctx.geometry
        step_size = ctx.step_size  # ✅ 取出

        grad_np = grad_output.detach().cpu().numpy().squeeze()
        nx, ny, nz = grad_np.shape
        n_angles = len(angles)
        nu, nv = geometry.detector_size

        builder = ti.FieldsBuilder()
        volume_field = ti.field(dtype=ti.f32)
        projection_field = ti.field(dtype=ti.f32)
        angles_field = ti.field(dtype=ti.f32)

        builder.dense(ti.ijk, (nx, ny, nz)).place(volume_field)
        builder.dense(ti.ijk, (n_angles, nu, nv)).place(projection_field)
        builder.dense(ti.i, n_angles).place(angles_field)

        snode_tree = builder.finalize()

        volume_field.from_numpy(grad_np)
        angles_field.from_numpy(angles.cpu().numpy())

        TaichiMainThreadExecutor.execute(
            conebeam_forward_kernel,
            volume_field, projection_field, angles_field,
            geometry.detector_spacing[0], geometry.detector_spacing[1],
            geometry.detector_center[0], geometry.detector_center[1],
            geometry.source_distance, geometry.detector_distance,
            step_size,  # ✅ 使用正确的 step_size
            geometry.voxel_size[0], geometry.voxel_size[1], geometry.voxel_size[2]
        )

        grad_proj_np = projection_field.to_numpy()
        snode_tree.destroy()

        grad_proj = torch.from_numpy(grad_proj_np).to(grad_output.device)

        if len(ctx.original_shape) == 3:
            return grad_proj, None, None, None  # ✅ 4个返回值
        else:
            return grad_proj.unsqueeze(0).unsqueeze(0), None, None, None


class ProjectionOperator(ABC, nn.Module):
    """投影算子基类"""

    def __init__(self, geometry: CTGeometry, step_size: float = 0.3,
                 backend: Backend = 'torch', grad_enabled: bool = False,
                 device: Optional[torch.device] = None):  # ✅ 新增参数
        super().__init__()
        self.geometry = geometry
        self.step_size = step_size
        self.backend = backend
        self.grad_enabled = grad_enabled

        # ✅ 设置 device（优先使用传入的，否则使用 CUDA/CPU）
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device

        self.register_buffer('angles', torch.from_numpy(geometry.angles))

        # 根据梯度模式设置缓存
        TaichiFieldManager.set_cache_mode(not grad_enabled)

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

    def _forward_no_grad(self, image_np: np.ndarray) -> np.ndarray:
        """无梯度前向投影（使用缓存）"""
        raise NotImplementedError

    def _backward_no_grad(self, sino_np: np.ndarray) -> np.ndarray:
        """无梯度后向投影（使用缓存）"""
        raise NotImplementedError


class ParallelBeamProjector(ProjectionOperator):
    """平行束投影算子（自动使用物理单位）"""

    def forward(self, image: TensorType) -> TensorType:
        """前向投影（自动选择梯度/非梯度模式）"""
        original_ndim = image.ndim if isinstance(image, np.ndarray) else image.ndim
        image = self._prepare_input(image)

        if self.grad_enabled and isinstance(image, torch.Tensor) and image.requires_grad:
            # 梯度模式：使用 autograd Function
            sinogram = ParallelForwardFunction.apply(
                image, self.angles, self.geometry, self.step_size
            )
        else:
            # 非梯度模式：直接调用 Taichi kernel
            image_np = image.detach().cpu().numpy() if isinstance(image, torch.Tensor) else image
            image_np = image_np.squeeze()
            sinogram_np = self._forward_no_grad(image_np)

            if self.backend == 'torch':
                sinogram = torch.from_numpy(sinogram_np).to(self.device)
                sinogram = sinogram.unsqueeze(0).unsqueeze(0)
            else:
                sinogram = sinogram_np

        return self._prepare_output(sinogram, original_ndim)

    def backward_project(self, sinogram: TensorType) -> TensorType:
        """后向投影（自动选择梯度/非梯度模式）"""
        original_ndim = sinogram.ndim if isinstance(sinogram, np.ndarray) else sinogram.ndim
        sinogram = self._prepare_input(sinogram)

        if self.grad_enabled and isinstance(sinogram, torch.Tensor) and sinogram.requires_grad:
            # 梯度模式
            image = ParallelBackwardFunction.apply(
                sinogram, self.angles, self.geometry, self.step_size
            )
        else:
            # 非梯度模式
            sino_np = sinogram.detach().cpu().numpy() if isinstance(sinogram, torch.Tensor) else sinogram
            sino_np = sino_np.squeeze()
            image_np = self._backward_no_grad(sino_np)

            if self.backend == 'torch':
                image = torch.from_numpy(image_np).to(self.device)
                image = image.unsqueeze(0).unsqueeze(0)
            else:
                image = image_np

        return self._prepare_output(image, original_ndim)

    def _forward_no_grad(self, image_np: np.ndarray) -> np.ndarray:
        """无梯度前向投影"""
        img_size = image_np.shape[0]
        n_angles = self.geometry.n_angles
        n_det = self.geometry.n_detectors

        image_field = TaichiFieldManager.get_field((img_size, img_size), key_prefix="pb_img")
        sinogram_field = TaichiFieldManager.get_field((n_angles, n_det), key_prefix="pb_sino")
        angles_field = TaichiFieldManager.get_field((n_angles,), key_prefix="pb_angles")

        image_field.from_numpy(image_np)
        angles_field.from_numpy(self.geometry.angles)

        parallel_forward_kernel(
            image_field, sinogram_field, angles_field,
            self.geometry.detector_spacing, self.geometry.detector_center,
            self.step_size, self.geometry.pixel_size
        )
        ti.sync()

        return sinogram_field.to_numpy()

    def _backward_no_grad(self, sino_np: np.ndarray) -> np.ndarray:
        """无梯度后向投影"""
        n_angles, n_det = sino_np.shape
        img_size = self.geometry.img_size_2d[0]

        sinogram_field = TaichiFieldManager.get_field((n_angles, n_det), key_prefix="pb_sino")
        image_field = TaichiFieldManager.get_field((img_size, img_size), key_prefix="pb_img")
        angles_field = TaichiFieldManager.get_field((n_angles,), key_prefix="pb_angles")

        sinogram_field.from_numpy(sino_np)
        angles_field.from_numpy(self.geometry.angles)

        parallel_backward_kernel(
            sinogram_field, image_field, angles_field,
            self.geometry.detector_spacing, self.geometry.detector_center,
            self.geometry.pixel_size
        )
        ti.sync()

        return image_field.to_numpy()


class FanBeamProjector(ProjectionOperator):
    """扇形束投影算子（自动使用物理单位）"""

    def forward(self, image: TensorType) -> TensorType:
        original_ndim = image.ndim if isinstance(image, np.ndarray) else image.ndim
        image = self._prepare_input(image)

        if self.grad_enabled and isinstance(image, torch.Tensor) and image.requires_grad:
            sinogram = FanBeamForwardFunction.apply(
                image, self.angles, self.geometry, self.step_size
            )
        else:
            image_np = image.detach().cpu().numpy() if isinstance(image, torch.Tensor) else image
            image_np = image_np.squeeze()
            sinogram_np = self._forward_no_grad(image_np)

            if self.backend == 'torch':
                sinogram = torch.from_numpy(sinogram_np).to(self.device)
                sinogram = sinogram.unsqueeze(0).unsqueeze(0)
            else:
                sinogram = sinogram_np

        return self._prepare_output(sinogram, original_ndim)

    def backward_project(self, sinogram: TensorType) -> TensorType:
        original_ndim = sinogram.ndim if isinstance(sinogram, np.ndarray) else sinogram.ndim
        sinogram = self._prepare_input(sinogram)

        if self.grad_enabled and isinstance(sinogram, torch.Tensor) and sinogram.requires_grad:
            image = FanBeamBackwardFunction.apply(
                sinogram, self.angles, self.geometry, self.step_size
            )
        else:
            sino_np = sinogram.detach().cpu().numpy() if isinstance(sinogram, torch.Tensor) else sinogram
            sino_np = sino_np.squeeze()
            image_np = self._backward_no_grad(sino_np)

            if self.backend == 'torch':
                image = torch.from_numpy(image_np).to(self.device)
                image = image.unsqueeze(0).unsqueeze(0)
            else:
                image = image_np

        return self._prepare_output(image, original_ndim)

    def _forward_no_grad(self, image_np: np.ndarray) -> np.ndarray:
        img_size = image_np.shape[0]
        n_angles = self.geometry.n_angles
        n_det = self.geometry.n_detectors

        image_field = TaichiFieldManager.get_field((img_size, img_size), key_prefix="fb_img")
        sinogram_field = TaichiFieldManager.get_field((n_angles, n_det), key_prefix="fb_sino")
        angles_field = TaichiFieldManager.get_field((n_angles,), key_prefix="fb_angles")

        image_field.from_numpy(image_np)
        angles_field.from_numpy(self.geometry.angles)

        fanbeam_forward_kernel(
            image_field, sinogram_field, angles_field,
            self.geometry.detector_spacing, self.geometry.detector_center,
            self.geometry.source_distance, self.geometry.detector_distance,
            self.step_size, self.geometry.pixel_size
        )
        ti.sync()

        return sinogram_field.to_numpy()

    def _backward_no_grad(self, sino_np: np.ndarray) -> np.ndarray:
        n_angles, n_det = sino_np.shape
        img_size = self.geometry.img_size_2d[0]

        sinogram_field = TaichiFieldManager.get_field((n_angles, n_det), key_prefix="fb_sino")
        image_field = TaichiFieldManager.get_field((img_size, img_size), key_prefix="fb_img")
        angles_field = TaichiFieldManager.get_field((n_angles,), key_prefix="fb_angles")

        sinogram_field.from_numpy(sino_np)
        angles_field.from_numpy(self.geometry.angles)

        fanbeam_backward_kernel(
            sinogram_field, image_field, angles_field,
            self.geometry.detector_spacing, self.geometry.detector_center,
            self.geometry.source_distance, self.geometry.detector_distance,
            self.geometry.pixel_size
        )
        ti.sync()

        return image_field.to_numpy()


class ConeBeamProjector(ProjectionOperator):
    """锥束投影算子（自动使用物理单位）"""

    def forward(self, volume: TensorType) -> TensorType:
        original_ndim = volume.ndim if isinstance(volume, np.ndarray) else volume.ndim
        volume = self._prepare_input(volume)

        if self.grad_enabled and isinstance(volume, torch.Tensor) and volume.requires_grad:
            projection = ConeBeamForwardFunction.apply(
                volume, self.angles, self.geometry, self.step_size
            )
        else:
            vol_np = volume.detach().cpu().numpy() if isinstance(volume, torch.Tensor) else volume
            vol_np = vol_np.squeeze()
            projection_np = self._forward_no_grad(vol_np)

            if self.backend == 'torch':
                projection = torch.from_numpy(projection_np).to(self.device)
                projection = projection.unsqueeze(0).unsqueeze(0)
            else:
                projection = projection_np

        return self._prepare_output(projection, original_ndim)

    def backward_project(self, projection: TensorType) -> TensorType:
        original_ndim = projection.ndim if isinstance(projection, np.ndarray) else projection.ndim
        projection = self._prepare_input(projection)

        if self.grad_enabled and isinstance(projection, torch.Tensor) and projection.requires_grad:
            volume = ConeBeamBackwardFunction.apply(
                projection, self.angles, self.geometry, self.step_size
            )
        else:
            proj_np = projection.detach().cpu().numpy() if isinstance(projection, torch.Tensor) else projection
            proj_np = proj_np.squeeze()
            volume_np = self._backward_no_grad(proj_np)

            if self.backend == 'torch':
                volume = torch.from_numpy(volume_np).to(self.device)
                volume = volume.unsqueeze(0).unsqueeze(0)
            else:
                volume = volume_np

        return self._prepare_output(volume, original_ndim)

    def _forward_no_grad(self, volume_np: np.ndarray) -> np.ndarray:
        nx, ny, nz = volume_np.shape
        n_angles = self.geometry.n_angles
        nu, nv = self.geometry.detector_size

        volume_field = TaichiFieldManager.get_field((nx, ny, nz), key_prefix="cb_vol")
        projection_field = TaichiFieldManager.get_field((n_angles, nu, nv), key_prefix="cb_proj")
        angles_field = TaichiFieldManager.get_field((n_angles,), key_prefix="cb_angles")

        volume_field.from_numpy(volume_np)
        angles_field.from_numpy(self.geometry.angles)

        # 使用平均 voxel_size 作为参考
        avg_voxel_size = np.mean(self.geometry.voxel_size)

        conebeam_forward_kernel(
            volume_field, projection_field, angles_field,
            self.geometry.detector_spacing[0], self.geometry.detector_spacing[1],
            self.geometry.detector_center[0], self.geometry.detector_center[1],
            self.geometry.source_distance, self.geometry.detector_distance,
            self.step_size,
            self.geometry.voxel_size[0], self.geometry.voxel_size[1], self.geometry.voxel_size[2]
        )
        ti.sync()

        return projection_field.to_numpy()

    def _backward_no_grad(self, proj_np: np.ndarray) -> np.ndarray:
        n_angles, nu, nv = proj_np.shape
        nx, ny, nz = self.geometry.volume_size

        projection_field = TaichiFieldManager.get_field((n_angles, nu, nv), key_prefix="cb_proj")
        volume_field = TaichiFieldManager.get_field((nx, ny, nz), key_prefix="cb_vol")
        angles_field = TaichiFieldManager.get_field((n_angles,), key_prefix="cb_angles")

        projection_field.from_numpy(proj_np)
        angles_field.from_numpy(self.geometry.angles)

        conebeam_backward_kernel(
            projection_field, volume_field, angles_field,
            self.geometry.detector_spacing[0], self.geometry.detector_spacing[1],
            self.geometry.detector_center[0], self.geometry.detector_center[1],
            self.geometry.source_distance, self.geometry.detector_distance,
            self.geometry.voxel_size[0], self.geometry.voxel_size[1], self.geometry.voxel_size[2]
        )
        ti.sync()

        return volume_field.to_numpy()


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
        """应用滤波器：支持 2D(A,U) / 3D(A,U,V) / 4D(B,C,A,U) / 5D(B,C,A,U,V)"""
        # 统一到 torch
        if self.backend == 'numpy':
            sino_torch = torch.from_numpy(sinogram)
        else:
            sino_torch = sinogram

        original_shape = tuple(sino_torch.shape)
        device, dtype = sino_torch.device, sino_torch.dtype

        # 规范到 [B, C, Aflat, U] 做 1D ramp 滤波（沿最后一维 U）
        if sino_torch.ndim == 2:
            # (A, U) -> B=1,C=1,Aflat=A,U=U
            A, U = sino_torch.shape
            B = C = 1
            V = 1
            sino4 = sino_torch.unsqueeze(0).unsqueeze(0)  # [1,1,A,U]

            def reshape_back(x):  # -> (A,U)
                return x.squeeze(0).squeeze(0)
        elif sino_torch.ndim == 3:
            # 约定为 (A, U, V)（锥束未批量/未通道）
            A, U, V = sino_torch.shape
            B = C = 1
            # 拉平成 A*V：先 [A,V,U] -> [A*V,U]
            sino4 = sino_torch.permute(0, 2, 1).reshape(1, 1, A * V, U)

            def reshape_back(x):  # x: [1,1,A*V,U] -> (A,U,V)
                return x.reshape(1, 1, A, V, U).permute(2, 4, 3).squeeze(0).squeeze(0)
        elif sino_torch.ndim == 4:
            # (B, C, A, U)
            B, C, A, U = sino_torch.shape
            V = 1
            sino4 = sino_torch

            def reshape_back(x):  # 恒等
                return x
        elif sino_torch.ndim == 5:
            # (B, C, A, U, V) -> [B,C,A*V,U]
            B, C, A, U, V = sino_torch.shape
            sino4 = sino_torch.permute(0, 1, 2, 4, 3).reshape(B, C, A * V, U)

            def reshape_back(x):  # -> [B,C,A,U,V]
                return x.reshape(B, C, A, V, U).permute(0, 1, 2, 4, 3)
        else:
            raise ValueError(f"CTFilter expects 2D/3D/4D/5D, got shape {original_shape}")

        # 做 1D ramp 滤波（沿 U 维）
        _, _, Aflat, U = sino4.shape
        padded_size = 2 ** int(np.ceil(np.log2(2 * U)))

        padded = torch.zeros(B, C, Aflat, padded_size, dtype=dtype, device=device)
        padded[..., :U] = sino4

        filter_kernel = self._create_filter_kernel(U, det_spacing, padded_size, device)  # [padded]
        fft_sino = torch.fft.fft(padded, dim=-1)
        fft_sino = fft_sino * filter_kernel  # 依靠广播沿最后一维相乘
        filtered = torch.fft.ifft(fft_sino, dim=-1).real

        result4 = filtered[..., :U]
        result = reshape_back(result4)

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
        """应用余弦权重（FDK 标准）"""
        if isinstance(projection, torch.Tensor):
            device = projection.device
            nu, nv = self.geometry.detector_size

            # ✅ 计算探测器坐标（物理单位）
            u_coords = (torch.arange(nu, device=device) - self.geometry.detector_center[0]) * \
                       self.geometry.detector_spacing[0]
            v_coords = (torch.arange(nv, device=device) - self.geometry.detector_center[1]) * \
                       self.geometry.detector_spacing[1]

            u_grid, v_grid = torch.meshgrid(u_coords, v_coords, indexing='ij')

            # ✅ FDK 标准余弦权重（只在 U 方向）
            SID = self.geometry.source_distance + self.geometry.detector_distance
            weight = SID / torch.sqrt(SID ** 2 + u_grid ** 2)

            # 广播到 [1, 1, nu, nv]
            return projection * weight.unsqueeze(0).unsqueeze(0)
        else:
            # NumPy 版本
            nu, nv = self.geometry.detector_size
            u_coords = (np.arange(nu) - self.geometry.detector_center[0]) * \
                       self.geometry.detector_spacing[0]
            v_coords = (np.arange(nv) - self.geometry.detector_center[1]) * \
                       self.geometry.detector_spacing[1]

            u_grid, v_grid = np.meshgrid(u_coords, v_coords, indexing='ij')

            SID = self.geometry.source_distance + self.geometry.detector_distance
            weight = SID / np.sqrt(SID ** 2 + u_grid ** 2)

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
                sino_slice = sinogram[:, :, angle_idx:angle_idx + 1, :]
                forward_proj = self.projector.forward(reconstruction)
                forward_slice = forward_proj[:, :, angle_idx:angle_idx + 1, :]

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
    def __init__(self,
                 geometry: CTGeometry,
                 reconstruction_method: ReconstructionMethod = ReconstructionMethod.FBP,
                 filter_type: FilterType = FilterType.RAMP,
                 step_size: float = 0.3,  # 输入：像素/体素单位
                 backend: Backend = 'torch',
                 device: Optional[torch.device] = None,
                 grad_enabled: bool = False):
        """
        Args:
            step_size: 射线追踪步长（像素/体素单位）
                       例如 0.3 表示每步前进 0.3 个像素
        """
        self.geometry = geometry
        self.reconstruction_method = reconstruction_method
        self.backend = backend
        self.device = device or (torch.device('cuda') if torch.cuda.is_available()
                                 else torch.device('cpu'))
        self.grad_enabled = grad_enabled

        # ✅ 关键修改：在这里转换为物理单位
        self.step_size_physical = self._convert_step_size_to_physical(step_size)

        TaichiFieldManager.set_cache_mode(not grad_enabled)

        self.projector = self._create_projector(self.step_size_physical)  # ✅ 传入物理单位
        self.reconstructor = self._create_reconstructor(filter_type)
        self.timing = {}

    def _convert_step_size_to_physical(self, step_size: float) -> float:
        """将像素单位的 step_size 转换为物理单位"""
        if isinstance(self.geometry, ParallelBeamGeometry):
            return step_size * self.geometry.pixel_size
        elif isinstance(self.geometry, FanBeamGeometry):
            return step_size * self.geometry.pixel_size
        elif isinstance(self.geometry, ConeBeamGeometry):
            # 使用平均 voxel_size
            return step_size * np.mean(self.geometry.voxel_size)
        else:
            raise ValueError(f"Unsupported geometry: {type(self.geometry)}")

    def _create_projector(self, step_size: float) -> ProjectionOperator:
        """创建投影算子（传递 device）"""
        if isinstance(self.geometry, ParallelBeamGeometry):
            return ParallelBeamProjector(
                self.geometry, step_size, self.backend,
                self.grad_enabled, self.device  # ✅ 传递 device
            )
        elif isinstance(self.geometry, FanBeamGeometry):
            return FanBeamProjector(
                self.geometry, step_size, self.backend,
                self.grad_enabled, self.device  # ✅ 传递 device
            )
        elif isinstance(self.geometry, ConeBeamGeometry):
            return ConeBeamProjector(
                self.geometry, step_size, self.backend,
                self.grad_enabled, self.device  # ✅ 传递 device
            )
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
        """前向投影（可选梯度）"""
        import time
        t0 = time.time()
        sinogram = self.projector.forward(image)
        self.timing['forward_projection'] = time.time() - t0
        return sinogram

    def backward_project(self, sinogram: TensorType) -> TensorType:
        """后向投影（可选梯度）"""
        import time
        t0 = time.time()
        image = self.projector.backward_project(sinogram)
        self.timing['backward_projection'] = time.time() - t0
        return image

    def reconstruct(self, sinogram: TensorType) -> TensorType:
        """重建（可选梯度）"""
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
        print("\n" + "=" * 60)
        print("Performance Timing")
        print("=" * 60)
        for key, value in self.timing.items():
            print(f"{key:.<50} {value * 1000:>8.2f} ms")
        print(f"{'Gradient Mode':.<50} {'Enabled' if self.grad_enabled else 'Disabled':>8}")
        print("=" * 60)

    def __del__(self):
        """清理资源"""
        if not self.grad_enabled:
            TaichiFieldManager.clear_cache()


# ==================== Export ====================

__all__ = [
    'GeometryType', 'ReconstructionMethod', 'FilterType',
    'ParallelBeamGeometry', 'FanBeamGeometry', 'ConeBeamGeometry',
    'ParallelBeamProjector', 'FanBeamProjector', 'ConeBeamProjector',
    'FBPReconstructor', 'FDKReconstructor', 'SARTReconstructor',
    'CTSimulator', 'CTFilter', 'TensorUtils', 'TaichiFieldManager'
]
