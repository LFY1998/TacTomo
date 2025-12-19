"""
Parallel-beam geometry definition.

Notes:
- This module only contains geometry data and validation/derived properties;
- Sampling diagnostics are delegated to `tactomo.geometry.validator.SamplingValidator`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Union

import numpy as np

from ..types import GeometryType, PhysicalUnit, ReconstructionMethod
from .base import CTGeometry
from .validator import SamplingValidator


@dataclass(frozen=True)
class ParallelBeamGeometry(CTGeometry):
    """平行束几何参数（向后兼容的物理单位支持）"""

    image_size: Union[int, Tuple[int, int]]
    n_angles: int
    n_detectors: int
    detector_spacing: float = 1.0
    angle_range: Tuple[float, float] = (0.0, np.pi)
    detector_offset: float = 0.0  # 探测器切向偏移（物理单位，与 spacing 同单位）
    # ✅ 新增参数（有默认值，不破坏现有代码）
    pixel_size: float = 1.0  # 像素物理尺寸
    unit: PhysicalUnit = "mm"  # 物理单位
    # ✅ 新增：是否在初始化时自动验证
    auto_validate_sampling: bool = False

    def __post_init__(self):
        self.validate()
        if self.pixel_size != 1.0 or self.unit != "normalized":
            self._check_physical_consistency()

        # ✅ 新增：采样定理验证
        if self.auto_validate_sampling:
            self._validate_sampling()
        self._report_scan_mode()
       

    def _validate_sampling(self) -> None:
        """验证采样参数（新增方法）"""
        validation_result = SamplingValidator.validate_parallel_beam(self)

        if not validation_result["valid"]:
            SamplingValidator.print_validation_report(
                validation_result, "Parallel Beam Geometry"
            )

    def get_type(self) -> GeometryType:
        return GeometryType.PARALLEL

    def validate(self) -> None:
        assert self.n_angles > 0, "n_angles must be positive"
        assert self.n_detectors > 0, "n_detectors must be positive"
        assert self.detector_spacing > 0, "detector_spacing must be positive"
        assert self.angle_range[1] > self.angle_range[0], "Invalid angle range"
        assert self.pixel_size > 0, "pixel_size must be positive"
        assert np.isfinite(self.detector_offset), "detector_offset must be finite"

    def get_compatible_methods(self) -> List[ReconstructionMethod]:
        return [
            ReconstructionMethod.FBP,
            ReconstructionMethod.SART,
            ReconstructionMethod.OSEM,
            ReconstructionMethod.ADMM,
        ]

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
                UserWarning,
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
        # 计算总扫描范围
        total_range = self.angle_range[1] - self.angle_range[0]

        # 判断是否为全圆扫描 (2*pi)
        # 使用 np.isclose 处理浮点数比较，允许一点点误差
        is_full_circle = np.isclose(abs(total_range), 2 * np.pi, atol=1e-4)

        # 如果是全圆扫描，endpoint=False (不包含最后一个点，避免0和2pi重叠)
        # 如果是短扫描/有限角，endpoint=True (包含最后一个点，精确覆盖范围)
        return np.linspace(
            self.angle_range[0],
            self.angle_range[1],
            self.n_angles,
            endpoint=not is_full_circle,  # 关键修改
            dtype=np.float32,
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
            "unit": self.unit,
            "pixel_size": f"{self.pixel_size} {self.unit}",
            "fov": f"{fov_h:.2f} x {fov_w:.2f} {self.unit}",
            "detector_spacing": f"{self.detector_spacing} {self.unit}",
            "detector_coverage": f"{self.n_detectors * self.detector_spacing:.2f} {self.unit}",
            "resolution": f"{1.0 / self.pixel_size:.2f} pixels/{self.unit}",
        }

    def print_physical_info(self) -> None:
        """打印物理信息（新增方法）"""
        info = self.physical_info
        print("\n" + "=" * 70)
        print(f"Parallel Beam Geometry - Physical Parameters")
        print("=" * 70)
        print(f"Physical Unit       : {info['unit']}")
        print(
            f"Image Size          : {self.img_size_2d[0]} x {self.img_size_2d[1]} pixels"
        )
        print(f"Pixel Size          : {info['pixel_size']}")
        print(f"Field of View       : {info['fov']}")
        print(f"Resolution          : {info['resolution']}")
        print(f"Detector Elements   : {self.n_detectors}")
        print(f"Detector Spacing    : {info['detector_spacing']}")
        print(f"Detector Coverage   : {info['detector_coverage']}")
        print(f"Number of Angles    : {self.n_angles}")
        print(
            f"Angular Range       : {np.rad2deg(self.angle_range[0]):.1f}° - {np.rad2deg(self.angle_range[1]):.1f}°"
        )
        print("=" * 70)

    @property
    def scan_range(self) -> float:
        """实际扫描角度范围（弧度）"""
        return float(abs(self.angle_range[1] - self.angle_range[0]))

    @property
    def scan_mode(self) -> str:
        """
        当前平行束扫描类型：
        - standard: 标准非冗余扫描（≈ π）
        - full: 冗余全扫描（≈ 2π）
        - adaptive: 超过 π 但不足 2π
        - insufficient: 小于 π 的不足扫描
        """
        scan = self.scan_range
        if np.isclose(scan, np.pi, atol=1e-3):
            return "standard"
        if np.isclose(scan, 2 * np.pi, atol=1e-3):
            return "full"
        if scan > np.pi:
            return "adaptive"
        return "insufficient"

    def _report_scan_mode(self) -> None:
        """打印平行束扫描范围分类（避免缺失导致实例化报错）"""
        mode = self.scan_mode
        scan_deg = np.rad2deg(self.scan_range)
        start_deg = np.rad2deg(self.angle_range[0])
        end_deg = np.rad2deg(self.angle_range[1])
        mapping = {
            "standard": "标准扫描 (pi, Non-redundant)",
            "full": "冗余全扫描 (2pi)",
            "adaptive": "超范围扫描 (Adaptive)",
            "insufficient": "数据不足 (Insufficient)",
        }
        label = mapping.get(mode, mode)
        print(
            f"[ParallelBeamGeometry] 扫描角度: {scan_deg:.2f}° "
            f"(范围 {start_deg:.2f}° -> {end_deg:.2f}°) -> {label}"
        )
        if mode == "insufficient":
            min_deg = np.rad2deg(np.pi)
            print(f"  · 至少需要 {min_deg:.2f}° 才能满足标准平行束扫描。")


# ==================== FanBeamGeometry ====================


