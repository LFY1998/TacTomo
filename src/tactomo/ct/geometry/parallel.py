"""
Parallel-beam geometry definition.

Notes:
- This module only contains geometry data and validation/derived properties;
- Sampling diagnostics are delegated to `tactomo.ct.geometry.validator.SamplingValidator`.
"""

from __future__ import annotations

from numbers import Integral
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Union

import numpy as np

from ..types import GeometryType, PhysicalUnit, ReconstructionMethod
from .base import (
    CTGeometry,
    finite_real,
    fixed_tuple,
    is_full_turn,
    positive_count,
    validate_acquisition,
)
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
    pixel_size: float = 1.0  # 像素物理尺寸
    unit: PhysicalUnit = "mm"  # 物理单位
    auto_validate_sampling: bool = False

    angle_endpoint: bool | None = None

    def __post_init__(self):
        object.__setattr__(self, "angle_range", fixed_tuple("angle_range", self.angle_range, 2))
        if not isinstance(self.image_size, Integral):
            object.__setattr__(self, "image_size", fixed_tuple("image_size", self.image_size, 2))
        self.validate()
        object.__setattr__(self, "n_angles", int(self.n_angles))
        object.__setattr__(self, "n_detectors", int(self.n_detectors))
        object.__setattr__(self, "detector_spacing", float(self.detector_spacing))
        object.__setattr__(self, "detector_offset", float(self.detector_offset))
        object.__setattr__(self, "pixel_size", float(self.pixel_size))
        if isinstance(self.image_size, Integral):
            object.__setattr__(self, "image_size", int(self.image_size))
        else:
            object.__setattr__(self, "image_size", tuple(map(int, self.image_size)))
        object.__setattr__(self, "angle_range", tuple(map(float, self.angle_range)))
        if self.auto_validate_sampling:
            self._validate_sampling()

    def _validate_sampling(self) -> None:
        SamplingValidator._report_if_invalid(
            SamplingValidator.validate_parallel_beam(self), "Parallel Beam Geometry"
        )

    def get_type(self) -> GeometryType:
        return GeometryType.PARALLEL

    def validate(self) -> None:
        validate_acquisition(self)
        for size in self.img_size_2d:
            positive_count("image_size", size)
        positive_count("n_detectors", self.n_detectors)
        finite_real("detector_spacing", self.detector_spacing, positive=True)
        finite_real("pixel_size", self.pixel_size, positive=True)
        finite_real("detector_offset", self.detector_offset)

    def get_compatible_methods(self) -> List[ReconstructionMethod]:
        return [
            ReconstructionMethod.FBP,
            ReconstructionMethod.SART,
        ]

    @property
    def img_size_2d(self) -> Tuple[int, int]:
        if isinstance(self.image_size, Integral):
            return (self.image_size, self.image_size)
        return self.image_size

    @property
    def detector_center(self) -> float:
        return (self.n_detectors - 1) * 0.5

    @property
    def fov(self) -> float:
        """视野（物理单位）"""
        if isinstance(self.image_size, Integral):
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
    def scan_mode(self) -> str:
        """
        当前平行束扫描类型：
        - standard: 标准非冗余扫描（≈ π）
        - full: 冗余全扫描（≈ 2π）
        - adaptive: 超过 π 但不足 2π
        - insufficient: 小于 π 的不足扫描
        """
        scan = self.scan_range
        if np.isclose(scan, np.pi, atol=1e-4, rtol=0):
            return "standard"
        if is_full_turn(scan):
            return "full"
        if scan > np.pi:
            return "adaptive"
        return "insufficient"
