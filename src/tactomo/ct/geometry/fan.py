"""
Fan-beam geometry definition.

Notes:
- This module only contains geometry data and validation/derived properties;
- Parker/short-scan analysis belongs to the geometry layer;
- Sampling diagnostics are delegated to `tactomo.ct.geometry.validator.SamplingValidator`.
"""

from __future__ import annotations

import math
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
class FanBeamGeometry(CTGeometry):
    """扇形束几何参数（向后兼容的物理单位支持）"""

    image_size: Union[int, Tuple[int, int]]
    n_angles: int
    n_detectors: int
    source_distance: float
    detector_distance: float
    detector_spacing: float = 1.0
    angle_range: Tuple[float, float] = (0.0, 2 * np.pi)
    detector_offset: float = 0.0  # 探测器切向偏移（物理单位）
    pixel_size: float = 1.0
    unit: PhysicalUnit = "mm"
    auto_validate_sampling: bool = False  # ✅ 新增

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
        object.__setattr__(self, "source_distance", float(self.source_distance))
        object.__setattr__(self, "detector_distance", float(self.detector_distance))
        if isinstance(self.image_size, Integral):
            object.__setattr__(self, "image_size", int(self.image_size))
        else:
            object.__setattr__(self, "image_size", tuple(map(int, self.image_size)))
        object.__setattr__(self, "angle_range", tuple(map(float, self.angle_range)))
        if self.auto_validate_sampling:
            self._validate_sampling()

    def _validate_sampling(self) -> None:
        SamplingValidator._report_if_invalid(
            SamplingValidator.validate_fanbeam(self), "Fan Beam Geometry"
        )

    def get_type(self) -> GeometryType:
        return GeometryType.FANBEAM

    def validate(self) -> None:
        validate_acquisition(self)
        for size in self.img_size_2d:
            positive_count("image_size", size)
        positive_count("n_detectors", self.n_detectors)
        finite_real("detector_spacing", self.detector_spacing, positive=True)
        finite_real("pixel_size", self.pixel_size, positive=True)
        finite_real("detector_offset", self.detector_offset)
        finite_real("source_distance", self.source_distance, positive=True)
        finite_real("detector_distance", self.detector_distance, positive=True)
        finite_real("source-to-detector distance", self.source_distance + self.detector_distance, positive=True)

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
    def fan_angle_max(self) -> float:
        """最大扇角 γ_max（弧度）"""
        sid = self.source_distance + self.detector_distance
        half_detector = 0.5 * self.n_detectors * self.detector_spacing
        return math.atan((half_detector + abs(self.detector_offset)) / sid)

    @property
    def min_short_scan_angle(self) -> float:
        """Parker 短扫所需的最小角度（弧度）"""
        return math.pi + 2.0 * self.fan_angle_max

    @property
    def scan_mode(self) -> str:
        """当前扫描类型：full/parker/adaptive/insufficient"""
        scan = self.scan_range
        if is_full_turn(scan):
            return "full"
        min_angle = self.min_short_scan_angle
        if abs(scan - min_angle) <= 1e-4:
            return "parker"
        if scan > min_angle:
            return "adaptive"
        return "insufficient"

    @property
    def magnification(self) -> float:
        return (self.source_distance + self.detector_distance) / self.source_distance

    @property
    def fov(self) -> float:
        if isinstance(self.image_size, Integral):
            return self.image_size * self.pixel_size
        return max(self.image_size) * self.pixel_size

    @property
    def fov_2d(self) -> Tuple[float, float]:
        img_h, img_w = self.img_size_2d
        return (img_h * self.pixel_size, img_w * self.pixel_size)

    @property
    def fan_angle(self) -> float:
        """扇角（弧度）"""
        return 2.0 * self.fan_angle_max

    @property
    def physical_info(self) -> Dict[str, Any]:
        fov_h, fov_w = self.fov_2d
        return {
            "unit": self.unit,
            "pixel_size": f"{self.pixel_size} {self.unit}",
            "fov": f"{fov_h:.2f} x {fov_w:.2f} {self.unit}",
            "source_distance": f"{self.source_distance} {self.unit}",
            "detector_distance": f"{self.detector_distance} {self.unit}",
            "sid": f"{self.source_distance + self.detector_distance} {self.unit}",
            "magnification": f"{self.magnification:.3f}",
            "fan_angle": f"{np.rad2deg(self.fan_angle):.2f}°",
        }

    def print_physical_info(self) -> None:
        info = self.physical_info
        print("\n" + "=" * 70)
        print(f"Fan Beam Geometry - Physical Parameters")
        print("=" * 70)
        print(f"Physical Unit       : {info['unit']}")
        print(
            f"Image Size          : {self.img_size_2d[0]} x {self.img_size_2d[1]} pixels"
        )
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
