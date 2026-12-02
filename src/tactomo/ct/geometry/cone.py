"""
Cone-beam geometry definition.

Notes:
- This module only contains geometry data and validation/derived properties;
- Parker/short-scan analysis belongs to the geometry layer;
- Sampling diagnostics are delegated to `tactomo.ct.geometry.validator.SamplingValidator`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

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
class ConeBeamGeometry(CTGeometry):
    """锥束几何参数（向后兼容的物理单位支持）"""

    volume_size: Tuple[int, int, int]
    n_angles: int
    detector_size: Tuple[int, int]
    detector_spacing: Tuple[float, float]
    source_distance: float
    detector_distance: float
    angle_range: Tuple[float, float] = (0.0, 2 * np.pi)
    detector_offset: Tuple[float, float] = (0.0, 0.0)  # (u_offset, v_offset)，与 spacing 同单位
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    unit: PhysicalUnit = "mm"
    auto_validate_sampling: bool = False  # ✅ 新增

    angle_endpoint: bool | None = None

    def __post_init__(self):
        object.__setattr__(self, "volume_size", fixed_tuple("volume_size", self.volume_size, 3))
        object.__setattr__(self, "detector_size", fixed_tuple("detector_size", self.detector_size, 2))
        object.__setattr__(self, "detector_spacing", fixed_tuple("detector_spacing", self.detector_spacing, 2))
        object.__setattr__(self, "voxel_size", fixed_tuple("voxel_size", self.voxel_size, 3))
        object.__setattr__(self, "detector_offset", fixed_tuple("detector_offset", self.detector_offset, 2))
        object.__setattr__(self, "angle_range", fixed_tuple("angle_range", self.angle_range, 2))
        self.validate()
        object.__setattr__(self, "n_angles", int(self.n_angles))
        object.__setattr__(self, "source_distance", float(self.source_distance))
        object.__setattr__(self, "detector_distance", float(self.detector_distance))
        object.__setattr__(self, "volume_size", tuple(map(int, self.volume_size)))
        object.__setattr__(self, "detector_size", tuple(map(int, self.detector_size)))
        object.__setattr__(self, "detector_spacing", tuple(map(float, self.detector_spacing)))
        object.__setattr__(self, "voxel_size", tuple(map(float, self.voxel_size)))
        object.__setattr__(self, "detector_offset", tuple(map(float, self.detector_offset)))
        object.__setattr__(self, "angle_range", tuple(map(float, self.angle_range)))
        if self.auto_validate_sampling:
            self._validate_sampling()

    def _validate_sampling(self) -> None:
        SamplingValidator._report_if_invalid(
            SamplingValidator.validate_conebeam(self), "Cone Beam Geometry"
        )

    def get_type(self) -> GeometryType:
        return GeometryType.CONEBEAM

    def validate(self) -> None:
        validate_acquisition(self)
        for size in self.volume_size:
            positive_count("volume_size", size)
        for size in self.detector_size:
            positive_count("detector_size", size)
        for spacing in self.detector_spacing:
            finite_real("detector_spacing", spacing, positive=True)
        for size in self.voxel_size:
            finite_real("voxel_size", size, positive=True)
        for offset in self.detector_offset:
            finite_real("detector_offset", offset)
        finite_real("source_distance", self.source_distance, positive=True)
        finite_real("detector_distance", self.detector_distance, positive=True)
        finite_real("source-to-detector distance", self.source_distance + self.detector_distance, positive=True)

    def get_compatible_methods(self) -> List[ReconstructionMethod]:
        return [ReconstructionMethod.FDK, ReconstructionMethod.SART]

    @property
    def detector_center(self) -> Tuple[float, float]:
        return ((self.detector_size[0] - 1) * 0.5, (self.detector_size[1] - 1) * 0.5)

    @property
    def fan_angle_max(self) -> float:
        """横向最大扇角 γ_max（弧度）"""
        sid = self.source_distance + self.detector_distance
        half_detector = 0.5 * self.detector_size[0] * self.detector_spacing[0]
        return math.atan((half_detector + abs(self.detector_offset[0])) / sid)

    @property
    def min_short_scan_angle(self) -> float:
        """最小 Parker 短扫角度（弧度）"""
        return math.pi + 2.0 * self.fan_angle_max

    @property
    def scan_mode(self) -> str:
        """当前扫描类型"""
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
    def fov(self) -> Tuple[float, float, float]:
        """3D视野"""
        return (
            self.volume_size[0] * self.voxel_size[0],
            self.volume_size[1] * self.voxel_size[1],
            self.volume_size[2] * self.voxel_size[2],
        )

    @property
    def cone_angle(self) -> Tuple[float, float]:
        """锥角 (u, v) 弧度"""
        angle_u = 2 * np.arctan(
            (self.detector_size[0] * self.detector_spacing[0] / 2)
            / (self.source_distance + self.detector_distance)
        )
        angle_v = 2 * np.arctan(
            (self.detector_size[1] * self.detector_spacing[1] / 2)
            / (self.source_distance + self.detector_distance)
        )
        return (angle_u, angle_v)

    @property
    def physical_info(self) -> Dict[str, Any]:
        fov = self.fov
        cone_u, cone_v = self.cone_angle
        return {
            "unit": self.unit,
            "voxel_size": f"{self.voxel_size[0]}x{self.voxel_size[1]}x{self.voxel_size[2]} {self.unit}^3",
            "fov": f"{fov[0]:.1f}x{fov[1]:.1f}x{fov[2]:.1f} {self.unit}^3",
            "cone_angle": f"{np.rad2deg(cone_u):.2f} deg x {np.rad2deg(cone_v):.2f} deg",
            "sid": f"{self.source_distance + self.detector_distance} {self.unit}",
        }

    def print_physical_info(self) -> None:
        info = self.physical_info
        print("\n" + "=" * 70)
        print(f"Cone Beam Geometry - Physical Parameters")
        print("=" * 70)
        print(f"Physical Unit       : {info['unit']}")
        print(
            f"Volume Size         : {self.volume_size[0]}x{self.volume_size[1]}x{self.volume_size[2]} voxels"
        )
        print(f"Voxel Size          : {info['voxel_size']}")
        print(f"Field of View       : {info['fov']}")
        print(f"SID                 : {info['sid']}")
        print(f"Cone Angle          : {info['cone_angle']}")
        print(f"Detector Size       : {self.detector_size[0]}x{self.detector_size[1]}")
        print(
            f"Detector Spacing    : {self.detector_spacing[0]}x{self.detector_spacing[1]} {self.unit}^2"
        )
        print("=" * 70)
