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
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple, Union

import numpy as np

from ..types import GeometryType, PhysicalUnit, ReconstructionMethod
from ._planar_views import common_detector_spacing, planar_vector_array, validate_planar_views
from ._projective_calibration import camera_array, detector_basis_from_matrices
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
    """Flat fan-beam acquisition with ideal or measured 2D view poses."""

    image_size: Union[int, Tuple[int, int]]
    n_angles: int
    n_detectors: int
    source_distance: float | None
    detector_distance: float | None
    detector_spacing: float | None = 1.0
    angle_range: Tuple[float, float] | None = (0.0, 2 * np.pi)
    detector_offset: float | None = 0.0
    pixel_size: float = 1.0
    unit: PhysicalUnit = "mm"
    auto_validate_sampling: bool = False  # ✅ 新增

    angle_endpoint: bool | None = None
    image_center: Tuple[float, float] = field(default=(0.0, 0.0), kw_only=True)
    _calibrated_vectors: tuple[tuple[float, ...], ...] | None = field(default=None, kw_only=True, repr=False)

    def __post_init__(self):
        if not self.is_calibrated:
            object.__setattr__(self, "angle_range", fixed_tuple("angle_range", self.angle_range, 2))
        object.__setattr__(self, "image_center", fixed_tuple("image_center", self.image_center, 2))
        if not isinstance(self.image_size, Integral):
            object.__setattr__(self, "image_size", fixed_tuple("image_size", self.image_size, 2))
        self.validate()
        object.__setattr__(self, "n_angles", int(self.n_angles))
        object.__setattr__(self, "n_detectors", int(self.n_detectors))
        object.__setattr__(self, "pixel_size", float(self.pixel_size))
        object.__setattr__(self, "image_center", tuple(map(float, self.image_center)))
        if isinstance(self.image_size, Integral):
            object.__setattr__(self, "image_size", int(self.image_size))
        else:
            object.__setattr__(self, "image_size", tuple(map(int, self.image_size)))
        if self.is_calibrated:
            vectors = np.asarray(self._calibrated_vectors, dtype=np.float64)
            object.__setattr__(self, "_calibrated_vectors", tuple(map(tuple, vectors.tolist())))
            object.__setattr__(self, "detector_spacing", common_detector_spacing(vectors))
        else:
            object.__setattr__(self, "detector_spacing", float(self.detector_spacing))
            object.__setattr__(self, "detector_offset", float(self.detector_offset))
            object.__setattr__(self, "source_distance", float(self.source_distance))
            object.__setattr__(self, "detector_distance", float(self.detector_distance))
            object.__setattr__(self, "angle_range", tuple(map(float, self.angle_range)))
        if self.auto_validate_sampling:
            self._validate_sampling()

    @classmethod
    def from_vectors(
        cls, image_size, n_detectors, vectors, *, pixel_size=1.0,
        image_center=(0.0, 0.0), unit: PhysicalUnit = "mm",
    ) -> FanBeamGeometry:
        """Use ASTRA ``fanflat_vec`` rows (source, detector center, U step).

        Each item is a world XY vector in physical units. U advances toward
        increasing detector indices. X and Y follow image columns and rows.
        """
        vectors = planar_vector_array(vectors)
        return cls(
            image_size, len(vectors), n_detectors, None, None, angle_range=None, detector_offset=None,
            pixel_size=pixel_size, unit=unit, image_center=image_center, _calibrated_vectors=vectors,
        )

    @classmethod
    def from_projection_matrices(
        cls, image_size, n_detectors, projection_matrices, *, source_to_detector=None,
        detector_u_spacing=None, pixel_size=1.0, image_center=(0.0, 0.0), unit: PhysicalUnit = "mm",
    ) -> FanBeamGeometry:
        """Use 2×3 world-to-detector matrices in zero-based pixel-center coordinates.

        Each matrix maps a homogeneous XY point to a homogeneous detector
        coordinate. The image center sets the forward half-space. Supply a
        source-to-detector normal distance or U pixel pitch in world units.
        Each scale can be shared or specified per view.
        """
        positive_count("n_detectors", n_detectors)
        image_center = fixed_tuple("image_center", image_center, 2)
        for coordinate in image_center:
            finite_real("image_center", coordinate)
        matrices = camera_array("projection_matrices", projection_matrices, (2, 3))
        source, basis = detector_basis_from_matrices(
            matrices, source_to_detector=source_to_detector, detector_u_spacing=detector_u_spacing,
            facing=np.asarray(image_center, dtype=np.float64),
        )
        center = source + basis @ ((n_detectors - 1) / 2, 1.0)
        vectors = np.concatenate((source, center, basis[:, :, 0]), axis=-1)
        return cls.from_vectors(
            image_size, n_detectors, vectors, pixel_size=pixel_size, image_center=image_center, unit=unit,
        )

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated_vectors is not None

    @property
    def view_vectors(self) -> np.ndarray:
        """World-coordinate rows (source, detector center, U step)."""
        if self.is_calibrated:
            return np.asarray(self._calibrated_vectors, dtype=np.float64)
        angles = self.angles.astype(np.float64)
        radial = np.column_stack((np.cos(angles), np.sin(angles)))
        tangent = np.column_stack((-radial[:, 1], radial[:, 0]))
        origin = np.asarray(self.image_center)
        source = origin - self.source_distance * radial
        center = origin + self.detector_distance * radial + self.detector_offset * tangent
        return np.concatenate((source, center, self.detector_spacing * tangent), axis=-1)

    def _validate_sampling(self) -> None:
        SamplingValidator._report_if_invalid(
            SamplingValidator.validate_fanbeam(self), "Fan Beam Geometry"
        )

    def get_type(self) -> GeometryType:
        return GeometryType.FANBEAM

    def validate(self) -> None:
        for size in self.img_size_2d:
            positive_count("image_size", size)
        positive_count("n_detectors", self.n_detectors)
        finite_real("pixel_size", self.pixel_size, positive=True)
        for coordinate in self.image_center:
            finite_real("image_center", coordinate)
        if self.is_calibrated:
            if self.source_distance is not None or self.detector_distance is not None:
                raise ValueError("Per-view fan calibration already defines the source and detector positions.")
            validate_planar_views(self, fan=True)
            return
        validate_acquisition(self)
        finite_real("detector_spacing", self.detector_spacing, positive=True)
        finite_real("detector_offset", self.detector_offset)
        finite_real("source_distance", self.source_distance, positive=True)
        finite_real("detector_distance", self.detector_distance, positive=True)
        finite_real("source-to-detector distance", self.source_distance + self.detector_distance, positive=True)

    def get_compatible_methods(self) -> List[ReconstructionMethod]:
        if self.is_calibrated:
            return [ReconstructionMethod.SART, ReconstructionMethod.CGLS]
        return [
            ReconstructionMethod.FBP,
            ReconstructionMethod.SART,
            ReconstructionMethod.CGLS,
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
        self._require_parametric()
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
        self._require_parametric()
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
        info = {
            "unit": self.unit,
            "pixel_size": f"{self.pixel_size} {self.unit}",
            "fov": f"{fov_h:.2f} x {fov_w:.2f} {self.unit}",
        }
        if self.is_calibrated:
            info["views"] = self.n_views
            return info
        return {
            **info,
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
        if self.is_calibrated:
            print(f"Calibrated Views    : {info['views']}")
        else:
            print(f"Source Distance     : {info['source_distance']}")
            print(f"Detector Distance   : {info['detector_distance']}")
            print(f"SID                 : {info['sid']}")
            print(f"Magnification       : {info['magnification']}")
            print(f"Fan Angle           : {info['fan_angle']}")
        print(f"Detector Elements   : {self.n_detectors}")
        if self.detector_spacing is not None:
            print(f"Detector Spacing    : {self.detector_spacing} {self.unit}")
        print("=" * 70)
