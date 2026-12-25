"""
Cone-beam geometry definition.

Notes:
- This module only contains geometry data and validation/derived properties;
- Parker/short-scan analysis belongs to the geometry layer;
- Sampling diagnostics are delegated to `tactomo.ct.geometry.validator.SamplingValidator`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np

from ..types import GeometryType, PhysicalUnit, ReconstructionMethod
from ._cone_views import (
    axial_view_vectors,
    camera_array,
    common_detector_spacing,
    source_poses,
    validate_vectors,
    vector_array,
    vectors_from_matrices,
)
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
    """Flat-panel cone-beam acquisition with ideal or measured view poses.

    The direct constructor defines a circular scan around the volume center.
    ``from_helix`` generates explicit poses for a constant-travel helix, and
    the calibration constructors import measured poses. All forms expose
    physical rays as ``view_vectors`` in acquisition order.
    """

    volume_size: Tuple[int, int, int]
    n_angles: int
    detector_size: Tuple[int, int]
    detector_spacing: Tuple[float, float] | None = None
    source_distance: float | None = None
    detector_distance: float | None = None
    angle_range: Tuple[float, float] | None = (0.0, 2 * np.pi)
    detector_offset: Tuple[float, float] | None = (0.0, 0.0)
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    unit: PhysicalUnit = "mm"
    auto_validate_sampling: bool = False  # ✅ 新增

    angle_endpoint: bool | None = None
    volume_center: Tuple[float, float, float] = field(default=(0.0, 0.0, 0.0), kw_only=True)
    _calibrated_vectors: tuple[tuple[float, ...], ...] | None = field(default=None, kw_only=True, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "volume_size", fixed_tuple("volume_size", self.volume_size, 3))
        object.__setattr__(self, "detector_size", fixed_tuple("detector_size", self.detector_size, 2))
        object.__setattr__(self, "voxel_size", fixed_tuple("voxel_size", self.voxel_size, 3))
        object.__setattr__(self, "volume_center", fixed_tuple("volume_center", self.volume_center, 3))
        circular_fields = ("detector_spacing", "detector_offset", "angle_range")
        if not self.is_calibrated:
            for name in circular_fields:
                object.__setattr__(self, name, fixed_tuple(name, getattr(self, name), 2))
        self.validate()
        object.__setattr__(self, "n_angles", int(self.n_angles))
        object.__setattr__(self, "volume_size", tuple(map(int, self.volume_size)))
        object.__setattr__(self, "detector_size", tuple(map(int, self.detector_size)))
        object.__setattr__(self, "voxel_size", tuple(map(float, self.voxel_size)))
        object.__setattr__(self, "volume_center", tuple(map(float, self.volume_center)))
        if self.is_calibrated:
            vectors = np.asarray(self._calibrated_vectors, dtype=np.float64)
            object.__setattr__(self, "_calibrated_vectors", tuple(map(tuple, vectors.tolist())))
            object.__setattr__(self, "detector_spacing", common_detector_spacing(vectors))
        else:
            object.__setattr__(self, "source_distance", float(self.source_distance))
            object.__setattr__(self, "detector_distance", float(self.detector_distance))
            for name in circular_fields:
                object.__setattr__(self, name, tuple(map(float, getattr(self, name))))
        if self.auto_validate_sampling:
            self._validate_sampling()

    @classmethod
    def from_vectors(
        cls, volume_size, detector_size, vectors, *, voxel_size=(1.0, 1.0, 1.0),
        volume_center=(0.0, 0.0, 0.0), unit: PhysicalUnit = "mm",
    ) -> ConeBeamGeometry:
        """Use rows ``(source, detector_center, step_u, step_v)`` as in ASTRA cone_vec.

        Each item is a world XYZ vector in the same unit as the volume. The
        center is the midpoint of the pixel centers, and the steps point
        toward increasing indices in the respective detector directions.
        """
        vectors = vector_array(vectors)
        return cls(
            volume_size, len(vectors), detector_size, angle_range=None, detector_offset=None,
            voxel_size=voxel_size, unit=unit, volume_center=volume_center, _calibrated_vectors=vectors,
        )

    @classmethod
    def from_helix(
        cls, volume_size, n_angles, detector_size, *, detector_spacing,
        source_distance, detector_distance, axial_travel_per_turn,
        angle_range=(0.0, math.tau), start_z=None, detector_offset=(0.0, 0.0),
        voxel_size=(1.0, 1.0, 1.0), volume_center=(0.0, 0.0, 0.0),
        unit: PhysicalUnit = "mm", angle_endpoint: bool = False,
    ) -> ConeBeamGeometry:
        """Generate an ideal cone-beam helix about the world Z axis through the volume center.

        ``angle_range`` is an unwrapped, directed interval in radians. The
        source and detector advance together by ``axial_travel_per_turn`` in
        world Z per complete turn in acquisition order. A positive value
        always advances toward +Z, for either direction of rotation. Set
        ``angle_endpoint=True`` to include the final angle as a sample.

        ``start_z`` sets the absolute Z of the first source position. By
        default, the first and last sampled source positions are centered
        about ``volume_center[2]``. Lengths use the geometry's ``unit``.
        The result stores explicit view poses for a matched adjoint and
        OS-SART reconstruction.
        """
        positive_count("n_angles", n_angles)
        if n_angles < 2:
            raise ValueError("A helical scan requires at least two views.")
        if not isinstance(angle_endpoint, bool):
            raise ValueError("angle_endpoint must be a bool.")
        angle_start, angle_stop = fixed_tuple("angle_range", angle_range, 2)
        finite_real("angle_range", angle_start)
        finite_real("angle_range", angle_stop)
        angular_span = float(angle_stop) - float(angle_start)
        if angular_span == 0:
            raise ValueError("angle_range must span a nonzero interval.")
        finite_real("axial_travel_per_turn", axial_travel_per_turn)
        if axial_travel_per_turn == 0:
            raise ValueError("axial_travel_per_turn must be nonzero for a helical scan.")
        finite_real("source_distance", source_distance, positive=True)
        finite_real("detector_distance", detector_distance, positive=True)
        finite_real("source-to-detector distance", float(source_distance) + float(detector_distance), positive=True)
        detector_spacing = fixed_tuple("detector_spacing", detector_spacing, 2)
        for spacing in detector_spacing:
            finite_real("detector_spacing", spacing, positive=True)
        detector_offset = fixed_tuple("detector_offset", detector_offset, 2)
        for offset in detector_offset:
            finite_real("detector_offset", offset)
        volume_center = fixed_tuple("volume_center", volume_center, 3)
        for component in volume_center:
            finite_real("volume_center", component)

        through_scan = np.linspace(0.0, angular_span, num=int(n_angles), endpoint=angle_endpoint)
        initial_phase = math.remainder(float(angle_start), math.tau)
        axial_motion = (np.abs(through_scan) / math.tau) * float(axial_travel_per_turn)
        if start_z is None:
            height = float(volume_center[2]) + (axial_motion - axial_motion[-1] / 2)
        else:
            finite_real("start_z", start_z)
            height = float(start_z) + axial_motion
        origins = np.broadcast_to(np.asarray(volume_center, dtype=np.float64), (int(n_angles), 3)).copy()
        origins[:, 2] = height
        vectors = axial_view_vectors(
            initial_phase + through_scan, origins, source_distance, detector_distance, detector_spacing, detector_offset,
        )
        return cls.from_vectors(
            volume_size, detector_size, vectors, voxel_size=voxel_size, volume_center=volume_center, unit=unit,
        )

    @classmethod
    def from_intrinsics(
        cls, volume_size, detector_size, *, intrinsics, world_to_source,
        source_to_detector=None, detector_u_spacing=None,
        voxel_size=(1.0, 1.0, 1.0), volume_center=(0.0, 0.0, 0.0), unit: PhysicalUnit = "mm",
    ) -> ConeBeamGeometry:
        """Use pinhole intrinsics K and extrinsics [R|t] for every measured view.

        ``world_to_source`` maps a world point to source-camera coordinates.
        Positive camera Z points toward the detector. K is in zero-based
        pixel-center coordinates and can be shared or per-view. The detector
        plane is set by its normal distance or its U pixel pitch, in world units.
        """
        detector_size = fixed_tuple("detector_size", detector_size, 2)
        k = camera_array("intrinsics", intrinsics, (3, 3))
        poses = source_poses(world_to_source)
        if len(k) not in (1, len(poses)):
            raise ValueError("intrinsics must be shared or match the number of world_to_source views.")
        lower = k[:, (1, 2, 2, 2), (0, 0, 1, 2)]
        focal_lengths = np.diagonal(k, axis1=1, axis2=2)[:, :2]
        if not np.allclose(lower, (0, 0, 0, 1), atol=1e-8, rtol=0) or (focal_lengths <= 0).any():
            raise ValueError("intrinsics must be upper triangular with positive focal lengths and K[2, 2] = 1.")
        rotation = poses[:, :, :3]
        if not np.allclose(rotation @ rotation.transpose(0, 2, 1), np.eye(3), rtol=0, atol=1e-5) or (
            np.linalg.det(rotation) <= 0
        ).any():
            raise ValueError("world_to_source must contain proper rotations R and translations t.")
        vectors = vectors_from_matrices(
            k @ poses, detector_size, source_to_detector=source_to_detector, detector_u_spacing=detector_u_spacing,
        )
        return cls.from_vectors(
            volume_size, detector_size, vectors, voxel_size=voxel_size, volume_center=volume_center, unit=unit,
        )

    @classmethod
    def from_projection_matrices(
        cls, volume_size, detector_size, projection_matrices, *, source_to_detector=None, detector_u_spacing=None,
        voxel_size=(1.0, 1.0, 1.0), volume_center=(0.0, 0.0, 0.0), unit: PhysicalUnit = "mm",
    ) -> ConeBeamGeometry:
        """Use a projective 3×4 matrix from world XYZ to zero-based detector pixels.

        Each matrix may be scaled by any nonzero factor. Its forward half
        space is oriented toward the volume center. Supply the physical
        ``source_to_detector`` normal distance or ``detector_u_spacing``.
        """
        detector_size = fixed_tuple("detector_size", detector_size, 2)
        volume_center = fixed_tuple("volume_center", volume_center, 3)
        for component in volume_center:
            finite_real("volume_center", component)
        matrices = camera_array("projection_matrices", projection_matrices, (3, 4))
        vectors = vectors_from_matrices(
            matrices, detector_size, source_to_detector=source_to_detector, detector_u_spacing=detector_u_spacing,
            facing=np.asarray(volume_center, dtype=np.float64),
        )
        return cls.from_vectors(
            volume_size, detector_size, vectors, voxel_size=voxel_size, volume_center=volume_center, unit=unit,
        )

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated_vectors is not None

    @property
    def view_vectors(self) -> np.ndarray:
        """World-coordinate rows ``(source, detector_center, step_u, step_v)``."""
        if self.is_calibrated:
            return np.asarray(self._calibrated_vectors, dtype=np.float64)
        return axial_view_vectors(
            self.angles.astype(np.float64), np.asarray(self.volume_center), self.source_distance,
            self.detector_distance, self.detector_spacing, self.detector_offset,
        )

    def _require_circular(self) -> None:
        if self.is_calibrated:
            raise ValueError("A circular scan model is required. Per-view poses are available in view_vectors.")

    def _validate_sampling(self) -> None:
        SamplingValidator._report_if_invalid(
            SamplingValidator.validate_conebeam(self), "Cone Beam Geometry"
        )

    def get_type(self) -> GeometryType:
        return GeometryType.CONEBEAM

    def validate(self) -> None:
        for size in self.volume_size:
            positive_count("volume_size", size)
        for size in self.detector_size:
            positive_count("detector_size", size)
        for size in self.voxel_size:
            finite_real("voxel_size", size, positive=True)
        for component in self.volume_center:
            finite_real("volume_center", component)
        if self.is_calibrated:
            positive_count("n_views", self.n_views)
            if self.unit not in ("mm", "cm", "normalized"):
                raise ValueError("unit must be 'mm', 'cm' or 'normalized'")
            vectors = vector_array(self._calibrated_vectors)
            if len(vectors) != self.n_views:
                raise ValueError("The number of views must match the calibration vectors.")
            if any(value is not None for value in (
                self.angle_range, self.angle_endpoint, self.source_distance, self.detector_distance, self.detector_offset,
            )):
                raise ValueError("Use either the circular scan parameters or an explicit-view constructor.")
            validate_vectors(vectors, self.detector_size, self.volume_center)
            return
        validate_acquisition(self)
        for spacing in self.detector_spacing:
            finite_real("detector_spacing", spacing, positive=True)
        for offset in self.detector_offset:
            finite_real("detector_offset", offset)
        finite_real("source_distance", self.source_distance, positive=True)
        finite_real("detector_distance", self.detector_distance, positive=True)
        finite_real("source-to-detector distance", self.source_distance + self.detector_distance, positive=True)

    def get_compatible_methods(self) -> List[ReconstructionMethod]:
        if self.is_calibrated:
            return [ReconstructionMethod.SART, ReconstructionMethod.CGLS]
        return [ReconstructionMethod.FDK, ReconstructionMethod.SART, ReconstructionMethod.CGLS]

    @property
    def detector_center(self) -> Tuple[float, float]:
        return ((self.detector_size[0] - 1) * 0.5, (self.detector_size[1] - 1) * 0.5)

    @property
    def fan_angle_max(self) -> float:
        """横向最大扇角 γ_max（弧度）"""
        self._require_circular()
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
        self._require_circular()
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
        self._require_circular()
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
        info = {
            "unit": self.unit,
            "voxel_size": f"{self.voxel_size[0]}x{self.voxel_size[1]}x{self.voxel_size[2]} {self.unit}^3",
            "fov": f"{fov[0]:.1f}x{fov[1]:.1f}x{fov[2]:.1f} {self.unit}^3",
        }
        if self.is_calibrated:
            info["views"] = self.n_views
        else:
            cone_u, cone_v = self.cone_angle
            info["cone_angle"] = f"{np.rad2deg(cone_u):.2f} deg x {np.rad2deg(cone_v):.2f} deg"
            info["sid"] = f"{self.source_distance + self.detector_distance} {self.unit}"
        return info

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
        if self.is_calibrated:
            print(f"Explicit Views      : {info['views']}")
        else:
            print(f"SID                 : {info['sid']}")
            print(f"Cone Angle          : {info['cone_angle']}")
        print(f"Detector Size       : {self.detector_size[0]}x{self.detector_size[1]}")
        if self.detector_spacing is not None:
            print(f"Detector Spacing    : {self.detector_spacing[0]}x{self.detector_spacing[1]} {self.unit}")
        print("=" * 70)
