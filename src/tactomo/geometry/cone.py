"""
Cone-beam geometry definition.

Notes:
- This module only contains geometry data and validation/derived properties;
- Parker/short-scan analysis belongs to the geometry layer;
- Sampling diagnostics are delegated to `tactomo.geometry.validator.SamplingValidator`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np

from ..types import GeometryType, PhysicalUnit, ReconstructionMethod
from .base import CTGeometry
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
    # ✅ 新增参数
    voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    unit: PhysicalUnit = "mm"
    auto_validate_sampling: bool = False  # ✅ 新增

    def __post_init__(self):
        self.validate()
        if any(v != 1.0 for v in self.voxel_size) or self.unit != "normalized":
            self._check_physical_consistency()

        # ✅ 新增：采样定理验证
        if self.auto_validate_sampling:
            self._validate_sampling()
        self._report_scan_mode()

    def _validate_sampling(self) -> None:
        """验证采样参数（新增方法）"""
        validation_result = SamplingValidator.validate_conebeam(self)

        if not validation_result["valid"]:
            SamplingValidator.print_validation_report(
                validation_result, "Cone Beam Geometry"
            )

    def get_type(self) -> GeometryType:
        return GeometryType.CONEBEAM

    def validate(self) -> None:
        assert all(s > 0 for s in self.volume_size), "volume_size must be positive"
        assert self.n_angles > 0, "n_angles must be positive"
        assert all(s > 0 for s in self.detector_size), "detector_size must be positive"
        assert all(
            s > 0 for s in self.detector_spacing
        ), "detector_spacing must be positive"
        assert self.source_distance > 0, "source_distance must be positive"
        assert self.detector_distance > 0, "detector_distance must be positive"
        assert all(v > 0 for v in self.voxel_size), "voxel_size must be positive"
        assert len(self.detector_offset) == 2, "detector_offset must be (u,v)"
        assert all(np.isfinite(v) for v in self.detector_offset), "detector_offset must be finite"

    def get_compatible_methods(self) -> List[ReconstructionMethod]:
        return [ReconstructionMethod.FDK, ReconstructionMethod.SART]

    def _check_physical_consistency(self) -> None:
        fov = self.fov
        det_coverage_u = self.detector_size[0] * self.detector_spacing[0]
        max_inscribed = (
            2
            * self.source_distance
            * np.tan(
                np.arctan(
                    det_coverage_u
                    / (2 * (self.source_distance + self.detector_distance))
                )
            )
        )

        if fov[0] > max_inscribed * 0.95 or fov[1] > max_inscribed * 0.95:
            warnings.warn(
                f"[Physical Check] FOV ({fov[0]:.1f}x{fov[1]:.1f}{self.unit}) "
                f"may exceed coverage (max: {max_inscribed:.1f}{self.unit}).",
                UserWarning,
            )

    @property
    def detector_center(self) -> Tuple[float, float]:
        return ((self.detector_size[0] - 1) * 0.5, (self.detector_size[1] - 1) * 0.5)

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

    @property
    def scan_range(self) -> float:
        """实际扫描角度范围（弧度）"""
        return float(abs(self.angle_range[1] - self.angle_range[0]))

    @property
    def fan_angle_max(self) -> float:
        """横向最大扇角 γ_max（弧度）"""
        sid = self.source_distance + self.detector_distance
        half_detector = 0.5 * self.detector_size[0] * self.detector_spacing[0]
        return float(np.arctan(half_detector / sid))

    @property
    def min_short_scan_angle(self) -> float:
        """最小 Parker 短扫角度（弧度）"""
        return float(np.pi + 2.0 * self.fan_angle_max)

    @property
    def scan_mode(self) -> str:
        """当前扫描类型"""
        scan = self.scan_range
        min_angle = self.min_short_scan_angle
        if np.isclose(scan, 2 * np.pi, atol=1e-3):
            return "full"
        if np.isclose(scan, min_angle, atol=1e-3):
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

    def _report_scan_mode(self) -> None:
        """打印扫描角度分类"""
        mode = self.scan_mode
        scan_deg = np.rad2deg(self.scan_range)
        start_deg = np.rad2deg(self.angle_range[0])
        end_deg = np.rad2deg(self.angle_range[1])
        min_deg = np.rad2deg(self.min_short_scan_angle)
        gamma_max_deg = np.rad2deg(self.fan_angle_max)
        mapping = {
            "full": "全扫描 (Full Scan)",
            "parker": "标准短扫 (Parker)",
            "adaptive": "超短扫 (Adaptive)",
            "insufficient": "数据不足 (Insufficient)",
        }
        label = mapping.get(mode, mode)
        print(
            f"[ConeBeamGeometry] 扫描角度: {scan_deg:.2f}° "
            f"(范围 {start_deg:.2f}° -> {end_deg:.2f}°) -> {label}"
        )
        print(
            f"  · 最小短扫角度: {min_deg:.2f}° (180° + 2*γ_max, γ_max={gamma_max_deg:.2f}°)"
        )
        if mode == "insufficient":
            print(
                f"  · 至少需要 {min_deg:.2f}° 才能满足 Parker 短扫，"
                "建议增加角度或调整几何。"
            )


# ==================== Utility Functions ====================


