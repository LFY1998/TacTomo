"""
Fan-beam geometry definition.

Notes:
- This module only contains geometry data and validation/derived properties;
- Parker/short-scan analysis belongs to the geometry layer;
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
    # ✅ 新增参数
    pixel_size: float = 1.0
    unit: PhysicalUnit = "mm"
    auto_validate_sampling: bool = False  # ✅ 新增
    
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
        validation_result = SamplingValidator.validate_fanbeam(self)

        if not validation_result["valid"]:
            SamplingValidator.print_validation_report(
                validation_result, "Fan Beam Geometry"
            )

    def get_type(self) -> GeometryType:
        return GeometryType.FANBEAM

    def validate(self) -> None:
        assert self.n_angles > 0, "n_angles must be positive"
        assert self.n_detectors > 0, "n_detectors must be positive"
        assert self.source_distance > 0, "source_distance must be positive"
        assert self.detector_distance > 0, "detector_distance must be positive"
        assert self.detector_spacing > 0, "detector_spacing must be positive"
        assert self.pixel_size > 0, "pixel_size must be positive"
        assert np.isfinite(self.detector_offset), "detector_offset must be finite"

    def get_compatible_methods(self) -> List[ReconstructionMethod]:
        return [
            ReconstructionMethod.FBP,
            ReconstructionMethod.SART,
            ReconstructionMethod.OSEM,
        ]

    def _check_physical_consistency(self) -> None:
        fov = self.fov
        max_fan_angle = np.arctan(
            (self.n_detectors * self.detector_spacing / 2)
            / (self.source_distance + self.detector_distance)
        )
        max_inscribed_fov = 2 * self.source_distance * np.sin(max_fan_angle)

        if fov > max_inscribed_fov * 0.95:
            warnings.warn(
                f"[Physical Check] FOV ({fov:.2f}{self.unit}) exceeds inscribed circle "
                f"({max_inscribed_fov:.2f}{self.unit}).",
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

    @property
    def scan_range(self) -> float:
        """实际扫描角度范围（弧度）"""
        return float(abs(self.angle_range[1] - self.angle_range[0]))

    @property
    def fan_angle_max(self) -> float:
        """最大扇角 γ_max（弧度）"""
        sid = self.source_distance + self.detector_distance
        half_detector = 0.5 * self.n_detectors * self.detector_spacing
        return float(np.arctan(half_detector / sid))

    @property
    def min_short_scan_angle(self) -> float:
        """Parker 短扫所需的最小角度（弧度）"""
        return float(np.pi + 2.0 * self.fan_angle_max)

    @property
    def scan_mode(self) -> str:
        """当前扫描类型：full/parker/adaptive/insufficient"""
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

    def _report_scan_mode(self) -> None:
        """打印扫描范围对应的类型"""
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
            f"[FanBeamGeometry] 扫描角度: {scan_deg:.2f}° "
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


# ==================== ConeBeamGeometry ====================


