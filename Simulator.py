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
Backend = Literal["numpy", "torch"]
PhysicalUnit = Literal["mm", "cm", "normalized"]
PI = 3.1415926535897932384626433832795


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


class SamplingValidator:
    """采样定理验证工具"""

    @staticmethod
    def validate_parallel_beam(geometry: "ParallelBeamGeometry") -> Dict[str, Any]:
        """验证平行束几何参数"""
        fov = geometry.fov
        detector_coverage = geometry.n_detectors * geometry.detector_spacing
        max_ray_length = fov * np.sqrt(2)

        # 1. 探测器覆盖检查
        min_detector_coverage = max_ray_length * 1.05  # 建议 5% 裕度
        coverage_ratio = detector_coverage / max_ray_length
        coverage_ok = coverage_ratio >= 0.95

        # 2. 角度采样检查（Nyquist）
        max_img_size = max(geometry.img_size_2d)
        min_angles = int(np.ceil(np.pi / 2 * max_img_size))
        angle_ratio = geometry.n_angles / min_angles
        angles_ok = angle_ratio >= 1.0

        # 3. 探测器采样检查
        min_detectors = int(np.ceil(np.pi / 2 * max_img_size * 1.2))  # 建议 20% 裕度
        detector_ratio = geometry.n_detectors / min_detectors
        detectors_ok = detector_ratio >= 0.95

        # 生成推荐参数
        recommendations = {}
        if not coverage_ok:
            recommendations["detector_coverage"] = {
                "current": detector_coverage,
                "minimum": max_ray_length,
                "recommended": min_detector_coverage,
                "n_detectors_recommended": int(
                    np.ceil(min_detector_coverage / geometry.detector_spacing)
                ),
            }

        if not angles_ok:
            recommendations["n_angles"] = {
                "current": geometry.n_angles,
                "minimum": min_angles,
                "recommended": int(min_angles * 1.2),
            }

        if not detectors_ok:
            recommendations["n_detectors"] = {
                "current": geometry.n_detectors,
                "minimum": int(np.ceil(np.pi / 2 * max_img_size)),
                "recommended": min_detectors,
            }

        return {
            "valid": coverage_ok and angles_ok and detectors_ok,
            "checks": {
                "detector_coverage": {
                    "passed": coverage_ok,
                    "ratio": coverage_ratio,
                    "message": f"Detector coverage: {coverage_ratio:.1%} of required",
                },
                "angular_sampling": {
                    "passed": angles_ok,
                    "ratio": angle_ratio,
                    "message": f"Angular sampling: {angle_ratio:.2f}x Nyquist rate",
                },
                "detector_sampling": {
                    "passed": detectors_ok,
                    "ratio": detector_ratio,
                    "message": f"Detector sampling: {detector_ratio:.1%} of recommended",
                },
            },
            "recommendations": recommendations,
        }

    @staticmethod
    def validate_fanbeam(geometry: "FanBeamGeometry") -> Dict[str, Any]:
        """验证扇形束几何参数"""
        SID = geometry.source_distance + geometry.detector_distance
        SOD = geometry.source_distance  # 假设物体在旋转中心
        magnification = SID / SOD
        fov = geometry.fov
        detector_length = geometry.n_detectors * geometry.detector_spacing
        max_img_size = max(geometry.img_size_2d)

        # 1. 探测器覆盖检查（考虑放大和对角线）
        min_detector_length = np.sqrt(2) * fov * magnification
        coverage_ratio = detector_length / min_detector_length
        coverage_ok = coverage_ratio >= 0.95

        # 2. 角度采样检查
        min_angles = int(np.ceil(np.pi / 2 * max_img_size))
        angle_ratio = geometry.n_angles / min_angles
        angles_ok = angle_ratio >= 1.0

        # 3. 探测器采样检查（考虑放大）
        min_detectors_nyquist = int(np.ceil(np.pi / 2 * max_img_size * magnification))
        min_detectors_recommended = int(np.ceil(min_detectors_nyquist * 1.2))
        detector_ratio = geometry.n_detectors / min_detectors_nyquist
        detectors_ok = detector_ratio >= 1.0

        # 4. 扇角检查（不应超过 60°，建议 < 50°）
        fan_angle_deg = np.rad2deg(geometry.fan_angle)
        fan_angle_ok = fan_angle_deg <= 60.0

        # 生成推荐参数
        recommendations = {}
        if not coverage_ok:
            recommended_n_det = int(
                np.ceil(min_detector_length * 1.05 / geometry.detector_spacing)
            )
            recommendations["detector_coverage"] = {
                "current": detector_length,
                "minimum": min_detector_length,
                "recommended": min_detector_length * 1.05,
                "n_detectors_recommended": recommended_n_det,
                "detector_spacing_alternative": detector_length / recommended_n_det,
            }

        if not angles_ok:
            recommendations["n_angles"] = {
                "current": geometry.n_angles,
                "minimum": min_angles,
                "recommended": int(min_angles * 1.2),
            }

        if not detectors_ok:
            recommendations["n_detectors"] = {
                "current": geometry.n_detectors,
                "minimum": min_detectors_nyquist,
                "recommended": min_detectors_recommended,
                "note": f"Required due to magnification factor {magnification:.2f}",
            }

        if not fan_angle_ok:
            max_acceptable_det_length = 2 * SID * np.tan(np.deg2rad(50))
            recommendations["fan_angle"] = {
                "current": f"{fan_angle_deg:.1f}°",
                "maximum": "60°",
                "recommended": "< 50°",
                "detector_length_for_50deg": max_acceptable_det_length,
                "n_detectors_for_50deg": int(
                    np.ceil(max_acceptable_det_length / geometry.detector_spacing)
                ),
            }

        return {
            "valid": coverage_ok and angles_ok and detectors_ok and fan_angle_ok,
            "checks": {
                "detector_coverage": {
                    "passed": coverage_ok,
                    "ratio": coverage_ratio,
                    "message": f"Detector coverage: {coverage_ratio:.1%} (with {magnification:.2f}x magnification)",
                },
                "angular_sampling": {
                    "passed": angles_ok,
                    "ratio": angle_ratio,
                    "message": f"Angular sampling: {angle_ratio:.2f}x Nyquist rate",
                },
                "detector_sampling": {
                    "passed": detectors_ok,
                    "ratio": detector_ratio,
                    "message": f"Detector sampling: {detector_ratio:.1%} of Nyquist (mag={magnification:.2f})",
                },
                "fan_angle": {
                    "passed": fan_angle_ok,
                    "value": fan_angle_deg,
                    "message": f"Fan angle: {fan_angle_deg:.1f}° ({'OK' if fan_angle_ok else 'Too large'})",
                },
            },
            "recommendations": recommendations,
        }

    @staticmethod
    def validate_conebeam(geometry: "ConeBeamGeometry") -> Dict[str, Any]:
        """验证锥束几何参数"""
        SID = geometry.source_distance + geometry.detector_distance
        SOD = geometry.source_distance
        magnification = SID / SOD
        fov = geometry.fov
        detector_size_u = geometry.detector_size[0] * geometry.detector_spacing[0]
        detector_size_v = geometry.detector_size[1] * geometry.detector_spacing[1]
        max_volume_size = max(geometry.volume_size[:2])  # 忽略 Z 方向

        # 1. 探测器覆盖检查（U 和 V 方向）
        min_detector_u = np.sqrt(2) * max(fov[:2]) * magnification
        min_detector_v = fov[2] * magnification
        coverage_u_ratio = detector_size_u / min_detector_u
        coverage_v_ratio = detector_size_v / min_detector_v
        coverage_ok = coverage_u_ratio >= 0.95 and coverage_v_ratio >= 0.95

        # 2. 角度采样检查
        min_angles = int(np.ceil(np.pi / 2 * max_volume_size))
        angle_ratio = geometry.n_angles / min_angles
        angles_ok = angle_ratio >= 1.0

        # 3. 探测器采样检查（U 和 V 方向）
        min_det_u_nyquist = int(np.ceil(np.pi / 2 * max_volume_size * magnification))
        min_det_v_nyquist = int(np.ceil(geometry.volume_size[2] * magnification))
        min_det_u_recommended = int(np.ceil(min_det_u_nyquist * 1.2))
        min_det_v_recommended = int(np.ceil(min_det_v_nyquist * 1.2))

        detector_u_ratio = geometry.detector_size[0] / min_det_u_nyquist
        detector_v_ratio = geometry.detector_size[1] / min_det_v_nyquist
        detectors_ok = detector_u_ratio >= 1.0 and detector_v_ratio >= 1.0

        # 4. 锥角检查
        cone_angle_u, cone_angle_v = geometry.cone_angle
        cone_u_deg = np.rad2deg(cone_angle_u)
        cone_v_deg = np.rad2deg(cone_angle_v)
        cone_angle_ok = cone_u_deg <= 30.0 and cone_v_deg <= 30.0  # FDK 近似要求

        # 生成推荐参数
        recommendations = {}
        if not coverage_ok:
            recommendations["detector_coverage"] = {
                "current_u": detector_size_u,
                "current_v": detector_size_v,
                "minimum_u": min_detector_u,
                "minimum_v": min_detector_v,
                "recommended_u": min_detector_u * 1.05,
                "recommended_v": min_detector_v * 1.05,
                "n_detectors_u_recommended": int(
                    np.ceil(min_detector_u * 1.05 / geometry.detector_spacing[0])
                ),
                "n_detectors_v_recommended": int(
                    np.ceil(min_detector_v * 1.05 / geometry.detector_spacing[1])
                ),
            }

        if not angles_ok:
            recommendations["n_angles"] = {
                "current": geometry.n_angles,
                "minimum": min_angles,
                "recommended": int(min_angles * 1.2),
            }

        if not detectors_ok:
            recommendations["detector_sampling"] = {
                "current_u": geometry.detector_size[0],
                "current_v": geometry.detector_size[1],
                "minimum_u": min_det_u_nyquist,
                "minimum_v": min_det_v_nyquist,
                "recommended_u": min_det_u_recommended,
                "recommended_v": min_det_v_recommended,
                "note": f"Required due to magnification factor {magnification:.2f}",
            }

        if not cone_angle_ok:
            max_det_u_30deg = 2 * SID * np.tan(np.deg2rad(15))  # ±15° = 30° total
            max_det_v_30deg = 2 * SID * np.tan(np.deg2rad(15))
            recommendations["cone_angle"] = {
                "current_u": f"{cone_u_deg:.1f}°",
                "current_v": f"{cone_v_deg:.1f}°",
                "maximum": "30° (FDK approximation limit)",
                "detector_size_u_for_30deg": max_det_u_30deg,
                "detector_size_v_for_30deg": max_det_v_30deg,
                "n_detectors_u_for_30deg": int(
                    np.ceil(max_det_u_30deg / geometry.detector_spacing[0])
                ),
                "n_detectors_v_for_30deg": int(
                    np.ceil(max_det_v_30deg / geometry.detector_spacing[1])
                ),
            }

        return {
            "valid": coverage_ok and angles_ok and detectors_ok and cone_angle_ok,
            "checks": {
                "detector_coverage": {
                    "passed": coverage_ok,
                    "ratio_u": coverage_u_ratio,
                    "ratio_v": coverage_v_ratio,
                    "message": f"Detector coverage: U={coverage_u_ratio:.1%}, V={coverage_v_ratio:.1%}",
                },
                "angular_sampling": {
                    "passed": angles_ok,
                    "ratio": angle_ratio,
                    "message": f"Angular sampling: {angle_ratio:.2f}x Nyquist rate",
                },
                "detector_sampling": {
                    "passed": detectors_ok,
                    "ratio_u": detector_u_ratio,
                    "ratio_v": detector_v_ratio,
                    "message": f"Detector sampling: U={detector_u_ratio:.1%}, V={detector_v_ratio:.1%}",
                },
                "cone_angle": {
                    "passed": cone_angle_ok,
                    "value_u": cone_u_deg,
                    "value_v": cone_v_deg,
                    "message": f"Cone angle: U={cone_u_deg:.1f}°, V={cone_v_deg:.1f}° ({'OK' if cone_angle_ok else 'Exceeds FDK limit'})",
                },
            },
            "recommendations": recommendations,
        }

    @staticmethod
    def print_validation_report(validation_result: Dict[str, Any], geometry_name: str):
        """打印验证报告"""
        print("\n" + "=" * 70)
        print(f"{geometry_name} - Sampling Validation Report")
        print("=" * 70)

        # 总体状态
        if validation_result["valid"]:
            print("[OK] Overall Status: PASSED (All sampling criteria met)")
        else:
            print(
                "[WARN] Overall Status: WARNING (Some criteria not met, but reconstruction will proceed)"
            )

        print("\nDetailed Checks:")
        print("-" * 70)

        # 详细检查
        for check_name, check_info in validation_result["checks"].items():
            status = "[OK]" if check_info["passed"] else "[WARN]"
            print(
                f"{status} {check_name.replace('_', ' ').title()}: {check_info['message']}"
            )

        # 推荐参数
        if validation_result["recommendations"]:
            print("\n" + "=" * 70)
            print("Recommended Parameter Adjustments:")
            print("=" * 70)

            for param_name, rec_info in validation_result["recommendations"].items():
                print(f"\n{param_name.replace('_', ' ').title()}:")
                for key, value in rec_info.items():
                    if key != "note":
                        print(f"  - {key}: {value}")
                if "note" in rec_info:
                    print(f"  Note: {rec_info['note']}")

        print("=" * 70 + "\n")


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
    detector_offset: float = 0.0  # 探测器切向偏移（物理单位，与 spacing 同单位）
    # ✅ 新增参数（有默认值，不破坏现有代码）
    pixel_size: float = 1.0  # 像素物理尺寸
    unit: PhysicalUnit = "mm"  # 物理单位
    # ✅ 新增：是否在初始化时自动验证
    auto_validate_sampling: bool = True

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
    auto_validate_sampling: bool = True  # ✅ 新增

    def __post_init__(self):
        self.validate()
        if self.pixel_size != 1.0 or self.unit != "normalized":
            self._check_physical_consistency()

        # ✅ 新增：采样定理验证
        if self.auto_validate_sampling:
            self._validate_sampling()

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
    auto_validate_sampling: bool = True  # ✅ 新增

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


class TensorUtils:
    """张量工具类"""

    @staticmethod
    def to_backend(
        data: TensorType, backend: Backend, device: Optional[torch.device] = None
    ) -> TensorType:
        """转换到指定后端"""
        if backend == "torch":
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
    def validate_shape(
        data: TensorType, expected_ndim: int, name: str = "tensor"
    ) -> None:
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

try:
    ti.init(arch=ti.cuda, default_fp=ti.f32)
except Exception:
    ti.init(arch=ti.vulkan if ti._lib.core.with_vulkan() else ti.cpu, default_fp=ti.f32)


@ti.func
def bilinear_interpolate(image: ti.template(), x: ti.f32, y: ti.f32) -> ti.f32:
    """双线性插值（修复边界检查）"""
    height, width = image.shape[0], image.shape[1]

    # ✅ 修复：先限制输入范围
    x = ti.max(0.0, ti.min(ti.f32(width - 1.001), x))
    y = ti.max(0.0, ti.min(ti.f32(height - 1.001), y))

    x0 = int(ti.floor(x))
    y0 = int(ti.floor(y))

    # 双重保险
    x0 = ti.max(0, ti.min(width - 2, x0))
    y0 = ti.max(0, ti.min(height - 2, y0))

    fx = x - x0
    fy = y - y0

    v00 = image[y0, x0]
    v10 = image[y0, x0 + 1]
    v01 = image[y0 + 1, x0]
    v11 = image[y0 + 1, x0 + 1]

    fx_smooth = fx * fx * (3.0 - 2.0 * fx)
    fy_smooth = fy * fy * (3.0 - 2.0 * fy)

    v0 = v00 * (1.0 - fx_smooth) + v10 * fx_smooth
    v1 = v01 * (1.0 - fx_smooth) + v11 * fx_smooth

    return v0 * (1.0 - fy_smooth) + v1 * fy_smooth


@ti.func
def trilinear_interpolate(
    volume: ti.template(), x: ti.f32, y: ti.f32, z: ti.f32
) -> ti.f32:
    """三线性插值，供 Joseph 锥束积分调用"""
    nx, ny, nz = volume.shape[0], volume.shape[1], volume.shape[2]

    x = ti.max(0.0, ti.min(ti.f32(nx - 1.001), x))
    y = ti.max(0.0, ti.min(ti.f32(ny - 1.001), y))
    z = ti.max(0.0, ti.min(ti.f32(nz - 1.001), z))

    x0 = int(ti.floor(x))
    y0 = int(ti.floor(y))
    z0 = int(ti.floor(z))

    x0 = ti.max(0, ti.min(nx - 2, x0))
    y0 = ti.max(0, ti.min(ny - 2, y0))
    z0 = ti.max(0, ti.min(nz - 2, z0))

    fx = x - x0
    fy = y - y0
    fz = z - z0

    c000 = volume[x0, y0, z0]
    c100 = volume[x0 + 1, y0, z0]
    c010 = volume[x0, y0 + 1, z0]
    c001 = volume[x0, y0, z0 + 1]
    c110 = volume[x0 + 1, y0 + 1, z0]
    c101 = volume[x0 + 1, y0, z0 + 1]
    c011 = volume[x0, y0 + 1, z0 + 1]
    c111 = volume[x0 + 1, y0 + 1, z0 + 1]

    c00 = c000 * (1.0 - fx) + c100 * fx
    c01 = c001 * (1.0 - fx) + c101 * fx
    c10 = c010 * (1.0 - fx) + c110 * fx
    c11 = c011 * (1.0 - fx) + c111 * fx

    c0 = c00 * (1.0 - fy) + c10 * fy
    c1 = c01 * (1.0 - fy) + c11 * fy

    return c0 * (1.0 - fz) + c1 * fz


@ti.func
def joseph_integrate_2d(
    image: ti.template(),
    pixel_size: ti.f32,
    center_offset: ti.f32,
    start_x: ti.f32,
    start_y: ti.f32,
    dir_x: ti.f32,
    dir_y: ti.f32,
    t_min: ti.f32,
    t_max: ti.f32,
) -> ti.f32:
    """Joseph 2D 线积分（主轴自适应步长）"""
    height, width = image.shape[0], image.shape[1]
    scaled_x = ti.abs(dir_x) / pixel_size
    scaled_y = ti.abs(dir_y) / pixel_size
    dominant = ti.max(scaled_x, scaled_y)

    sum_val = 0.0
    if dominant >= 1e-6:
        segment = 1.0 / dominant
        n_segments = int(ti.ceil((t_max - t_min) / segment))

        for seg in range(n_segments):
            t_start = t_min + ti.f32(seg) * segment
            if t_start >= t_max:
                break
            t_end = ti.min(t_start + segment, t_max)
            t_mid = 0.5 * (t_start + t_end)

            x_mid = start_x + t_mid * dir_x
            y_mid = start_y + t_mid * dir_y
            x_idx = x_mid / pixel_size + center_offset
            y_idx = y_mid / pixel_size + center_offset

            if 0 <= x_idx < width - 1 and 0 <= y_idx < height - 1:
                sum_val += bilinear_interpolate(image, x_idx, y_idx) * (t_end - t_start)

    return sum_val


@ti.func
def joseph_integrate_3d(
    volume: ti.template(),
    voxel_size_x: ti.f32,
    voxel_size_y: ti.f32,
    voxel_size_z: ti.f32,
    center_x: ti.f32,
    center_y: ti.f32,
    center_z: ti.f32,
    start_x: ti.f32,
    start_y: ti.f32,
    start_z: ti.f32,
    dir_x: ti.f32,
    dir_y: ti.f32,
    dir_z: ti.f32,
    t_min: ti.f32,
    t_max: ti.f32,
) -> ti.f32:
    """Joseph 3D 线积分（主轴自适应步长 + 三线性插值）"""
    nx, ny, nz = volume.shape[0], volume.shape[1], volume.shape[2]

    scaled_x = ti.abs(dir_x) / voxel_size_x
    scaled_y = ti.abs(dir_y) / voxel_size_y
    scaled_z = ti.abs(dir_z) / voxel_size_z
    dominant = ti.max(scaled_x, ti.max(scaled_y, scaled_z))

    sum_val = 0.0
    if dominant >= 1e-6:
        segment = 1.0 / dominant
        n_segments = int(ti.ceil((t_max - t_min) / segment))

        for seg in range(n_segments):
            t_start = t_min + ti.f32(seg) * segment
            if t_start >= t_max:
                break
            t_end = ti.min(t_start + segment, t_max)
            t_mid = 0.5 * (t_start + t_end)

            x_mid = start_x + t_mid * dir_x
            y_mid = start_y + t_mid * dir_y
            z_mid = start_z + t_mid * dir_z

            x_idx = x_mid / voxel_size_x + center_x
            y_idx = y_mid / voxel_size_y + center_y
            z_idx = z_mid / voxel_size_z + center_z

            if (
                0 <= x_idx < nx - 1
                and 0 <= y_idx < ny - 1
                and 0 <= z_idx < nz - 1
            ):
                sample = trilinear_interpolate(volume, x_idx, y_idx, z_idx)
                sum_val += sample * (t_end - t_start)

    return sum_val


@ti.func
def lanczos2_interpolate_1d(
    data: ti.template(), angle_idx: ti.i32, pos: ti.f32, n: ti.i32
) -> ti.f32:
    """Lanczos-2 插值（修复边界检查）"""
    # ✅ 修复：限制输入范围
    pos = ti.max(0.0, ti.min(ti.f32(n - 1.001), pos))

    idx = int(ti.floor(pos))
    x = pos - idx

    i0 = ti.max(0, idx - 2)
    i1 = ti.max(0, idx - 1)
    i2 = idx
    i3 = ti.min(n - 1, idx + 1)
    i4 = ti.min(n - 1, idx + 2)

    p0 = data[angle_idx, i0]
    p1 = data[angle_idx, i1]
    p2 = data[angle_idx, i2]
    p3 = data[angle_idx, i3]
    p4 = data[angle_idx, i4]

    # Lanczos-2 权重计算（不变）
    w0 = 0.0
    w1 = 0.0
    w2 = 0.0
    w3 = 0.0
    w4 = 0.0

    pi = PI

    t0 = x + 2.0
    if ti.abs(t0) < 1e-6:
        w0 = 1.0
    elif ti.abs(t0) < 2.0:
        pi_t0 = pi * t0
        w0 = (ti.sin(pi_t0) / pi_t0) * (ti.sin(pi_t0 / 2.0) / (pi_t0 / 2.0))

    t1 = x + 1.0
    if ti.abs(t1) < 1e-6:
        w1 = 1.0
    elif ti.abs(t1) < 2.0:
        pi_t1 = pi * t1
        w1 = (ti.sin(pi_t1) / pi_t1) * (ti.sin(pi_t1 / 2.0) / (pi_t1 / 2.0))

    if ti.abs(x) < 1e-6:
        w2 = 1.0
    elif ti.abs(x) < 2.0:
        pi_x = pi * x
        w2 = (ti.sin(pi_x) / pi_x) * (ti.sin(pi_x / 2.0) / (pi_x / 2.0))

    t3 = x - 1.0
    if ti.abs(t3) < 1e-6:
        w3 = 1.0
    elif ti.abs(t3) < 2.0:
        pi_t3 = pi * t3
        w3 = (ti.sin(pi_t3) / pi_t3) * (ti.sin(pi_t3 / 2.0) / (pi_t3 / 2.0))

    t4 = x - 2.0
    if ti.abs(t4) < 1e-6:
        w4 = 1.0
    elif ti.abs(t4) < 2.0:
        pi_t4 = pi * t4
        w4 = (ti.sin(pi_t4) / pi_t4) * (ti.sin(pi_t4 / 2.0) / (pi_t4 / 2.0))

    return p0 * w0 + p1 * w1 + p2 * w2 + p3 * w3 + p4 * w4


INF = 1e9


# ==================== 完全替换 parallel_forward_kernel ====================


@ti.kernel
def parallel_forward_kernel(
    image: ti.template(),
    sinogram: ti.template(),
    angles: ti.template(),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    step_size: ti.f32,
    pixel_size: ti.f32,  # ✅ 新增（默认值保持兼容）
):
    """平行束前向投影 - 支持物理单位"""
    n_angles = angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    half_extent = (
        (img_size - 1) * pixel_size * 0.5
    )  # 图像覆盖的半跨度（以中心像素为原点）
    center_offset = (img_size - 1) * 0.5  # 像素坐标系中心

    ti.loop_config(block_dim=256)
    for angle_idx, det_idx in ti.ndrange(n_angles, n_det):
        angle = angles[angle_idx]
        cos_a, sin_a = ti.cos(angle), ti.sin(angle)

        ray_dir_x, ray_dir_y = sin_a, -cos_a
        t = (det_idx - det_center) * det_spacing + det_offset
        start_x, start_y = t * cos_a, t * sin_a

        t_min, t_max = -half_extent * 2.0, half_extent * 2.0

        if ti.abs(ray_dir_x) > 1e-6:
            t1 = (-half_extent - start_x) / ray_dir_x
            t2 = (half_extent - start_x) / ray_dir_x
            t_min = ti.max(t_min, ti.min(t1, t2))
            t_max = ti.min(t_max, ti.max(t1, t2))

        if ti.abs(ray_dir_y) > 1e-6:
            t1 = (-half_extent - start_y) / ray_dir_y
            t2 = (half_extent - start_y) / ray_dir_y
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
                x = x_phys / pixel_size + center_offset
                y = y_phys / pixel_size + center_offset

                if 0 <= x < img_size and 0 <= y < img_size:
                    v = bilinear_interpolate(image, x, y)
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
    det_offset: ti.f32,
    pixel_size: ti.f32,  # ✅ 新增
):
    """平行束后向投影 - 支持物理单位"""
    n_angles = angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    center_offset = (img_size - 1) * 0.5
    angle_increment = ti.abs(angles[n_angles - 1] - angles[0]) / (n_angles - 1)

    ti.loop_config(block_dim=256)
    for x, y in ti.ndrange(img_size, img_size):
        # ✅ 像素坐标转物理坐标
        pixel_x = (x - center_offset) * pixel_size
        pixel_y = (y - center_offset) * pixel_size
        sum_val = 0.0

        for angle_idx in range(n_angles):
            angle = angles[angle_idx]
            t = pixel_x * ti.cos(angle) + pixel_y * ti.sin(angle)
            det_pos = (t - det_offset) / det_spacing + det_center

            if 0 <= det_pos < n_det:
                sum_val += lanczos2_interpolate_1d(
                    sinogram,  # 完整 field
                    angle_idx,  # 当前角度
                    det_pos,  # 位置
                    n_det,  # 探测器数量
                )
        image[y, x] = sum_val * angle_increment


# ==================== parallel_forward_joseph_kernel ====================


@ti.kernel
def parallel_forward_joseph_kernel(
    image: ti.template(),
    sinogram: ti.template(),
    angles: ti.template(),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    pixel_size: ti.f32,
):
    """平行束前向投影（Joseph，自适应步长 / 物理单位）"""
    n_angles = angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    half_extent = (img_size - 1) * pixel_size * 0.5
    center = (img_size - 1) * 0.5

    ti.loop_config(block_dim=256)
    for angle_idx, det_idx in ti.ndrange(n_angles, n_det):
        angle = angles[angle_idx]
        cos_a, sin_a = ti.cos(angle), ti.sin(angle)

        dir_x, dir_y = sin_a, -cos_a
        t = (det_idx - det_center) * det_spacing + det_offset
        start_x, start_y = t * cos_a, t * sin_a

        t_min = -INF
        t_max = INF

        if ti.abs(dir_x) > 1e-6:
            tx1 = (-half_extent - start_x) / dir_x
            tx2 = (half_extent - start_x) / dir_x
            t_min = ti.max(t_min, ti.min(tx1, tx2))
            t_max = ti.min(t_max, ti.max(tx1, tx2))
        else:
            if ti.abs(start_x) > half_extent:
                t_min, t_max = INF, -INF

        if ti.abs(dir_y) > 1e-6:
            ty1 = (-half_extent - start_y) / dir_y
            ty2 = (half_extent - start_y) / dir_y
            t_min = ti.max(t_min, ti.min(ty1, ty2))
            t_max = ti.min(t_max, ti.max(ty1, ty2))
        else:
            if ti.abs(start_y) > half_extent:
                t_min, t_max = INF, -INF

        sum_val = 0.0
        if t_min < t_max:
            sum_val = joseph_integrate_2d(
                image, pixel_size, center, start_x, start_y, dir_x, dir_y, t_min, t_max
            )

        sinogram[angle_idx, det_idx] = sum_val


# ==================== 完全替换 fanbeam_forward_kernel ====================


@ti.kernel
def fanbeam_forward_kernel(
    image: ti.template(),
    sinogram: ti.template(),
    angles: ti.template(),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    step_size: ti.f32,
    pixel_size: ti.f32,  # ✅ 新增
):
    """扇形束前向投影 - 支持物理单位"""
    n_angles = angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    half_extent = (img_size - 1) * pixel_size * 0.5
    center_offset = (img_size - 1) * 0.5

    ti.loop_config(block_dim=256)
    for angle_idx, det_idx in ti.ndrange(n_angles, n_det):
        angle = angles[angle_idx]
        cos_a, sin_a = ti.cos(angle), ti.sin(angle)

        source_x = -source_dist * cos_a
        source_y = -source_dist * sin_a

        det_u_phys = (det_idx - det_center) * det_spacing + det_offset
        det_x = detector_dist * cos_a - det_u_phys * sin_a
        det_y = detector_dist * sin_a + det_u_phys * cos_a

        ray_dir_x = det_x - source_x
        ray_dir_y = det_y - source_y
        ray_length = ti.sqrt(ray_dir_x**2 + ray_dir_y**2)
        ray_dir_x /= ray_length
        ray_dir_y /= ray_length

        t_min, t_max = 0.0, ray_length

        if ti.abs(ray_dir_x) > 1e-6:
            t1 = (-half_extent - source_x) / ray_dir_x
            t2 = (half_extent - source_x) / ray_dir_x
            t_min = ti.max(t_min, ti.min(t1, t2))
            t_max = ti.min(t_max, ti.max(t1, t2))

        if ti.abs(ray_dir_y) > 1e-6:
            t1 = (-half_extent - source_y) / ray_dir_y
            t2 = (half_extent - source_y) / ray_dir_y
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
                x = x_phys / pixel_size + center_offset
                y = y_phys / pixel_size + center_offset

                if 0 <= x < img_size and 0 <= y < img_size:
                    v = bilinear_interpolate(image, x, y)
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
    det_offset: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    pixel_size: ti.f32,
):
    """扇形束后向投影 - 修复归一化"""
    n_angles = angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    center_offset = (img_size - 1) * 0.5

    SID = source_dist + detector_dist
    magnification = SID / source_dist  # ✅ 添加
    angle_increment = ti.abs(angles[n_angles - 1] - angles[0]) / (
        magnification * (n_angles - 1)
    )

    ti.loop_config(block_dim=256)
    for x, y in ti.ndrange(img_size, img_size):
        pixel_x = (x - center_offset) * pixel_size
        pixel_y = (y - center_offset) * pixel_size
        sum_val = 0.0

        for angle_idx in range(n_angles):
            angle = angles[angle_idx]
            cos_a, sin_a = ti.cos(angle), ti.sin(angle)

            # 圆轨迹 + 平板探测器的闭式映射（等价于“射线-探测器求交”，但更快）
            # 旋转坐标系：Xr=径向，Yr=切向
            Xr = pixel_x * cos_a + pixel_y * sin_a
            Yr = -pixel_x * sin_a + pixel_y * cos_a

            # U = source_dist + Xr（等价于旧实现里的 dx*cos + dy*sin）
            U = source_dist + Xr
            if U > 1e-6:
                s = SID / U
                u_phys = Yr * s
                det_pos = (u_phys - det_offset) / det_spacing + det_center

                if 0 <= det_pos < n_det:
                    v = lanczos2_interpolate_1d(
                        sinogram,
                        angle_idx,
                        det_pos,
                        n_det,
                    )
                    sum_val += v * (s * s)

        image[y, x] = sum_val * angle_increment


# ==================== fanbeam_forward_joseph_kernel ====================


@ti.kernel
def fanbeam_forward_joseph_kernel(
    image: ti.template(),
    sinogram: ti.template(),
    angles: ti.template(),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    pixel_size: ti.f32,
):
    """扇形束前向投影（Joseph，自适应步长 / 物理单位）"""
    n_angles = angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    half_extent = (img_size - 1) * pixel_size * 0.5
    center = (img_size - 1) * 0.5

    ti.loop_config(block_dim=256)
    for angle_idx, det_idx in ti.ndrange(n_angles, n_det):
        angle = angles[angle_idx]
        cos_a, sin_a = ti.cos(angle), ti.sin(angle)

        source_x = -source_dist * cos_a
        source_y = -source_dist * sin_a

        det_u_phys = (det_idx - det_center) * det_spacing + det_offset
        det_x = detector_dist * cos_a - det_u_phys * sin_a
        det_y = detector_dist * sin_a + det_u_phys * cos_a

        dir_x = det_x - source_x
        dir_y = det_y - source_y
        ray_len = ti.sqrt(dir_x * dir_x + dir_y * dir_y)
        dir_x /= ray_len
        dir_y /= ray_len

        t_min = 0.0
        t_max = ray_len

        if ti.abs(dir_x) > 1e-6:
            tx1 = (-half_extent - source_x) / dir_x
            tx2 = (half_extent - source_x) / dir_x
            t_min = ti.max(t_min, ti.min(tx1, tx2))
            t_max = ti.min(t_max, ti.max(tx1, tx2))
        else:
            if ti.abs(source_x) > half_extent:
                t_min, t_max = INF, -INF

        if ti.abs(dir_y) > 1e-6:
            ty1 = (-half_extent - source_y) / dir_y
            ty2 = (half_extent - source_y) / dir_y
            t_min = ti.max(t_min, ti.min(ty1, ty2))
            t_max = ti.min(t_max, ti.max(ty1, ty2))
        else:
            if ti.abs(source_y) > half_extent:
                t_min, t_max = INF, -INF

        sum_val = 0.0
        if t_min < t_max:
            sum_val = joseph_integrate_2d(
                image,
                pixel_size,
                center,
                source_x,
                source_y,
                dir_x,
                dir_y,
                t_min,
                t_max,
            )

        sinogram[angle_idx, det_idx] = sum_val


# ==================== Parallel/Fan Torch/Taichi Ndarray Fast Path ====================


@ti.kernel
def parallel_forward_ndarray_step_kernel(
    image: ti.types.ndarray(dtype=ti.f32, ndim=2),
    sinogram: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    step_size: ti.f32,
    pixel_size: ti.f32,
):
    """平行束前向投影（step），torch CUDA 张量直连 Taichi ndarray。"""
    n_angles = cos_angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    half_extent = (img_size - 1) * pixel_size * 0.5
    center_offset = (img_size - 1) * 0.5

    ti.loop_config(block_dim=256)
    for angle_idx, det_idx in ti.ndrange(n_angles, n_det):
        cos_a = cos_angles[angle_idx]
        sin_a = sin_angles[angle_idx]

        ray_dir_x, ray_dir_y = sin_a, -cos_a
        t = (det_idx - det_center) * det_spacing + det_offset
        start_x, start_y = t * cos_a, t * sin_a

        t_min, t_max = -half_extent * 2.0, half_extent * 2.0

        if ti.abs(ray_dir_x) > 1e-6:
            t1 = (-half_extent - start_x) / ray_dir_x
            t2 = (half_extent - start_x) / ray_dir_x
            t_min = ti.max(t_min, ti.min(t1, t2))
            t_max = ti.min(t_max, ti.max(t1, t2))

        if ti.abs(ray_dir_y) > 1e-6:
            t1 = (-half_extent - start_y) / ray_dir_y
            t2 = (half_extent - start_y) / ray_dir_y
            t_min = ti.max(t_min, ti.min(t1, t2))
            t_max = ti.min(t_max, ti.max(t1, t2))

        sum_val = 0.0
        if t_min < t_max:
            n_steps = int(ti.ceil((t_max - t_min) / step_size))
            for step in range(n_steps):
                s = t_min + (step + 0.5) * step_size
                if s >= t_max:
                    break

                x_phys = start_x + s * ray_dir_x
                y_phys = start_y + s * ray_dir_y
                x = x_phys / pixel_size + center_offset
                y = y_phys / pixel_size + center_offset

                if 0 <= x < img_size and 0 <= y < img_size:
                    sum_val += bilinear_interpolate(image, x, y)

        sinogram[angle_idx, det_idx] = sum_val * step_size


@ti.kernel
def parallel_forward_ndarray_joseph_kernel(
    image: ti.types.ndarray(dtype=ti.f32, ndim=2),
    sinogram: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    pixel_size: ti.f32,
):
    """平行束前向投影（Joseph），torch CUDA 张量直连 Taichi ndarray。"""
    n_angles = cos_angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    half_extent = (img_size - 1) * pixel_size * 0.5
    center = (img_size - 1) * 0.5

    ti.loop_config(block_dim=256)
    for angle_idx, det_idx in ti.ndrange(n_angles, n_det):
        cos_a = cos_angles[angle_idx]
        sin_a = sin_angles[angle_idx]

        dir_x, dir_y = sin_a, -cos_a
        t = (det_idx - det_center) * det_spacing + det_offset
        start_x, start_y = t * cos_a, t * sin_a

        t_min = -INF
        t_max = INF

        if ti.abs(dir_x) > 1e-6:
            tx1 = (-half_extent - start_x) / dir_x
            tx2 = (half_extent - start_x) / dir_x
            t_min = ti.max(t_min, ti.min(tx1, tx2))
            t_max = ti.min(t_max, ti.max(tx1, tx2))
        else:
            if ti.abs(start_x) > half_extent:
                t_min, t_max = INF, -INF

        if ti.abs(dir_y) > 1e-6:
            ty1 = (-half_extent - start_y) / dir_y
            ty2 = (half_extent - start_y) / dir_y
            t_min = ti.max(t_min, ti.min(ty1, ty2))
            t_max = ti.min(t_max, ti.max(ty1, ty2))
        else:
            if ti.abs(start_y) > half_extent:
                t_min, t_max = INF, -INF

        sum_val = 0.0
        if t_min < t_max:
            sum_val = joseph_integrate_2d(
                image, pixel_size, center, start_x, start_y, dir_x, dir_y, t_min, t_max
            )

        sinogram[angle_idx, det_idx] = sum_val


@ti.kernel
def parallel_backward_ndarray_kernel(
    sinogram: ti.types.ndarray(dtype=ti.f32, ndim=2),
    image: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    pixel_size: ti.f32,
    angle_increment: ti.f32,
):
    """平行束后向投影（Lanczos-2），torch CUDA 张量直连 Taichi ndarray。"""
    n_angles = cos_angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    center_offset = (img_size - 1) * 0.5

    ti.loop_config(block_dim=256)
    for x, y in ti.ndrange(img_size, img_size):
        pixel_x = (x - center_offset) * pixel_size
        pixel_y = (y - center_offset) * pixel_size

        sum_val = 0.0
        for angle_idx in range(n_angles):
            cos_a = cos_angles[angle_idx]
            sin_a = sin_angles[angle_idx]
            t = pixel_x * cos_a + pixel_y * sin_a
            det_pos = (t - det_offset) / det_spacing + det_center

            if 0 <= det_pos < n_det:
                sum_val += lanczos2_interpolate_1d(
                    sinogram,
                    angle_idx,
                    det_pos,
                    n_det,
                )

        image[y, x] = sum_val * angle_increment


@ti.kernel
def fanbeam_forward_ndarray_step_kernel(
    image: ti.types.ndarray(dtype=ti.f32, ndim=2),
    sinogram: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    step_size: ti.f32,
    pixel_size: ti.f32,
):
    """扇形束前向投影（step），torch CUDA 张量直连 Taichi ndarray。"""
    n_angles = cos_angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    half_extent = (img_size - 1) * pixel_size * 0.5
    center_offset = (img_size - 1) * 0.5

    ti.loop_config(block_dim=256)
    for angle_idx, det_idx in ti.ndrange(n_angles, n_det):
        cos_a = cos_angles[angle_idx]
        sin_a = sin_angles[angle_idx]

        source_x = -source_dist * cos_a
        source_y = -source_dist * sin_a

        det_u_phys = (det_idx - det_center) * det_spacing + det_offset
        det_x = detector_dist * cos_a - det_u_phys * sin_a
        det_y = detector_dist * sin_a + det_u_phys * cos_a

        ray_dir_x = det_x - source_x
        ray_dir_y = det_y - source_y
        ray_length = ti.sqrt(ray_dir_x * ray_dir_x + ray_dir_y * ray_dir_y)
        ray_dir_x /= ray_length
        ray_dir_y /= ray_length

        t_min, t_max = 0.0, ray_length

        if ti.abs(ray_dir_x) > 1e-6:
            t1 = (-half_extent - source_x) / ray_dir_x
            t2 = (half_extent - source_x) / ray_dir_x
            t_min = ti.max(t_min, ti.min(t1, t2))
            t_max = ti.min(t_max, ti.max(t1, t2))

        if ti.abs(ray_dir_y) > 1e-6:
            t1 = (-half_extent - source_y) / ray_dir_y
            t2 = (half_extent - source_y) / ray_dir_y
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
                x = x_phys / pixel_size + center_offset
                y = y_phys / pixel_size + center_offset

                if 0 <= x < img_size and 0 <= y < img_size:
                    sum_val += bilinear_interpolate(image, x, y)

        sinogram[angle_idx, det_idx] = sum_val * step_size


@ti.kernel
def fanbeam_forward_ndarray_joseph_kernel(
    image: ti.types.ndarray(dtype=ti.f32, ndim=2),
    sinogram: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    pixel_size: ti.f32,
):
    """扇形束前向投影（Joseph），torch CUDA 张量直连 Taichi ndarray。"""
    n_angles = cos_angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    half_extent = (img_size - 1) * pixel_size * 0.5
    center = (img_size - 1) * 0.5

    ti.loop_config(block_dim=256)
    for angle_idx, det_idx in ti.ndrange(n_angles, n_det):
        cos_a = cos_angles[angle_idx]
        sin_a = sin_angles[angle_idx]

        source_x = -source_dist * cos_a
        source_y = -source_dist * sin_a

        det_u_phys = (det_idx - det_center) * det_spacing + det_offset
        det_x = detector_dist * cos_a - det_u_phys * sin_a
        det_y = detector_dist * sin_a + det_u_phys * cos_a

        dir_x = det_x - source_x
        dir_y = det_y - source_y
        ray_len = ti.sqrt(dir_x * dir_x + dir_y * dir_y)
        dir_x /= ray_len
        dir_y /= ray_len

        t_min = 0.0
        t_max = ray_len

        if ti.abs(dir_x) > 1e-6:
            tx1 = (-half_extent - source_x) / dir_x
            tx2 = (half_extent - source_x) / dir_x
            t_min = ti.max(t_min, ti.min(tx1, tx2))
            t_max = ti.min(t_max, ti.max(tx1, tx2))
        else:
            if ti.abs(source_x) > half_extent:
                t_min, t_max = INF, -INF

        if ti.abs(dir_y) > 1e-6:
            ty1 = (-half_extent - source_y) / dir_y
            ty2 = (half_extent - source_y) / dir_y
            t_min = ti.max(t_min, ti.min(ty1, ty2))
            t_max = ti.min(t_max, ti.max(ty1, ty2))
        else:
            if ti.abs(source_y) > half_extent:
                t_min, t_max = INF, -INF

        sum_val = 0.0
        if t_min < t_max:
            sum_val = joseph_integrate_2d(
                image,
                pixel_size,
                center,
                source_x,
                source_y,
                dir_x,
                dir_y,
                t_min,
                t_max,
            )

        sinogram[angle_idx, det_idx] = sum_val


@ti.kernel
def fanbeam_backward_ndarray_kernel(
    sinogram: ti.types.ndarray(dtype=ti.f32, ndim=2),
    image: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    pixel_size: ti.f32,
    angle_increment: ti.f32,
):
    """扇形束后向投影（闭式映射 + Lanczos-2），torch CUDA 张量直连 Taichi ndarray。"""
    n_angles = cos_angles.shape[0]
    n_det = sinogram.shape[1]
    img_size = image.shape[0]
    center_offset = (img_size - 1) * 0.5

    SID = source_dist + detector_dist

    ti.loop_config(block_dim=256)
    for x, y in ti.ndrange(img_size, img_size):
        pixel_x = (x - center_offset) * pixel_size
        pixel_y = (y - center_offset) * pixel_size

        sum_val = 0.0
        for angle_idx in range(n_angles):
            cos_a = cos_angles[angle_idx]
            sin_a = sin_angles[angle_idx]

            Xr = pixel_x * cos_a + pixel_y * sin_a
            Yr = -pixel_x * sin_a + pixel_y * cos_a

            U = source_dist + Xr
            if U > 1e-6:
                s = SID / U
                u_phys = Yr * s
                det_pos = (u_phys - det_offset) / det_spacing + det_center

                if 0 <= det_pos < n_det:
                    v = lanczos2_interpolate_1d(
                        sinogram,
                        angle_idx,
                        det_pos,
                        n_det,
                    )
                    sum_val += v * (s * s)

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
    det_offset_u: ti.f32,
    det_offset_v: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    step_size: ti.f32,
    voxel_size_x: ti.f32,  # ✅ 新增
    voxel_size_y: ti.f32,
    voxel_size_z: ti.f32,
):
    """锥束前向投影 - 支持物理单位"""
    n_angles = angles.shape[0]
    nu, nv = projection.shape[1], projection.shape[2]
    nx, ny, nz = volume.shape
    half_x = (nx - 1) * voxel_size_x * 0.5
    half_y = (ny - 1) * voxel_size_y * 0.5
    half_z = (nz - 1) * voxel_size_z * 0.5
    center_x = (nx - 1) * 0.5
    center_y = (ny - 1) * 0.5
    center_z = (nz - 1) * 0.5

    for angle_idx, u_idx, v_idx in ti.ndrange(n_angles, nu, nv):
        angle = angles[angle_idx]
        cos_a, sin_a = ti.cos(angle), ti.sin(angle)

        source_x = -source_dist * cos_a
        source_y = -source_dist * sin_a
        source_z = 0.0

        u_offset = (u_idx - det_center_u) * det_spacing_u + det_offset_u
        v_offset = (v_idx - det_center_v) * det_spacing_v + det_offset_v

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

                x = x_phys / voxel_size_x + center_x
                y = y_phys / voxel_size_y + center_y
                z = z_phys / voxel_size_z + center_z

                if 0 <= x < nx - 1 and 0 <= y < ny - 1 and 0 <= z < nz - 1:
                    x0, y0, z0 = int(ti.floor(x)), int(ti.floor(y)), int(ti.floor(z))
                    fx, fy, fz = x - x0, y - y0, z - z0

                    v = (
                        volume[x0, y0, z0] * (1 - fx) * (1 - fy) * (1 - fz)
                        + volume[x0 + 1, y0, z0] * fx * (1 - fy) * (1 - fz)
                        + volume[x0, y0 + 1, z0] * (1 - fx) * fy * (1 - fz)
                        + volume[x0, y0, z0 + 1] * (1 - fx) * (1 - fy) * fz
                        + volume[x0 + 1, y0 + 1, z0] * fx * fy * (1 - fz)
                        + volume[x0 + 1, y0, z0 + 1] * fx * (1 - fy) * fz
                        + volume[x0, y0 + 1, z0 + 1] * (1 - fx) * fy * fz
                        + volume[x0 + 1, y0 + 1, z0 + 1] * fx * fy * fz
                    )
                    sum_val += v

        projection[angle_idx, u_idx, v_idx] = sum_val * step_size


# ==================== conebeam_forward_joseph_kernel ====================


@ti.kernel
def conebeam_forward_joseph_kernel(
    volume: ti.template(),
    projection: ti.template(),
    angles: ti.template(),
    det_spacing_u: ti.f32,
    det_spacing_v: ti.f32,
    det_center_u: ti.f32,
    det_center_v: ti.f32,
    det_offset_u: ti.f32,
    det_offset_v: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    voxel_size_x: ti.f32,
    voxel_size_y: ti.f32,
    voxel_size_z: ti.f32,
):
    """锥束前向投影（Joseph，自适应步长 / 物理单位）"""
    n_angles = angles.shape[0]
    nu, nv = projection.shape[1], projection.shape[2]
    nx, ny, nz = volume.shape
    half_x = (nx - 1) * voxel_size_x * 0.5
    half_y = (ny - 1) * voxel_size_y * 0.5
    half_z = (nz - 1) * voxel_size_z * 0.5
    center_x = (nx - 1) * 0.5
    center_y = (ny - 1) * 0.5
    center_z = (nz - 1) * 0.5

    for angle_idx, u_idx, v_idx in ti.ndrange(n_angles, nu, nv):
        angle = angles[angle_idx]
        cos_a, sin_a = ti.cos(angle), ti.sin(angle)

        source_x = -source_dist * cos_a
        source_y = -source_dist * sin_a
        source_z = 0.0

        u_offset = (u_idx - det_center_u) * det_spacing_u + det_offset_u
        v_offset = (v_idx - det_center_v) * det_spacing_v + det_offset_v

        det_x = detector_dist * cos_a - u_offset * sin_a
        det_y = detector_dist * sin_a + u_offset * cos_a
        det_z = v_offset

        dir_x = det_x - source_x
        dir_y = det_y - source_y
        dir_z = det_z - source_z
        ray_len = ti.sqrt(dir_x * dir_x + dir_y * dir_y + dir_z * dir_z)
        dir_x /= ray_len
        dir_y /= ray_len
        dir_z /= ray_len

        t_min = 0.0
        t_max = ray_len

        if ti.abs(dir_x) > 1e-6:
            tx1 = (-half_x - source_x) / dir_x
            tx2 = (half_x - source_x) / dir_x
            t_min = ti.max(t_min, ti.min(tx1, tx2))
            t_max = ti.min(t_max, ti.max(tx1, tx2))
        else:
            if ti.abs(source_x) > half_x:
                t_min, t_max = INF, -INF

        if ti.abs(dir_y) > 1e-6:
            ty1 = (-half_y - source_y) / dir_y
            ty2 = (half_y - source_y) / dir_y
            t_min = ti.max(t_min, ti.min(ty1, ty2))
            t_max = ti.min(t_max, ti.max(ty1, ty2))
        else:
            if ti.abs(source_y) > half_y:
                t_min, t_max = INF, -INF

        if ti.abs(dir_z) > 1e-6:
            tz1 = (-half_z - source_z) / dir_z
            tz2 = (half_z - source_z) / dir_z
            t_min = ti.max(t_min, ti.min(tz1, tz2))
            t_max = ti.min(t_max, ti.max(tz1, tz2))
        else:
            if ti.abs(source_z) > half_z:
                t_min, t_max = INF, -INF

        sum_val = 0.0
        if t_min < t_max:
            sum_val = joseph_integrate_3d(
                volume,
                voxel_size_x,
                voxel_size_y,
                voxel_size_z,
                center_x,
                center_y,
                center_z,
                source_x,
                source_y,
                source_z,
                dir_x,
                dir_y,
                dir_z,
                t_min,
                t_max,
            )

        projection[angle_idx, u_idx, v_idx] = sum_val


# ==================== ConeBeam Torch/Taichi Ndarray Fast Path ====================


@ti.kernel
def conebeam_forward_ndarray_step_kernel(
    volume: ti.types.ndarray(dtype=ti.f32, ndim=3),
    projection: ti.types.ndarray(dtype=ti.f32, ndim=3),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing_u: ti.f32,
    det_spacing_v: ti.f32,
    det_center_u: ti.f32,
    det_center_v: ti.f32,
    det_offset_u: ti.f32,
    det_offset_v: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    step_size: ti.f32,
    voxel_size_x: ti.f32,
    voxel_size_y: ti.f32,
    voxel_size_z: ti.f32,
):
    """锥束前向投影（step），torch CUDA 张量直连 Taichi ndarray。"""
    n_angles = cos_angles.shape[0]
    nu, nv = projection.shape[1], projection.shape[2]
    nx, ny, nz = volume.shape[0], volume.shape[1], volume.shape[2]
    half_x = (nx - 1) * voxel_size_x * 0.5
    half_y = (ny - 1) * voxel_size_y * 0.5
    half_z = (nz - 1) * voxel_size_z * 0.5
    center_x = (nx - 1) * 0.5
    center_y = (ny - 1) * 0.5
    center_z = (nz - 1) * 0.5

    ti.loop_config(block_dim=256)
    for angle_idx, u_idx, v_idx in ti.ndrange(n_angles, nu, nv):
        cos_a = cos_angles[angle_idx]
        sin_a = sin_angles[angle_idx]

        source_x = -source_dist * cos_a
        source_y = -source_dist * sin_a
        source_z = 0.0

        u_offset = (u_idx - det_center_u) * det_spacing_u + det_offset_u
        v_offset = (v_idx - det_center_v) * det_spacing_v + det_offset_v

        det_x = detector_dist * cos_a - u_offset * sin_a
        det_y = detector_dist * sin_a + u_offset * cos_a
        det_z = v_offset

        ray_dir_x = det_x - source_x
        ray_dir_y = det_y - source_y
        ray_dir_z = det_z - source_z
        ray_length = ti.sqrt(ray_dir_x * ray_dir_x + ray_dir_y * ray_dir_y + ray_dir_z * ray_dir_z)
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

                x = x_phys / voxel_size_x + center_x
                y = y_phys / voxel_size_y + center_y
                z = z_phys / voxel_size_z + center_z

                if 0 <= x < nx - 1 and 0 <= y < ny - 1 and 0 <= z < nz - 1:
                    x0, y0, z0 = int(ti.floor(x)), int(ti.floor(y)), int(ti.floor(z))
                    fx, fy, fz = x - x0, y - y0, z - z0

                    v = (
                        volume[x0, y0, z0] * (1 - fx) * (1 - fy) * (1 - fz)
                        + volume[x0 + 1, y0, z0] * fx * (1 - fy) * (1 - fz)
                        + volume[x0, y0 + 1, z0] * (1 - fx) * fy * (1 - fz)
                        + volume[x0, y0, z0 + 1] * (1 - fx) * (1 - fy) * fz
                        + volume[x0 + 1, y0 + 1, z0] * fx * fy * (1 - fz)
                        + volume[x0 + 1, y0, z0 + 1] * fx * (1 - fy) * fz
                        + volume[x0, y0 + 1, z0 + 1] * (1 - fx) * fy * fz
                        + volume[x0 + 1, y0 + 1, z0 + 1] * fx * fy * fz
                    )
                    sum_val += v

        projection[angle_idx, u_idx, v_idx] = sum_val * step_size


@ti.kernel
def conebeam_forward_ndarray_joseph_kernel(
    volume: ti.types.ndarray(dtype=ti.f32, ndim=3),
    projection: ti.types.ndarray(dtype=ti.f32, ndim=3),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing_u: ti.f32,
    det_spacing_v: ti.f32,
    det_center_u: ti.f32,
    det_center_v: ti.f32,
    det_offset_u: ti.f32,
    det_offset_v: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    voxel_size_x: ti.f32,
    voxel_size_y: ti.f32,
    voxel_size_z: ti.f32,
):
    """锥束前向投影（Joseph），torch CUDA 张量直连 Taichi ndarray。"""
    n_angles = cos_angles.shape[0]
    nu, nv = projection.shape[1], projection.shape[2]
    nx, ny, nz = volume.shape[0], volume.shape[1], volume.shape[2]
    half_x = (nx - 1) * voxel_size_x * 0.5
    half_y = (ny - 1) * voxel_size_y * 0.5
    half_z = (nz - 1) * voxel_size_z * 0.5
    center_x = (nx - 1) * 0.5
    center_y = (ny - 1) * 0.5
    center_z = (nz - 1) * 0.5

    ti.loop_config(block_dim=256)
    for angle_idx, u_idx, v_idx in ti.ndrange(n_angles, nu, nv):
        cos_a = cos_angles[angle_idx]
        sin_a = sin_angles[angle_idx]

        source_x = -source_dist * cos_a
        source_y = -source_dist * sin_a
        source_z = 0.0

        u_offset = (u_idx - det_center_u) * det_spacing_u + det_offset_u
        v_offset = (v_idx - det_center_v) * det_spacing_v + det_offset_v

        det_x = detector_dist * cos_a - u_offset * sin_a
        det_y = detector_dist * sin_a + u_offset * cos_a
        det_z = v_offset

        dir_x = det_x - source_x
        dir_y = det_y - source_y
        dir_z = det_z - source_z
        ray_len = ti.sqrt(dir_x * dir_x + dir_y * dir_y + dir_z * dir_z)
        dir_x /= ray_len
        dir_y /= ray_len
        dir_z /= ray_len

        t_min = 0.0
        t_max = ray_len

        if ti.abs(dir_x) > 1e-6:
            tx1 = (-half_x - source_x) / dir_x
            tx2 = (half_x - source_x) / dir_x
            t_min = ti.max(t_min, ti.min(tx1, tx2))
            t_max = ti.min(t_max, ti.max(tx1, tx2))
        else:
            if ti.abs(source_x) > half_x:
                t_min, t_max = INF, -INF

        if ti.abs(dir_y) > 1e-6:
            ty1 = (-half_y - source_y) / dir_y
            ty2 = (half_y - source_y) / dir_y
            t_min = ti.max(t_min, ti.min(ty1, ty2))
            t_max = ti.min(t_max, ti.max(ty1, ty2))
        else:
            if ti.abs(source_y) > half_y:
                t_min, t_max = INF, -INF

        if ti.abs(dir_z) > 1e-6:
            tz1 = (-half_z - source_z) / dir_z
            tz2 = (half_z - source_z) / dir_z
            t_min = ti.max(t_min, ti.min(tz1, tz2))
            t_max = ti.min(t_max, ti.max(tz1, tz2))
        else:
            if ti.abs(source_z) > half_z:
                t_min, t_max = INF, -INF

        sum_val = 0.0
        if t_min < t_max:
            sum_val = joseph_integrate_3d(
                volume,
                voxel_size_x,
                voxel_size_y,
                voxel_size_z,
                center_x,
                center_y,
                center_z,
                source_x,
                source_y,
                source_z,
                dir_x,
                dir_y,
                dir_z,
                t_min,
                t_max,
            )

        projection[angle_idx, u_idx, v_idx] = sum_val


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
    det_offset_u: ti.f32,
    det_offset_v: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    voxel_size_x: ti.f32,
    voxel_size_y: ti.f32,
    voxel_size_z: ti.f32,
):
    """锥束后向投影 - FDK 标准归一化"""
    n_angles = angles.shape[0]
    nu, nv = projection.shape[1], projection.shape[2]
    nx, ny, nz = volume.shape
    center_x = (nx - 1) * 0.5
    center_y = (ny - 1) * 0.5
    center_z = (nz - 1) * 0.5

    SID = source_dist + detector_dist
    angle_range = ti.abs(angles[n_angles - 1] - angles[0])
    magnification = SID / source_dist
    normalization_factor = angle_range / (magnification * (n_angles - 1))

    for x, y, z in ti.ndrange(nx, ny, nz):
        sum_val = 0.0

        voxel_x = (x - center_x) * voxel_size_x
        voxel_y = (y - center_y) * voxel_size_y
        voxel_z = (z - center_z) * voxel_size_z

        for angle_idx in range(n_angles):
            angle = angles[angle_idx]
            cos_a = ti.cos(angle)
            sin_a = ti.sin(angle)

            # 圆轨迹 + 平板探测器的闭式映射（比“射线-平面求交”更快）
            # 旋转坐标系：Xr=径向，Yr=切向
            Xr = voxel_x * cos_a + voxel_y * sin_a
            Yr = -voxel_x * sin_a + voxel_y * cos_a

            # U = source_dist + Xr（等价于旧实现里的 dx*cos + dy*sin）
            U = source_dist + Xr
            if U > 1e-6:
                s = SID / U  # 放大比例
                u_phys = Yr * s
                v_phys = voxel_z * s

                u_pos = (u_phys - det_offset_u) / det_spacing_u + det_center_u
                v_pos = (v_phys - det_offset_v) / det_spacing_v + det_center_v

                if 0 <= u_pos < nu - 1 and 0 <= v_pos < nv - 1:
                    u0, v0 = int(ti.floor(u_pos)), int(ti.floor(v_pos))
                    fu, fv = u_pos - u0, v_pos - v0

                    p = (
                        projection[angle_idx, u0, v0] * (1 - fu) * (1 - fv)
                        + projection[angle_idx, u0 + 1, v0] * fu * (1 - fv)
                        + projection[angle_idx, u0, v0 + 1] * (1 - fu) * fv
                        + projection[angle_idx, u0 + 1, v0 + 1] * fu * fv
                    )

                    # FDK 标准权重：距离平方反比（s^2）
                    sum_val += p * (s * s)

        volume[x, y, z] = sum_val * normalization_factor


@ti.kernel
def conebeam_backward_add_fast_ndarray(
    projection: ti.types.ndarray(dtype=ti.f32, ndim=3),
    volume: ti.types.ndarray(dtype=ti.f32, ndim=3),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing_u: ti.f32,
    det_spacing_v: ti.f32,
    det_center_u: ti.f32,
    det_center_v: ti.f32,
    det_offset_u: ti.f32,
    det_offset_v: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    voxel_size_x: ti.f32,
    voxel_size_y: ti.f32,
    voxel_size_z: ti.f32,
    normalization_factor: ti.f32,
):
    """
    锥束后向投影（高速版，直接写入/累加外部 ndarray）。

    设计目标：
    - 避免 Ti field / FieldsBuilder 的反复创建与销毁
    - 避免 torch<->numpy 往返拷贝
    - 使用圆轨迹几何的闭式映射，减少每角度计算量
    """
    n_angles = cos_angles.shape[0]
    nu, nv = projection.shape[1], projection.shape[2]
    nx, ny, nz = volume.shape[0], volume.shape[1], volume.shape[2]
    center_x = (nx - 1) * 0.5
    center_y = (ny - 1) * 0.5
    center_z = (nz - 1) * 0.5

    SID = source_dist + detector_dist

    # GPU: 用较大的 block_dim 提升吞吐（Taichi 会自行做线性化映射）
    ti.loop_config(block_dim=256)
    for x, y, z in ti.ndrange(nx, ny, nz):
        voxel_x = (x - center_x) * voxel_size_x
        voxel_y = (y - center_y) * voxel_size_y
        voxel_z = (z - center_z) * voxel_size_z

        sum_val = 0.0
        for angle_idx in range(n_angles):
            cos_a = cos_angles[angle_idx]
            sin_a = sin_angles[angle_idx]

            Xr = voxel_x * cos_a + voxel_y * sin_a
            Yr = -voxel_x * sin_a + voxel_y * cos_a

            U = source_dist + Xr
            if U > 1e-6:
                s = SID / U
                u_phys = Yr * s
                v_phys = voxel_z * s

                u_pos = (u_phys - det_offset_u) / det_spacing_u + det_center_u
                v_pos = (v_phys - det_offset_v) / det_spacing_v + det_center_v

                if 0 <= u_pos < nu - 1 and 0 <= v_pos < nv - 1:
                    u0, v0 = int(ti.floor(u_pos)), int(ti.floor(v_pos))
                    fu, fv = u_pos - u0, v_pos - v0

                    p = (
                        projection[angle_idx, u0, v0] * (1 - fu) * (1 - fv)
                        + projection[angle_idx, u0 + 1, v0] * fu * (1 - fv)
                        + projection[angle_idx, u0, v0 + 1] * (1 - fu) * fv
                        + projection[angle_idx, u0 + 1, v0 + 1] * fu * fv
                    )
                    sum_val += p * (s * s)

        # 直接累加到外部 volume（用于分块角度时多次调用）
        volume[x, y, z] += sum_val * normalization_factor


# ==================== Field Manager (With Caching) ====================

from typing import Dict, Tuple, Any  # ✓ 添加 Any


class TaichiFieldManager:
    """Taichi Field 管理器（Taichi 1.7+ 兼容版）"""

    _fields = {}
    _builders = {}  # ✅ 存储 FieldsBuilder
    _cache_enabled = False  # ✅ 默认禁用缓存

    @classmethod
    def get_field(
        cls,
        shape: Tuple[int, ...],
        dtype=ti.f32,
        key_prefix: str = "",
        use_cache: bool = None,
    ) -> ti.field:
        """
        获取 Taichi field（支持强制不缓存，兼容 Taichi 1.7+）

        Args:
            shape: field 形状
            dtype: 数据类型
            key_prefix: 键前缀（必须唯一！）
            use_cache: 是否使用缓存（None=使用全局设置）
        """
        if use_cache is None:
            use_cache = cls._cache_enabled

        key = (key_prefix, shape, dtype)

        # ✅ 如果禁用缓存，直接创建新 field
        if not use_cache:
            builder = ti.FieldsBuilder()
            field = ti.field(dtype=dtype)
            builder.dense(
                ti.ijk if len(shape) == 3 else (ti.ij if len(shape) == 2 else ti.i),
                shape,
            ).place(field)
            snode_tree = builder.finalize()

            # ✅ 存储 builder 以便后续销毁
            cls._builders[id(field)] = snode_tree
            return field

        # 缓存逻辑（不推荐使用）
        if key not in cls._fields:
            builder = ti.FieldsBuilder()
            field = ti.field(dtype=dtype)
            builder.dense(
                ti.ijk if len(shape) == 3 else (ti.ij if len(shape) == 2 else ti.i),
                shape,
            ).place(field)
            snode_tree = builder.finalize()
            cls._fields[key] = field
            cls._builders[key] = snode_tree

        return cls._fields[key]

    @classmethod
    def destroy_field(cls, field):
        """销毁 field（Taichi 1.7+ 正确方法）"""
        try:
            field_id = id(field)
            if field_id in cls._builders:
                snode_tree = cls._builders[field_id]
                snode_tree.destroy()  # ✅ 使用 SNodeTree.destroy()
                del cls._builders[field_id]
        except Exception as e:
            pass  # 静默失败

    @classmethod
    def clear_cache(cls):
        """清理所有缓存的 fields"""
        # 销毁所有缓存的 SNodeTree
        for snode_tree in cls._builders.values():
            try:
                snode_tree.destroy()
            except:
                pass

        cls._fields.clear()
        cls._builders.clear()

        # 强制清理资源
        ti.sync()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import gc

        gc.collect()

    @classmethod
    def set_cache_mode(cls, enabled: bool):
        """设置缓存模式"""
        prev = cls._cache_enabled
        cls._cache_enabled = enabled
        # 仅在“从启用 -> 禁用”时清空，避免重复 clear 导致性能损失
        if prev and (not enabled):
            cls.clear_cache()


class TaichiMainThreadExecutor:
    """确保 Taichi 在主线程执行（仅梯度模式需要）"""

    _main_thread_id = threading.current_thread().ident
    _lock = threading.Lock()

    @staticmethod
    def is_main_thread():
        return (
            threading.current_thread().ident == TaichiMainThreadExecutor._main_thread_id
        )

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


def _taichi_field_from_tensor(field, tensor: torch.Tensor) -> bool:
    """尝试用 Taichi 的 torch 互操作填充 field；失败则返回 False。"""
    if not isinstance(tensor, torch.Tensor):
        return False
    if hasattr(field, "from_torch"):
        try:
            field.from_torch(tensor.contiguous())
            return True
        except Exception:
            return False
    return False


def _taichi_field_to_tensor(field, device: torch.device) -> Optional[torch.Tensor]:
    """尝试将 Taichi field 直接转为 torch.Tensor；失败则返回 None。"""
    if hasattr(field, "to_torch"):
        try:
            return field.to_torch(device=device)
        except TypeError:
            try:
                return field.to_torch(device)
            except Exception:
                try:
                    return field.to_torch()
                except Exception:
                    return None
        except Exception:
            return None
    return None

    # ==================== PyTorch Autograd Functions (Gradient Mode) ====================


class ParallelForwardFunction(Function):
    """平行束前向投影（可微分）- 修复版"""

    @staticmethod
    def forward(ctx, image, angles, geometry, step_size):
        ctx.save_for_backward(angles)
        ctx.geometry = geometry
        ctx.step_size = step_size
        ctx.original_shape = image.shape

        # 规范化到 [B,1,H,W]
        img_t = image.detach()
        if img_t.ndim == 2:
            img_t = img_t.unsqueeze(0).unsqueeze(0)
        elif img_t.ndim == 3:
            img_t = img_t.unsqueeze(1)
        elif img_t.ndim != 4:
            raise ValueError(
                f"ParallelForwardFunction expects 2D/3D/4D input, got shape {tuple(img_t.shape)}"
            )

        B = img_t.shape[0]
        img_np_all = img_t.cpu().numpy()[:, 0]  # [B,H,W]
        img_size = img_np_all.shape[1]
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

        angles_field.from_numpy(angles.detach().cpu().numpy())
        sino_np_all = np.empty((B, n_angles, n_det), dtype=np.float32)
        for b in range(B):
            image_field.from_numpy(img_np_all[b])
            TaichiMainThreadExecutor.execute(
                parallel_forward_kernel,
                image_field,
                sinogram_field,
                angles_field,
                geometry.detector_spacing,
                geometry.detector_center,
                geometry.detector_offset,
                step_size,
                geometry.pixel_size,
            )
            sino_np_all[b] = sinogram_field.to_numpy()

        snode_tree.destroy()
        sino_t = torch.from_numpy(sino_np_all).to(image.device)
        if len(ctx.original_shape) == 2:
            return sino_t[0]
        if len(ctx.original_shape) == 3:
            return sino_t
        return sino_t.unsqueeze(1)

    @staticmethod
    def backward(ctx, grad_output):
        (angles,) = ctx.saved_tensors
        geometry = ctx.geometry

        grad_t = grad_output.detach()
        if grad_t.ndim == 2:
            grad_t = grad_t.unsqueeze(0).unsqueeze(0)
        elif grad_t.ndim == 3:
            grad_t = grad_t.unsqueeze(1)
        elif grad_t.ndim != 4:
            raise ValueError(
                f"ParallelForwardFunction backward expects 2D/3D/4D input, got shape {tuple(grad_t.shape)}"
            )

        grad_np_all = grad_t.cpu().numpy()[:, 0]  # [B,A,U]
        B, n_angles, n_det = grad_np_all.shape
        img_size = geometry.img_size_2d[0]

        builder = ti.FieldsBuilder()
        sinogram_field = ti.field(dtype=ti.f32)
        image_field = ti.field(dtype=ti.f32)
        angles_field = ti.field(dtype=ti.f32)

        builder.dense(ti.ij, (n_angles, n_det)).place(sinogram_field)
        builder.dense(ti.ij, (img_size, img_size)).place(image_field)
        builder.dense(ti.i, n_angles).place(angles_field)
        snode_tree = builder.finalize()

        angles_field.from_numpy(angles.detach().cpu().numpy())
        grad_img_all = np.empty((B, img_size, img_size), dtype=np.float32)
        for b in range(B):
            sinogram_field.from_numpy(grad_np_all[b])
            TaichiMainThreadExecutor.execute(
                parallel_backward_kernel,
                sinogram_field,
                image_field,
                angles_field,
                geometry.detector_spacing,
                geometry.detector_center,
                geometry.detector_offset,
                geometry.pixel_size,
            )
            grad_img_all[b] = image_field.to_numpy()

        grad_img_all *= ctx.step_size
        snode_tree.destroy()

        grad_image_t = torch.from_numpy(grad_img_all).to(grad_output.device)
        if len(ctx.original_shape) == 2:
            grad_image_t = grad_image_t[0]
        elif len(ctx.original_shape) == 4:
            grad_image_t = grad_image_t.unsqueeze(1)
        return grad_image_t, None, None, None


class ParallelBackwardFunction(Function):
    """平行束后向投影（可微分）- 修复版"""

    @staticmethod
    def forward(ctx, sinogram, angles, geometry, step_size):  # ✅ 新增 step_size 参数
        ctx.save_for_backward(angles)
        ctx.geometry = geometry
        ctx.step_size = step_size  # ✅ 保存 step_size
        ctx.original_shape = sinogram.shape

        # 规范化到 [B,1,A,U]
        sino_t = sinogram.detach()
        if sino_t.ndim == 2:
            sino_t = sino_t.unsqueeze(0).unsqueeze(0)
        elif sino_t.ndim == 3:
            sino_t = sino_t.unsqueeze(1)
        elif sino_t.ndim != 4:
            raise ValueError(
                f"ParallelBackwardFunction expects 2D/3D/4D sinogram, got shape {tuple(sino_t.shape)}"
            )

        sino_np_all = sino_t.cpu().numpy()[:, 0]  # [B,A,U]
        B, n_angles, n_det = sino_np_all.shape
        img_size = geometry.img_size_2d[0]

        builder = ti.FieldsBuilder()
        sinogram_field = ti.field(dtype=ti.f32)
        image_field = ti.field(dtype=ti.f32)
        angles_field = ti.field(dtype=ti.f32)

        builder.dense(ti.ij, (n_angles, n_det)).place(sinogram_field)
        builder.dense(ti.ij, (img_size, img_size)).place(image_field)
        builder.dense(ti.i, n_angles).place(angles_field)
        snode_tree = builder.finalize()

        angles_field.from_numpy(angles.cpu().numpy())
        img_np_all = np.empty((B, img_size, img_size), dtype=np.float32)
        for b in range(B):
            sinogram_field.from_numpy(sino_np_all[b])
            TaichiMainThreadExecutor.execute(
                parallel_backward_kernel,
                sinogram_field,
                image_field,
                angles_field,
                geometry.detector_spacing,
                geometry.detector_center,
                geometry.pixel_size,
            )
            img_np_all[b] = image_field.to_numpy()

        snode_tree.destroy()
        image_t = torch.from_numpy(img_np_all).to(sinogram.device)
        if len(ctx.original_shape) == 2:
            return image_t[0]
        if len(ctx.original_shape) == 3:
            return image_t
        return image_t.unsqueeze(1)

    @staticmethod
    def backward(ctx, grad_output):
        (angles,) = ctx.saved_tensors
        geometry = ctx.geometry
        step_size = ctx.step_size  # ✅ 取出 step_size

        grad_t = grad_output.detach()
        if grad_t.ndim == 2:
            grad_t = grad_t.unsqueeze(0).unsqueeze(0)
        elif grad_t.ndim == 3:
            grad_t = grad_t.unsqueeze(1)
        elif grad_t.ndim != 4:
            raise ValueError(
                f"ParallelBackwardFunction backward expects 2D/3D/4D image, got shape {tuple(grad_t.shape)}"
            )

        grad_np_all = grad_t.cpu().numpy()[:, 0]  # [B,H,W]
        B, img_size, _ = grad_np_all.shape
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

        angles_field.from_numpy(angles.cpu().numpy())
        grad_sino_all = np.empty((B, n_angles, n_det), dtype=np.float32)
        for b in range(B):
            image_field.from_numpy(grad_np_all[b])
            TaichiMainThreadExecutor.execute(
                parallel_forward_kernel,
                image_field,
                sinogram_field,
                angles_field,
                geometry.detector_spacing,
                geometry.detector_center,
                geometry.detector_offset,
                step_size,
                geometry.pixel_size,
            )
            grad_sino_all[b] = sinogram_field.to_numpy()

        snode_tree.destroy()
        grad_sino_t = torch.from_numpy(grad_sino_all).to(grad_output.device)
        if len(ctx.original_shape) == 2:
            return grad_sino_t[0], None, None, None
        if len(ctx.original_shape) == 3:
            return grad_sino_t, None, None, None
        return grad_sino_t.unsqueeze(1), None, None, None


class FanBeamForwardFunction(Function):
    """扇形束前向投影（可微分）- 修复版"""

    @staticmethod
    def forward(ctx, image, angles, geometry, step_size):
        ctx.save_for_backward(angles)
        ctx.geometry = geometry
        ctx.step_size = step_size
        ctx.original_shape = image.shape

        # 规范化到 [B,1,H,W]
        img_t = image.detach()
        if img_t.ndim == 2:
            img_t = img_t.unsqueeze(0).unsqueeze(0)
        elif img_t.ndim == 3:
            img_t = img_t.unsqueeze(1)
        elif img_t.ndim != 4:
            raise ValueError(
                f"FanBeamForwardFunction expects 2D/3D/4D input, got shape {tuple(img_t.shape)}"
            )

        B = img_t.shape[0]
        img_np_all = img_t.cpu().numpy()[:, 0]  # [B,H,W]
        img_size = img_np_all.shape[1]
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

        angles_field.from_numpy(angles.detach().cpu().numpy())
        sino_np_all = np.empty((B, n_angles, n_det), dtype=np.float32)
        for b in range(B):
            image_field.from_numpy(img_np_all[b])
            TaichiMainThreadExecutor.execute(
                fanbeam_forward_kernel,
                image_field,
                sinogram_field,
                angles_field,
                geometry.detector_spacing,
                geometry.detector_center,
                geometry.detector_offset,
                geometry.source_distance,
                geometry.detector_distance,
                step_size,
                geometry.pixel_size,
            )
            sino_np_all[b] = sinogram_field.to_numpy()

        snode_tree.destroy()
        sino_t = torch.from_numpy(sino_np_all).to(image.device)
        if len(ctx.original_shape) == 2:
            return sino_t[0]
        if len(ctx.original_shape) == 3:
            return sino_t
        return sino_t.unsqueeze(1)

    @staticmethod
    def backward(ctx, grad_output):
        (angles,) = ctx.saved_tensors
        geometry = ctx.geometry

        grad_t = grad_output.detach()
        if grad_t.ndim == 2:
            grad_t = grad_t.unsqueeze(0).unsqueeze(0)
        elif grad_t.ndim == 3:
            grad_t = grad_t.unsqueeze(1)
        elif grad_t.ndim != 4:
            raise ValueError(
                f"FanBeamForwardFunction backward expects 2D/3D/4D sinogram grad, got shape {tuple(grad_t.shape)}"
            )

        grad_np_all = grad_t.cpu().numpy()[:, 0]  # [B,A,U]
        B, n_angles, n_det = grad_np_all.shape
        img_size = geometry.img_size_2d[0]

        builder = ti.FieldsBuilder()
        sinogram_field = ti.field(dtype=ti.f32)
        image_field = ti.field(dtype=ti.f32)
        angles_field = ti.field(dtype=ti.f32)

        builder.dense(ti.ij, (n_angles, n_det)).place(sinogram_field)
        builder.dense(ti.ij, (img_size, img_size)).place(image_field)
        builder.dense(ti.i, n_angles).place(angles_field)
        snode_tree = builder.finalize()

        angles_field.from_numpy(angles.detach().cpu().numpy())
        grad_img_all = np.empty((B, img_size, img_size), dtype=np.float32)
        for b in range(B):
            sinogram_field.from_numpy(grad_np_all[b])
            TaichiMainThreadExecutor.execute(
                fanbeam_backward_kernel,
                sinogram_field,
                image_field,
                angles_field,
                geometry.detector_spacing,
                geometry.detector_center,
                geometry.detector_offset,
                geometry.source_distance,
                geometry.detector_distance,
                geometry.pixel_size,
            )
            grad_img_all[b] = image_field.to_numpy()

        grad_img_all *= ctx.step_size
        snode_tree.destroy()

        grad_image_t = torch.from_numpy(grad_img_all).to(grad_output.device)
        if len(ctx.original_shape) == 2:
            grad_image_t = grad_image_t[0]
        elif len(ctx.original_shape) == 4:
            grad_image_t = grad_image_t.unsqueeze(1)
        return grad_image_t, None, None, None


class FanBeamBackwardFunction(Function):
    """扇形束后向投影（可微分）- 修复版"""

    @staticmethod
    def forward(ctx, sinogram, angles, geometry, step_size):  # ✅ 新增 step_size
        ctx.save_for_backward(angles)
        ctx.geometry = geometry
        ctx.step_size = step_size  # ✅ 保存
        ctx.original_shape = sinogram.shape

        # 规范化到 [B,1,A,U]
        sino_t = sinogram.detach()
        if sino_t.ndim == 2:
            sino_t = sino_t.unsqueeze(0).unsqueeze(0)
        elif sino_t.ndim == 3:
            sino_t = sino_t.unsqueeze(1)
        elif sino_t.ndim != 4:
            raise ValueError(
                f"FanBeamBackwardFunction expects 2D/3D/4D sinogram, got shape {tuple(sino_t.shape)}"
            )

        sino_np_all = sino_t.cpu().numpy()[:, 0]  # [B,A,U]
        B, n_angles, n_det = sino_np_all.shape
        img_size = geometry.img_size_2d[0]

        builder = ti.FieldsBuilder()
        sinogram_field = ti.field(dtype=ti.f32)
        image_field = ti.field(dtype=ti.f32)
        angles_field = ti.field(dtype=ti.f32)

        builder.dense(ti.ij, (n_angles, n_det)).place(sinogram_field)
        builder.dense(ti.ij, (img_size, img_size)).place(image_field)
        builder.dense(ti.i, n_angles).place(angles_field)
        snode_tree = builder.finalize()

        angles_field.from_numpy(angles.cpu().numpy())
        img_np_all = np.empty((B, img_size, img_size), dtype=np.float32)
        for b in range(B):
            sinogram_field.from_numpy(sino_np_all[b])
            TaichiMainThreadExecutor.execute(
                fanbeam_backward_kernel,
                sinogram_field,
                image_field,
                angles_field,
                geometry.detector_spacing,
                geometry.detector_center,
                geometry.detector_offset,
                geometry.source_distance,
                geometry.detector_distance,
                geometry.pixel_size,
            )
            img_np_all[b] = image_field.to_numpy()

        snode_tree.destroy()
        image_t = torch.from_numpy(img_np_all).to(sinogram.device)
        if len(ctx.original_shape) == 2:
            return image_t[0]
        if len(ctx.original_shape) == 3:
            return image_t
        return image_t.unsqueeze(1)

    @staticmethod
    def backward(ctx, grad_output):
        (angles,) = ctx.saved_tensors
        geometry = ctx.geometry
        step_size = ctx.step_size  # ✅ 取出

        grad_t = grad_output.detach()
        if grad_t.ndim == 2:
            grad_t = grad_t.unsqueeze(0).unsqueeze(0)
        elif grad_t.ndim == 3:
            grad_t = grad_t.unsqueeze(1)
        elif grad_t.ndim != 4:
            raise ValueError(
                f"FanBeamBackwardFunction backward expects 2D/3D/4D image, got shape {tuple(grad_t.shape)}"
            )

        grad_np_all = grad_t.cpu().numpy()[:, 0]  # [B,H,W]
        B, img_size, _ = grad_np_all.shape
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

        angles_field.from_numpy(angles.cpu().numpy())
        grad_sino_all = np.empty((B, n_angles, n_det), dtype=np.float32)
        for b in range(B):
            image_field.from_numpy(grad_np_all[b])
            TaichiMainThreadExecutor.execute(
                fanbeam_forward_kernel,
                image_field,
                sinogram_field,
                angles_field,
                geometry.detector_spacing,
                geometry.detector_center,
                geometry.detector_offset,
                geometry.source_distance,
                geometry.detector_distance,
                step_size,
                geometry.pixel_size,
            )
            grad_sino_all[b] = sinogram_field.to_numpy()

        snode_tree.destroy()
        grad_sino_t = torch.from_numpy(grad_sino_all).to(grad_output.device)
        if len(ctx.original_shape) == 2:
            return grad_sino_t[0], None, None, None
        if len(ctx.original_shape) == 3:
            return grad_sino_t, None, None, None
        return grad_sino_t.unsqueeze(1), None, None, None


class ConeBeamForwardFunction(Function):
    """锥束前向投影（可微分）- 修复版"""

    @staticmethod
    def forward(ctx, volume, angles, geometry, step_size):
        ctx.save_for_backward(angles)
        ctx.geometry = geometry
        ctx.step_size = step_size
        ctx.original_shape = volume.shape

        # 规范化到 [B,1,H,W,L]
        vol_t = volume.detach()
        if vol_t.ndim == 3:
            vol_t = vol_t.unsqueeze(0).unsqueeze(0)
        elif vol_t.ndim == 4:
            vol_t = vol_t.unsqueeze(1)
        elif vol_t.ndim != 5:
            raise ValueError(
                f"ConeBeamForwardFunction expects 3D/4D/5D volume, got shape {tuple(vol_t.shape)}"
            )

        B = vol_t.shape[0]
        vol_np_all = vol_t.cpu().numpy()[:, 0]  # [B,nx,ny,nz]
        nx, ny, nz = vol_np_all.shape[1:]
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

        angles_field.from_numpy(angles.detach().cpu().numpy())
        proj_np_all = np.empty((B, n_angles, nu, nv), dtype=np.float32)
        for b in range(B):
            volume_field.from_numpy(vol_np_all[b])
            TaichiMainThreadExecutor.execute(
                conebeam_forward_kernel,
                volume_field,
                projection_field,
                angles_field,
                geometry.detector_spacing[0],
                geometry.detector_spacing[1],
                geometry.detector_center[0],
                geometry.detector_center[1],
                geometry.detector_offset[0],
                geometry.detector_offset[1],
                geometry.source_distance,
                geometry.detector_distance,
                step_size,
                geometry.voxel_size[0],
                geometry.voxel_size[1],
                geometry.voxel_size[2],
            )
            proj_np_all[b] = projection_field.to_numpy()

        snode_tree.destroy()
        proj_t = torch.from_numpy(proj_np_all).to(volume.device)
        if len(ctx.original_shape) == 3:
            return proj_t[0]
        if len(ctx.original_shape) == 4:
            return proj_t
        return proj_t.unsqueeze(1)

    @staticmethod
    def backward(ctx, grad_output):
        (angles,) = ctx.saved_tensors
        geometry = ctx.geometry

        grad_t = grad_output.detach()
        if grad_t.ndim == 3:
            grad_t = grad_t.unsqueeze(0).unsqueeze(0)
        elif grad_t.ndim == 4:
            grad_t = grad_t.unsqueeze(1)
        elif grad_t.ndim != 5:
            raise ValueError(
                f"ConeBeamForwardFunction backward expects 3D/4D/5D projection grad, got shape {tuple(grad_t.shape)}"
            )

        grad_np_all = grad_t.cpu().numpy()[:, 0]  # [B,A,U,V]
        B, n_angles, nu, nv = grad_np_all.shape
        nx, ny, nz = geometry.volume_size

        builder = ti.FieldsBuilder()
        projection_field = ti.field(dtype=ti.f32)
        volume_field = ti.field(dtype=ti.f32)
        angles_field = ti.field(dtype=ti.f32)

        builder.dense(ti.ijk, (n_angles, nu, nv)).place(projection_field)
        builder.dense(ti.ijk, (nx, ny, nz)).place(volume_field)
        builder.dense(ti.i, n_angles).place(angles_field)
        snode_tree = builder.finalize()

        angles_field.from_numpy(angles.detach().cpu().numpy())
        grad_vol_all = np.empty((B, nx, ny, nz), dtype=np.float32)
        for b in range(B):
            projection_field.from_numpy(grad_np_all[b])
            TaichiMainThreadExecutor.execute(
                conebeam_backward_kernel,
                projection_field,
                volume_field,
                angles_field,
                geometry.detector_spacing[0],
                geometry.detector_spacing[1],
                geometry.detector_center[0],
                geometry.detector_center[1],
                geometry.detector_offset[0],
                geometry.detector_offset[1],
                geometry.source_distance,
                geometry.detector_distance,
                geometry.voxel_size[0],
                geometry.voxel_size[1],
                geometry.voxel_size[2],
            )
            grad_vol_all[b] = volume_field.to_numpy()

        grad_vol_all *= ctx.step_size
        snode_tree.destroy()

        grad_volume_t = torch.from_numpy(grad_vol_all).to(grad_output.device)
        if len(ctx.original_shape) == 3:
            grad_volume_t = grad_volume_t[0]
        elif len(ctx.original_shape) == 5:
            grad_volume_t = grad_volume_t.unsqueeze(1)
        return grad_volume_t, None, None, None


class ConeBeamBackwardFunction(Function):
    """锥束后向投影（可微分）- 修复版"""

    @staticmethod
    def forward(ctx, projection, angles, geometry, step_size):  # ✅ 新增 step_size
        ctx.save_for_backward(angles)
        ctx.geometry = geometry
        ctx.step_size = step_size  # ✅ 保存
        ctx.original_shape = projection.shape

        # 规范化到 [B,1,A,U,V]
        proj_t = projection.detach()
        if proj_t.ndim == 3:
            proj_t = proj_t.unsqueeze(0).unsqueeze(0)
        elif proj_t.ndim == 4:
            proj_t = proj_t.unsqueeze(1)
        elif proj_t.ndim != 5:
            raise ValueError(
                f"ConeBeamBackwardFunction expects 3D/4D/5D projection, got shape {tuple(proj_t.shape)}"
            )

        proj_np_all = proj_t.cpu().numpy()[:, 0]  # [B,A,U,V]
        B, n_angles, nu, nv = proj_np_all.shape
        nx, ny, nz = geometry.volume_size

        builder = ti.FieldsBuilder()
        projection_field = ti.field(dtype=ti.f32)
        volume_field = ti.field(dtype=ti.f32)
        angles_field = ti.field(dtype=ti.f32)

        builder.dense(ti.ijk, (n_angles, nu, nv)).place(projection_field)
        builder.dense(ti.ijk, (nx, ny, nz)).place(volume_field)
        builder.dense(ti.i, n_angles).place(angles_field)
        snode_tree = builder.finalize()

        angles_field.from_numpy(angles.cpu().numpy())
        vol_np_all = np.empty((B, nx, ny, nz), dtype=np.float32)
        for b in range(B):
            projection_field.from_numpy(proj_np_all[b])
            TaichiMainThreadExecutor.execute(
                conebeam_backward_kernel,
                projection_field,
                volume_field,
                angles_field,
                geometry.detector_spacing[0],
                geometry.detector_spacing[1],
                geometry.detector_center[0],
                geometry.detector_center[1],
                geometry.detector_offset[0],
                geometry.detector_offset[1],
                geometry.source_distance,
                geometry.detector_distance,
                geometry.voxel_size[0],
                geometry.voxel_size[1],
                geometry.voxel_size[2],
            )
            vol_np_all[b] = volume_field.to_numpy()

        snode_tree.destroy()
        volume_t = torch.from_numpy(vol_np_all).to(projection.device)
        if len(ctx.original_shape) == 3:
            return volume_t[0]
        if len(ctx.original_shape) == 4:
            return volume_t
        return volume_t.unsqueeze(1)

    @staticmethod
    def backward(ctx, grad_output):
        (angles,) = ctx.saved_tensors
        geometry = ctx.geometry
        step_size = ctx.step_size  # ✅ 取出

        grad_t = grad_output.detach()
        if grad_t.ndim == 3:
            grad_t = grad_t.unsqueeze(0).unsqueeze(0)
        elif grad_t.ndim == 4:
            grad_t = grad_t.unsqueeze(1)
        elif grad_t.ndim != 5:
            raise ValueError(
                f"ConeBeamBackwardFunction backward expects 3D/4D/5D volume grad, got shape {tuple(grad_t.shape)}"
            )

        grad_np_all = grad_t.cpu().numpy()[:, 0]  # [B,nx,ny,nz]
        B, nx, ny, nz = grad_np_all.shape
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

        angles_field.from_numpy(angles.cpu().numpy())
        grad_proj_all = np.empty((B, n_angles, nu, nv), dtype=np.float32)
        for b in range(B):
            volume_field.from_numpy(grad_np_all[b])
            TaichiMainThreadExecutor.execute(
                conebeam_forward_kernel,
                volume_field,
                projection_field,
                angles_field,
                geometry.detector_spacing[0],
                geometry.detector_spacing[1],
                geometry.detector_center[0],
                geometry.detector_center[1],
                geometry.detector_offset[0],
                geometry.detector_offset[1],
                geometry.source_distance,
                geometry.detector_distance,
                step_size,
                geometry.voxel_size[0],
                geometry.voxel_size[1],
                geometry.voxel_size[2],
            )
            grad_proj_all[b] = projection_field.to_numpy()

        snode_tree.destroy()
        grad_proj_t = torch.from_numpy(grad_proj_all).to(grad_output.device)
        if len(ctx.original_shape) == 3:
            return grad_proj_t[0], None, None, None
        if len(ctx.original_shape) == 4:
            return grad_proj_t, None, None, None
        return grad_proj_t.unsqueeze(1), None, None, None


class ProjectionOperator(ABC, nn.Module):
    """投影算子基类"""

    def __init__(
        self,
        geometry: CTGeometry,
        step_size: float = 0.3,
        backend: Backend = "torch",
        grad_enabled: bool = False,
        device: Optional[torch.device] = None,
        ray_mode: Literal["step", "joseph"] = "step",
    ):  # ✅ 新增参数
        super().__init__()
        self.geometry = geometry
        self.step_size = step_size
        self.backend = backend
        self.grad_enabled = grad_enabled
        self.ray_mode = ray_mode

        # ✅ 设置 device（优先使用传入的，否则使用 CUDA/CPU）
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        # angles：torch backend 下放到 self.device（便于 Taichi ndarray 直连 / 避免频繁 H2D）
        angles_np = geometry.angles
        angles_t = torch.from_numpy(angles_np).float()
        if self.backend == "torch":
            angles_t = angles_t.to(self.device)
        else:
            angles_t = angles_t.cpu()
        self.register_buffer("angles", angles_t)

        # 预存 sin/cos：避免 kernel 内部重复三角函数（Parallel/Fan 的 backprojection 同样受益）
        self.register_buffer("angles_cos", torch.cos(self.angles))
        self.register_buffer("angles_sin", torch.sin(self.angles))

        # 预计算角度采样间隔（避免在高频 forward/backward 中反复构造 geometry.angles）
        # - 统一用 (angles[-1]-angles[0])/(n-1) 计算：即使 full-circle 用 endpoint=False，也能得到正确 Δθ=2π/n
        if len(angles_np) >= 2:
            self._angle_increment = float(
                abs(angles_np[-1] - angles_np[0]) / (len(angles_np) - 1)
            )
        else:
            self._angle_increment = 0.0
        self._angle_increment_divergent: Optional[float] = None
        if isinstance(geometry, (FanBeamGeometry, ConeBeamGeometry)):
            SID = float(geometry.source_distance + geometry.detector_distance)
            magnification = SID / float(geometry.source_distance)
            self._angle_increment_divergent = self._angle_increment / magnification

        # 配置 Taichi field 缓存：
        # - 梯度模式：禁用（避免 Autograd/线程限制与显存波动）
        # - ConeBeam：默认禁用（field 体积巨大，易 OOM；常用路径走 ti.ndarray 直连不需要缓存）
        # - 其他 2D 几何：默认启用（field 小且复用收益明显）
        if grad_enabled:
            TaichiFieldManager.set_cache_mode(False)
        elif isinstance(self.geometry, ConeBeamGeometry):
            TaichiFieldManager.set_cache_mode(False)
        elif isinstance(self.geometry, (ParallelBeamGeometry, FanBeamGeometry)):
            TaichiFieldManager.set_cache_mode(True)
        else:
            TaichiFieldManager.set_cache_mode(False)

        if grad_enabled and ray_mode != "step":
            raise ValueError("Gradient mode currently仅支持步进法（ray_mode='step'）。")

    @abstractmethod
    def forward(self, image: TensorType) -> TensorType:
        """前向投影"""
        pass

    @abstractmethod
    def backward_project(self, sinogram: TensorType) -> TensorType:
        """后向投影"""
        pass

    def _to_torch(self, data: TensorType) -> torch.Tensor:
        """将输入安全地转换为 torch.Tensor（不改变 numpy/torch backend 的外部语义）"""
        if isinstance(data, torch.Tensor):
            return data
        if isinstance(data, np.ndarray):
            return torch.from_numpy(data)
        raise TypeError(f"Unsupported input type: {type(data)}")

    def _prepare_image_input(self, data: TensorType) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        严格准备图像/体数据。

        支持形状（与你的约定一致）：
        - Parallel/Fan: [H,W], [B,H,W], [B,1,H,W]
        - Cone: [H,W,L], [B,H,W,L], [B,1,H,W,L]

        Returns:
            tensor: 规范化为 [B,1,...] 的 torch.Tensor
            meta: 原始维度/设备信息，用于恢复输出
        """
        t = self._to_torch(data)
        original_ndim = t.ndim
        input_device = t.device if isinstance(data, torch.Tensor) else self.device

        # backend 语义：numpy 模式下内部统一在 CPU；torch 模式保持输入设备（numpy 输入则用 self.device）
        if self.backend == "numpy":
            t = t.cpu()
        else:
            if not isinstance(data, torch.Tensor):
                t = t.to(self.device)

        if isinstance(self.geometry, ConeBeamGeometry):
            # 3D volume
            if t.ndim == 3:  # [H,W,L]
                t = t.unsqueeze(0).unsqueeze(0)
            elif t.ndim == 4:  # [B,H,W,L]
                t = t.unsqueeze(1)
            elif t.ndim == 5:  # [B,1,H,W,L]
                if t.shape[1] != 1:
                    raise ValueError("Cone-beam volume only supports single channel [B,1,H,W,L].")
            else:
                raise ValueError(
                    f"Cone-beam volume expects 3D/4D/5D input, got shape {tuple(t.shape)}"
                )

            exp_h, exp_w, exp_l = self.geometry.volume_size
            if tuple(t.shape[-3:]) != (exp_h, exp_w, exp_l):
                raise ValueError(
                    f"Volume spatial size mismatch: got {tuple(t.shape[-3:])}, expected {(exp_h, exp_w, exp_l)}"
                )
        else:
            # 2D image
            if t.ndim == 2:  # [H,W]
                t = t.unsqueeze(0).unsqueeze(0)
            elif t.ndim == 3:  # [B,H,W]
                t = t.unsqueeze(1)
            elif t.ndim == 4:  # [B,1,H,W]
                if t.shape[1] != 1:
                    raise ValueError("2D CT only supports single channel [B,1,H,W].")
            else:
                raise ValueError(
                    f"2D CT image expects 2D/3D/4D input, got shape {tuple(t.shape)}"
                )

            exp_h, exp_w = self.geometry.img_size_2d
            if tuple(t.shape[-2:]) != (exp_h, exp_w):
                raise ValueError(
                    f"Image spatial size mismatch: got {tuple(t.shape[-2:])}, expected {(exp_h, exp_w)}"
                )

        return t.contiguous().float(), {
            "original_ndim": original_ndim,
            "device": input_device,
        }

    def _prepare_sinogram_input(self, data: TensorType) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        严格准备投影/正弦图数据。

        支持形状：
        - Parallel/Fan sino: [A,U], [B,A,U], [B,1,A,U]
        - Cone proj: [A,U,V], [B,A,U,V], [B,1,A,U,V]
        """
        t = self._to_torch(data)
        original_ndim = t.ndim
        input_device = t.device if isinstance(data, torch.Tensor) else self.device

        if self.backend == "numpy":
            t = t.cpu()
        else:
            if not isinstance(data, torch.Tensor):
                t = t.to(self.device)

        if isinstance(self.geometry, ConeBeamGeometry):
            if t.ndim == 3:  # [A,U,V]
                t = t.unsqueeze(0).unsqueeze(0)
            elif t.ndim == 4:  # [B,A,U,V]
                t = t.unsqueeze(1)
            elif t.ndim == 5:  # [B,1,A,U,V]
                if t.shape[1] != 1:
                    raise ValueError("Cone-beam projection only supports single channel [B,1,A,U,V].")
            else:
                raise ValueError(
                    f"Cone-beam projection expects 3D/4D/5D input, got shape {tuple(t.shape)}"
                )

            exp_a = self.geometry.n_angles
            exp_u, exp_v = self.geometry.detector_size
            if tuple(t.shape[-3:]) != (exp_a, exp_u, exp_v):
                raise ValueError(
                    f"Projection size mismatch: got {tuple(t.shape[-3:])}, expected {(exp_a, exp_u, exp_v)}"
                )
        else:
            if t.ndim == 2:  # [A,U]
                t = t.unsqueeze(0).unsqueeze(0)
            elif t.ndim == 3:  # [B,A,U]
                t = t.unsqueeze(1)
            elif t.ndim == 4:  # [B,1,A,U]
                if t.shape[1] != 1:
                    raise ValueError("Sinogram only supports single channel [B,1,A,U].")
            else:
                raise ValueError(
                    f"Sinogram expects 2D/3D/4D input, got shape {tuple(t.shape)}"
                )

            exp_a = self.geometry.n_angles
            exp_u = self.geometry.n_detectors
            if tuple(t.shape[-2:]) != (exp_a, exp_u):
                raise ValueError(
                    f"Sinogram size mismatch: got {tuple(t.shape[-2:])}, expected {(exp_a, exp_u)}"
                )

        return t.contiguous().float(), {
            "original_ndim": original_ndim,
            "device": input_device,
        }

    def _restore_output(self, data: torch.Tensor, meta: Dict[str, Any]) -> TensorType:
        """根据 meta 恢复到用户期望的维度与 backend 类型。"""
        orig_ndim = meta["original_ndim"]
        # internal data is [B,1,...]
        if orig_ndim == data.ndim - 2:
            out = data[0, 0]
        elif orig_ndim == data.ndim - 1:
            out = data[:, 0]
        elif orig_ndim == data.ndim:
            out = data
        else:
            raise RuntimeError(
                f"Cannot restore output: original_ndim={orig_ndim}, internal_ndim={data.ndim}"
            )

        if self.backend == "numpy":
            return out.detach().cpu().numpy()
        # torch backend: 保持原设备
        return out.to(meta["device"])

    def _forward_no_grad(self, image_np: np.ndarray) -> np.ndarray:
        """无梯度前向投影（使用缓存）"""
        raise NotImplementedError

    def _backward_no_grad(self, sino_np: np.ndarray) -> np.ndarray:
        """无梯度后向投影（使用缓存）"""
        raise NotImplementedError


class ParallelBeamProjector(ProjectionOperator):
    """平行束投影算子（自动使用物理单位）"""

    def forward(self, image: TensorType) -> TensorType:
        """前向投影（严格维度约定 + 支持 batch）"""
        image_t, meta = self._prepare_image_input(image)  # [B,1,H,W]
        B = image_t.shape[0]

        if self.grad_enabled and image_t.requires_grad:
            # 梯度模式：autograd Function（内部支持 batch）
            sinogram_t = ParallelForwardFunction.apply(
                image_t, self.angles, self.geometry, self.step_size
            )  # [B,1,A,U]
        else:
            # 非梯度模式：逐 batch 调用 Taichi kernel（torch backend 时尽量避免 CPU round-trip）
            if self.backend == "torch":
                sino_list = [
                    self._forward_no_grad(image_t[b, 0]) for b in range(B)
                ]
            else:
                img_np_all = image_t.detach().cpu().numpy()[:, 0]  # [B,H,W]
                sino_list = [self._forward_no_grad(img_np_all[b]) for b in range(B)]

            if isinstance(sino_list[0], torch.Tensor):
                sinogram_t = torch.stack(sino_list, dim=0).unsqueeze(1)
            else:
                sinogram_np = np.stack(sino_list, axis=0)  # [B,A,U]
                sinogram_t = torch.from_numpy(sinogram_np).unsqueeze(1)

            if self.backend == "torch":
                sinogram_t = sinogram_t.to(meta["device"])

        return self._restore_output(sinogram_t, meta)

    def backward_project(self, sinogram: TensorType) -> TensorType:
        """后向投影（严格维度约定 + 支持 batch）"""
        sino_t, meta = self._prepare_sinogram_input(sinogram)  # [B,1,A,U]
        B = sino_t.shape[0]

        if self.grad_enabled and sino_t.requires_grad:
            image_t = ParallelBackwardFunction.apply(
                sino_t, self.angles, self.geometry, self.step_size
            )  # [B,1,H,W]
        else:
            if self.backend == "torch":
                img_list = [
                    self._backward_no_grad(sino_t[b, 0]) for b in range(B)
                ]
            else:
                sino_np_all = sino_t.detach().cpu().numpy()[:, 0]  # [B,A,U]
                img_list = [self._backward_no_grad(sino_np_all[b]) for b in range(B)]

            if isinstance(img_list[0], torch.Tensor):
                image_t = torch.stack(img_list, dim=0).unsqueeze(1)
            else:
                image_np = np.stack(img_list, axis=0)  # [B,H,W]
                image_t = torch.from_numpy(image_np).unsqueeze(1)

            if self.backend == "torch":
                image_t = image_t.to(meta["device"])

        return self._restore_output(image_t, meta)

    def _forward_no_grad(
        self, image_np: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        """无梯度前向投影（torch backend 时尽量走 taichi<->torch 直连）"""
        # ✅ fast path: torch CUDA 张量直连 Taichi ndarray（避免额外 ti.field 分配/拷贝）
        if isinstance(image_np, torch.Tensor) and image_np.device.type == "cuda":
            img = image_np
            if img.dtype != torch.float32:
                img = img.float()
            if not img.is_contiguous():
                img = img.contiguous()

            n_angles = int(self.geometry.n_angles)
            n_det = int(self.geometry.n_detectors)
            sino_au = torch.empty(
                (n_angles, n_det), device=img.device, dtype=torch.float32
            )

            cos_angles = self.angles_cos
            sin_angles = self.angles_sin
            if cos_angles.device != img.device:
                cos_angles = cos_angles.to(img.device)
            if sin_angles.device != img.device:
                sin_angles = sin_angles.to(img.device)

            try:
                if self.ray_mode == "joseph":
                    parallel_forward_ndarray_joseph_kernel(
                        img,
                        sino_au,
                        cos_angles,
                        sin_angles,
                        float(self.geometry.detector_spacing),
                        float(self.geometry.detector_center),
                        float(self.geometry.detector_offset),
                        float(self.geometry.pixel_size),
                    )
                else:
                    parallel_forward_ndarray_step_kernel(
                        img,
                        sino_au,
                        cos_angles,
                        sin_angles,
                        float(self.geometry.detector_spacing),
                        float(self.geometry.detector_center),
                        float(self.geometry.detector_offset),
                        float(self.step_size),
                        float(self.geometry.pixel_size),
                    )
                ti.sync()
                return sino_au
            except Exception as e:
                warnings.warn(
                    f"[ParallelBeamProjector] forward ndarray 直连失败，回退到慢速 field 实现：{e}",
                    RuntimeWarning,
                )

        img_size = int(image_np.shape[0])
        n_angles = self.geometry.n_angles
        n_det = self.geometry.n_detectors

        image_field = TaichiFieldManager.get_field(
            (img_size, img_size), key_prefix="pb_img"
        )
        sinogram_field = TaichiFieldManager.get_field(
            (n_angles, n_det), key_prefix="pb_sino"
        )
        angles_field = TaichiFieldManager.get_field((n_angles,), key_prefix="pb_angles")

        used_torch_io = False
        if isinstance(image_np, torch.Tensor):
            used_torch_io = _taichi_field_from_tensor(image_field, image_np)
        if not used_torch_io:
            img_np = (
                image_np.detach().cpu().numpy()
                if isinstance(image_np, torch.Tensor)
                else image_np
            )
            image_field.from_numpy(img_np)
        angles_field.from_numpy(self.geometry.angles)

        if self.ray_mode == "joseph":
            parallel_forward_joseph_kernel(
                image_field,
                sinogram_field,
                angles_field,
                self.geometry.detector_spacing,
                self.geometry.detector_center,
                self.geometry.detector_offset,
                self.geometry.pixel_size,
            )
        else:
            parallel_forward_kernel(
                image_field,
                sinogram_field,
                angles_field,
                self.geometry.detector_spacing,
                self.geometry.detector_center,
                self.geometry.detector_offset,
                self.step_size,
                self.geometry.pixel_size,
            )
        ti.sync()

        if used_torch_io:
            out_t = _taichi_field_to_tensor(
                sinogram_field, image_np.device  # type: ignore[arg-type]
            )
            if out_t is not None:
                return out_t
        return sinogram_field.to_numpy()

    def _backward_no_grad(
        self, sino_np: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        """无梯度后向投影（torch backend 时尽量走 taichi<->torch 直连）"""
        # ✅ fast path: torch CUDA 张量直连 Taichi ndarray（避免额外 ti.field 分配/拷贝）
        if isinstance(sino_np, torch.Tensor) and sino_np.device.type == "cuda":
            sino = sino_np
            if sino.dtype != torch.float32:
                sino = sino.float()
            if not sino.is_contiguous():
                sino = sino.contiguous()

            n_angles, n_det = int(sino.shape[0]), int(sino.shape[1])
            img_size = int(self.geometry.img_size_2d[0])
            img_yx = torch.empty(
                (img_size, img_size), device=sino.device, dtype=torch.float32
            )

            cos_angles = self.angles_cos
            sin_angles = self.angles_sin
            if cos_angles.device != sino.device:
                cos_angles = cos_angles.to(sino.device)
            if sin_angles.device != sino.device:
                sin_angles = sin_angles.to(sino.device)

            angle_increment = float(self._angle_increment)

            try:
                parallel_backward_ndarray_kernel(
                    sino,
                    img_yx,
                    cos_angles,
                    sin_angles,
                    float(self.geometry.detector_spacing),
                    float(self.geometry.detector_center),
                    float(self.geometry.detector_offset),
                    float(self.geometry.pixel_size),
                    float(angle_increment),
                )
                ti.sync()
                return img_yx
            except Exception as e:
                warnings.warn(
                    f"[ParallelBeamProjector] backward ndarray 直连失败，回退到慢速 field 实现：{e}",
                    RuntimeWarning,
                )

        n_angles, n_det = int(sino_np.shape[0]), int(sino_np.shape[1])
        img_size = self.geometry.img_size_2d[0]

        sinogram_field = TaichiFieldManager.get_field(
            (n_angles, n_det), key_prefix="pb_sino"
        )
        image_field = TaichiFieldManager.get_field(
            (img_size, img_size), key_prefix="pb_img"
        )
        angles_field = TaichiFieldManager.get_field((n_angles,), key_prefix="pb_angles")

        used_torch_io = False
        if isinstance(sino_np, torch.Tensor):
            used_torch_io = _taichi_field_from_tensor(sinogram_field, sino_np)
        if not used_torch_io:
            s_np = (
                sino_np.detach().cpu().numpy()
                if isinstance(sino_np, torch.Tensor)
                else sino_np
            )
            sinogram_field.from_numpy(s_np)
        angles_field.from_numpy(self.geometry.angles)

        parallel_backward_kernel(
            sinogram_field,
            image_field,
            angles_field,
            self.geometry.detector_spacing,
            self.geometry.detector_center,
            self.geometry.detector_offset,
            self.geometry.pixel_size,
        )
        ti.sync()

        if used_torch_io:
            out_t = _taichi_field_to_tensor(
                image_field, sino_np.device  # type: ignore[arg-type]
            )
            if out_t is not None:
                return out_t
        return image_field.to_numpy()


class FanBeamProjector(ProjectionOperator):
    """扇形束投影算子（自动使用物理单位）"""

    def forward(self, image: TensorType) -> TensorType:
        """前向投影（严格维度约定 + 支持 batch）"""
        image_t, meta = self._prepare_image_input(image)  # [B,1,H,W]
        B = image_t.shape[0]

        if self.grad_enabled and image_t.requires_grad:
            sinogram_t = FanBeamForwardFunction.apply(
                image_t, self.angles, self.geometry, self.step_size
            )  # [B,1,A,U]
        else:
            if self.backend == "torch":
                sino_list = [
                    self._forward_no_grad(image_t[b, 0]) for b in range(B)
                ]
            else:
                img_np_all = image_t.detach().cpu().numpy()[:, 0]  # [B,H,W]
                sino_list = [self._forward_no_grad(img_np_all[b]) for b in range(B)]

            if isinstance(sino_list[0], torch.Tensor):
                sinogram_t = torch.stack(sino_list, dim=0).unsqueeze(1)
            else:
                sinogram_np = np.stack(sino_list, axis=0)  # [B,A,U]
                sinogram_t = torch.from_numpy(sinogram_np).unsqueeze(1)

            if self.backend == "torch":
                sinogram_t = sinogram_t.to(meta["device"])

        return self._restore_output(sinogram_t, meta)

    def backward_project(self, sinogram: TensorType) -> TensorType:
        """后向投影（严格维度约定 + 支持 batch）"""
        sino_t, meta = self._prepare_sinogram_input(sinogram)  # [B,1,A,U]
        B = sino_t.shape[0]

        if self.grad_enabled and sino_t.requires_grad:
            image_t = FanBeamBackwardFunction.apply(
                sino_t, self.angles, self.geometry, self.step_size
            )  # [B,1,H,W]
        else:
            if self.backend == "torch":
                img_list = [
                    self._backward_no_grad(sino_t[b, 0]) for b in range(B)
                ]
            else:
                sino_np_all = sino_t.detach().cpu().numpy()[:, 0]  # [B,A,U]
                img_list = [self._backward_no_grad(sino_np_all[b]) for b in range(B)]

            if isinstance(img_list[0], torch.Tensor):
                image_t = torch.stack(img_list, dim=0).unsqueeze(1)
            else:
                image_np = np.stack(img_list, axis=0)  # [B,H,W]
                image_t = torch.from_numpy(image_np).unsqueeze(1)

            if self.backend == "torch":
                image_t = image_t.to(meta["device"])

        return self._restore_output(image_t, meta)

    def _forward_no_grad(
        self, image_np: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        # ✅ fast path: torch CUDA 张量直连 Taichi ndarray（避免额外 ti.field 分配/拷贝）
        if isinstance(image_np, torch.Tensor) and image_np.device.type == "cuda":
            img = image_np
            if img.dtype != torch.float32:
                img = img.float()
            if not img.is_contiguous():
                img = img.contiguous()

            n_angles = int(self.geometry.n_angles)
            n_det = int(self.geometry.n_detectors)
            sino_au = torch.empty(
                (n_angles, n_det), device=img.device, dtype=torch.float32
            )

            cos_angles = self.angles_cos
            sin_angles = self.angles_sin
            if cos_angles.device != img.device:
                cos_angles = cos_angles.to(img.device)
            if sin_angles.device != img.device:
                sin_angles = sin_angles.to(img.device)

            try:
                if self.ray_mode == "joseph":
                    fanbeam_forward_ndarray_joseph_kernel(
                        img,
                        sino_au,
                        cos_angles,
                        sin_angles,
                        float(self.geometry.detector_spacing),
                        float(self.geometry.detector_center),
                        float(self.geometry.detector_offset),
                        float(self.geometry.source_distance),
                        float(self.geometry.detector_distance),
                        float(self.geometry.pixel_size),
                    )
                else:
                    fanbeam_forward_ndarray_step_kernel(
                        img,
                        sino_au,
                        cos_angles,
                        sin_angles,
                        float(self.geometry.detector_spacing),
                        float(self.geometry.detector_center),
                        float(self.geometry.detector_offset),
                        float(self.geometry.source_distance),
                        float(self.geometry.detector_distance),
                        float(self.step_size),
                        float(self.geometry.pixel_size),
                    )
                ti.sync()
                return sino_au
            except Exception as e:
                warnings.warn(
                    f"[FanBeamProjector] forward ndarray 直连失败，回退到慢速 field 实现：{e}",
                    RuntimeWarning,
                )

        img_size = int(image_np.shape[0])
        n_angles = self.geometry.n_angles
        n_det = self.geometry.n_detectors

        image_field = TaichiFieldManager.get_field(
            (img_size, img_size), key_prefix="fb_img"
        )
        sinogram_field = TaichiFieldManager.get_field(
            (n_angles, n_det), key_prefix="fb_sino"
        )
        angles_field = TaichiFieldManager.get_field((n_angles,), key_prefix="fb_angles")

        used_torch_io = False
        if isinstance(image_np, torch.Tensor):
            used_torch_io = _taichi_field_from_tensor(image_field, image_np)
        if not used_torch_io:
            img_np = (
                image_np.detach().cpu().numpy()
                if isinstance(image_np, torch.Tensor)
                else image_np
            )
            image_field.from_numpy(img_np)
        angles_field.from_numpy(self.geometry.angles)

        if self.ray_mode == "joseph":
            fanbeam_forward_joseph_kernel(
                image_field,
                sinogram_field,
                angles_field,
                self.geometry.detector_spacing,
                self.geometry.detector_center,
                self.geometry.detector_offset,
                self.geometry.source_distance,
                self.geometry.detector_distance,
                self.geometry.pixel_size,
            )
        else:
            fanbeam_forward_kernel(
                image_field,
                sinogram_field,
                angles_field,
                self.geometry.detector_spacing,
                self.geometry.detector_center,
                self.geometry.detector_offset,
                self.geometry.source_distance,
                self.geometry.detector_distance,
                self.step_size,
                self.geometry.pixel_size,
            )
        ti.sync()

        if used_torch_io:
            out_t = _taichi_field_to_tensor(
                sinogram_field, image_np.device  # type: ignore[arg-type]
            )
            if out_t is not None:
                return out_t
        return sinogram_field.to_numpy()

    def _backward_no_grad(
        self, sino_np: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        # ✅ fast path: torch CUDA 张量直连 Taichi ndarray（避免额外 ti.field 分配/拷贝）
        if isinstance(sino_np, torch.Tensor) and sino_np.device.type == "cuda":
            sino = sino_np
            if sino.dtype != torch.float32:
                sino = sino.float()
            if not sino.is_contiguous():
                sino = sino.contiguous()

            n_angles, n_det = int(sino.shape[0]), int(sino.shape[1])
            img_size = int(self.geometry.img_size_2d[0])
            img_yx = torch.empty(
                (img_size, img_size), device=sino.device, dtype=torch.float32
            )

            cos_angles = self.angles_cos
            sin_angles = self.angles_sin
            if cos_angles.device != sino.device:
                cos_angles = cos_angles.to(sino.device)
            if sin_angles.device != sino.device:
                sin_angles = sin_angles.to(sino.device)

            angle_increment = float(
                self._angle_increment_divergent
                if self._angle_increment_divergent is not None
                else self._angle_increment
            )

            try:
                fanbeam_backward_ndarray_kernel(
                    sino,
                    img_yx,
                    cos_angles,
                    sin_angles,
                    float(self.geometry.detector_spacing),
                    float(self.geometry.detector_center),
                    float(self.geometry.detector_offset),
                    float(self.geometry.source_distance),
                    float(self.geometry.detector_distance),
                    float(self.geometry.pixel_size),
                    float(angle_increment),
                )
                ti.sync()
                return img_yx
            except Exception as e:
                warnings.warn(
                    f"[FanBeamProjector] backward ndarray 直连失败，回退到慢速 field 实现：{e}",
                    RuntimeWarning,
                )

        n_angles, n_det = int(sino_np.shape[0]), int(sino_np.shape[1])
        img_size = self.geometry.img_size_2d[0]

        sinogram_field = TaichiFieldManager.get_field(
            (n_angles, n_det), key_prefix="fb_sino"
        )
        image_field = TaichiFieldManager.get_field(
            (img_size, img_size), key_prefix="fb_img"
        )
        angles_field = TaichiFieldManager.get_field((n_angles,), key_prefix="fb_angles")

        used_torch_io = False
        if isinstance(sino_np, torch.Tensor):
            used_torch_io = _taichi_field_from_tensor(sinogram_field, sino_np)
        if not used_torch_io:
            s_np = (
                sino_np.detach().cpu().numpy()
                if isinstance(sino_np, torch.Tensor)
                else sino_np
            )
            sinogram_field.from_numpy(s_np)
        angles_field.from_numpy(self.geometry.angles)

        fanbeam_backward_kernel(
            sinogram_field,
            image_field,
            angles_field,
            self.geometry.detector_spacing,
            self.geometry.detector_center,
            self.geometry.detector_offset,
            self.geometry.source_distance,
            self.geometry.detector_distance,
            self.geometry.pixel_size,
        )
        ti.sync()

        if used_torch_io:
            out_t = _taichi_field_to_tensor(
                image_field, sino_np.device  # type: ignore[arg-type]
            )
            if out_t is not None:
                return out_t
        return image_field.to_numpy()


class ConeBeamProjector(ProjectionOperator):
    """锥束投影算子（自动使用物理单位）"""

    def forward(self, volume: TensorType) -> TensorType:
        """前向投影（严格维度约定 + 支持 batch）"""
        volume_t, meta = self._prepare_image_input(volume)  # [B,1,H,W,L]
        B = volume_t.shape[0]

        if self.grad_enabled and volume_t.requires_grad:
            projection_t = ConeBeamForwardFunction.apply(
                volume_t, self.angles, self.geometry, self.step_size
            )  # [B,1,A,U,V]
        else:
            if self.backend == "torch":
                proj_list = [
                    self._forward_no_grad(volume_t[b, 0]) for b in range(B)
                ]
            else:
                vol_np_all = volume_t.detach().cpu().numpy()[:, 0]  # [B,H,W,L]
                proj_list = [self._forward_no_grad(vol_np_all[b]) for b in range(B)]

            if isinstance(proj_list[0], torch.Tensor):
                projection_t = torch.stack(proj_list, dim=0).unsqueeze(1)
            else:
                proj_np = np.stack(proj_list, axis=0)  # [B,A,U,V]
                projection_t = torch.from_numpy(proj_np).unsqueeze(1)

            if self.backend == "torch":
                projection_t = projection_t.to(meta["device"])

        return self._restore_output(projection_t, meta)

    def backward_project(self, projection: TensorType) -> TensorType:
        """后向投影（严格维度约定 + 支持 batch）。

        性能关键点（ConeBeam/FDK 常用路径）：
        - torch CUDA 张量 -> Taichi kernel 直连（ti.ndarray），避免 CPU<->GPU 往返与重复显存占用
        - 使用闭式几何映射 + 预存 sin/cos，减少每角度开销
        """
        projection_t, meta = self._prepare_sinogram_input(projection)  # [B,1,A,U,V]
        B = projection_t.shape[0]

        if self.grad_enabled and projection_t.requires_grad:
            volume_t = ConeBeamBackwardFunction.apply(
                projection_t, self.angles, self.geometry, self.step_size
            )  # [B,1,H,W,L]
        else:
            # ✅ 常用/推荐：torch+CUDA 直连 Taichi（不额外分配 taichi field）
            if self.backend == "torch" and projection_t.device.type == "cuda":
                vol_list = [
                    self._backward_no_grad_torch_fast(projection_t[b, 0])
                    for b in range(B)
                ]  # each: [nx,ny,nz] on CUDA
                volume_t = torch.stack(vol_list, dim=0).unsqueeze(1)  # [B,1,nx,ny,nz]
            else:
                # 兜底：保持旧逻辑（会发生 H2D/D2H 往返，速度较慢）
                proj_np_all = projection_t.detach().cpu().numpy()[:, 0]  # [B,A,U,V]
                vol_list = [
                    self._backward_no_grad_chunked(proj_np_all[b]) for b in range(B)
                ]
                volume_np = np.stack(vol_list, axis=0)  # [B,H,W,L]
                volume_t = torch.from_numpy(volume_np).unsqueeze(1)  # [B,1,H,W,L]
                if self.backend == "torch":
                    volume_t = volume_t.to(meta["device"])

        return self._restore_output(volume_t, meta)

    def _compute_backprojection_normalization_factor(self) -> float:
        """计算 ConeBeam FDK 后向投影的全局归一化系数（与 kernel 内实现一致）。"""
        if self._angle_increment_divergent is not None:
            return float(self._angle_increment_divergent)
        angles = self.geometry.angles
        n_angles = int(len(angles))
        if n_angles < 2:
            return 0.0
        angle_range = float(abs(angles[-1] - angles[0]))
        SID = float(self.geometry.source_distance + self.geometry.detector_distance)
        magnification = SID / float(self.geometry.source_distance)
        return angle_range / (magnification * (n_angles - 1))

    def _backward_no_grad_torch_fast(self, proj_auv: torch.Tensor) -> torch.Tensor:
        """
        torch CUDA -> Taichi ndarray 直连的后向投影（FDK）。

        Args:
            proj_auv: shape [A,U,V]，torch.float32，device=cuda

        Returns:
            volume_xyz: shape [nx,ny,nz]，torch.float32，device=cuda
        """
        if proj_auv.dtype != torch.float32:
            proj_auv = proj_auv.float()
        if not proj_auv.is_contiguous():
            proj_auv = proj_auv.contiguous()

        nx, ny, nz = self.geometry.volume_size
        volume_xyz = torch.zeros(
            (nx, ny, nz), device=proj_auv.device, dtype=torch.float32
        )

        # 小张量：允许按需 to(device)（避免多 GPU/CPU 情况下 device 不一致）
        cos_angles = self.angles_cos.to(proj_auv.device)
        sin_angles = self.angles_sin.to(proj_auv.device)
        norm = float(self._compute_backprojection_normalization_factor())

        try:
            conebeam_backward_add_fast_ndarray(
                proj_auv,
                volume_xyz,
                cos_angles,
                sin_angles,
                float(self.geometry.detector_spacing[0]),
                float(self.geometry.detector_spacing[1]),
                float(self.geometry.detector_center[0]),
                float(self.geometry.detector_center[1]),
                float(self.geometry.detector_offset[0]),
                float(self.geometry.detector_offset[1]),
                float(self.geometry.source_distance),
                float(self.geometry.detector_distance),
                float(self.geometry.voxel_size[0]),
                float(self.geometry.voxel_size[1]),
                float(self.geometry.voxel_size[2]),
                norm,
            )
            ti.sync()
            return volume_xyz
        except Exception as e:
            warnings.warn(
                f"[ConeBeamProjector] Taichi ndarray 直连失败，回退到慢速 field 实现：{e}",
                RuntimeWarning,
            )
            vol_np = self._backward_no_grad_chunked(proj_auv.detach().cpu().numpy())
            return torch.from_numpy(vol_np).to(proj_auv.device)

    def _backward_no_grad_chunked(
        self, proj_np: np.ndarray, n_angle_chunks: int = 8
    ) -> np.ndarray:
        """
        分块后向投影（Taichi 1.7+ 兼容版）

        Args:
            proj_np: [n_angles, nu, nv] 投影数据
            n_angle_chunks: 角度分块数（改为 4，更稳定）
        """
        n_angles, nu, nv = proj_np.shape
        nx, ny, nz = self.geometry.volume_size

        volume_accumulated = np.zeros((nx, ny, nz), dtype=np.float32)
        chunk_size = (n_angles + n_angle_chunks - 1) // n_angle_chunks

        print(f"\nCone Beam Backward Projection (Chunked)")
        print(f"{'=' * 70}")
        print(f"Total Angles        : {n_angles}")
        print(f"Angle Chunks        : {n_angle_chunks}")
        print(f"Angles per Chunk    : {chunk_size}")
        print(f"{'=' * 70}\n")

        for chunk_idx in range(n_angle_chunks):
            angle_start = chunk_idx * chunk_size
            angle_end = min((chunk_idx + 1) * chunk_size, n_angles)

            if angle_start >= n_angles:
                break

            print(
                f"Processing chunk {chunk_idx + 1}/{n_angle_chunks} (angles {angle_start}-{angle_end})...",
                end=" ",
                flush=True,
            )

            # 提取当前角度块
            proj_chunk = proj_np[angle_start:angle_end, :, :]
            angles_chunk = self.geometry.angles[angle_start:angle_end]
            n_angles_chunk = angle_end - angle_start

            # ✅ 使用时间戳确保键的唯一性
            import time

            unique_key = f"cb_{chunk_idx}_{int(time.time() * 1e6)}"

            # 初始化 field 引用
            projection_field = None
            volume_field = None
            angles_field = None

            try:
                # ✅ 强制不使用缓存
                projection_field = TaichiFieldManager.get_field(
                    (n_angles_chunk, nu, nv),
                    key_prefix=f"{unique_key}_proj",
                    use_cache=False,
                )
                volume_field = TaichiFieldManager.get_field(
                    (nx, ny, nz), key_prefix=f"{unique_key}_vol", use_cache=False
                )
                angles_field = TaichiFieldManager.get_field(
                    (n_angles_chunk,),
                    key_prefix=f"{unique_key}_angles",
                    use_cache=False,
                )

                # 填充数据
                projection_field.from_numpy(proj_chunk)
                angles_field.from_numpy(angles_chunk)
                volume_field.from_numpy(np.zeros((nx, ny, nz), dtype=np.float32))

                # 执行后向投影
                conebeam_backward_kernel(
                    projection_field,
                    volume_field,
                    angles_field,
                    self.geometry.detector_spacing[0],
                    self.geometry.detector_spacing[1],
                    self.geometry.detector_center[0],
                    self.geometry.detector_center[1],
                    self.geometry.detector_offset[0],
                    self.geometry.detector_offset[1],
                    self.geometry.source_distance,
                    self.geometry.detector_distance,
                    self.geometry.voxel_size[0],
                    self.geometry.voxel_size[1],
                    self.geometry.voxel_size[2],
                )
                ti.sync()

                # 累加结果
                volume_chunk = volume_field.to_numpy()
                volume_accumulated += volume_chunk

                print(f"OK ({volume_chunk.min():.3f}, {volume_chunk.max():.3f})")

            finally:
                # ✅ 正确销毁 fields
                if projection_field is not None:
                    TaichiFieldManager.destroy_field(projection_field)
                if volume_field is not None:
                    TaichiFieldManager.destroy_field(volume_field)
                if angles_field is not None:
                    TaichiFieldManager.destroy_field(angles_field)

                # 清理引用
                del projection_field, volume_field, angles_field

                # ✅ 强制同步和清理
                ti.sync()

                # 强制垃圾回收
                import gc

                gc.collect()

        print(f"\nBackward projection completed")
        print(
            f"Volume range: [{volume_accumulated.min():.3f}, {volume_accumulated.max():.3f}]\n"
        )

        return volume_accumulated

    def _forward_no_grad(
        self, volume_np: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        # ✅ fast path: torch CUDA 张量直连 Taichi ndarray（避免额外 ti.field 分配/拷贝）
        if isinstance(volume_np, torch.Tensor) and volume_np.device.type == "cuda":
            vol = volume_np
            if vol.dtype != torch.float32:
                vol = vol.float()
            if not vol.is_contiguous():
                vol = vol.contiguous()

            n_angles = int(self.geometry.n_angles)
            nu, nv = self.geometry.detector_size
            proj_auv = torch.empty(
                (n_angles, nu, nv), device=vol.device, dtype=torch.float32
            )

            cos_angles = self.angles_cos.to(vol.device)
            sin_angles = self.angles_sin.to(vol.device)

            try:
                if self.ray_mode == "joseph":
                    conebeam_forward_ndarray_joseph_kernel(
                        vol,
                        proj_auv,
                        cos_angles,
                        sin_angles,
                        float(self.geometry.detector_spacing[0]),
                        float(self.geometry.detector_spacing[1]),
                        float(self.geometry.detector_center[0]),
                        float(self.geometry.detector_center[1]),
                        float(self.geometry.detector_offset[0]),
                        float(self.geometry.detector_offset[1]),
                        float(self.geometry.source_distance),
                        float(self.geometry.detector_distance),
                        float(self.geometry.voxel_size[0]),
                        float(self.geometry.voxel_size[1]),
                        float(self.geometry.voxel_size[2]),
                    )
                else:
                    conebeam_forward_ndarray_step_kernel(
                        vol,
                        proj_auv,
                        cos_angles,
                        sin_angles,
                        float(self.geometry.detector_spacing[0]),
                        float(self.geometry.detector_spacing[1]),
                        float(self.geometry.detector_center[0]),
                        float(self.geometry.detector_center[1]),
                        float(self.geometry.detector_offset[0]),
                        float(self.geometry.detector_offset[1]),
                        float(self.geometry.source_distance),
                        float(self.geometry.detector_distance),
                        float(self.step_size),
                        float(self.geometry.voxel_size[0]),
                        float(self.geometry.voxel_size[1]),
                        float(self.geometry.voxel_size[2]),
                    )

                ti.sync()
                return proj_auv
            except Exception as e:
                warnings.warn(
                    f"[ConeBeamProjector] forward ndarray 直连失败，回退到慢速 field 实现：{e}",
                    RuntimeWarning,
                )

        nx, ny, nz = int(volume_np.shape[0]), int(volume_np.shape[1]), int(volume_np.shape[2])
        n_angles = self.geometry.n_angles
        nu, nv = self.geometry.detector_size

        volume_field = TaichiFieldManager.get_field((nx, ny, nz), key_prefix="cb_vol")
        projection_field = TaichiFieldManager.get_field(
            (n_angles, nu, nv), key_prefix="cb_proj"
        )
        angles_field = TaichiFieldManager.get_field((n_angles,), key_prefix="cb_angles")

        use_cache = TaichiFieldManager._cache_enabled
        try:
            used_torch_io = False
            if isinstance(volume_np, torch.Tensor):
                used_torch_io = _taichi_field_from_tensor(volume_field, volume_np)
            if not used_torch_io:
                v_np = (
                    volume_np.detach().cpu().numpy()
                    if isinstance(volume_np, torch.Tensor)
                    else volume_np
                )
                volume_field.from_numpy(v_np)
            angles_field.from_numpy(self.geometry.angles)

            if self.ray_mode == "joseph":
                conebeam_forward_joseph_kernel(
                    volume_field,
                    projection_field,
                    angles_field,
                    self.geometry.detector_spacing[0],
                    self.geometry.detector_spacing[1],
                    self.geometry.detector_center[0],
                    self.geometry.detector_center[1],
                    self.geometry.detector_offset[0],
                    self.geometry.detector_offset[1],
                    self.geometry.source_distance,
                    self.geometry.detector_distance,
                    self.geometry.voxel_size[0],
                    self.geometry.voxel_size[1],
                    self.geometry.voxel_size[2],
                )
            else:
                conebeam_forward_kernel(
                    volume_field,
                    projection_field,
                    angles_field,
                    self.geometry.detector_spacing[0],
                    self.geometry.detector_spacing[1],
                    self.geometry.detector_center[0],
                    self.geometry.detector_center[1],
                    self.geometry.detector_offset[0],
                    self.geometry.detector_offset[1],
                    self.geometry.source_distance,
                    self.geometry.detector_distance,
                    self.step_size,
                    self.geometry.voxel_size[0],
                    self.geometry.voxel_size[1],
                    self.geometry.voxel_size[2],
                )
            ti.sync()
            if used_torch_io:
                out_t = _taichi_field_to_tensor(
                    projection_field, volume_np.device  # type: ignore[arg-type]
                )
                result_np = out_t if out_t is not None else projection_field.to_numpy()
            else:
                result_np = projection_field.to_numpy()
        finally:
            # 当全局缓存关闭时，这里创建的是一次性 field，需要显式销毁
            if not use_cache:
                TaichiFieldManager.destroy_field(volume_field)
                TaichiFieldManager.destroy_field(projection_field)
                TaichiFieldManager.destroy_field(angles_field)
        return result_np

    def _backward_no_grad(
        self, proj_np: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        n_angles, nu, nv = int(proj_np.shape[0]), int(proj_np.shape[1]), int(proj_np.shape[2])
        nx, ny, nz = self.geometry.volume_size

        projection_field = TaichiFieldManager.get_field(
            (n_angles, nu, nv), key_prefix="cb_proj"
        )
        volume_field = TaichiFieldManager.get_field((nx, ny, nz), key_prefix="cb_vol")
        angles_field = TaichiFieldManager.get_field((n_angles,), key_prefix="cb_angles")

        use_cache = TaichiFieldManager._cache_enabled
        try:
            used_torch_io = False
            if isinstance(proj_np, torch.Tensor):
                used_torch_io = _taichi_field_from_tensor(projection_field, proj_np)
            if not used_torch_io:
                p_np = (
                    proj_np.detach().cpu().numpy()
                    if isinstance(proj_np, torch.Tensor)
                    else proj_np
                )
                projection_field.from_numpy(p_np)
            angles_field.from_numpy(self.geometry.angles)

            conebeam_backward_kernel(
                projection_field,
                volume_field,
                angles_field,
                self.geometry.detector_spacing[0],
                self.geometry.detector_spacing[1],
                self.geometry.detector_center[0],
                self.geometry.detector_center[1],
                self.geometry.detector_offset[0],
                self.geometry.detector_offset[1],
                self.geometry.source_distance,
                self.geometry.detector_distance,
                self.geometry.voxel_size[0],
                self.geometry.voxel_size[1],
                self.geometry.voxel_size[2],
            )
            ti.sync()
            if used_torch_io:
                out_t = _taichi_field_to_tensor(
                    volume_field, proj_np.device  # type: ignore[arg-type]
                )
                result_np = out_t if out_t is not None else volume_field.to_numpy()
            else:
                result_np = volume_field.to_numpy()
        finally:
            if not use_cache:
                TaichiFieldManager.destroy_field(projection_field)
                TaichiFieldManager.destroy_field(volume_field)
                TaichiFieldManager.destroy_field(angles_field)
        return result_np


# ==================== Filters ====================


class ParallelBeamFilter(nn.Module):
    """CT滤波器（GPU加速）"""

    def __init__(
        self, filter_type: FilterType = FilterType.RAMP, backend: Backend = "torch"
    ):
        super().__init__()
        self.filter_type = filter_type
        self.backend = backend
        self._cache = {}

    def _create_filter_kernel(
        self, n_det: int, det_spacing: float, padded_size: int, device: torch.device
    ) -> torch.Tensor:
        """创建滤波器核"""
        cache_key = (n_det, det_spacing, padded_size, self.filter_type, device)
        if cache_key in self._cache:
            return self._cache[cache_key]

        freq = torch.fft.fftfreq(padded_size, d=det_spacing, device=device)
        fc = freq.abs().max() + 1e-12  # 防除零
        H = freq.abs()  # ramp ∝ |f|

        if self.filter_type == FilterType.SHEPP_LOGAN:
            H *= torch.sinc(freq / (2 * fc))
        elif self.filter_type == FilterType.COSINE:
            H *= torch.cos(torch.pi * freq / (2 * fc))
        elif self.filter_type == FilterType.HAMMING:
            H *= 0.54 + 0.46 * torch.cos(torch.pi * freq / fc)
        elif self.filter_type == FilterType.HANN:
            H *= 0.5 * (1 + torch.cos(torch.pi * freq / fc))

        self._cache[cache_key] = H
        return H

    def forward(self, sinogram: TensorType, det_spacing: float) -> TensorType:
        """应用滤波器：支持 2D(A,U) / 3D(A,U,V) / 4D(B,C,A,U) / 5D(B,C,A,U,V)"""
        # 统一到 torch
        if self.backend == "numpy":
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
            # 约定为 (B, A, U)（2D 扫描的批量 sinogram，无通道）
            B, A, U = sino_torch.shape
            C = 1
            V = 1
            sino4 = sino_torch.unsqueeze(1)  # [B,1,A,U]

            def reshape_back(x):  # -> (B,A,U)
                return x.squeeze(1)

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
            raise ValueError(
                f"CTFilter expects 2D/3D/4D/5D, got shape {original_shape}"
            )

        # 做 1D ramp 滤波（沿 U 维）
        _, _, Aflat, U = sino4.shape
        padded_size = 2 ** int(np.ceil(np.log2(2 * U)))

        padded = torch.zeros(B, C, Aflat, padded_size, dtype=dtype, device=device)
        padded[..., :U] = sino4

        filter_kernel = self._create_filter_kernel(
            U, det_spacing, padded_size, device
        )  # [padded]
        fft_sino = torch.fft.fft(padded, dim=-1)
        fft_sino = fft_sino * filter_kernel  # 依靠广播沿最后一维相乘
        filtered = torch.fft.ifft(fft_sino, dim=-1).real

        result4 = filtered[..., :U]
        result = reshape_back(result4)

        if self.backend == "numpy":
            result = result.detach().cpu().numpy()
        return result


class RedundancyWeighter:
    """
    冗余加权工具（Wesarg/Silverstein 自适应公式）

    功能：
        1. 全扫描 (≈2π)            -> 0.5
        2. 标准短扫 (π + 2γ_max)   -> Parker 权重
        3. 超短扫 (π + 2γ_max < range < 2π) -> 自适应权重
        4. 数据不足                -> 返回 1 并发出警告
    """

    @staticmethod
    def compute_weights(
        sinogram: torch.Tensor, geometry: Union["FanBeamGeometry", "ConeBeamGeometry"]
    ) -> torch.Tensor:
        """
        计算冗余加权

        Args:
            sinogram: 规范化后的投影张量。
                      FanBeam: [B, C, A, U]
                      ConeBeam: [B, C, A, U, V]
            geometry: FanBeamGeometry 或 ConeBeamGeometry 对象

        Returns:
            torch.Tensor: 与 `sinogram` 同形状的权重
        """
        if not isinstance(sinogram, torch.Tensor):
            raise TypeError("RedundancyWeighter 需要 torch.Tensor 作为输入。")

        device = sinogram.device
        dtype = sinogram.dtype
        compute_dtype = dtype if dtype in (torch.float32, torch.float64) else torch.float32

        scan_range = geometry.scan_range
        # 全扫描：直接返回 0.5
        if np.isclose(scan_range, 2 * np.pi, atol=1e-3):
            # 使用标量避免分配与投影同等大小的权重张量
            return torch.tensor(0.5, device=device, dtype=dtype)

        if sinogram.ndim == 4:
            n_angles = sinogram.shape[-2]
            target_shape_gamma = (1, 1, 1, -1)
            target_shape_beta = (1, 1, -1, 1)
            det_dim = sinogram.shape[-1]
        elif sinogram.ndim == 5:
            n_angles = sinogram.shape[-3]
            target_shape_gamma = (1, 1, 1, -1, 1)
            target_shape_beta = (1, 1, -1, 1, 1)
            det_dim = sinogram.shape[-2]
        else:
            raise ValueError(
                f"Redundancy weighting expects 4D or 5D tensors, got shape {tuple(sinogram.shape)}"
            )

        if isinstance(geometry, FanBeamGeometry):
            n_det_u = geometry.n_detectors
            det_center = geometry.detector_center
            det_spacing = geometry.detector_spacing
            sid = geometry.source_distance + geometry.detector_distance
            offset_u = geometry.detector_offset
        elif isinstance(geometry, ConeBeamGeometry):
            n_det_u = geometry.detector_size[0]
            det_center = geometry.detector_center[0]
            det_spacing = geometry.detector_spacing[0]
            sid = geometry.source_distance + geometry.detector_distance
            offset_u = geometry.detector_offset[0]
        else:
            raise TypeError("Unsupported geometry type for redundancy weighting.")

        if n_angles != geometry.n_angles:
            warnings.warn(
                f"角度数量与几何不一致：张量 {n_angles} vs 几何 {geometry.n_angles}",
                UserWarning,
            )
        if det_dim != n_det_u:
            warnings.warn(
                f"探测器数量与几何不一致：张量 {det_dim} vs 几何 {n_det_u}",
                UserWarning,
            )

        # 为 ConeBeam 减少权重维度：权重只依赖 (Angle, U)，V 方向广播即可
        if sinogram.ndim == 4:
            weights_shape = (1, 1, n_angles, n_det_u)
        else:
            weights_shape = (1, 1, n_angles, n_det_u, 1)

        u = (
            torch.arange(n_det_u, device=device, dtype=compute_dtype)
            - torch.tensor(det_center, device=device, dtype=compute_dtype)
        ) * det_spacing + torch.tensor(offset_u, device=device, dtype=compute_dtype)
        sid_tensor = torch.tensor(sid, device=device, dtype=compute_dtype)
        gamma = torch.atan(u / sid_tensor)

        required_angle = geometry.min_short_scan_angle

        if scan_range < required_angle - 1e-3:
            warnings.warn(
                f"Short scan range {np.rad2deg(scan_range):.2f}° 小于最小需求 "
                f"{np.rad2deg(required_angle):.2f}°，可能出现伪影。",
                UserWarning,
            )
            return torch.ones(weights_shape, device=device, dtype=dtype)

        gamma = gamma.view(target_shape_gamma)
        beta = torch.linspace(
            0.0,
            float(scan_range),
            steps=n_angles,
            device=device,
            dtype=compute_dtype,
        ).view(target_shape_beta)

        weights = torch.ones(weights_shape, device=device, dtype=compute_dtype)
        pi = torch.tensor(np.pi, device=device, dtype=compute_dtype)
        scan_tensor = torch.tensor(scan_range, device=device, dtype=compute_dtype)

        # Leading edge
        delta_L = torch.clamp(scan_tensor - pi - 2.0 * gamma, min=1e-6)
        mask_L = beta < delta_L
        if mask_L.any():
            ratio = torch.clamp(beta / delta_L, 0.0, 1.0)
            val = torch.sin(0.5 * pi * ratio).pow(2)
            weights = torch.where(mask_L, val, weights)

        # Trailing edge
        delta_R = torch.clamp(scan_tensor - pi + 2.0 * gamma, min=1e-6)
        dist_from_end = scan_tensor - beta
        mask_R = dist_from_end < delta_R
        if mask_R.any():
            ratio = torch.clamp(dist_from_end / delta_R, 0.0, 1.0)
            val = torch.sin(0.5 * pi * ratio).pow(2)
            weights = torch.where(mask_R, val, weights)

        return weights.to(dtype=dtype)


class FanBeamFilter(nn.Module):
    """扇形束专用滤波器（包含余弦加权）"""

    def __init__(
        self, filter_type: FilterType = FilterType.RAMP, backend: Backend = "torch"
    ):
        super().__init__()
        self.filter_type = filter_type
        self.backend = backend
        self._cache = {}

    def _create_filter_kernel(
        self, n_det: int, det_spacing: float, padded_size: int, device: torch.device
    ) -> torch.Tensor:
        """创建标准 ramp 滤波器核（与平行束相同）"""
        cache_key = (n_det, det_spacing, padded_size, self.filter_type, device)
        if cache_key in self._cache:
            return self._cache[cache_key]

        freq = torch.fft.fftfreq(padded_size, d=det_spacing, device=device)
        fc = freq.abs().max() + 1e-12  # 防除零
        H = freq.abs()  # ramp ∝ |f|

        if self.filter_type == FilterType.SHEPP_LOGAN:
            H *= torch.sinc(freq / (2 * fc))
        elif self.filter_type == FilterType.COSINE:
            H *= torch.cos(torch.pi * freq / (2 * fc))
        elif self.filter_type == FilterType.HAMMING:
            H *= 0.54 + 0.46 * torch.cos(torch.pi * freq / fc)
        elif self.filter_type == FilterType.HANN:
            H *= 0.5 * (1 + torch.cos(torch.pi * freq / fc))

        self._cache[cache_key] = H
        return H

    def _compute_cosine_weight(
        self,
        n_det: int,
        det_center: float,
        det_spacing: float,
        det_offset: float,
        source_dist: float,
        detector_dist: float,
        device: torch.device,
    ) -> torch.Tensor:
        """计算扇形束余弦权重 cos(γ)"""
        # 探测器坐标（物理单位）
        u = (torch.arange(n_det, device=device) - det_center) * det_spacing + det_offset

        # 扇角 γ = arctan(u / SID)
        SID = source_dist + detector_dist
        gamma = torch.atan(u / SID)

        # 余弦权重
        return torch.cos(gamma)

    def forward(
        self,
        sinogram: TensorType,
        geometry: FanBeamGeometry,
    ) -> TensorType:
        """
        扇形束滤波（正确步骤）：
        1. 投影数据乘以 cos(γ)（空间域）
        2. 1D ramp 滤波（频率域）
        """
        det_spacing = geometry.detector_spacing
        det_center = geometry.detector_center
        source_dist = geometry.source_distance
        detector_dist = geometry.detector_distance

        if self.backend == "numpy":
            sino_torch = torch.from_numpy(sinogram)
        else:
            sino_torch = sinogram

        device, dtype = sino_torch.device, sino_torch.dtype
        original_shape = tuple(sino_torch.shape)

        # 规范化到 [B, C, A, U]
        if sino_torch.ndim == 2:
            # (A,U) -> [1,1,A,U]
            sino_torch = sino_torch.unsqueeze(0).unsqueeze(0)
            squeeze_mode = "bc"
        elif sino_torch.ndim == 3:
            # (B,A,U) -> [B,1,A,U]
            sino_torch = sino_torch.unsqueeze(1)
            squeeze_mode = "c"
        else:
            squeeze_mode = None

        B, C, A, U = sino_torch.shape

        # ✅ 冗余加权（Parker/Adaptive）
        # 为避免额外的同尺寸临时张量，在无梯度场景下使用原地乘法
        redundancy_weights = RedundancyWeighter.compute_weights(sino_torch, geometry)
        if torch.is_grad_enabled() and sino_torch.requires_grad:
            sino_torch = sino_torch * redundancy_weights
        else:
            sino_torch.mul_(redundancy_weights)
        del redundancy_weights

        # ✅ 第一步：cos(γ) 加权
        cos_weight = self._compute_cosine_weight(
            U, det_center, det_spacing, geometry.detector_offset, source_dist, detector_dist, device
        )  # shape: [U]
        weighted_sino = sino_torch * cos_weight  # 广播到 [B,C,A,U]

        # ✅ 第二步：1D ramp 滤波
        padded_size = 2 ** int(np.ceil(np.log2(2 * U)))
        padded = torch.zeros(B, C, A, padded_size, dtype=dtype, device=device)
        padded[..., :U] = weighted_sino

        filter_kernel = self._create_filter_kernel(U, det_spacing, padded_size, device)
        fft_sino = torch.fft.fft(padded, dim=-1)
        fft_sino = fft_sino * filter_kernel
        filtered = torch.fft.ifft(fft_sino, dim=-1).real[..., :U]

        result = filtered

        if squeeze_mode == "bc":
            result = result.squeeze(0).squeeze(0)
        elif squeeze_mode == "c":
            result = result.squeeze(1)

        if self.backend == "numpy":
            result = result.detach().cpu().numpy()

        return result


class FDKFilter(nn.Module):
    """FDK 专用滤波器（修复显存估算）"""

    def __init__(
        self,
        filter_type: FilterType = FilterType.RAMP,
        backend: Backend = "torch",
        memory_margin: float = 0.5,
        aggressive_cuda_cache_clear: bool = False,
    ):  # ✅ 增加到 50% 安全边际
        super().__init__()
        self.filter_type = filter_type
        self.backend = backend
        self.memory_margin = memory_margin
        self.aggressive_cuda_cache_clear = aggressive_cuda_cache_clear
        self._cache = {}

    def _create_filter_kernel(
        self, n_det: int, det_spacing: float, padded_size: int, device: torch.device
    ) -> torch.Tensor:
        """标准 ramp 滤波器"""
        cache_key = (n_det, det_spacing, padded_size, self.filter_type, device)
        if cache_key in self._cache:
            return self._cache[cache_key]

        freq = torch.fft.fftfreq(padded_size, d=det_spacing, device=device)
        fc = freq.abs().max() + 1e-12
        H = freq.abs()

        if self.filter_type == FilterType.SHEPP_LOGAN:
            H *= torch.sinc(freq / (2 * fc))
        elif self.filter_type == FilterType.COSINE:
            H *= torch.cos(torch.pi * freq / (2 * fc))
        elif self.filter_type == FilterType.HAMMING:
            H *= 0.54 + 0.46 * torch.cos(torch.pi * freq / fc)
        elif self.filter_type == FilterType.HANN:
            H *= 0.5 * (1 + torch.cos(torch.pi * freq / fc))

        self._cache[cache_key] = H
        return H

    def _compute_cosine_weight(
        self,
        nu: int,
        nv: int,
        det_center_u: float,
        det_center_v: float,
        det_spacing_u: float,
        det_spacing_v: float,
        det_offset_u: float,
        det_offset_v: float,
        source_dist: float,
        detector_dist: float,
        device: torch.device,
    ) -> torch.Tensor:
        """计算 FDK 余弦权重"""
        SID = source_dist + detector_dist
        u_coords = (torch.arange(nu, device=device) - det_center_u) * det_spacing_u + det_offset_u
        v_coords = (torch.arange(nv, device=device) - det_center_v) * det_spacing_v + det_offset_v
        u_grid, v_grid = torch.meshgrid(u_coords, v_coords, indexing="ij")
        # 标准 FDK 预加权：cos(theta) = SID / sqrt(SID^2 + u^2 + v^2)
        weight = SID / torch.sqrt(SID**2 + u_grid**2 + v_grid**2)
        return weight

    def _estimate_memory_usage(
        self,
        B: int,
        C: int,
        A: int,
        chunk_v: int,
        U: int,
        padded_size: int,
        dtype: torch.dtype,
    ) -> int:
        """
        ✅ 修复：更准确的显存估算

        关键修复点：
        1. FFT 会产生复数（2倍显存）
        2. PyTorch 内部会有额外的临时缓存
        3. 考虑显存碎片化
        """
        bytes_per_element = 4 if dtype == torch.float32 else 8

        # 1. 输入数据
        input_memory = B * C * A * U * chunk_v * bytes_per_element

        # 2. Cosine 加权后的数据（会保留原数据）
        weighted_memory = input_memory

        # 3. Reshape 后的数据
        reshaped_memory = B * C * A * chunk_v * U * bytes_per_element

        # 4. Zero-padding（最大显存消耗点）
        padded_memory = B * C * A * chunk_v * padded_size * bytes_per_element

        # 5. ✅ FFT 结果（复数，2倍！）
        fft_memory = B * C * A * chunk_v * padded_size * bytes_per_element * 2

        # 6. ✅ FFT 滤波后（仍是复数）
        filtered_fft_memory = fft_memory

        # 7. IFFT 结果（实数）
        ifft_memory = padded_memory

        # 8. 截断后的输出
        output_memory = reshaped_memory

        # ✅ 峰值显存 = 同时存在的最大数据量
        # 在 FFT 阶段：padded + fft + filter_kernel
        peak_memory = (
            padded_memory  # 输入 padding
            + fft_memory  # FFT 复数结果
            + filtered_fft_memory  # 滤波后的 FFT（乘法前需要两份）
        )

        # ✅ 额外开销：
        # - PyTorch 缓存分配器：1.2×
        # - 中间变量：1.1×
        # - 碎片化：1.15×
        safety_multiplier = 1.2 * 1.1 * 1.15

        total_memory = peak_memory * safety_multiplier

        return int(total_memory)

    def _calculate_optimal_chunks(
        self,
        B: int,
        C: int,
        A: int,
        U: int,
        V: int,
        padded_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> int:
        """✅ 修复：更保守的分块策略"""
        if device.type != "cuda":
            return 1

        try:
            # ✅ 清理缓存，获取更准确的可用显存
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

            # ✅ 关键修复：使用全局 CUDA 空闲显存（包含 Taichi 等非 PyTorch 占用）
            # 否则会高估可用显存，导致后续大张量/FFT 临时缓冲 OOM。
            try:
                free_memory, total_memory = torch.cuda.mem_get_info(device)
            except TypeError:
                # 旧版 PyTorch 兼容：mem_get_info 不接受 device 参数
                free_memory, total_memory = torch.cuda.mem_get_info()

            used_memory = total_memory - free_memory
            available_memory = free_memory

            # ✅ 只使用一部分空闲显存（memory_margin=0.5 -> 使用 50%）
            usable_memory = available_memory * (1 - self.memory_margin)

            # 估算单个 V 切片的显存需求
            single_v_memory = self._estimate_memory_usage(
                B, C, A, 1, U, padded_size, dtype
            )

            # ✅ 计算理论最小分块数
            if single_v_memory * V <= usable_memory:
                min_chunks = 1
            else:
                # 每块的 V 尺寸
                chunk_v_size = int(usable_memory / single_v_memory)
                if chunk_v_size < 1:
                    chunk_v_size = 1
                min_chunks = int(np.ceil(V / chunk_v_size))

            # ✅ 增加更大的安全系数
            if V > 1024:
                safety_factor = 2.0  # 大数据：2×
            elif V > 512:
                safety_factor = 1.8
            else:
                safety_factor = 1.5

            optimal_chunks = int(np.ceil(min_chunks * safety_factor))

            # ✅ 限制范围
            optimal_chunks = max(optimal_chunks, 2)  # 至少 2 块
            optimal_chunks = min(optimal_chunks, V // 2)  # 最多 V/2 块
            optimal_chunks = min(optimal_chunks, 64)  # 绝对上限 64 块

            # 计算实际分块大小
            chunk_v_size = (V + optimal_chunks - 1) // optimal_chunks
            per_chunk_memory = self._estimate_memory_usage(
                B, C, A, chunk_v_size, U, padded_size, dtype
            )

            # ✅ 验证：如果单块显存仍超限，强制增加分块数
            max_iterations = 10
            iteration = 0
            while per_chunk_memory > usable_memory and iteration < max_iterations:
                optimal_chunks = int(optimal_chunks * 1.5)
                optimal_chunks = min(optimal_chunks, V // 2)
                chunk_v_size = (V + optimal_chunks - 1) // optimal_chunks
                per_chunk_memory = self._estimate_memory_usage(
                    B, C, A, chunk_v_size, U, padded_size, dtype
                )
                iteration += 1

            # 打印详细信息
            print(f"\n{'=' * 70}")
            print(f"FDK Filter Dynamic Memory Allocation (Fixed)")
            print(f"{'=' * 70}")
            print(f"Total GPU Memory       : {total_memory / 1e9:.2f} GB")
            print(f"Currently Used         : {used_memory / 1e9:.2f} GB")
            print(f"Available Memory       : {available_memory / 1e9:.2f} GB")
            print(f"Usable Memory (50%)    : {usable_memory / 1e9:.2f} GB")
            print(f"Single V-slice Memory  : {single_v_memory / 1e9:.3f} GB")
            print(f"Theoretical Min Chunks : {min_chunks}")
            print(f"Safety Factor          : {safety_factor:.1f}x")
            print(f"Optimal Chunks         : {optimal_chunks}")
            print(f"Chunk Size (V-dim)     : {chunk_v_size}")
            print(f"Per-Chunk Memory       : {per_chunk_memory / 1e9:.2f} GB")
            print(f"Peak Memory per Chunk  : {per_chunk_memory / 1e9:.2f} GB")

            # ✅ 警告检查
            if per_chunk_memory > usable_memory:
                warnings.warn(
                    f"WARNING: Per-chunk memory ({per_chunk_memory / 1e9:.2f} GB) exceeds "
                    f"usable memory ({usable_memory / 1e9:.2f} GB). "
                    f"Consider reducing detector resolution or volume size."
                )

            print(f"{'=' * 70}\n")

            return optimal_chunks

        except Exception as e:
            warnings.warn(
                f"Failed to calculate optimal chunks: {e}. Using conservative default."
            )
            return min(32, V // 4)  # 保守默认值

    def forward(
        self,
        projection: TensorType,
        geometry: ConeBeamGeometry,
    ) -> TensorType:
        """FDK 滤波（流式处理版）"""
        det_spacing_u = geometry.detector_spacing[0]
        det_spacing_v = geometry.detector_spacing[1]
        det_center_u = geometry.detector_center[0]
        det_center_v = geometry.detector_center[1]
        source_dist = geometry.source_distance
        detector_dist = geometry.detector_distance

        if self.backend == "numpy":
            proj_torch = torch.from_numpy(projection)
        else:
            proj_torch = projection

        device, dtype = proj_torch.device, proj_torch.dtype

        # 规范化到 [B, C, A, U, V]
        if proj_torch.ndim == 3:
            # (A,U,V) -> [1,1,A,U,V]
            proj_torch = proj_torch.unsqueeze(0).unsqueeze(0)
            squeeze_mode = "bc"
        elif proj_torch.ndim == 4:
            # (B,A,U,V) -> [B,1,A,U,V]
            proj_torch = proj_torch.unsqueeze(1)
            squeeze_mode = "c"
        else:
            squeeze_mode = None

        B, C, A, U, V = proj_torch.shape

        # ✅ 冗余加权（覆盖 Parker / Adaptive）
        # ConeBeam 权重只依赖 (Angle, U)，在 V 上广播；无梯度时原地相乘节省显存
        redundancy_weights = RedundancyWeighter.compute_weights(proj_torch, geometry)
        if torch.is_grad_enabled() and proj_torch.requires_grad:
            proj_torch = proj_torch * redundancy_weights
        else:
            proj_torch.mul_(redundancy_weights)
        del redundancy_weights

        # 可选：清理显存缓存（会显著降低速度，默认关闭）
        if self.aggressive_cuda_cache_clear and device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        # 余弦加权
        cos_weight = self._compute_cosine_weight(
            U,
            V,
            det_center_u,
            det_center_v,
            det_spacing_u,
            det_spacing_v,
            geometry.detector_offset[0],
            geometry.detector_offset[1],
            source_dist,
            detector_dist,
            device,
        )
        cos_weight = cos_weight.to(dtype=dtype)

        # ✅ 关键修复：避免 `weighted_proj = proj_torch * cos_weight` 产生整幅额外拷贝（~5GB）
        # 在无梯度/不需要保留输入的情况下，允许原地预加权 + 原地写回滤波结果，从而避免 OOM。
        inplace_ok = not (torch.is_grad_enabled() and proj_torch.requires_grad)
        if inplace_ok:
            # 注意：这会修改输入 projection（当前实现已对冗余权重做了原地乘法，因此语义一致）
            proj_torch.mul_(cos_weight)
        # 动态计算分块数
        padded_size = 2 ** int(np.ceil(np.log2(2 * U)))
        n_chunks = self._calculate_optimal_chunks(
            B, C, A, U, V, padded_size, dtype, device
        )

        chunk_size = (V + n_chunks - 1) // n_chunks

        # ✅ 关键修复：优先使用原地写回（无梯度场景）避免一次性分配整幅输出导致 OOM
        # 若需要保留输入（requires_grad=True），再分配输出张量。
        result = proj_torch if inplace_ok else torch.empty_like(proj_torch)

        # ✅ 流式处理：直接写入预分配的张量
        for i in range(n_chunks):
            v_start = i * chunk_size
            v_end = min((i + 1) * chunk_size, V)

            if v_start >= V:
                break

            # 提取当前块
            # - inplace_ok=True: proj_torch 已完成余弦预加权，直接取块
            # - inplace_ok=False: 在块上做余弦预加权，避免整幅拷贝
            chunk = proj_torch[:, :, :, :, v_start:v_end].contiguous()
            if not inplace_ok:
                cw = cos_weight[:, v_start:v_end].view(1, 1, 1, U, v_end - v_start)
                chunk.mul_(cw)

            # 拉平成 [B, C, A×chunk_size, U]
            chunk_reshaped = (
                chunk.permute(0, 1, 2, 4, 3)
                .reshape(B, C, A * (v_end - v_start), U)
                .contiguous()
            )

            # FFT 滤波
            padded = torch.zeros(
                B, C, A * (v_end - v_start), padded_size, dtype=dtype, device=device
            )
            padded[..., :U] = chunk_reshaped

            filter_kernel = self._create_filter_kernel(
                U, det_spacing_u, padded_size, device
            )

            # 原地操作
            fft_proj = torch.fft.fft(padded, dim=-1)
            del padded

            fft_proj.mul_(filter_kernel)
            filtered = torch.fft.ifft(fft_proj, dim=-1).real[..., :U].contiguous()
            del fft_proj

            # 还原形状
            filtered_chunk = (
                filtered.reshape(B, C, A, v_end - v_start, U)
                .permute(0, 1, 2, 4, 3)
                .contiguous()
            )
            del filtered

            # ✅ 直接写入预分配的张量（避免拼接）
            result[:, :, :, :, v_start:v_end] = filtered_chunk

            # 立即清理
            del chunk, chunk_reshaped, filtered_chunk
            if self.aggressive_cuda_cache_clear and device.type == "cuda":
                torch.cuda.empty_cache()

        if squeeze_mode == "bc":
            result = result.squeeze(0).squeeze(0)
        elif squeeze_mode == "c":
            result = result.squeeze(1)

        if self.backend == "numpy":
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

    def __init__(
        self, projector: ProjectionOperator, filter_type: FilterType = FilterType.RAMP
    ):
        super().__init__(projector)
        self.filter = ParallelBeamFilter(filter_type, projector.backend)


class FBPReconstructor(AnalyticalReconstruction):
    """FBP 重建器（平行束）"""

    def __init__(
        self, projector: ProjectionOperator, filter_type: FilterType = FilterType.RAMP
    ):
        super().__init__(projector, filter_type)
        self.validate_compatibility(ReconstructionMethod.FBP)

        # ✅ 根据几何类型选择滤波器
        if isinstance(self.geometry, FanBeamGeometry):
            # 使用扇形束专用滤波器
            self.filter = FanBeamFilter(filter_type, projector.backend)
        else:
            # 平行束使用标准滤波器
            self.filter = ParallelBeamFilter(filter_type, projector.backend)

    def reconstruct(self, sinogram: TensorType) -> TensorType:
        """FBP 重建"""
        if isinstance(self.geometry, FanBeamGeometry):
            # 扇形束滤波（传入几何参数）
            filtered_sino = self.filter(sinogram, self.geometry)
        else:
            # 平行束滤波
            filtered_sino = self.filter(sinogram, self.geometry.detector_spacing)

        reconstruction = self.projector.backward_project(filtered_sino)
        return reconstruction


class FDKReconstructor(AnalyticalReconstruction):
    """FDK 重建器（锥束）"""

    def __init__(
        self, projector: ConeBeamProjector, filter_type: FilterType = FilterType.RAMP
    ):
        super().__init__(projector, filter_type)
        self.validate_compatibility(ReconstructionMethod.FDK)

        # ✅ 使用 FDK 专用滤波器
        self.filter = FDKFilter(filter_type, projector.backend)

    def reconstruct(self, projection: TensorType) -> TensorType:
        """FDK 重建（正确步骤）"""
        # ✅ 滤波（已包含余弦加权）
        filtered_proj = self.filter(projection, self.geometry)

        # 后向投影
        reconstruction = self.projector.backward_project(filtered_proj)
        return reconstruction


class IterativeReconstruction(ReconstructionAlgorithm):
    """迭代重建基类"""

    def __init__(
        self,
        projector: ProjectionOperator,
        max_iterations: int = 50,
        tolerance: float = 1e-6,
    ):
        super().__init__(projector)
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.convergence_history = []

    def _compute_data_fidelity(
        self, current_recon: TensorType, measured_sino: TensorType
    ) -> float:
        """计算数据保真项"""
        forward_sino = self.projector.forward(current_recon)

        if isinstance(forward_sino, torch.Tensor):
            return torch.mean((forward_sino - measured_sino) ** 2).item()
        else:
            return np.mean((forward_sino - measured_sino) ** 2)


class SARTReconstructor(IterativeReconstruction):
    """SART重建器（可微分）"""

    def __init__(
        self,
        projector: ProjectionOperator,
        max_iterations: int = 50,
        relaxation: float = 1.0,
    ):
        super().__init__(projector, max_iterations)
        self.validate_compatibility(ReconstructionMethod.SART)
        self.relaxation = relaxation

    def reconstruct(self, sinogram: TensorType) -> TensorType:
        """SART重建"""
        backend = self.projector.backend

        # 先用 projector 的严格接口做维度校验与规范化
        sino_t, meta = self.projector._prepare_sinogram_input(sinogram)
        B = sino_t.shape[0]
        n_angles = self.geometry.n_angles

        if isinstance(self.geometry, ConeBeamGeometry):
            recon_shape = (B, 1, *self.geometry.volume_size)
        else:
            recon_shape = (B, 1, *self.geometry.img_size_2d)

        if backend == "torch":
            reconstruction = torch.zeros(recon_shape, device=meta["device"])
            sinogram_norm = sino_t  # torch, [B,1,A,U(,V)]
        else:
            reconstruction = np.zeros(recon_shape, dtype=np.float32)
            sinogram_norm = sino_t.detach().cpu().numpy()

        is_cone = isinstance(self.geometry, ConeBeamGeometry)

        for iteration in range(self.max_iterations):
            for angle_idx in range(n_angles):
                if is_cone:
                    sino_slice = sinogram_norm[:, :, angle_idx : angle_idx + 1, :, :]
                    forward_proj = self.projector.forward(reconstruction)
                    forward_slice = forward_proj[:, :, angle_idx : angle_idx + 1, :, :]
                else:
                    sino_slice = sinogram_norm[:, :, angle_idx : angle_idx + 1, :]
                    forward_proj = self.projector.forward(reconstruction)
                    forward_slice = forward_proj[:, :, angle_idx : angle_idx + 1, :]

                error = sino_slice - forward_slice
                correction = self.projector.backward_project(error)
                reconstruction += self.relaxation * correction / n_angles

            fidelity = self._compute_data_fidelity(reconstruction, sinogram_norm)
            self.convergence_history.append(fidelity)

            if (
                iteration > 0
                and abs(self.convergence_history[-2] - fidelity) < self.tolerance
            ):
                print(f"SART converged at iteration {iteration}")
                break

        recon_t = reconstruction if backend == "torch" else torch.from_numpy(reconstruction)
        return self.projector._restore_output(recon_t, meta)


# ==================== Main CT Simulator ====================


class CTSimulator:
    def __init__(
        self,
        geometry: CTGeometry,
        reconstruction_method: ReconstructionMethod = ReconstructionMethod.FBP,
        filter_type: FilterType = FilterType.RAMP,
        step_size: float = 0.3,  # 输入：像素/体素单位
        backend: Backend = "torch",
        device: Optional[torch.device] = None,
        grad_enabled: bool = False,
        ray_mode: Literal["step", "joseph"] = "step",
    ):
        """
        Args:
            step_size: 射线追踪步长（像素/体素单位）
                       例如 0.3 表示每步前进 0.3 个像素
        """
        self.geometry = geometry
        self.reconstruction_method = reconstruction_method
        self.backend = backend
        self.device = device or (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        self.grad_enabled = grad_enabled
        self.ray_mode = ray_mode

        # ✅ 关键修改：在这里转换为物理单位
        self.step_size_physical = self._convert_step_size_to_physical(step_size)

        TaichiFieldManager.set_cache_mode(not grad_enabled)
        self._configure_cache_strategy()
        self.projector = self._create_projector(
            self.step_size_physical
        )  # ✅ 传入物理单位
        self.reconstructor = self._create_reconstructor(filter_type)
        self.timing = {}

    def _configure_cache_strategy(self):
        """
        根据几何类型配置缓存策略

        策略说明：
        - 平行束（ParallelBeam）：启用缓存 ✅
          理由：显存占用小（~100MB），缓存收益明显

        - 扇形束（FanBeam）：启用缓存 ✅
          理由：显存占用中等（~500MB），缓存收益中等

        - 锥形束（ConeBeam）：禁用缓存 ❌
          理由：显存占用巨大（1-5GB），易发生 OOM
        """
        geometry_type = type(self.geometry).__name__

        if isinstance(self.geometry, ParallelBeamGeometry):
            use_cache = True
            reason = "小显存占用（~100MB）"
            memory_estimate = self._estimate_field_memory(self.geometry)

        elif isinstance(self.geometry, FanBeamGeometry):
            use_cache = True
            reason = "中等显存占用（~500MB）"
            memory_estimate = self._estimate_field_memory(self.geometry)

        elif isinstance(self.geometry, ConeBeamGeometry):
            use_cache = False
            reason = "大显存占用（1-5GB），避免 OOM"
            memory_estimate = self._estimate_field_memory(self.geometry)

        else:
            # 未知几何类型，保守策略
            use_cache = False
            reason = "未知几何类型，保守策略"
            memory_estimate = None

        # 应用缓存策略
        TaichiFieldManager.set_cache_mode(use_cache)

        # 打印配置信息
        print(f"\n{'=' * 70}")
        print(f"Taichi Field 缓存策略配置")
        print(f"{'=' * 70}")
        print(f"几何类型:        {geometry_type}")
        print(f"缓存状态:        {'启用' if use_cache else '禁用'}")
        print(f"原因:            {reason}")
        if memory_estimate is not None:
            print(f"预估显存占用:    {memory_estimate:.2f} GB")
        print(f"{'=' * 70}\n")

    def _estimate_field_memory(self, geometry: CTGeometry) -> float:
        """
        估算 Taichi Field 的显存占用

        Args:
            geometry: CT 几何配置（基类）

        Returns:
            显存占用（GB）
        """
        bytes_per_float32 = 4

        if isinstance(geometry, ParallelBeamGeometry):
            # projection_field: [n_angles, n_det]
            # image_field: [img_h, img_w]
            # angles_field: [n_angles]
            proj_size = geometry.n_angles * geometry.n_detectors * bytes_per_float32
            img_size = (
                geometry.img_size_2d[0] * geometry.img_size_2d[1] * bytes_per_float32
            )
            angles_size = geometry.n_angles * bytes_per_float32
            total_bytes = proj_size + img_size + angles_size

        elif isinstance(geometry, FanBeamGeometry):
            # projection_field: [n_angles, n_det]
            # image_field: [img_h, img_w]
            # angles_field: [n_angles]
            proj_size = geometry.n_angles * geometry.n_detectors * bytes_per_float32
            img_size = (
                geometry.img_size_2d[0] * geometry.img_size_2d[1] * bytes_per_float32
            )
            angles_size = geometry.n_angles * bytes_per_float32
            total_bytes = proj_size + img_size + angles_size

        elif isinstance(geometry, ConeBeamGeometry):
            # projection_field: [n_angles, nu, nv]
            # volume_field: [nx, ny, nz]
            # angles_field: [n_angles]
            proj_size = (
                geometry.n_angles
                * geometry.detector_size[0]
                * geometry.detector_size[1]
                * bytes_per_float32
            )
            vol_size = (
                geometry.volume_size[0]
                * geometry.volume_size[1]
                * geometry.volume_size[2]
                * bytes_per_float32
            )
            angles_size = geometry.n_angles * bytes_per_float32
            total_bytes = proj_size + vol_size + angles_size

        else:
            return 0.0

        return total_bytes / (1024**3)  # 转换为 GB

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
                self.geometry,
                step_size,
                self.backend,
                self.grad_enabled,
                self.device,
                self.ray_mode,  # ✅ 传递 device + 射线模式
            )
        elif isinstance(self.geometry, FanBeamGeometry):
            return FanBeamProjector(
                self.geometry,
                step_size,
                self.backend,
                self.grad_enabled,
                self.device,
                self.ray_mode,  # ✅ 传递 device + 射线模式
            )
        elif isinstance(self.geometry, ConeBeamGeometry):
            return ConeBeamProjector(
                self.geometry,
                step_size,
                self.backend,
                self.grad_enabled,
                self.device,
                self.ray_mode,  # ✅ 传递 device + 射线模式
            )
        else:
            raise ValueError(f"Unsupported geometry type: {type(self.geometry)}")

    def _create_reconstructor(self, filter_type: FilterType) -> ReconstructionAlgorithm:
        """创建重建器"""
        if self.reconstruction_method == ReconstructionMethod.FBP:
            if isinstance(self.geometry, ConeBeamGeometry):
                raise ValueError(
                    "FBP is not compatible with cone-beam geometry. Use FDK instead."
                )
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
            raise ValueError(
                f"Unknown reconstruction method: {self.reconstruction_method}"
            )

    def forward_project(self, image: TensorType) -> TensorType:
        """前向投影（可选梯度）"""
        import time

        t0 = time.time()
        sinogram = self.projector.forward(image)
        self.timing["forward_projection"] = time.time() - t0
        return sinogram

    def backward_project(self, sinogram: TensorType) -> TensorType:
        """后向投影（可选梯度）"""
        import time

        t0 = time.time()
        image = self.projector.backward_project(sinogram)
        self.timing["backward_projection"] = time.time() - t0
        return image

    def forward(self, image: TensorType) -> TensorType:
        return self.forward_project(image)

    def fbp(self, sinogram: TensorType) -> TensorType:
        return self.reconstruct(sinogram)

    def reconstruct(self, sinogram: TensorType) -> TensorType:
        """重建（可选梯度）"""
        import time

        t0 = time.time()
        reconstruction = self.reconstructor.reconstruct(sinogram)
        self.timing["reconstruction"] = time.time() - t0
        return reconstruction

    def full_pipeline(self, phantom: TensorType) -> Dict[str, TensorType]:
        """完整流程"""
        sinogram = self.forward_project(phantom)
        reconstruction = self.reconstruct(sinogram)

        return {
            "sinogram": sinogram,
            "reconstruction": reconstruction,
            "timing": self.timing,
        }

    def print_timing(self):
        """打印性能统计"""
        print("\n" + "=" * 60)
        print("Performance Timing")
        print("=" * 60)
        for key, value in self.timing.items():
            print(f"{key:.<50} {value * 1000:>8.2f} ms")
        print(
            f"{'Gradient Mode':.<50} {'Enabled' if self.grad_enabled else 'Disabled':>8}"
        )
        print("=" * 60)

    def __del__(self):
        """清理资源"""
        if not self.grad_enabled:
            TaichiFieldManager.clear_cache()


# ==================== Export ====================

__all__ = [
    "GeometryType",
    "ReconstructionMethod",
    "FilterType",
    "ParallelBeamGeometry",
    "FanBeamGeometry",
    "ConeBeamGeometry",
    "ParallelBeamProjector",
    "FanBeamProjector",
    "ConeBeamProjector",
    "FBPReconstructor",
    "FDKReconstructor",
    "SARTReconstructor",
    "CTSimulator",
    "ParallelBeamFilter",
    "TensorUtils",
    "TaichiFieldManager",
]
