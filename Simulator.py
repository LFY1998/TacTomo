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
import random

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


# ==================== Reconstruction Configurations ====================


@dataclass
class ReconstructionConfig:
    """CTSimulator 重建配置基类（多态 dataclass）。

    设计目标：
    - 通过 Config 的具体子类来区分重建方法（FBP/FDK/OS-SART 等），避免 CTSimulator 入口出现大量散乱参数；
    - 解析重建（FBP/FDK）仅暴露少量必要参数；迭代重建（OS-SART）集中管理迭代/子集等参数。
    """


@dataclass
class FBPConfig(ReconstructionConfig):
    """FBP 重建配置。

    Attributes:
        filter_type: 1D 滤波类型（Ramp/Shepp-Logan 等）。
    """

    filter_type: FilterType = FilterType.RAMP


@dataclass
class FDKConfig(ReconstructionConfig):
    """FDK 重建配置（锥束）。"""

    filter_type: FilterType = FilterType.RAMP


@dataclass
class OSSARTConfig(ReconstructionConfig):
    """标准 OS-SART（含 R/C 两个归一化）配置。

    更新形式：
        x <- x + λ * C * A^T * R * (b - A x)

    - R：行归一化（每条射线除以 A(1)）
    - C：列归一化/灵敏度图（每个像素除以 A^T(1)）

    Notes:
        - 目前仅支持 2D 平行束/扇形束（torch backend）。
        - 自适应子集大小：根据 `target_subset_size` 自动减少子集数量，避免每个子集角度过少导致效率/稳定性问题。
    """

    max_iterations: int = 75
    tolerance: float = 1e-7
    relaxation: float = 2.0

    n_subsets: int = 15
    subset_mode: Literal["interleaved", "contiguous"] = "interleaved"

    adaptive_subset_size: bool = False
    target_subset_size: int = 36

    relaxation_decay: float = 0.999
    relaxation_min: float = 0.5

    shuffle_subsets: bool = True
    shuffle_seed: Optional[int] = 1

    def __post_init__(self) -> None:
        if self.max_iterations <= 0:
            raise ValueError(f"max_iterations must be positive, got {self.max_iterations}.")
        if self.tolerance < 0.0:
            raise ValueError(f"tolerance must be non-negative, got {self.tolerance}.")
        if self.relaxation < 0.0:
            raise ValueError(f"relaxation must be non-negative, got {self.relaxation}.")
        if self.n_subsets <= 0:
            raise ValueError(f"n_subsets must be positive, got {self.n_subsets}.")
        if self.subset_mode not in ("interleaved", "contiguous"):
            raise ValueError(f"subset_mode must be 'interleaved' or 'contiguous', got {self.subset_mode!r}.")
        if self.target_subset_size <= 0:
            raise ValueError(
                f"target_subset_size must be positive, got {self.target_subset_size}."
            )
        if self.relaxation_decay <= 0.0:
            raise ValueError(
                f"relaxation_decay must be positive, got {self.relaxation_decay}."
            )
        if self.relaxation_min < 0.0:
            raise ValueError(
                f"relaxation_min must be non-negative, got {self.relaxation_min}."
            )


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
    # 与 torch-only 数据流保持一致：优先保证 CPU 可用性（vulkan 可能无法与 torch 互操作）
    ti.init(arch=ti.cpu, default_fp=ti.f32)

@ti.func
def bilinear_interpolate_linear(image: ti.template(), x: ti.f32, y: ti.f32) -> ti.f32:
    """
    标准双线性插值 (Linear Interpolation)：
    直接使用坐标小数部分作为权重，物理意义更明确，符合 Radon 变换特性。
    """
    height, width = image.shape[0], image.shape[1]

    # === 1. NaN/Inf 清洗 ===
    if not (x > -1e10 and x < 1e10): x = 0.0
    if not (y > -1e10 and y < 1e10): y = 0.0

    # === 2. 计算基础整数索引 ===
    x0_f = ti.floor(x)
    y0_f = ti.floor(y)
    x0 = int(x0_f)
    y0 = int(y0_f)

    # === 3. 计算权重 (标准线性) ===
    # fx, fy 范围在 [0, 1)
    fx = x - x0_f
    fy = y - y0_f
    
    # 【关键修改】这里不再使用 fx*fx*(3-2fx)，而是直接用线性距离
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy

    # === 4. 安全采样 (Safe Gather) ===
    val = 0.0

    if x0 >= 0 and x0 < width and y0 >= 0 and y0 < height:
        val += image[y0, x0] * w00
        
    if (x0 + 1) >= 0 and (x0 + 1) < width and y0 >= 0 and y0 < height:
        val += image[y0, x0 + 1] * w10
        
    if x0 >= 0 and x0 < width and (y0 + 1) >= 0 and (y0 + 1) < height:
        val += image[y0 + 1, x0] * w01
        
    if (x0 + 1) >= 0 and (x0 + 1) < width and (y0 + 1) >= 0 and (y0 + 1) < height:
        val += image[y0 + 1, x0 + 1] * w11

    return val


@ti.func
def bilinear_splat_linear(
    image_grad: ti.template(), x: ti.f32, y: ti.f32, val: ti.f32
) -> None:
    """
    bilinear_interpolate_linear 的伴随算子 (Splat)：
    将梯度按完全相同的线性权重散射回 image_grad。
    """
    height, width = image_grad.shape[0], image_grad.shape[1]

    # === 1. NaN/Inf 清洗 ===
    if not (x > -1e10 and x < 1e10): x = 0.0
    if not (y > -1e10 and y < 1e10): y = 0.0

    # === 2. 计算基础整数索引 ===
    x0_f = ti.floor(x)
    y0_f = ti.floor(y)
    x0 = int(x0_f)
    y0 = int(y0_f)

    # === 3. 计算权重 (标准线性) ===
    # 必须与前向完全一致，保证共轭性
    fx = x - x0_f
    fy = y - y0_f
    
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy

    # === 4. 安全散射 (Safe Scatter / Atomic Add) ===
    
    if x0 >= 0 and x0 < width and y0 >= 0 and y0 < height:
        ti.atomic_add(image_grad[y0, x0], w00 * val)
        
    if (x0 + 1) >= 0 and (x0 + 1) < width and y0 >= 0 and y0 < height:
        ti.atomic_add(image_grad[y0, x0 + 1], w10 * val)
        
    if x0 >= 0 and x0 < width and (y0 + 1) >= 0 and (y0 + 1) < height:
        ti.atomic_add(image_grad[y0 + 1, x0], w01 * val)
        
    if (x0 + 1) >= 0 and (x0 + 1) < width and (y0 + 1) >= 0 and (y0 + 1) < height:
        ti.atomic_add(image_grad[y0 + 1, x0 + 1], w11 * val)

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
    """
    Joseph 2D 线积分（主轴自适应步长 + 双线性采样）。
    """
    scaled_x = ti.abs(dir_x) / pixel_size
    scaled_y = ti.abs(dir_y) / pixel_size
    dominant = ti.max(scaled_x, scaled_y)

    raw_length = t_max - t_min
    
    # 1. 基础有效性检查
    valid = (dominant >= 1e-6) & (raw_length > 0.0)
    length = ti.select(valid, raw_length, 0.0)
    safe_dominant = ti.max(dominant, 1e-6)
    segment = 1.0 / safe_dominant
    
    # 2. 计算步数 (浮点)
    n_seg_f = length / segment

    n_seg_clamped = n_seg_f
    n_seg_clamped = ti.max(n_seg_clamped, 0.0) # 防止负数

    n_segments = int(ti.ceil(n_seg_clamped))

    sum_val = 0.0
    
    # 4. 循环
    # 即使 length=0，range(0) 也会自动跳过，安全。
    for seg in range(n_segments):
        t_start = t_min + ti.f32(seg) * segment
        
        # 二次检查，防止浮点误差导致最后一步轻微越界
        if t_start < t_max:
            t_end = ti.min(t_start + segment, t_max)
            t_mid = t_start + 0.5 * (t_end - t_start)

            x_mid = start_x + t_mid * dir_x
            y_mid = start_y + t_mid * dir_y
            x_idx = x_mid / pixel_size + center_offset
            y_idx = y_mid / pixel_size + center_offset

            # 调用那个“绝对安全”的 bilinear_interpolate
            # 权重乘以步长
            val = bilinear_interpolate_linear(image, x_idx, y_idx)
            sum_val += val * (t_end - t_start)

    return sum_val


@ti.func
def joseph_splat_2d(
    image_grad: ti.template(),
    incoming: ti.f32,
    pixel_size: ti.f32,
    center_offset: ti.f32,
    start_x: ti.f32,
    start_y: ti.f32,
    dir_x: ti.f32,
    dir_y: ti.f32,
    t_min: ti.f32,
    t_max: ti.f32,
) -> None:
    """`joseph_integrate_2d` 的伴随：将单条射线的 incoming 梯度散射回 image_grad。"""
    scaled_x = ti.abs(dir_x) / pixel_size
    scaled_y = ti.abs(dir_y) / pixel_size
    dominant = ti.max(scaled_x, scaled_y)

    raw_length = t_max - t_min
    valid = (dominant >= 1e-6) & (raw_length > 0.0)
    length = ti.select(valid, raw_length, 0.0)
    safe_dominant = ti.max(dominant, 1e-6)
    segment = 1.0 / safe_dominant

    n_seg_f = length / segment
    n_seg_clamped = n_seg_f
    n_seg_clamped = ti.max(n_seg_clamped, 0.0)
    n_segments = int(ti.ceil(n_seg_clamped))

    for seg in range(n_segments):
        t_start = t_min + ti.f32(seg) * segment
        if t_start < t_max:
            t_end = ti.min(t_start + segment, t_max)
            t_mid = t_start + 0.5 * (t_end - t_start)

            x_mid = start_x + t_mid * dir_x
            y_mid = start_y + t_mid * dir_y
            x_idx = x_mid / pixel_size + center_offset
            y_idx = y_mid / pixel_size + center_offset

            bilinear_splat_linear(
                image_grad, x_idx, y_idx, incoming * (t_end - t_start)
            )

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

    length = ti.max(t_max - t_min, 0.0)
    valid = (dominant >= 1e-6) & (length > 0.0)
    length = length * ti.cast(valid, ti.f32)
    segment = 1.0 / ti.max(dominant, 1e-6)
    n_segments = int(ti.ceil(length / segment))

    sum_val = 0.0
    for seg in range(n_segments):
        t_start = t_min + ti.f32(seg) * segment
        if t_start < t_max:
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
    """Lanczos-2 插值（优化版：移除恒为0的w0，保持边界安全）"""
    # 1. 范围限制 (保留你的写法，非常安全)
    pos_safe = ti.max(0.0, ti.min(ti.f32(n - 1.001), pos))

    idx = int(ti.floor(pos_safe))
    x = pos_safe - idx  # x range [0, 1)

    # 2. 只需要计算 idx-1, idx, idx+1, idx+2 这四个点
    # 使用 Clamp-to-Edge 策略防止越界
    i1 = ti.max(0, idx - 1)
    i2 = idx
    i3 = ti.min(n - 1, idx + 1)
    i4 = ti.min(n - 1, idx + 2)

    p1 = data[angle_idx, i1]
    p2 = data[angle_idx, i2]
    p3 = data[angle_idx, i3]
    p4 = data[angle_idx, i4]

    pi = 3.141592653589793

    # --- 计算权重 (移除 w0) ---

    # Point 1 (idx-1): dist = x + 1.0
    # range: [1.0, 2.0), always valid
    t1 = x + 1.0
    pi_t1 = pi * t1
    val1 = ti.sin(pi_t1) * ti.sin(pi_t1 * 0.5) / (pi_t1 * pi_t1 * 0.5)
    w1 = ti.select(
        t1 < 1e-6, 1.0, val1
    )  # 只有当x=-1时才触发近似，实际x>=0这里其实不需要select

    # Point 2 (idx): dist = x
    # range: [0.0, 1.0)
    pi_x = pi * x
    val2 = ti.sin(pi_x) * ti.sin(pi_x * 0.5) / (pi_x * pi_x * 0.5)
    w2 = ti.select(x < 1e-6, 1.0, val2)

    # Point 3 (idx+1): dist = x - 1.0
    # range: [-1.0, 0.0)
    t3 = x - 1.0
    pi_t3 = pi * t3
    val3 = ti.sin(pi_t3) * ti.sin(pi_t3 * 0.5) / (pi_t3 * pi_t3 * 0.5)
    w3 = ti.select(ti.abs(t3) < 1e-6, 1.0, val3)

    # Point 4 (idx+2): dist = x - 2.0
    # range: [-2.0, -1.0)
    t4 = x - 2.0
    pi_t4 = pi * t4
    val4 = ti.sin(pi_t4) * ti.sin(pi_t4 * 0.5) / (pi_t4 * pi_t4 * 0.5)
    w4 = ti.select(ti.abs(t4) < 1e-6, 1.0, val4)

    return p1 * w1 + p2 * w2 + p3 * w3 + p4 * w4


@ti.func
def lanczos2_splat_1d(
    grad: ti.template(), angle_idx: ti.i32, pos: ti.f32, n: ti.i32, val: ti.f32
) -> None:
    """`lanczos2_interpolate_1d` 的伴随：将 val 按同样权重散射回 grad[angle_idx, :]（atomic_add）。"""
    pos_safe = ti.max(0.0, ti.min(ti.f32(n - 1.001), pos))
    idx = int(ti.floor(pos_safe))
    x = pos_safe - idx  # x range [0, 1)

    i1 = ti.max(0, idx - 1)
    i2 = idx
    i3 = ti.min(n - 1, idx + 1)
    i4 = ti.min(n - 1, idx + 2)

    pi = 3.141592653589793

    t1 = x + 1.0
    pi_t1 = pi * t1
    val1 = ti.sin(pi_t1) * ti.sin(pi_t1 * 0.5) / (pi_t1 * pi_t1 * 0.5)
    w1 = ti.select(t1 < 1e-6, 1.0, val1)

    pi_x = pi * x
    val2 = ti.sin(pi_x) * ti.sin(pi_x * 0.5) / (pi_x * pi_x * 0.5)
    w2 = ti.select(x < 1e-6, 1.0, val2)

    t3 = x - 1.0
    pi_t3 = pi * t3
    val3 = ti.sin(pi_t3) * ti.sin(pi_t3 * 0.5) / (pi_t3 * pi_t3 * 0.5)
    w3 = ti.select(ti.abs(t3) < 1e-6, 1.0, val3)

    t4 = x - 2.0
    pi_t4 = pi * t4
    val4 = ti.sin(pi_t4) * ti.sin(pi_t4 * 0.5) / (pi_t4 * pi_t4 * 0.5)
    w4 = ti.select(ti.abs(t4) < 1e-6, 1.0, val4)

    ti.atomic_add(grad[angle_idx, i1], w1 * val)
    ti.atomic_add(grad[angle_idx, i2], w2 * val)
    ti.atomic_add(grad[angle_idx, i3], w3 * val)
    ti.atomic_add(grad[angle_idx, i4], w4 * val)


INF = 1e9


# ==================== Parallel/Fan Taichi Kernels (ti.types.ndarray) ====================


@ti.kernel
def parallel_forward_joseph_kernel(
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
    # ti.loop_config(block_dim=256)
    for angle_idx, det_idx in ti.ndrange(sinogram.shape[0], sinogram.shape[1]):
        img_size = image.shape[0]
        half_extent = (img_size - 1) * pixel_size * 0.5
        center = (img_size - 1) * 0.5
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

        sum_val = joseph_integrate_2d(
            image, pixel_size, center, start_x, start_y, dir_x, dir_y, t_min, t_max
        )

        sinogram[angle_idx, det_idx] = sum_val


@ti.kernel
def parallel_forward_joseph_kernel_grad(
    image_grad: ti.types.ndarray(dtype=ti.f32, ndim=2),
    sinogram_grad: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    pixel_size: ti.f32,
):
    """Parallel-beam forward (Joseph) 的梯度核：image_grad += A^T(sinogram_grad)。"""
    for angle_idx, det_idx in ti.ndrange(sinogram_grad.shape[0], sinogram_grad.shape[1]):
        incoming = sinogram_grad[angle_idx, det_idx]
        if ti.abs(incoming) > 1e-12:
            img_size = image_grad.shape[0]
            half_extent = (img_size - 1) * pixel_size * 0.5
            center = (img_size - 1) * 0.5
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

            joseph_splat_2d(
                image_grad,
                incoming,
                pixel_size,
                center,
                start_x,
                start_y,
                dir_x,
                dir_y,
                t_min,
                t_max,
            )


@ti.kernel
def parallel_ossart_subset_correction_kernel(
    image: ti.types.ndarray(dtype=ti.f32, ndim=2),
    sinogram_measured: ti.types.ndarray(dtype=ti.f32, ndim=2),
    inv_ray_weight: ti.types.ndarray(dtype=ti.f32, ndim=2),
    image_correction: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    pixel_size: ti.f32,
):
    """OS-SART 子集修正项（含行归一化 R）：

    image_correction += A^T ( R (b - A(image)) )

    其中 R_i = 1 / A(1)_i，A 为 Joseph 离散前向算子。
    """
    # ti.loop_config(block_dim=256)
    for angle_idx, det_idx in ti.ndrange(
        sinogram_measured.shape[0], sinogram_measured.shape[1]
    ):
        img_size = image.shape[0]
        half_extent = (img_size - 1) * pixel_size * 0.5
        center = (img_size - 1) * 0.5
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

        pred = joseph_integrate_2d(
            image, pixel_size, center, start_x, start_y, dir_x, dir_y, t_min, t_max
        )
        err = (sinogram_measured[angle_idx, det_idx] - pred) * inv_ray_weight[
            angle_idx, det_idx
        ]
        if ti.abs(err) > 1e-12:
            joseph_splat_2d(
                image_correction,
                err,
                pixel_size,
                center,
                start_x,
                start_y,
                dir_x,
                dir_y,
                t_min,
                t_max,
            )


@ti.kernel
def parallel_backward_pixel_driven_kernel(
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
    """Parallel-beam backprojection (pixel-driven, cubic interpolation)."""
    ti.loop_config(block_dim=256)
    for x, y in ti.ndrange(image.shape[0], image.shape[1]):
        center_offset = (image.shape[0] - 1) * 0.5
        inv_det_spacing = 1.0 / det_spacing
        pixel_x = (x - center_offset) * pixel_size
        pixel_y = (y - center_offset) * pixel_size
        sum_val = 0.0

        n_angles = cos_angles.shape[0]
        n_det = sinogram.shape[1]
        for angle_idx in range(n_angles):
            cos_a = cos_angles[angle_idx]
            sin_a = sin_angles[angle_idx]
            t = pixel_x * cos_a + pixel_y * sin_a
            det_pos = (t - det_offset) * inv_det_spacing + det_center

            # ✅ 替换为 Cubic 插值
            if 0 <= det_pos < n_det:
                sum_val += lanczos2_interpolate_1d(sinogram, angle_idx, det_pos, n_det)

        image[y, x] = sum_val * angle_increment


@ti.kernel
def parallel_backward_pixel_driven_kernel_grad(
    sinogram_grad: ti.types.ndarray(dtype=ti.f32, ndim=2),
    image_grad: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    pixel_size: ti.f32,
    angle_increment: ti.f32,
):
    """Parallel-beam backprojection (pixel-driven) 的梯度核：sinogram_grad += B^T(image_grad)。"""
    ti.loop_config(block_dim=256)
    for x, y in ti.ndrange(image_grad.shape[0], image_grad.shape[1]):
        incoming = image_grad[y, x] * angle_increment
        if ti.abs(incoming) > 1e-12:
            center_offset = (image_grad.shape[0] - 1) * 0.5
            inv_det_spacing = 1.0 / det_spacing
            pixel_x = (x - center_offset) * pixel_size
            pixel_y = (y - center_offset) * pixel_size

            n_angles = cos_angles.shape[0]
            n_det = sinogram_grad.shape[1]
            for angle_idx in range(n_angles):
                cos_a = cos_angles[angle_idx]
                sin_a = sin_angles[angle_idx]
                t = pixel_x * cos_a + pixel_y * sin_a
                det_pos = (t - det_offset) * inv_det_spacing + det_center
                if 0 <= det_pos < n_det:
                    lanczos2_splat_1d(sinogram_grad, angle_idx, det_pos, n_det, incoming)


@ti.kernel
def fanbeam_forward_joseph_kernel(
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
    # ti.loop_config(block_dim=256)
    for angle_idx, det_idx in ti.ndrange(sinogram.shape[0], sinogram.shape[1]):
        img_size = image.shape[0]
        half_extent = (img_size - 1) * pixel_size * 0.5
        center = (img_size - 1) * 0.5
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
        inv_ray_len = 1.0 / ray_len
        dir_x *= inv_ray_len
        dir_y *= inv_ray_len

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
def fanbeam_forward_joseph_kernel_grad(
    image_grad: ti.types.ndarray(dtype=ti.f32, ndim=2),
    sinogram_grad: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    pixel_size: ti.f32,
):
    """Fan-beam forward (Joseph) 的梯度核：image_grad += A^T(sinogram_grad)。"""
    for angle_idx, det_idx in ti.ndrange(sinogram_grad.shape[0], sinogram_grad.shape[1]):
        incoming = sinogram_grad[angle_idx, det_idx]
        if ti.abs(incoming) > 1e-12:
            img_size = image_grad.shape[0]
            half_extent = (img_size - 1) * pixel_size * 0.5
            center = (img_size - 1) * 0.5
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
            inv_ray_len = 1.0 / ray_len
            dir_x *= inv_ray_len
            dir_y *= inv_ray_len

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

            joseph_splat_2d(
                image_grad,
                incoming,
                pixel_size,
                center,
                source_x,
                source_y,
                dir_x,
                dir_y,
                t_min,
                t_max,
            )


@ti.kernel
def fanbeam_ossart_subset_correction_kernel(
    image: ti.types.ndarray(dtype=ti.f32, ndim=2),
    sinogram_measured: ti.types.ndarray(dtype=ti.f32, ndim=2),
    inv_ray_weight: ti.types.ndarray(dtype=ti.f32, ndim=2),
    image_correction: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cos_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_angles: ti.types.ndarray(dtype=ti.f32, ndim=1),
    det_spacing: ti.f32,
    det_center: ti.f32,
    det_offset: ti.f32,
    source_dist: ti.f32,
    detector_dist: ti.f32,
    pixel_size: ti.f32,
):
    """OS-SART 子集修正项（含行归一化 R，扇形束）：

    image_correction += A^T ( R (b - A(image)) )

    其中 R_i = 1 / A(1)_i，A 为 Joseph 离散前向算子。
    """
    # ti.loop_config(block_dim=256)
    for angle_idx, det_idx in ti.ndrange(
        sinogram_measured.shape[0], sinogram_measured.shape[1]
    ):
        img_size = image.shape[0]
        half_extent = (img_size - 1) * pixel_size * 0.5
        center = (img_size - 1) * 0.5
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
        inv_ray_len = 1.0 / ray_len
        dir_x *= inv_ray_len
        dir_y *= inv_ray_len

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

        pred = joseph_integrate_2d(
            image, pixel_size, center, source_x, source_y, dir_x, dir_y, t_min, t_max
        )
        err = (sinogram_measured[angle_idx, det_idx] - pred) * inv_ray_weight[
            angle_idx, det_idx
        ]
        if ti.abs(err) > 1e-12:
            joseph_splat_2d(
                image_correction,
                err,
                pixel_size,
                center,
                source_x,
                source_y,
                dir_x,
                dir_y,
                t_min,
                t_max,
            )


@ti.func
def cubic_weight(x: ti.f32) -> ti.math.vec4:
    """计算 Catmull-Rom 样条权重 (纯多项式，超快)"""
    x2 = x * x
    x3 = x2 * x
    # Catmull-Rom 矩阵形式展开
    w0 = -0.5 * x3 + x2 - 0.5 * x
    w1 = 1.5 * x3 - 2.5 * x2 + 1.0
    w2 = -1.5 * x3 + 2.0 * x2 + 0.5 * x
    w3 = 0.5 * x3 - 0.5 * x2
    return ti.math.vec4(w0, w1, w2, w3)


@ti.func
def cubic_interp_1d(
    data: ti.template(), angle_idx: ti.i32, pos: ti.f32, size: ti.i32
) -> ti.f32:
    """
    1D 三次插值 (用于平行束/扇形束)
    读取 pos 附近的 4 个点 (p0, p1, p2, p3)
    """
    # 限制范围，保证能取到左边一个和右边两个
    pos = ti.max(1.0, ti.min(ti.f32(size) - 2.001, pos))

    idx = int(ti.floor(pos))
    t = pos - idx

    weights = cubic_weight(t)

    # 读取相邻4个点
    p0 = data[angle_idx, idx - 1]
    p1 = data[angle_idx, idx]
    p2 = data[angle_idx, idx + 1]
    p3 = data[angle_idx, idx + 2]

    return p0 * weights[0] + p1 * weights[1] + p2 * weights[2] + p3 * weights[3]


@ti.func
def bicubic_interp_2d(
    data: ti.template(),
    angle_idx: ti.i32,
    u_pos: ti.f32,
    v_pos: ti.f32,
    nu: ti.i32,
    nv: ti.i32,
) -> ti.f32:
    """
    2D 双三次插值 (用于锥束)
    分离轴计算：先在U方向做4次1D插值，再在V方向做1次1D插值
    """
    # 边界保护
    u_pos = ti.max(1.0, ti.min(ti.f32(nu) - 2.001, u_pos))
    v_pos = ti.max(1.0, ti.min(ti.f32(nv) - 2.001, v_pos))

    u_idx = int(ti.floor(u_pos))
    v_idx = int(ti.floor(v_pos))

    tu = u_pos - u_idx
    tv = v_pos - v_idx

    wu = cubic_weight(tu)
    wv = cubic_weight(tv)

    # 优化：不显式写16次读取，而是按行插值
    # 行0 (v_idx - 1)
    r0 = (
        data[angle_idx, u_idx - 1, v_idx - 1] * wu[0]
        + data[angle_idx, u_idx, v_idx - 1] * wu[1]
        + data[angle_idx, u_idx + 1, v_idx - 1] * wu[2]
        + data[angle_idx, u_idx + 2, v_idx - 1] * wu[3]
    )

    # 行1 (v_idx)
    r1 = (
        data[angle_idx, u_idx - 1, v_idx] * wu[0]
        + data[angle_idx, u_idx, v_idx] * wu[1]
        + data[angle_idx, u_idx + 1, v_idx] * wu[2]
        + data[angle_idx, u_idx + 2, v_idx] * wu[3]
    )

    # 行2 (v_idx + 1)
    r2 = (
        data[angle_idx, u_idx - 1, v_idx + 1] * wu[0]
        + data[angle_idx, u_idx, v_idx + 1] * wu[1]
        + data[angle_idx, u_idx + 1, v_idx + 1] * wu[2]
        + data[angle_idx, u_idx + 2, v_idx + 1] * wu[3]
    )

    # 行3 (v_idx + 2)
    r3 = (
        data[angle_idx, u_idx - 1, v_idx + 2] * wu[0]
        + data[angle_idx, u_idx, v_idx + 2] * wu[1]
        + data[angle_idx, u_idx + 1, v_idx + 2] * wu[2]
        + data[angle_idx, u_idx + 2, v_idx + 2] * wu[3]
    )

    return r0 * wv[0] + r1 * wv[1] + r2 * wv[2] + r3 * wv[3]


@ti.kernel
def fanbeam_backward_pixel_driven_kernel(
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
    """Fan-beam backprojection (pixel-driven with geometric weighting)."""
    ti.loop_config(block_dim=256)
    for x, y in ti.ndrange(image.shape[0], image.shape[1]):
        center_offset = (image.shape[0] - 1) * 0.5
        SID = source_dist + detector_dist
        inv_det_spacing = 1.0 / det_spacing
        pixel_x = (x - center_offset) * pixel_size
        pixel_y = (y - center_offset) * pixel_size
        sum_val = 0.0

        n_angles = cos_angles.shape[0]
        n_det = sinogram.shape[1]
        for angle_idx in range(n_angles):
            cos_a = cos_angles[angle_idx]
            sin_a = sin_angles[angle_idx]
            Xr = pixel_x * cos_a + pixel_y * sin_a
            Yr = -pixel_x * sin_a + pixel_y * cos_a
            U = source_dist + Xr

            if U > 1e-4:
                scale = SID / U
                u_phys = Yr * scale
                det_pos = (u_phys - det_offset) * inv_det_spacing + det_center

                # ✅ 替换为 Cubic 插值
                if 0 <= det_pos < n_det:
                    # val = cubic_interp_1d(sinogram, angle_idx, det_pos, n_det)
                    val = lanczos2_interpolate_1d(sinogram, angle_idx, det_pos, n_det)
                    sum_val += val * (scale * scale)

        image[y, x] = sum_val * angle_increment


@ti.kernel
def fanbeam_backward_pixel_driven_kernel_grad(
    sinogram_grad: ti.types.ndarray(dtype=ti.f32, ndim=2),
    image_grad: ti.types.ndarray(dtype=ti.f32, ndim=2),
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
    """Fan-beam backprojection (pixel-driven) 的梯度核：sinogram_grad += B^T(image_grad)。"""
    ti.loop_config(block_dim=256)
    for x, y in ti.ndrange(image_grad.shape[0], image_grad.shape[1]):
        incoming_base = image_grad[y, x] * angle_increment
        if ti.abs(incoming_base) > 1e-12:
            center_offset = (image_grad.shape[0] - 1) * 0.5
            SID = source_dist + detector_dist
            inv_det_spacing = 1.0 / det_spacing
            pixel_x = (x - center_offset) * pixel_size
            pixel_y = (y - center_offset) * pixel_size

            n_angles = cos_angles.shape[0]
            n_det = sinogram_grad.shape[1]
            for angle_idx in range(n_angles):
                cos_a = cos_angles[angle_idx]
                sin_a = sin_angles[angle_idx]
                Xr = pixel_x * cos_a + pixel_y * sin_a
                Yr = -pixel_x * sin_a + pixel_y * cos_a
                U = source_dist + Xr
                if U > 1e-4:
                    scale = SID / U
                    u_phys = Yr * scale
                    det_pos = (u_phys - det_offset) * inv_det_spacing + det_center
                    if 0 <= det_pos < n_det:
                        incoming = incoming_base * (scale * scale)
                        lanczos2_splat_1d(sinogram_grad, angle_idx, det_pos, n_det, incoming)


# ==================== ConeBeam Taichi Kernels (ti.types.ndarray) ====================


@ti.kernel
def conebeam_forward_step_kernel(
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
    inv_voxel_size_x = 1.0 / voxel_size_x
    inv_voxel_size_y = 1.0 / voxel_size_y
    inv_voxel_size_z = 1.0 / voxel_size_z
    inv_step_size = 1.0 / step_size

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
        inv_ray_length = 1.0 / ray_length
        ray_dir_x *= inv_ray_length
        ray_dir_y *= inv_ray_length
        ray_dir_z *= inv_ray_length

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
            n_steps = int(ti.ceil((t_max - t_min) * inv_step_size))
            for step in range(n_steps):
                s = t_min + (step + 0.5) * step_size
                if s >= t_max:
                    break

                x_phys = source_x + s * ray_dir_x
                y_phys = source_y + s * ray_dir_y
                z_phys = source_z + s * ray_dir_z

                x = x_phys * inv_voxel_size_x + center_x
                y = y_phys * inv_voxel_size_y + center_y
                z = z_phys * inv_voxel_size_z + center_z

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
def conebeam_forward_joseph_kernel(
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
        inv_ray_len = 1.0 / ray_len
        dir_x *= inv_ray_len
        dir_y *= inv_ray_len
        dir_z *= inv_ray_len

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


@ti.kernel
def conebeam_backward_kernel(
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
    inv_det_spacing_u = 1.0 / det_spacing_u
    inv_det_spacing_v = 1.0 / det_spacing_v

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

                u_pos = (u_phys - det_offset_u) * inv_det_spacing_u + det_center_u
                v_pos = (v_phys - det_offset_v) * inv_det_spacing_v + det_center_v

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


@ti.kernel
def conebeam_backward_set_kernel(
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
    """Cone-beam backprojection (set): volume = sum(...)."""
    n_angles = cos_angles.shape[0]
    nu, nv = projection.shape[1], projection.shape[2]
    nx, ny, nz = volume.shape[0], volume.shape[1], volume.shape[2]
    center_x = (nx - 1) * 0.5
    center_y = (ny - 1) * 0.5
    center_z = (nz - 1) * 0.5

    SID = source_dist + detector_dist
    inv_det_spacing_u = 1.0 / det_spacing_u
    inv_det_spacing_v = 1.0 / det_spacing_v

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

                u_pos = (u_phys - det_offset_u) * inv_det_spacing_u + det_center_u
                v_pos = (v_phys - det_offset_v) * inv_det_spacing_v + det_center_v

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

        volume[x, y, z] = sum_val * normalization_factor


@ti.kernel
def conebeam_backward_zslab_kernel(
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
    z_offset: ti.i32,
    nz_total: ti.i32,
):
    """Cone-beam backprojection (add) on a Z-slab with global z indexing."""
    n_angles = cos_angles.shape[0]
    nu, nv = projection.shape[1], projection.shape[2]
    nx, ny, nz = volume.shape[0], volume.shape[1], volume.shape[2]
    center_x = (nx - 1) * 0.5
    center_y = (ny - 1) * 0.5
    center_z = (nz_total - 1) * 0.5

    SID = source_dist + detector_dist
    inv_det_spacing_u = 1.0 / det_spacing_u
    inv_det_spacing_v = 1.0 / det_spacing_v

    ti.loop_config(block_dim=256)
    for x, y, z in ti.ndrange(nx, ny, nz):
        voxel_x = (x - center_x) * voxel_size_x
        voxel_y = (y - center_y) * voxel_size_y
        z_global = ti.cast(z_offset, ti.f32) + ti.cast(z, ti.f32)
        voxel_z = (z_global - center_z) * voxel_size_z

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

                u_pos = (u_phys - det_offset_u) * inv_det_spacing_u + det_center_u
                v_pos = (v_phys - det_offset_v) * inv_det_spacing_v + det_center_v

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

        volume[x, y, z] += sum_val * normalization_factor


@ti.kernel
def conebeam_backward_set_zslab_kernel(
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
    z_offset: ti.i32,
    nz_total: ti.i32,
):
    """Cone-beam backprojection (set) on a Z-slab with global z indexing."""
    n_angles = cos_angles.shape[0]
    nu, nv = projection.shape[1], projection.shape[2]
    nx, ny, nz = volume.shape[0], volume.shape[1], volume.shape[2]
    center_x = (nx - 1) * 0.5
    center_y = (ny - 1) * 0.5
    center_z = (nz_total - 1) * 0.5

    SID = source_dist + detector_dist
    inv_det_spacing_u = 1.0 / det_spacing_u
    inv_det_spacing_v = 1.0 / det_spacing_v

    ti.loop_config(block_dim=256)
    for x, y, z in ti.ndrange(nx, ny, nz):
        voxel_x = (x - center_x) * voxel_size_x
        voxel_y = (y - center_y) * voxel_size_y
        z_global = ti.cast(z_offset, ti.f32) + ti.cast(z, ti.f32)
        voxel_z = (z_global - center_z) * voxel_size_z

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

                u_pos = (u_phys - det_offset_u) * inv_det_spacing_u + det_center_u
                v_pos = (v_phys - det_offset_v) * inv_det_spacing_v + det_center_v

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

        volume[x, y, z] = sum_val * normalization_factor


# ==================== Legacy Taichi Field Manager (Deprecated) ====================

class TaichiFieldManager:
    """
    Legacy: Taichi Field 管理器（Taichi 1.7+ 兼容版）。

    说明：
        当前主路径已迁移到 torch.Tensor <-> ti.ndarray 直连（不再依赖 ti.field/FieldsBuilder），
        因此本类仅保留用于历史脚本兼容（例如手动清理缓存）。
    """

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
    """
    Taichi kernel 执行器（梯度模式推荐使用）。

    说明：
        PyTorch autograd 可能在多线程中执行 backward。Taichi 的运行时/编译过程对并发并不总是安全，
        因此这里使用全局锁对 kernel 调用进行串行化，避免潜在的竞态与崩溃。
    """

    _main_thread_id = threading.current_thread().ident
    _lock = threading.Lock()
    _warned_non_main_thread = False

    @staticmethod
    def is_main_thread():
        return (
            threading.current_thread().ident == TaichiMainThreadExecutor._main_thread_id
        )

    @staticmethod
    def execute(func, *args, **kwargs):
        """执行 Taichi kernel，并在多线程场景下串行化。"""
        if not TaichiMainThreadExecutor.is_main_thread():
            if not TaichiMainThreadExecutor._warned_non_main_thread:
                warnings.warn(
                    "Taichi kernel 在非主线程中被调用；已使用全局锁串行化以确保安全，但可能降低梯度性能。",
                    RuntimeWarning,
                )
                TaichiMainThreadExecutor._warned_non_main_thread = True

        with TaichiMainThreadExecutor._lock:
            result = func(*args, **kwargs)
            ti.sync()
        return result


# ==================== PyTorch Autograd Functions (Gradient Mode) ====================


class ParallelForwardFunction(Function):
    """Parallel-beam forward projection (Joseph ray tracing, 手写梯度核)."""

    @staticmethod
    def forward(ctx, image, angles, geometry):
        """Compute sinogram = A(image)"""
        ctx.geometry = geometry
        ctx.original_shape = tuple(image.shape)

        # === 1. 数据预处理 ===
        img_t = image.detach()
        if img_t.ndim == 2:
            img_t = img_t.unsqueeze(0).unsqueeze(0)
        elif img_t.ndim == 3:
            img_t = img_t.unsqueeze(1)
        elif img_t.ndim != 4:
            raise ValueError(
                f"ParallelForwardFunction expects 2D/3D/4D input, got shape {tuple(img_t.shape)}"
            )

        if img_t.dtype != torch.float32:
            img_t = img_t.float()
        if not img_t.is_contiguous():
            img_t = img_t.contiguous()

        angles_t = angles.detach()
        if angles_t.device != img_t.device:
            angles_t = angles_t.to(img_t.device)
        cos_angles = torch.cos(angles_t).float().contiguous()
        sin_angles = torch.sin(angles_t).float().contiguous()

        B = int(img_t.shape[0])
        n_angles = int(cos_angles.shape[0])
        n_det = int(geometry.n_detectors)

        sino_list: List[torch.Tensor] = []
        for b in range(B):
            sino_au = torch.empty(
                (n_angles, n_det), device=img_t.device, dtype=torch.float32
            )
            # [Safe Fix] Forward 阶段强制 contiguous
            curr_img = img_t[b, 0].contiguous()

            TaichiMainThreadExecutor.execute(
                parallel_forward_joseph_kernel,
                curr_img,
                sino_au,
                cos_angles,
                sin_angles,
                float(geometry.detector_spacing),
                float(geometry.detector_center),
                float(geometry.detector_offset),
                float(geometry.pixel_size),
            )
            sino_list.append(sino_au)

        sino_bau = torch.stack(sino_list, dim=0)  # [B, A, U]
        ctx.save_for_backward(img_t, cos_angles, sin_angles)

        if len(ctx.original_shape) == 2:
            return sino_bau[0]
        if len(ctx.original_shape) == 3:
            return sino_bau
        return sino_bau.unsqueeze(1)

    @staticmethod
    def backward(ctx, grad_output):
        image_t, cos_angles, sin_angles = ctx.saved_tensors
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

        if grad_t.dtype != torch.float32:
            grad_t = grad_t.float()
        if not grad_t.is_contiguous():
            grad_t = grad_t.contiguous()

        grad_img = torch.zeros_like(image_t)  # 最终返回的大梯度

        B = int(grad_t.shape[0])
        for b in range(B):
            TaichiMainThreadExecutor.execute(
                parallel_forward_joseph_kernel_grad,
                grad_img[b, 0],
                grad_t[b, 0],
                cos_angles,
                sin_angles,
                float(geometry.detector_spacing),
                float(geometry.detector_center),
                float(geometry.detector_offset),
                float(geometry.pixel_size),
            )

        if len(ctx.original_shape) == 2:
            grad_image_t = grad_img[0, 0]
        elif len(ctx.original_shape) == 3:
            grad_image_t = grad_img[:, 0]
        elif len(ctx.original_shape) == 4:
            grad_image_t = grad_img
        else:
            raise ValueError(f"Unexpected original shape: {ctx.original_shape}")

        return grad_image_t, None, None


class ParallelBackwardFunction(Function):
    """Parallel-beam backprojection (pixel-driven, 手写梯度核)."""

    @staticmethod
    def forward(ctx, sinogram, angles, geometry):
        """Compute image = B(sinogram)"""
        ctx.geometry = geometry
        ctx.original_shape = tuple(sinogram.shape)

        # === 1. 数据预处理 ===
        sino_t = sinogram.detach()
        if sino_t.ndim == 2:
            sino_t = sino_t.unsqueeze(0).unsqueeze(0)
        elif sino_t.ndim == 3:
            sino_t = sino_t.unsqueeze(1)
        elif sino_t.ndim != 4:
            raise ValueError(
                f"ParallelBackwardFunction expects 2D/3D/4D sinogram, got shape {tuple(sino_t.shape)}"
            )

        if sino_t.dtype != torch.float32:
            sino_t = sino_t.float()
        if not sino_t.is_contiguous():
            sino_t = sino_t.contiguous()

        angles_t = angles.detach()
        if angles_t.device != sino_t.device:
            angles_t = angles_t.to(sino_t.device)
        cos_angles = torch.cos(angles_t).float().contiguous()
        sin_angles = torch.sin(angles_t).float().contiguous()

        angles_np = geometry.angles
        if len(angles_np) >= 2:
            ctx.angle_increment = float(
                abs(angles_np[-1] - angles_np[0]) / (len(angles_np) - 1)
            )
        else:
            ctx.angle_increment = 0.0

        B = int(sino_t.shape[0])
        img_size = int(geometry.img_size_2d[0])
        angle_increment = float(getattr(ctx, "angle_increment", 0.0))

        img_list: List[torch.Tensor] = []
        for b in range(B):
            img_yx = torch.empty(
                (img_size, img_size), device=sino_t.device, dtype=torch.float32
            )
            # [Safe Fix] Forward 强制 contiguous
            curr_sino = sino_t[b, 0].contiguous()

            TaichiMainThreadExecutor.execute(
                parallel_backward_pixel_driven_kernel,
                curr_sino,
                img_yx,
                cos_angles,
                sin_angles,
                float(geometry.detector_spacing),
                float(geometry.detector_center),
                float(geometry.detector_offset),
                float(geometry.pixel_size),
                float(angle_increment),
            )
            img_list.append(img_yx)

        img_bhw = torch.stack(img_list, dim=0)  # [B, H, W]
        ctx.save_for_backward(sino_t, cos_angles, sin_angles)

        if len(ctx.original_shape) == 2:
            return img_bhw[0]
        if len(ctx.original_shape) == 3:
            return img_bhw
        return img_bhw.unsqueeze(1)

    @staticmethod
    def backward(ctx, grad_output):
        sino_t, cos_angles, sin_angles = ctx.saved_tensors
        geometry = ctx.geometry
        angle_increment = float(getattr(ctx, "angle_increment", 0.0))

        grad_t = grad_output.detach()
        if grad_t.ndim == 2:
            grad_t = grad_t.unsqueeze(0).unsqueeze(0)
        elif grad_t.ndim == 3:
            grad_t = grad_t.unsqueeze(1)
        elif grad_t.ndim != 4:
            raise ValueError(
                f"ParallelBackwardFunction backward expects 2D/3D/4D image, got shape {tuple(grad_t.shape)}"
            )

        if grad_t.dtype != torch.float32:
            grad_t = grad_t.float()
        if not grad_t.is_contiguous():
            grad_t = grad_t.contiguous()

        grad_sino = torch.zeros_like(sino_t)  # 最终梯度

        B = int(grad_t.shape[0])
        for b in range(B):
            TaichiMainThreadExecutor.execute(
                parallel_backward_pixel_driven_kernel_grad,
                grad_sino[b, 0],
                grad_t[b, 0],
                cos_angles,
                sin_angles,
                float(geometry.detector_spacing),
                float(geometry.detector_center),
                float(geometry.detector_offset),
                float(geometry.pixel_size),
                float(angle_increment),
            )

        if len(ctx.original_shape) == 2:
            grad_sino_t = grad_sino[0, 0]
        elif len(ctx.original_shape) == 3:
            grad_sino_t = grad_sino[:, 0]
        else:
            grad_sino_t = grad_sino

        return grad_sino_t, None, None


class FanBeamForwardFunction(Function):
    """Fan-beam forward projection (Joseph ray tracing, 手写梯度核)."""

    @staticmethod
    def forward(ctx, image, angles, geometry):
        """Compute sinogram = A(image)"""
        ctx.geometry = geometry
        ctx.original_shape = tuple(image.shape)

        # === 1. 数据预处理 (保持你的逻辑) ===
        img_t = image.detach()
        if img_t.ndim == 2:
            img_t = img_t.unsqueeze(0).unsqueeze(0)
        elif img_t.ndim == 3:
            img_t = img_t.unsqueeze(1)

        if img_t.dtype != torch.float32:
            img_t = img_t.float()
        if not img_t.is_contiguous():
            img_t = img_t.contiguous()

        angles_t = angles.detach()
        if angles_t.device != img_t.device:
            angles_t = angles_t.to(img_t.device)
        cos_angles = torch.cos(angles_t).float().contiguous()
        sin_angles = torch.sin(angles_t).float().contiguous()

        # === 2. 几何参数计算 ===
        angles_np = geometry.angles
        if len(angles_np) >= 2:
            delta_theta = float(
                abs(angles_np[-1] - angles_np[0]) / (len(angles_np) - 1)
            )
        else:
            delta_theta = 0.0
        SID = float(geometry.source_distance + geometry.detector_distance)
        magnification = SID / float(geometry.source_distance)
        ctx.angle_increment = delta_theta / magnification

        B = int(img_t.shape[0])
        n_angles = int(cos_angles.shape[0])
        n_det = int(geometry.n_detectors)

        # === 3. 执行前向投影 ===
        sino_list: List[torch.Tensor] = []
        for b in range(B):
            sino_au = torch.empty(
                (n_angles, n_det), device=img_t.device, dtype=torch.float32
            )

            # [安全修正]: Forward 也可以加上 contiguous 保护，虽然主要崩溃在 backward
            curr_img = img_t[b, 0].contiguous()

            TaichiMainThreadExecutor.execute(
                fanbeam_forward_joseph_kernel,
                curr_img,
                sino_au,
                cos_angles,
                sin_angles,
                float(geometry.detector_spacing),
                float(geometry.detector_center),
                float(geometry.detector_offset),
                float(geometry.source_distance),
                float(geometry.detector_distance),
                float(geometry.pixel_size),
            )
            sino_list.append(sino_au)

        sino_bau = torch.stack(sino_list, dim=0)
        ctx.save_for_backward(img_t, cos_angles, sin_angles)

        # 恢复形状返回
        if len(ctx.original_shape) == 2:
            return sino_bau[0]
        if len(ctx.original_shape) == 3:
            return sino_bau
        return sino_bau.unsqueeze(1)

    @staticmethod
    def backward(ctx, grad_output):
        image_t, cos_angles, sin_angles = ctx.saved_tensors
        geometry = ctx.geometry

        # === 1. 梯度预处理 ===
        grad_t = grad_output.detach()
        # 处理维度
        if grad_t.ndim == 2:
            grad_t = grad_t.unsqueeze(0).unsqueeze(0)
        elif grad_t.ndim == 3:
            grad_t = grad_t.unsqueeze(1)

        if grad_t.dtype != torch.float32:
            grad_t = grad_t.float()
        if not grad_t.is_contiguous():
            grad_t = grad_t.contiguous()

        grad_img = torch.zeros_like(image_t)  # 最终要返回的大梯度

        B = int(grad_t.shape[0])
        for b in range(B):
            TaichiMainThreadExecutor.execute(
                fanbeam_forward_joseph_kernel_grad,
                grad_img[b, 0],
                grad_t[b, 0],
                cos_angles,
                sin_angles,
                float(geometry.detector_spacing),
                float(geometry.detector_center),
                float(geometry.detector_offset),
                float(geometry.source_distance),
                float(geometry.detector_distance),
                float(geometry.pixel_size),
            )

        # === 返回结果 ===
        if len(ctx.original_shape) == 2:
            return grad_img[0, 0], None, None
        elif len(ctx.original_shape) == 3:
            return grad_img[:, 0], None, None
        else:
            return grad_img, None, None


class FanBeamBackwardFunction(Function):
    """Fan-beam backprojection (pixel-driven, 手写梯度核)."""

    @staticmethod
    def forward(ctx, sinogram, angles, geometry):
        """Compute image = B(sinogram) for fan-beam geometry."""
        ctx.geometry = geometry
        ctx.original_shape = tuple(sinogram.shape)

        # === 1. 数据预处理 ===
        sino_t = sinogram.detach()
        if sino_t.ndim == 2:
            sino_t = sino_t.unsqueeze(0).unsqueeze(0)
        elif sino_t.ndim == 3:
            sino_t = sino_t.unsqueeze(1)
        elif sino_t.ndim != 4:
            raise ValueError(
                f"FanBeamBackwardFunction expects 2D/3D/4D sinogram, got shape {tuple(sino_t.shape)}"
            )
        if sino_t.dtype != torch.float32:
            sino_t = sino_t.float()
        if not sino_t.is_contiguous():
            sino_t = sino_t.contiguous()

        angles_t = angles.detach()
        if angles_t.device != sino_t.device:
            angles_t = angles_t.to(sino_t.device)
        cos_angles = torch.cos(angles_t).float().contiguous()
        sin_angles = torch.sin(angles_t).float().contiguous()

        angles_np = geometry.angles
        if len(angles_np) >= 2:
            delta_theta = float(
                abs(angles_np[-1] - angles_np[0]) / (len(angles_np) - 1)
            )
        else:
            delta_theta = 0.0
        SID = float(geometry.source_distance + geometry.detector_distance)
        magnification = SID / float(geometry.source_distance)
        ctx.angle_increment = delta_theta / magnification

        B = int(sino_t.shape[0])
        img_size = int(geometry.img_size_2d[0])
        angle_increment = float(getattr(ctx, "angle_increment", 0.0))

        # === 2. 执行反投影 (Forward) ===
        img_list: List[torch.Tensor] = []
        for b in range(B):
            img_yx = torch.empty(
                (img_size, img_size), device=sino_t.device, dtype=torch.float32
            )
            # [Safe Fix] Forward 阶段也加上 contiguous 保护，防止切片导致潜在的 kernel 访问越界
            curr_sino = sino_t[b, 0].contiguous()

            TaichiMainThreadExecutor.execute(
                fanbeam_backward_pixel_driven_kernel,
                curr_sino,
                img_yx,
                cos_angles,
                sin_angles,
                float(geometry.detector_spacing),
                float(geometry.detector_center),
                float(geometry.detector_offset),
                float(geometry.source_distance),
                float(geometry.detector_distance),
                float(geometry.pixel_size),
                float(angle_increment),
            )
            img_list.append(img_yx)

        img_bhw = torch.stack(img_list, dim=0)  # [B, H, W]
        ctx.save_for_backward(sino_t, cos_angles, sin_angles)

        if len(ctx.original_shape) == 2:
            return img_bhw[0]
        if len(ctx.original_shape) == 3:
            return img_bhw
        return img_bhw.unsqueeze(1)

    @staticmethod
    def backward(ctx, grad_output):
        sino_t, cos_angles, sin_angles = ctx.saved_tensors
        geometry = ctx.geometry
        angle_increment = float(getattr(ctx, "angle_increment", 0.0))

        # === 1. 梯度预处理 ===
        grad_t = grad_output.detach()
        if grad_t.ndim == 2:
            grad_t = grad_t.unsqueeze(0).unsqueeze(0)
        elif grad_t.ndim == 3:
            grad_t = grad_t.unsqueeze(1)
        elif grad_t.ndim != 4:
            raise ValueError(
                f"FanBeamBackwardFunction backward expects 2D/3D/4D image, got shape {tuple(grad_t.shape)}"
            )
        if grad_t.dtype != torch.float32:
            grad_t = grad_t.float()
        if not grad_t.is_contiguous():
            grad_t = grad_t.contiguous()

        grad_sino = torch.zeros_like(sino_t)  # 最终要返回给 PyTorch 的梯度

        B = int(grad_t.shape[0])
        for b in range(B):
            TaichiMainThreadExecutor.execute(
                fanbeam_backward_pixel_driven_kernel_grad,
                grad_sino[b, 0],
                grad_t[b, 0],
                cos_angles,
                sin_angles,
                float(geometry.detector_spacing),
                float(geometry.detector_center),
                float(geometry.detector_offset),
                float(geometry.source_distance),
                float(geometry.detector_distance),
                float(geometry.pixel_size),
                float(angle_increment),
            )

        # === 返回结果 ===
        if len(ctx.original_shape) == 2:
            grad_sino_t = grad_sino[0, 0]
        elif len(ctx.original_shape) == 3:
            grad_sino_t = grad_sino[:, 0]
        else:
            grad_sino_t = grad_sino

        return grad_sino_t, None, None


class ConeBeamForwardFunction(Function):
    """锥束前向投影（可微分，torch+Taichi ndarray 直连）。"""

    @staticmethod
    def forward(ctx, volume, angles, geometry, step_size):
        ctx.geometry = geometry
        ctx.step_size = float(step_size)
        ctx.original_shape = tuple(volume.shape)

        # 规范化到 [B,1,nx,ny,nz]
        vol_t = volume.detach()
        if vol_t.ndim == 3:
            vol_t = vol_t.unsqueeze(0).unsqueeze(0)
        elif vol_t.ndim == 4:
            vol_t = vol_t.unsqueeze(1)
        elif vol_t.ndim != 5:
            raise ValueError(
                f"ConeBeamForwardFunction expects 3D/4D/5D volume, got shape {tuple(vol_t.shape)}"
            )

        if vol_t.dtype != torch.float32:
            vol_t = vol_t.float()
        if not vol_t.is_contiguous():
            vol_t = vol_t.contiguous()

        angles_t = angles.detach()
        if angles_t.device != vol_t.device:
            angles_t = angles_t.to(vol_t.device)
        cos_angles = torch.cos(angles_t).float().contiguous()
        sin_angles = torch.sin(angles_t).float().contiguous()
        ctx.save_for_backward(cos_angles, sin_angles)

        # 预计算 divergent Δθ（与 conebeam_backward_add_kernel 一致）
        angles_np = geometry.angles
        if len(angles_np) >= 2:
            delta_theta = float(abs(angles_np[-1] - angles_np[0]) / (len(angles_np) - 1))
        else:
            delta_theta = 0.0
        SID = float(geometry.source_distance + geometry.detector_distance)
        magnification = SID / float(geometry.source_distance)
        ctx.norm_factor = delta_theta / magnification

        B = int(vol_t.shape[0])
        n_angles = int(cos_angles.shape[0])
        nu, nv = geometry.detector_size
        nu, nv = int(nu), int(nv)

        proj_list: List[torch.Tensor] = []
        for b in range(B):
            proj_auv = torch.empty(
                (n_angles, nu, nv), device=vol_t.device, dtype=torch.float32
            )
            TaichiMainThreadExecutor.execute(
                conebeam_forward_step_kernel,
                vol_t[b, 0],
                proj_auv,
                cos_angles,
                sin_angles,
                float(geometry.detector_spacing[0]),
                float(geometry.detector_spacing[1]),
                float(geometry.detector_center[0]),
                float(geometry.detector_center[1]),
                float(geometry.detector_offset[0]),
                float(geometry.detector_offset[1]),
                float(geometry.source_distance),
                float(geometry.detector_distance),
                float(ctx.step_size),
                float(geometry.voxel_size[0]),
                float(geometry.voxel_size[1]),
                float(geometry.voxel_size[2]),
            )
            proj_list.append(proj_auv)

        proj_bauv = torch.stack(proj_list, dim=0)  # [B,A,U,V]
        if len(ctx.original_shape) == 3:
            return proj_bauv[0]
        if len(ctx.original_shape) == 4:
            return proj_bauv
        return proj_bauv.unsqueeze(1)

    @staticmethod
    def backward(ctx, grad_output):
        cos_angles, sin_angles = ctx.saved_tensors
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

        if grad_t.dtype != torch.float32:
            grad_t = grad_t.float()
        if not grad_t.is_contiguous():
            grad_t = grad_t.contiguous()

        B = int(grad_t.shape[0])
        nx, ny, nz = geometry.volume_size
        nx, ny, nz = int(nx), int(ny), int(nz)
        norm = float(getattr(ctx, "norm_factor", 0.0))

        grad_vol_list: List[torch.Tensor] = []
        for b in range(B):
            vol_xyz = torch.empty((nx, ny, nz), device=grad_t.device, dtype=torch.float32)
            TaichiMainThreadExecutor.execute(
                conebeam_backward_set_kernel,
                grad_t[b, 0],
                vol_xyz,
                cos_angles,
                sin_angles,
                float(geometry.detector_spacing[0]),
                float(geometry.detector_spacing[1]),
                float(geometry.detector_center[0]),
                float(geometry.detector_center[1]),
                float(geometry.detector_offset[0]),
                float(geometry.detector_offset[1]),
                float(geometry.source_distance),
                float(geometry.detector_distance),
                float(geometry.voxel_size[0]),
                float(geometry.voxel_size[1]),
                float(geometry.voxel_size[2]),
                float(norm),
            )
            grad_vol_list.append(vol_xyz)

        grad_bxyz = torch.stack(grad_vol_list, dim=0)  # [B,nx,ny,nz]
        grad_bxyz = grad_bxyz * float(ctx.step_size)

        if len(ctx.original_shape) == 3:
            grad_volume_t = grad_bxyz[0]
        elif len(ctx.original_shape) == 4:
            grad_volume_t = grad_bxyz
        elif len(ctx.original_shape) == 5:
            grad_volume_t = grad_bxyz.unsqueeze(1)
        else:
            raise ValueError(f"Unexpected original shape: {ctx.original_shape}")

        return grad_volume_t, None, None, None


class ConeBeamBackwardFunction(Function):
    """锥束后向投影（可微分，torch+Taichi ndarray 直连）。"""

    @staticmethod
    def forward(ctx, projection, angles, geometry, step_size):
        ctx.geometry = geometry
        ctx.step_size = float(step_size)
        ctx.original_shape = tuple(projection.shape)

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

        if proj_t.dtype != torch.float32:
            proj_t = proj_t.float()
        if not proj_t.is_contiguous():
            proj_t = proj_t.contiguous()

        angles_t = angles.detach()
        if angles_t.device != proj_t.device:
            angles_t = angles_t.to(proj_t.device)
        cos_angles = torch.cos(angles_t).float().contiguous()
        sin_angles = torch.sin(angles_t).float().contiguous()
        ctx.save_for_backward(cos_angles, sin_angles)

        # 归一化系数（与 conebeam_backward_add_kernel 一致）
        angles_np = geometry.angles
        if len(angles_np) >= 2:
            delta_theta = float(abs(angles_np[-1] - angles_np[0]) / (len(angles_np) - 1))
        else:
            delta_theta = 0.0
        SID = float(geometry.source_distance + geometry.detector_distance)
        magnification = SID / float(geometry.source_distance)
        ctx.norm_factor = delta_theta / magnification

        B = int(proj_t.shape[0])
        nx, ny, nz = geometry.volume_size
        nx, ny, nz = int(nx), int(ny), int(nz)
        norm = float(getattr(ctx, "norm_factor", 0.0))

        vol_list: List[torch.Tensor] = []
        for b in range(B):
            vol_xyz = torch.empty((nx, ny, nz), device=proj_t.device, dtype=torch.float32)
            TaichiMainThreadExecutor.execute(
                conebeam_backward_set_kernel,
                proj_t[b, 0],
                vol_xyz,
                cos_angles,
                sin_angles,
                float(geometry.detector_spacing[0]),
                float(geometry.detector_spacing[1]),
                float(geometry.detector_center[0]),
                float(geometry.detector_center[1]),
                float(geometry.detector_offset[0]),
                float(geometry.detector_offset[1]),
                float(geometry.source_distance),
                float(geometry.detector_distance),
                float(geometry.voxel_size[0]),
                float(geometry.voxel_size[1]),
                float(geometry.voxel_size[2]),
                float(norm),
            )
            vol_list.append(vol_xyz)

        vol_bxyz = torch.stack(vol_list, dim=0)  # [B,nx,ny,nz]
        if len(ctx.original_shape) == 3:
            return vol_bxyz[0]
        if len(ctx.original_shape) == 4:
            return vol_bxyz
        return vol_bxyz.unsqueeze(1)

    @staticmethod
    def backward(ctx, grad_output):
        cos_angles, sin_angles = ctx.saved_tensors
        geometry = ctx.geometry
        step_size = float(ctx.step_size)

        grad_t = grad_output.detach()
        if grad_t.ndim == 3:
            grad_t = grad_t.unsqueeze(0).unsqueeze(0)
        elif grad_t.ndim == 4:
            grad_t = grad_t.unsqueeze(1)
        elif grad_t.ndim != 5:
            raise ValueError(
                f"ConeBeamBackwardFunction backward expects 3D/4D/5D volume grad, got shape {tuple(grad_t.shape)}"
            )

        if grad_t.dtype != torch.float32:
            grad_t = grad_t.float()
        if not grad_t.is_contiguous():
            grad_t = grad_t.contiguous()

        B = int(grad_t.shape[0])
        n_angles = int(cos_angles.shape[0])
        nu, nv = geometry.detector_size
        nu, nv = int(nu), int(nv)

        grad_proj_list: List[torch.Tensor] = []
        for b in range(B):
            grad_proj_auv = torch.empty(
                (n_angles, nu, nv), device=grad_t.device, dtype=torch.float32
            )
            TaichiMainThreadExecutor.execute(
                conebeam_forward_step_kernel,
                grad_t[b, 0],
                grad_proj_auv,
                cos_angles,
                sin_angles,
                float(geometry.detector_spacing[0]),
                float(geometry.detector_spacing[1]),
                float(geometry.detector_center[0]),
                float(geometry.detector_center[1]),
                float(geometry.detector_offset[0]),
                float(geometry.detector_offset[1]),
                float(geometry.source_distance),
                float(geometry.detector_distance),
                float(step_size),
                float(geometry.voxel_size[0]),
                float(geometry.voxel_size[1]),
                float(geometry.voxel_size[2]),
            )
            grad_proj_list.append(grad_proj_auv)

        grad_bauv = torch.stack(grad_proj_list, dim=0)  # [B,A,U,V]
        if len(ctx.original_shape) == 3:
            return grad_bauv[0], None, None, None
        if len(ctx.original_shape) == 4:
            return grad_bauv, None, None, None
        return grad_bauv.unsqueeze(1), None, None, None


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
        inplace: bool = True,
    ):  # ✅ 新增参数
        super().__init__()
        self.geometry = geometry
        self.step_size = step_size
        self.backend = backend
        self.grad_enabled = grad_enabled
        self.ray_mode = ray_mode
        self.inplace = inplace

        # ✅ 设置 device（优先使用传入的，否则使用 CUDA/CPU）
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        # angles：torch backend 下放到 self.device（便于 Taichi ndarray 直连 / 避免频繁 H2D）
        angles_np = geometry.angles
        angles_t = torch.from_numpy(angles_np).float()
        angles_t = angles_t.to(self.device)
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

        if isinstance(geometry, (ParallelBeamGeometry, FanBeamGeometry)):
            if grad_enabled and self.ray_mode != "joseph":
                warnings.warn(
                    "Gradient mode for parallel/fan beam uses Joseph tracing; falling back to ray_mode='joseph'.",
                    UserWarning,
                )
                self.ray_mode = "joseph"
            elif self.ray_mode != "joseph":
                warnings.warn(
                    "ray_mode for parallel/fan beam supports joseph only; falling back to ray_mode='joseph'.",
                    UserWarning,
                )
                self.ray_mode = "joseph"
        elif isinstance(geometry, ConeBeamGeometry):
            if grad_enabled and self.ray_mode != "step":
                raise ValueError("Cone-beam gradient mode currently only supports ray_mode='step'.")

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
            return data if self.inplace else data.clone()
        if isinstance(data, np.ndarray):
            return torch.from_numpy(data if self.inplace else data.copy())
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

        # 内部统一用 torch 张量计算（numpy backend 仅影响 I/O 类型）
        # - torch 输入：仍记录原始 device，用于输出恢复；内部计算使用 self.device
        # - numpy 输入：转 torch 并放到 self.device
        if t.device != self.device:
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

        # 内部统一用 torch 张量计算（numpy backend 仅影响 I/O 类型）
        if t.device != self.device:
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
        target_device = meta.get("force_output_device", meta["device"])
        return out.to(target_device)

    def _forward_no_grad(self, image: torch.Tensor) -> torch.Tensor:
        """无梯度前向投影（torch-only 内核）"""
        raise NotImplementedError

    def _backward_no_grad(self, sino: torch.Tensor) -> torch.Tensor:
        """无梯度后向投影（torch-only 内核）"""
        raise NotImplementedError


class ParallelBeamProjector(ProjectionOperator):
    '''Parallel-beam projector (Joseph ray tracing only).'''

    def __init__(
        self,
        geometry: CTGeometry,
        backend: Backend = 'torch',
        grad_enabled: bool = False,
        device: Optional[torch.device] = None,
        ray_mode: Literal['step', 'joseph'] = 'joseph',
        inplace: bool = True,
        **kwargs,
    ):
        if 'step_size' in kwargs:
            warnings.warn(
                'step_size is ignored for parallel-beam Joseph projector.',
                UserWarning,
            )
            kwargs.pop('step_size')
        if kwargs:
            raise TypeError(f"Unexpected kwargs for ParallelBeamProjector: {list(kwargs.keys())}")

        super().__init__(
            geometry=geometry,
            step_size=0.0,
            backend=backend,
            grad_enabled=grad_enabled,
            device=device,
            ray_mode=ray_mode,
            inplace=inplace,
        )

    def forward(self, image: TensorType) -> TensorType:
        '''Forward projection with strict shape checks and batch support.'''
        image_t, meta = self._prepare_image_input(image)  # [B,1,H,W]
        B = image_t.shape[0]

        if self.grad_enabled and image_t.requires_grad:
            sinogram_t = ParallelForwardFunction.apply(
                image_t, self.angles, self.geometry
            )  # [B,1,A,U]
        else:
            sino_list = [self._forward_no_grad(image_t[b, 0]) for b in range(B)]
            sinogram_t = torch.stack(sino_list, dim=0).unsqueeze(1)  # [B,1,A,U]

        return self._restore_output(sinogram_t, meta)

    def backward_project(self, sinogram: TensorType) -> TensorType:
        '''Backprojection with strict shape checks and batch support.'''
        sino_t, meta = self._prepare_sinogram_input(sinogram)  # [B,1,A,U]
        B = sino_t.shape[0]

        if self.grad_enabled and sino_t.requires_grad:
            image_t = ParallelBackwardFunction.apply(
                sino_t, self.angles, self.geometry
            )  # [B,1,H,W]
        else:
            img_list = [self._backward_no_grad(sino_t[b, 0]) for b in range(B)]
            image_t = torch.stack(img_list, dim=0).unsqueeze(1)  # [B,1,H,W]

        return self._restore_output(image_t, meta)

    def _forward_no_grad(self, image: torch.Tensor) -> torch.Tensor:
        '''Forward projection without autograd (Taichi ndarray direct).'''
        if not isinstance(image, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(image)}")

        img = image
        if img.device != self.device:
            img = img.to(self.device)
        if img.dtype != torch.float32:
            img = img.float()
        if not img.is_contiguous():
            img = img.contiguous()

        n_angles = int(self.geometry.n_angles)
        n_det = int(self.geometry.n_detectors)
        sino_au = torch.empty((n_angles, n_det), device=img.device, dtype=torch.float32)

        cos_angles = self.angles_cos
        sin_angles = self.angles_sin
        if cos_angles.device != img.device:
            cos_angles = cos_angles.to(img.device)
        if sin_angles.device != img.device:
            sin_angles = sin_angles.to(img.device)

        parallel_forward_joseph_kernel(
            img,
            sino_au,
            cos_angles,
            sin_angles,
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.pixel_size),
        )
        ti.sync()
        return sino_au

    def _backward_no_grad(self, sino: torch.Tensor) -> torch.Tensor:
        '''Backprojection without autograd (Taichi ndarray direct).'''
        if not isinstance(sino, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(sino)}")

        s = sino
        if s.device != self.device:
            s = s.to(self.device)
        if s.dtype != torch.float32:
            s = s.float()
        if not s.is_contiguous():
            s = s.contiguous()

        img_size = int(self.geometry.img_size_2d[0])
        img_yx = torch.empty((img_size, img_size), device=s.device, dtype=torch.float32)

        cos_angles = self.angles_cos
        sin_angles = self.angles_sin
        if cos_angles.device != s.device:
            cos_angles = cos_angles.to(s.device)
        if sin_angles.device != s.device:
            sin_angles = sin_angles.to(s.device)

        parallel_backward_pixel_driven_kernel(
            s,
            img_yx,
            cos_angles,
            sin_angles,
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.pixel_size),
            float(self._angle_increment),
        )
        ti.sync()
        return img_yx


class FanBeamProjector(ProjectionOperator):
    '''Fan-beam projector (Joseph ray tracing only).'''

    def __init__(
        self,
        geometry: CTGeometry,
        backend: Backend = 'torch',
        grad_enabled: bool = False,
        device: Optional[torch.device] = None,
        ray_mode: Literal['step', 'joseph'] = 'joseph',
        inplace: bool = True,
        **kwargs,
    ):
        if 'step_size' in kwargs:
            warnings.warn(
                'step_size is ignored for fan-beam Joseph projector.',
                UserWarning,
            )
            kwargs.pop('step_size')
        if kwargs:
            raise TypeError(f"Unexpected kwargs for FanBeamProjector: {list(kwargs.keys())}")

        super().__init__(
            geometry=geometry,
            step_size=0.0,
            backend=backend,
            grad_enabled=grad_enabled,
            device=device,
            ray_mode=ray_mode,
            inplace=inplace,
        )

    def forward(self, image: TensorType) -> TensorType:
        '''Forward projection with strict shape checks and batch support.'''
        image_t, meta = self._prepare_image_input(image)  # [B,1,H,W]
        B = image_t.shape[0]

        if self.grad_enabled and image_t.requires_grad:
            sinogram_t = FanBeamForwardFunction.apply(
                image_t, self.angles, self.geometry
            )  # [B,1,A,U]
        else:
            sino_list = [self._forward_no_grad(image_t[b, 0]) for b in range(B)]
            sinogram_t = torch.stack(sino_list, dim=0).unsqueeze(1)  # [B,1,A,U]

        return self._restore_output(sinogram_t, meta)

    def backward_project(self, sinogram: TensorType) -> TensorType:
        '''Backprojection with strict shape checks and batch support.'''
        sino_t, meta = self._prepare_sinogram_input(sinogram)  # [B,1,A,U]
        B = sino_t.shape[0]

        if self.grad_enabled and sino_t.requires_grad:
            image_t = FanBeamBackwardFunction.apply(
                sino_t, self.angles, self.geometry
            )  # [B,1,H,W]
        else:
            img_list = [self._backward_no_grad(sino_t[b, 0]) for b in range(B)]
            image_t = torch.stack(img_list, dim=0).unsqueeze(1)  # [B,1,H,W]

        return self._restore_output(image_t, meta)

    def _forward_no_grad(self, image: torch.Tensor) -> torch.Tensor:
        '''Forward projection without autograd (Taichi ndarray direct).'''
        if not isinstance(image, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(image)}")

        img = image
        if img.device != self.device:
            img = img.to(self.device)
        if img.dtype != torch.float32:
            img = img.float()
        if not img.is_contiguous():
            img = img.contiguous()

        n_angles = int(self.geometry.n_angles)
        n_det = int(self.geometry.n_detectors)
        sino_au = torch.empty((n_angles, n_det), device=img.device, dtype=torch.float32)

        cos_angles = self.angles_cos
        sin_angles = self.angles_sin
        if cos_angles.device != img.device:
            cos_angles = cos_angles.to(img.device)
        if sin_angles.device != img.device:
            sin_angles = sin_angles.to(img.device)

        fanbeam_forward_joseph_kernel(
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
        ti.sync()
        return sino_au

    def _backward_no_grad(self, sino: torch.Tensor) -> torch.Tensor:
        '''Backprojection without autograd (Taichi ndarray direct).'''
        if not isinstance(sino, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(sino)}")

        s = sino
        if s.device != self.device:
            s = s.to(self.device)
        if s.dtype != torch.float32:
            s = s.float()
        if not s.is_contiguous():
            s = s.contiguous()

        img_size = int(self.geometry.img_size_2d[0])
        img_yx = torch.empty((img_size, img_size), device=s.device, dtype=torch.float32)

        cos_angles = self.angles_cos
        sin_angles = self.angles_sin
        if cos_angles.device != s.device:
            cos_angles = cos_angles.to(s.device)
        if sin_angles.device != s.device:
            sin_angles = sin_angles.to(s.device)

        angle_increment = float(
            self._angle_increment_divergent
            if self._angle_increment_divergent is not None
            else self._angle_increment
        )

        fanbeam_backward_pixel_driven_kernel(
            s,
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
            proj_list = [self._forward_no_grad(volume_t[b, 0]) for b in range(B)]
            projection_t = torch.stack(proj_list, dim=0).unsqueeze(1)  # [B,1,A,U,V]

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
            vol_list = [self._backward_no_grad(projection_t[b, 0]) for b in range(B)]
            volume_t = torch.stack(vol_list, dim=0).unsqueeze(1)  # [B,1,nx,ny,nz]

        if self.device.type == "cuda" and isinstance(volume_t, torch.Tensor):
            if volume_t.device.type == "cpu" and meta.get("device", None) is not None:
                meta["force_output_device"] = torch.device("cpu")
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

    # 注：旧版 ConeBeam 的 ti.field 分块后向投影已移除（torch+CUDA 张量直连 ti.ndarray 为主路径）

    def _forward_no_grad(self, volume: torch.Tensor) -> torch.Tensor:
        """无梯度前向投影（Taichi ndarray 直连，torch-only）。"""
        if not isinstance(volume, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(volume)}")

        vol = volume
        if vol.device != self.device:
            vol = vol.to(self.device)
        if vol.dtype != torch.float32:
            vol = vol.float()
        if not vol.is_contiguous():
            vol = vol.contiguous()

        n_angles = int(self.geometry.n_angles)
        nu, nv = self.geometry.detector_size
        proj_auv = torch.empty((n_angles, nu, nv), device=vol.device, dtype=torch.float32)

        cos_angles = self.angles_cos
        sin_angles = self.angles_sin
        if cos_angles.device != vol.device:
            cos_angles = cos_angles.to(vol.device)
        if sin_angles.device != vol.device:
            sin_angles = sin_angles.to(vol.device)

        if self.ray_mode == "joseph":
            conebeam_forward_joseph_kernel(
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
            conebeam_forward_step_kernel(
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

    def _backward_no_grad(self, proj_auv: torch.Tensor) -> torch.Tensor:
        """无梯度后向投影（FDK backprojection，Taichi ndarray 直连，torch-only）。"""
        if not isinstance(proj_auv, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(proj_auv)}")

        device_obj = self.device if isinstance(self.device, torch.device) else torch.device(self.device)

        proj = proj_auv
        if proj.device != device_obj:
            try:
                proj = proj.to(device_obj)
            except RuntimeError as e:
                if device_obj.type == "cuda" and "out of memory" in str(e).lower():
                    warnings.warn(
                        "Cone-beam backprojection: projection too large for GPU; "
                        "falling back to angle-chunked CPU->GPU streaming.",
                        UserWarning,
                    )
                else:
                    raise
        if proj.dtype != torch.float32:
            proj = proj.float()
        if not proj.is_contiguous():
            proj = proj.contiguous()

        nx, ny, nz = self.geometry.volume_size

        cos_angles = self.angles_cos
        sin_angles = self.angles_sin
        if cos_angles.device != device_obj:
            cos_angles = cos_angles.to(device_obj)
        if sin_angles.device != device_obj:
            sin_angles = sin_angles.to(device_obj)

        norm = float(self._compute_backprojection_normalization_factor())
        recon_mode: Optional[str] = None
        warned_full = False
        warned_angle = False
        warned_z = False
        warned_z_angle = False

        try:
            volume_xyz = torch.empty(
                (nx, ny, nz), device=device_obj, dtype=torch.float32
            )
        except RuntimeError as e:
            if device_obj.type == "cuda" and "out of memory" in str(e).lower():
                warnings.warn(
                    "Cone-beam backprojection: output volume too large for GPU; "
                    "falling back to z-slab reconstruction with CPU output.",
                    UserWarning,
                )
                torch.cuda.empty_cache()

                # Allocate CPU output and compute Z-slabs on GPU (maximize chunk sizes by available VRAM).
                volume_cpu = torch.empty((nx, ny, nz), device="cpu", dtype=torch.float32)

                A = int(proj.shape[0])
                U = int(proj.shape[1])
                V = int(proj.shape[2])

                def _available_cuda_bytes() -> int:
                    dev_for_mem = device_obj if device_obj.index is not None else None
                    try:
                        free_mem, _ = torch.cuda.mem_get_info(dev_for_mem)
                    except TypeError:
                        free_mem, _ = torch.cuda.mem_get_info()
                    try:
                        reserved = torch.cuda.memory_reserved(dev_for_mem)
                        allocated = torch.cuda.memory_allocated(dev_for_mem)
                    except TypeError:
                        reserved = torch.cuda.memory_reserved()
                        allocated = torch.cuda.memory_allocated()
                    return int(free_mem + max(0, reserved - allocated))

                bytes_per_z = max(1, int(nx) * int(ny) * 4)  # float32
                bytes_per_angle = max(1, U * V * 4)  # float32

                available = _available_cuda_bytes()
                target_bytes = int(available * 0.8)

                if proj.device == device_obj:
                    chunk_a = A
                    chunk_z = int(max(1, min(int(nz), target_bytes // bytes_per_z)))
                else:
                    z_min = min(int(nz), 16)
                    max_a_for_zmin = (target_bytes - z_min * bytes_per_z) // bytes_per_angle
                    chunk_a = int(max(1, min(A, max_a_for_zmin)))
                    remaining = target_bytes - chunk_a * bytes_per_angle
                    if remaining < bytes_per_z:
                        remaining = max(bytes_per_z, target_bytes // 2)
                    chunk_z = int(max(1, min(int(nz), remaining // bytes_per_z)))

                z_start = 0
                while z_start < int(nz):
                    z_end = min(z_start + chunk_z, int(nz))
                    slab_depth = int(z_end - z_start)

                    try:
                        slab_xyz = torch.empty((int(nx), int(ny), slab_depth), device=device_obj, dtype=torch.float32)
                    except RuntimeError as e2:
                        if device_obj.type == "cuda" and "out of memory" in str(e2).lower():
                            torch.cuda.empty_cache()
                            if slab_depth == 1 and proj.device == device_obj:
                                warnings.warn(
                                    "Cone-beam backprojection: insufficient GPU memory even for z-slab; "
                                    "moving projection to CPU and enabling angle-chunked streaming.",
                                    UserWarning,
                                )
                                proj = proj.detach().cpu().contiguous()
                                available = _available_cuda_bytes()
                                target_bytes = int(available * 0.8)
                                z_min = min(int(nz), 16)
                                max_a_for_zmin = (
                                    target_bytes - z_min * bytes_per_z
                                ) // bytes_per_angle
                                chunk_a = int(max(1, min(A, max_a_for_zmin)))
                                remaining = target_bytes - chunk_a * bytes_per_angle
                                chunk_z = int(max(1, min(int(nz), remaining // bytes_per_z)))
                                continue

                            new_chunk_z = max(1, chunk_z // 2)
                            if new_chunk_z == chunk_z:
                                raise
                            chunk_z = new_chunk_z
                            continue
                        raise

                    if proj.device == device_obj:
                        if recon_mode is None:
                            recon_mode = "z_slab_gpu_cpu_output"
                        if not warned_z:
                            warned_z = True
                            warnings.warn(
                                "Cone-beam backprojection path: Z-slab on GPU, volume stored on CPU.",
                                UserWarning,
                            )
                        conebeam_backward_set_zslab_kernel(
                            proj,
                            slab_xyz,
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
                            int(z_start),
                            int(nz),
                        )
                        ti.sync()
                    else:
                        a_start = 0
                        first = True
                        while a_start < A:
                            a_end = min(a_start + chunk_a, A)
                            try:
                                proj_chunk = proj[a_start:a_end].to(device_obj).contiguous()
                                cos_chunk = cos_angles[a_start:a_end].contiguous()
                                sin_chunk = sin_angles[a_start:a_end].contiguous()

                                if first:
                                    if recon_mode is None:
                                        recon_mode = "z_slab_angle_chunk"
                                    if not warned_z_angle:
                                        warned_z_angle = True
                                        warnings.warn(
                                            "Cone-beam backprojection path: Z-slab on GPU + angle-chunked projection streaming.",
                                            UserWarning,
                                        )
                                    conebeam_backward_set_zslab_kernel(
                                        proj_chunk,
                                        slab_xyz,
                                        cos_chunk,
                                        sin_chunk,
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
                                        int(z_start),
                                        int(nz),
                                    )
                                    first = False
                                else:
                                    conebeam_backward_zslab_kernel(
                                        proj_chunk,
                                        slab_xyz,
                                        cos_chunk,
                                        sin_chunk,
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
                                        int(z_start),
                                        int(nz),
                                    )

                                ti.sync()
                                del proj_chunk
                                a_start = a_end
                            except RuntimeError as e3:
                                if "out of memory" in str(e3).lower():
                                    torch.cuda.empty_cache()
                                    chunk_a = max(1, chunk_a // 2)
                                    if chunk_a == 1 and (a_end - a_start) == 1:
                                        raise
                                else:
                                    raise

                    volume_cpu[:, :, z_start:z_end].copy_(slab_xyz)
                    del slab_xyz
                    z_start = z_end

                return volume_cpu
            raise
        if proj.device == device_obj:
            # 一次性重建：用 set-kernel 避免 volume 的读-改-写
            conebeam_backward_set_kernel(
                proj,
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
            if not warned_full:
                warned_full = True
                warnings.warn(
                    "Cone-beam backprojection path: full GPU (no chunk, set-kernel).",
                    UserWarning,
                )
            return volume_xyz

        # OOM 回退：projection 在 CPU，按角度流式搬运并累加
        if device_obj.type != "cuda":
            raise RuntimeError(
                f"Cone-beam backprojection fallback expects CUDA device, got {device_obj}."
            )

        A = int(proj.shape[0])
        U = int(proj.shape[1])
        V = int(proj.shape[2])

        dev_for_mem = device_obj if device_obj.index is not None else None
        try:
            free_mem, _ = torch.cuda.mem_get_info(dev_for_mem)
        except TypeError:
            free_mem, _ = torch.cuda.mem_get_info()

        bytes_per_angle = max(1, U * V * 4)  # float32
        target_bytes = int(free_mem * 0.5)
        chunk_a = int(max(1, min(A, target_bytes // bytes_per_angle)))

        first = True
        a_start = 0
        while a_start < A:
            a_end = min(a_start + chunk_a, A)
            try:
                proj_chunk = proj[a_start:a_end].to(device_obj).contiguous()
                cos_chunk = cos_angles[a_start:a_end].contiguous()
                sin_chunk = sin_angles[a_start:a_end].contiguous()

                if first:
                    if not warned_angle:
                        warned_angle = True
                        warnings.warn(
                            "Cone-beam backprojection path: angle-chunked projection streaming on GPU.",
                            UserWarning,
                        )
                    conebeam_backward_set_kernel(
                        proj_chunk,
                        volume_xyz,
                        cos_chunk,
                        sin_chunk,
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
                    first = False
                else:
                    conebeam_backward_kernel(
                        proj_chunk,
                        volume_xyz,
                        cos_chunk,
                        sin_chunk,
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
                del proj_chunk
                a_start = a_end
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
                    chunk_a = max(1, chunk_a // 2)
                    if chunk_a == 1 and (a_end - a_start) == 1:
                        raise
                else:
                    raise

        return volume_xyz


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

        freq = torch.fft.rfftfreq(padded_size, d=det_spacing, device=device)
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

    def forward(
        self, sinogram: TensorType, det_spacing: float, return_torch: bool = False
    ) -> TensorType:
        """
        应用滤波器：沿探测器 U 方向做 1D FFT 滤波。

        Args:
            sinogram: 输入投影数据（numpy/torch），支持：
                - 2D: (A, U)
                - 3D: (B, A, U) 或 (A, U, V)
                - 4D: (B, C, A, U)
                - 5D: (B, C, A, U, V)
            det_spacing: 探测器采样间距（物理单位）。
            return_torch: True 时强制返回 torch.Tensor（用于内部流水线避免 numpy 往返）。
        """
        # 内部统一用 torch 做计算：backend 仅控制“默认输出类型”
        if isinstance(sinogram, torch.Tensor):
            sino_torch = sinogram
        elif isinstance(sinogram, np.ndarray):
            sino_torch = torch.from_numpy(sinogram)
        else:
            raise TypeError(f"Unsupported sinogram type: {type(sinogram)}")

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
        fft_sino = torch.fft.rfft(padded, dim=-1)
        fft_sino.mul_(filter_kernel)  # 依靠广播沿最后一维相乘
        filtered = torch.fft.irfft(fft_sino, n=padded_size, dim=-1)

        result4 = filtered[..., :U]
        result = reshape_back(result4)

        if return_torch:
            return result
        if self.backend == "numpy":
            return result.detach().cpu().numpy()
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

        freq = torch.fft.rfftfreq(padded_size, d=det_spacing, device=device)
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
        return_torch: bool = False,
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

        # 内部统一用 torch 做计算：backend 仅控制“默认输出类型”
        if isinstance(sinogram, torch.Tensor):
            sino_torch = sinogram
        elif isinstance(sinogram, np.ndarray):
            sino_torch = torch.from_numpy(sinogram)
        else:
            raise TypeError(f"Unsupported sinogram type: {type(sinogram)}")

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
        cos_weight = cos_weight.to(dtype=dtype)

        # 为避免额外的同尺寸临时张量，在无梯度场景下尽量用原地乘法
        inplace_ok = not (torch.is_grad_enabled() and sino_torch.requires_grad)
        if inplace_ok:
            sino_torch.mul_(cos_weight)  # 广播到 [B,C,A,U]
            weighted_sino = sino_torch
        else:
            weighted_sino = sino_torch * cos_weight  # 广播到 [B,C,A,U]

        # ✅ 第二步：1D ramp 滤波
        padded_size = 2 ** int(np.ceil(np.log2(2 * U)))
        padded = torch.zeros(B, C, A, padded_size, dtype=dtype, device=device)
        padded[..., :U] = weighted_sino

        filter_kernel = self._create_filter_kernel(U, det_spacing, padded_size, device)
        fft_sino = torch.fft.rfft(padded, dim=-1)
        fft_sino.mul_(filter_kernel)
        filtered = torch.fft.irfft(fft_sino, n=padded_size, dim=-1)[..., :U]

        result = filtered

        if squeeze_mode == "bc":
            result = result.squeeze(0).squeeze(0)
        elif squeeze_mode == "c":
            result = result.squeeze(1)

        if return_torch:
            return result
        if self.backend == "numpy":
            return result.detach().cpu().numpy()
        return result


class FDKFilter(nn.Module):
    """FDK 专用滤波器（修复显存估算）"""

    def __init__(
        self,
        filter_type: FilterType = FilterType.RAMP,
        backend: Backend = "torch",
        memory_margin: float = 0.5,
        aggressive_cuda_cache_clear: bool = False,
        verbose: bool = False,
    ):  # ✅ 增加到 50% 安全边际
        super().__init__()
        self.filter_type = filter_type
        self.backend = backend
        self.memory_margin = memory_margin
        self.aggressive_cuda_cache_clear = aggressive_cuda_cache_clear
        self.verbose = verbose
        self._cache = {}

    def _create_filter_kernel(
        self, n_det: int, det_spacing: float, padded_size: int, device: torch.device
    ) -> torch.Tensor:
        """标准 ramp 滤波器"""
        cache_key = (n_det, det_spacing, padded_size, self.filter_type, device)
        if cache_key in self._cache:
            return self._cache[cache_key]

        freq = torch.fft.rfftfreq(padded_size, d=det_spacing, device=device)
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
        freq_bins = padded_size // 2 + 1

        # 5. ✅ FFT 结果（复数，2倍！）
        fft_memory = B * C * A * chunk_v * freq_bins * bytes_per_element * 2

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
            # 注意：此处不强制 empty_cache()，避免破坏 PyTorch caching allocator 的吞吐

            # ✅ 关键修复：使用全局 CUDA 空闲显存（包含 Taichi 等非 PyTorch 占用）
            # 否则会高估可用显存，导致后续大张量/FFT 临时缓冲 OOM。
            try:
                free_memory, total_memory = torch.cuda.mem_get_info(device)
            except TypeError:
                # 旧版 PyTorch 兼容：mem_get_info 不接受 device 参数
                free_memory, total_memory = torch.cuda.mem_get_info()

            used_memory = total_memory - free_memory

            # PyTorch 自身的 caching allocator 中，reserved 但未 allocated 的部分也可被复用
            try:
                reserved = torch.cuda.memory_reserved(device)
                allocated = torch.cuda.memory_allocated(device)
            except TypeError:
                reserved = torch.cuda.memory_reserved()
                allocated = torch.cuda.memory_allocated()
            torch_free_pool = max(0, int(reserved - allocated))

            available_memory = free_memory + torch_free_pool

            # ✅ 只使用一部分空闲显存（memory_margin=0.5 -> 使用 50%）
            usable_memory = available_memory * (1 - self.memory_margin)

            # 估算单个 V 切片的显存需求
            single_v_memory = self._estimate_memory_usage(
                B, C, A, 1, U, padded_size, dtype
            )

            # ✅ 计算理论最小分块数
            if single_v_memory * V <= usable_memory:
                return 1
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
            # 防止极端情况下 optimal_chunks 被夹到 0（例如 V=1 且使用 V//2 上限）
            optimal_chunks = max(int(optimal_chunks), 1)
            optimal_chunks = min(int(optimal_chunks), int(V))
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
                optimal_chunks = max(int(optimal_chunks), 1)
                optimal_chunks = min(int(optimal_chunks), int(V))
                chunk_v_size = (V + optimal_chunks - 1) // optimal_chunks
                per_chunk_memory = self._estimate_memory_usage(
                    B, C, A, chunk_v_size, U, padded_size, dtype
                )
                iteration += 1

            # ✅ 警告检查（无论是否 verbose 都保留）
            if per_chunk_memory > usable_memory:
                warnings.warn(
                    f"WARNING: Per-chunk memory ({per_chunk_memory / 1e9:.2f} GB) exceeds "
                    f"usable memory ({usable_memory / 1e9:.2f} GB). "
                    f"Consider reducing detector resolution or volume size."
                )

            if self.verbose:
                print(f"\n{'=' * 70}")
                print("FDK Filter Dynamic Memory Allocation (Fixed)")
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
                print(f"{'=' * 70}\n")

            return optimal_chunks

        except Exception as e:
            warnings.warn(
                f"Failed to calculate optimal chunks: {e}. Using conservative default."
            )
            return max(1, min(32, V // 4))  # 保守默认值

    def forward(
        self,
        projection: TensorType,
        geometry: ConeBeamGeometry,
        return_torch: bool = False,
    ) -> TensorType:
        """FDK 滤波（流式处理版）"""
        det_spacing_u = geometry.detector_spacing[0]
        det_spacing_v = geometry.detector_spacing[1]
        det_center_u = geometry.detector_center[0]
        det_center_v = geometry.detector_center[1]
        source_dist = geometry.source_distance
        detector_dist = geometry.detector_distance

        # 内部统一用 torch 做计算：backend 仅控制“默认输出类型”
        if isinstance(projection, torch.Tensor):
            proj_torch = projection
        elif isinstance(projection, np.ndarray):
            proj_torch = torch.from_numpy(projection)
        else:
            raise TypeError(f"Unsupported projection type: {type(projection)}")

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
            fft_proj = torch.fft.rfft(padded, dim=-1)
            del padded

            fft_proj.mul_(filter_kernel)
            filtered = torch.fft.irfft(fft_proj, n=padded_size, dim=-1)[..., :U].contiguous()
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

        if return_torch:
            return result
        if self.backend == "numpy":
            return result.detach().cpu().numpy()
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
        """
        FBP 重建。

        设计目标：
        - 外部遵循 projector.backend（numpy/torch）I/O 语义；
        - 内部尽量保持 torch 张量，避免 filter->backproject 的 numpy 往返拷贝。
        """
        # 统一输入到 projector 的 torch 规范形态 [B,1,A,U]
        sino_t, meta = self.projector._prepare_sinogram_input(sinogram)

        # 滤波（保持 torch 输出，供后续 backprojection 直接消费）
        if isinstance(self.geometry, FanBeamGeometry):
            filtered_t = self.filter(sino_t, self.geometry, return_torch=True)
        else:
            filtered_t = self.filter(
                sino_t, self.geometry.detector_spacing, return_torch=True
            )

        # 后向投影：梯度模式走 autograd，否则走 torch+Taichi ndarray 快速路径
        if self.projector.grad_enabled and filtered_t.requires_grad:
            if isinstance(self.geometry, FanBeamGeometry):
                recon_t = FanBeamBackwardFunction.apply(
                    filtered_t, self.projector.angles, self.geometry
                )  # [B,1,H,W]
            else:
                recon_t = ParallelBackwardFunction.apply(
                    filtered_t, self.projector.angles, self.geometry
                )  # [B,1,H,W]
        else:
            B = int(filtered_t.shape[0])
            img_list = [
                self.projector._backward_no_grad(filtered_t[b, 0]) for b in range(B)
            ]
            recon_t = torch.stack(img_list, dim=0).unsqueeze(1)  # [B,1,H,W]

        return self.projector._restore_output(recon_t, meta)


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
        """
        FDK 重建（标准流程：冗余权重/余弦权重 + 1D ramp 滤波 + FDK backprojection）。

        设计目标同 FBP：内部保持 torch，避免 numpy 往返。
        """
        proj_t, meta = self.projector._prepare_sinogram_input(projection)  # [B,1,A,U,V]

        # ✅ 滤波（已包含冗余加权 + 余弦加权），保持 torch 输出
        filtered_t = self.filter(proj_t, self.geometry, return_torch=True)  # [B,1,A,U,V]

        if self.projector.grad_enabled and filtered_t.requires_grad:
            recon_t = ConeBeamBackwardFunction.apply(
                filtered_t, self.projector.angles, self.geometry, self.projector.step_size
            )  # [B,1,nx,ny,nz]
        else:
            B = int(filtered_t.shape[0])
            vol_list = [
                self.projector._backward_no_grad(filtered_t[b, 0]) for b in range(B)
            ]
            recon_t = torch.stack(vol_list, dim=0).unsqueeze(1)  # [B,1,nx,ny,nz]

        if self.projector.device.type == "cuda" and isinstance(recon_t, torch.Tensor):
            if recon_t.device.type == "cpu" and meta.get("device", None) is not None:
                meta["force_output_device"] = torch.device("cpu")
        return self.projector._restore_output(recon_t, meta)


class IterativeReconstruction(ReconstructionAlgorithm):
    """迭代重建基类"""

    def __init__(
        self,
        projector: ProjectionOperator,
        max_iterations: int = 50,
        tolerance: float = 1e-7,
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


class SARTReconstructor(IterativeReconstruction, ABC):
    """OS-SART 重建器基类（Ordered Subsets SART）。

    本实现遵循标准预条件形式：
        x <- x + λ * C * A^T * R * (b - A x)
    - R：行归一化（每条射线除以 A(1)）
    - C：列归一化/灵敏度图（每个像素除以 A^T(1)）
    其中 A 为 Joseph 离散前向算子；A^T 由对应的伴随核实现。
    """

    def __init__(self, projector: ProjectionOperator, config: OSSARTConfig):
        super().__init__(
            projector, max_iterations=config.max_iterations, tolerance=config.tolerance
        )
        self.validate_compatibility(ReconstructionMethod.SART)
        self.config = config

    def _resolve_n_subsets(self, n_angles: int) -> int:
        """解析本次重建使用的子集数量（可选自适应子集大小）。"""
        if n_angles <= 0:
            return 1

        n_subsets = min(int(self.config.n_subsets), n_angles)
        if not self.config.adaptive_subset_size:
            return max(1, n_subsets)

        target_subset_size = int(self.config.target_subset_size)
        suggested = (n_angles + target_subset_size - 1) // target_subset_size
        return max(1, min(n_subsets, suggested))

    def _build_subset_indices(
        self, device: torch.device, n_angles: int, n_subsets: int
    ) -> List[torch.Tensor]:
        """构建子集索引（放在 GPU 上，避免频繁 H2D）。"""
        if self.config.subset_mode == "interleaved":
            subset_indices = [
                torch.arange(i, n_angles, n_subsets, device=device, dtype=torch.long)
                for i in range(n_subsets)
            ]
        elif self.config.subset_mode == "contiguous":
            chunk = (n_angles + n_subsets - 1) // n_subsets
            subset_indices = []
            for i in range(n_subsets):
                start = i * chunk
                end = min((i + 1) * chunk, n_angles)
                if start >= end:
                    continue
                subset_indices.append(torch.arange(start, end, device=device, dtype=torch.long))
        else:
            raise ValueError(f"Unknown subset_mode: {self.config.subset_mode!r}")

        return [idx for idx in subset_indices if idx.numel() > 0]

    def _compute_relaxation(self, iteration: int) -> float:
        """计算当前迭代的松弛因子（Relaxation Decay）。"""
        alpha = float(self.config.relaxation) * (float(self.config.relaxation_decay) ** iteration)
        return max(float(self.config.relaxation_min), alpha)

    def _build_subset_order(self, rng: random.Random, n_subsets: int) -> List[int]:
        """生成当前迭代的子集处理顺序（可选 Shuffle）。"""
        order = list(range(n_subsets))
        if self.config.shuffle_subsets and n_subsets > 1:
            rng.shuffle(order)
        return order

    @abstractmethod
    def _execute_forward_ones(
        self,
        ones_img: torch.Tensor,
        ray_weight_out: torch.Tensor,
        cos_sub: torch.Tensor,
        sin_sub: torch.Tensor,
    ) -> None:
        """计算行归一化分母：A(1) -> ray_weight_out。"""

    @abstractmethod
    def _execute_adjoint_ones(
        self,
        sensitivity_out: torch.Tensor,
        ones_sino: torch.Tensor,
        cos_sub: torch.Tensor,
        sin_sub: torch.Tensor,
    ) -> None:
        """计算列归一化分母：A^T(1) -> sensitivity_out。"""

    @abstractmethod
    def _execute_subset_correction(
        self,
        image: torch.Tensor,
        measured_subset: torch.Tensor,
        inv_ray_weight: torch.Tensor,
        correction_out: torch.Tensor,
        cos_sub: torch.Tensor,
        sin_sub: torch.Tensor,
    ) -> None:
        """计算子集修正项：correction_out += A^T(R(b - A(image)))。"""

    def reconstruct(self, sinogram: TensorType) -> TensorType:
        """执行 OS-SART 重建（当前仅支持 2D 平行束/扇形束，torch backend）。"""
        if self.projector.backend != "torch":
            raise NotImplementedError("OS-SART currently supports torch backend only.")

        if isinstance(self.geometry, ConeBeamGeometry):
            raise NotImplementedError("Cone-beam OS-SART is not implemented yet.")

        # 先用 projector 的严格接口做维度校验与规范化：torch, [B,1,A,U]
        sino_t, meta = self.projector._prepare_sinogram_input(sinogram)
        device = sino_t.device
        B = int(sino_t.shape[0])
        n_angles = int(self.geometry.n_angles)

        recon_shape = (B, 1, *self.geometry.img_size_2d)
        reconstruction = torch.zeros(recon_shape, device=device)
        sinogram_norm = sino_t.detach()

        img_size = int(self.geometry.img_size_2d[0])
        n_det = int(self.geometry.n_detectors)
        eps = 1e-6

        n_subsets = self._resolve_n_subsets(n_angles)

        # ---- 预条件（R/C）缓存：与几何+设备+子集划分相关 ----
        cache_key = (
            type(self.geometry).__name__,
            str(device),
            int(n_angles),
            int(n_det),
            int(img_size),
            int(n_subsets),
            str(self.config.subset_mode),
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.pixel_size),
            float(getattr(self.geometry, "source_distance", 0.0)),
            float(getattr(self.geometry, "detector_distance", 0.0)),
        )

        cache = getattr(self, "_ossart_cache", None)
        if cache is not None and cache.get("key") == cache_key:
            subset_indices = cache["subset_indices"]
            subset_angles = cache["subset_angles"]
            subset_inv_ray_weight = cache["subset_inv_ray_weight"]
            subset_inv_sensitivity = cache["subset_inv_sensitivity"]
        else:
            subset_indices = self._build_subset_indices(device, n_angles, n_subsets)

            cos_full = self.projector.angles_cos
            sin_full = self.projector.angles_sin
            if cos_full.device != device:
                cos_full = cos_full.to(device)
            if sin_full.device != device:
                sin_full = sin_full.to(device)

            subset_angles = [
                (
                    cos_full.index_select(0, idx).contiguous(),
                    sin_full.index_select(0, idx).contiguous(),
                )
                for idx in subset_indices
            ]

            ones_img = torch.ones((img_size, img_size), device=device, dtype=torch.float32)

            subset_inv_ray_weight = []
            subset_inv_sensitivity = []
            for cos_sub, sin_sub in subset_angles:
                # 行归一化分母：A(1) -> [S,U]
                ray_weight = torch.empty(
                    (int(cos_sub.shape[0]), n_det), device=device, dtype=torch.float32
                )
                self._execute_forward_ones(ones_img, ray_weight, cos_sub, sin_sub)
                inv_ray = torch.where(ray_weight > eps, 1.0 / ray_weight, 0.0).contiguous()
                subset_inv_ray_weight.append(inv_ray)

                # 列归一化分母：A^T(1) -> [H,W]
                sens = torch.zeros((img_size, img_size), device=device, dtype=torch.float32)
                ones_sino = torch.ones_like(ray_weight)
                self._execute_adjoint_ones(sens, ones_sino, cos_sub, sin_sub)
                inv_sens = torch.where(sens > eps, 1.0 / sens, 0.0).contiguous()
                subset_inv_sensitivity.append(inv_sens)

            self._ossart_cache = {
                "key": cache_key,
                "subset_indices": subset_indices,
                "subset_angles": subset_angles,
                "subset_inv_ray_weight": subset_inv_ray_weight,
                "subset_inv_sensitivity": subset_inv_sensitivity,
            }

        # 当前输入 sinogram 的子集视图（每次 reconstruct 都不同，不能缓存）
        sino_bau = sino_t[:, 0]  # [B, A, U]
        subset_measured = [
            sino_bau.index_select(1, idx).contiguous() for idx in subset_indices
        ]  # List[[B, S, U]]

        rng = random.Random(self.config.shuffle_seed)
        corr_buffers = [torch.empty_like(reconstruction[b, 0]) for b in range(B)]

        n_subsets_cached = len(subset_indices)
        for iteration in range(self.max_iterations):
            alpha = self._compute_relaxation(iteration)

            subset_order = self._build_subset_order(rng, n_subsets_cached)
            for s in subset_order:
                cos_sub, sin_sub = subset_angles[s]
                meas_bsu = subset_measured[s]
                inv_ray = subset_inv_ray_weight[s]
                inv_sens = subset_inv_sensitivity[s]

                for b in range(B):
                    img = reconstruction[b, 0]
                    meas_sub = meas_bsu[b]
                    corr = corr_buffers[b]
                    corr.zero_()

                    self._execute_subset_correction(
                        img, meas_sub, inv_ray, corr, cos_sub, sin_sub
                    )

                    corr.mul_(inv_sens)
                    reconstruction[b, 0].add_(corr, alpha=alpha)

            fidelity = self._compute_data_fidelity(reconstruction, sinogram_norm)
            self.convergence_history.append(fidelity)

            if (
                iteration > 0
                and abs(self.convergence_history[-2] - fidelity) < self.tolerance
            ):
                print(f"SART converged at iteration {iteration}")
                break

        return self.projector._restore_output(reconstruction, meta)


class ParallelBeamSARTReconstructor(SARTReconstructor):
    """2D 平行束 OS-SART（Joseph A / 手写 A^T）。"""

    def __init__(self, projector: ProjectionOperator, config: OSSARTConfig):
        super().__init__(projector, config)
        if not isinstance(self.geometry, ParallelBeamGeometry):
            raise TypeError(
                f"ParallelBeamSARTReconstructor requires ParallelBeamGeometry, got {type(self.geometry)}"
            )

    def _execute_forward_ones(
        self,
        ones_img: torch.Tensor,
        ray_weight_out: torch.Tensor,
        cos_sub: torch.Tensor,
        sin_sub: torch.Tensor,
    ) -> None:
        TaichiMainThreadExecutor.execute(
            parallel_forward_joseph_kernel,
            ones_img,
            ray_weight_out,
            cos_sub,
            sin_sub,
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.pixel_size),
        )

    def _execute_adjoint_ones(
        self,
        sensitivity_out: torch.Tensor,
        ones_sino: torch.Tensor,
        cos_sub: torch.Tensor,
        sin_sub: torch.Tensor,
    ) -> None:
        TaichiMainThreadExecutor.execute(
            parallel_forward_joseph_kernel_grad,
            sensitivity_out,
            ones_sino,
            cos_sub,
            sin_sub,
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.pixel_size),
        )

    def _execute_subset_correction(
        self,
        image: torch.Tensor,
        measured_subset: torch.Tensor,
        inv_ray_weight: torch.Tensor,
        correction_out: torch.Tensor,
        cos_sub: torch.Tensor,
        sin_sub: torch.Tensor,
    ) -> None:
        TaichiMainThreadExecutor.execute(
            parallel_ossart_subset_correction_kernel,
            image,
            measured_subset,
            inv_ray_weight,
            correction_out,
            cos_sub,
            sin_sub,
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.pixel_size),
        )


class FanBeamSARTReconstructor(SARTReconstructor):
    """2D 扇形束 OS-SART（Joseph A / 手写 A^T）。"""

    def __init__(self, projector: ProjectionOperator, config: OSSARTConfig):
        super().__init__(projector, config)
        if not isinstance(self.geometry, FanBeamGeometry):
            raise TypeError(
                f"FanBeamSARTReconstructor requires FanBeamGeometry, got {type(self.geometry)}"
            )

    def _execute_forward_ones(
        self,
        ones_img: torch.Tensor,
        ray_weight_out: torch.Tensor,
        cos_sub: torch.Tensor,
        sin_sub: torch.Tensor,
    ) -> None:
        TaichiMainThreadExecutor.execute(
            fanbeam_forward_joseph_kernel,
            ones_img,
            ray_weight_out,
            cos_sub,
            sin_sub,
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.source_distance),
            float(self.geometry.detector_distance),
            float(self.geometry.pixel_size),
        )

    def _execute_adjoint_ones(
        self,
        sensitivity_out: torch.Tensor,
        ones_sino: torch.Tensor,
        cos_sub: torch.Tensor,
        sin_sub: torch.Tensor,
    ) -> None:
        TaichiMainThreadExecutor.execute(
            fanbeam_forward_joseph_kernel_grad,
            sensitivity_out,
            ones_sino,
            cos_sub,
            sin_sub,
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.source_distance),
            float(self.geometry.detector_distance),
            float(self.geometry.pixel_size),
        )

    def _execute_subset_correction(
        self,
        image: torch.Tensor,
        measured_subset: torch.Tensor,
        inv_ray_weight: torch.Tensor,
        correction_out: torch.Tensor,
        cos_sub: torch.Tensor,
        sin_sub: torch.Tensor,
    ) -> None:
        TaichiMainThreadExecutor.execute(
            fanbeam_ossart_subset_correction_kernel,
            image,
            measured_subset,
            inv_ray_weight,
            correction_out,
            cos_sub,
            sin_sub,
            float(self.geometry.detector_spacing),
            float(self.geometry.detector_center),
            float(self.geometry.detector_offset),
            float(self.geometry.source_distance),
            float(self.geometry.detector_distance),
            float(self.geometry.pixel_size),
        )


class ConeBeamSARTReconstructor(SARTReconstructor):
    """锥束 SART/OS-SART 占位类（暂不实现）。"""

    def reconstruct(self, sinogram: TensorType) -> TensorType:
        raise NotImplementedError("Cone-beam OS-SART is not implemented yet.")


# ==================== Main CT Simulator ====================


class CTSimulator:
    def __init__(
        self,
        geometry: CTGeometry,
        *,
        config: Optional[ReconstructionConfig] = None,
        step_size: float = 0.3,  # 输入：像素/体素单位
        backend: Backend = "torch",
        device: Optional[torch.device] = None,
        grad_enabled: bool = False,
        ray_mode: Literal["step", "joseph"] = "step",
        inplace: bool = True,
    ):
        """
        Args:
            config: 重建配置（如 `FBPConfig` / `FDKConfig` / `OSSARTConfig`）。
            step_size: Ray-marching step length in pixel/voxel units.
                - Parallel/Fan (Joseph): ignored.
                - Cone-beam (step): used and internally converted to physical units.
        """
        self.geometry = geometry
        self.backend = backend
        self.device = device or (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        self.grad_enabled = grad_enabled
        self.ray_mode = ray_mode
        self.inplace = inplace

        if isinstance(config, ReconstructionMethod) or isinstance(config, FilterType):
            raise TypeError(
                "CTSimulator no longer accepts `reconstruction_method` / `filter_type` in the constructor. "
                "Please pass a dataclass config via `config=...`, e.g. `FBPConfig()` / `FDKConfig()` / `OSSARTConfig()`."
            )
        if config is None:
            config = FDKConfig() if isinstance(self.geometry, ConeBeamGeometry) else FBPConfig()
        self.config = config

        if isinstance(self.geometry, ConeBeamGeometry):
            self.step_size_physical = self._convert_step_size_to_physical(step_size)
        else:
            self.step_size_physical = None

        self.projector = self._create_projector(self.step_size_physical)
        self.ray_mode = getattr(self.projector, "ray_mode", self.ray_mode)
        self.reconstructor = self._create_reconstructor(self.config)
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

    def _create_projector(self, step_size: Optional[float]) -> ProjectionOperator:
        """创建投影算子（传递 device）"""
        if isinstance(self.geometry, ParallelBeamGeometry):
            return ParallelBeamProjector(
                geometry=self.geometry,
                backend=self.backend,
                grad_enabled=self.grad_enabled,
                device=self.device,
                ray_mode=self.ray_mode,
                inplace=self.inplace,
            )
        elif isinstance(self.geometry, FanBeamGeometry):
            return FanBeamProjector(
                geometry=self.geometry,
                backend=self.backend,
                grad_enabled=self.grad_enabled,
                device=self.device,
                ray_mode=self.ray_mode,
                inplace=self.inplace,
            )
        elif isinstance(self.geometry, ConeBeamGeometry):
            if step_size is None:
                raise ValueError("Cone-beam projector requires a valid step_size.")
            return ConeBeamProjector(
                self.geometry,
                step_size,
                self.backend,
                self.grad_enabled,
                self.device,
                self.ray_mode,  # ✅ 传递 device + 射线模式
                self.inplace,
            )
        else:
            raise ValueError(f"Unsupported geometry type: {type(self.geometry)}")

    def _create_reconstructor(self, config: ReconstructionConfig) -> ReconstructionAlgorithm:
        """创建重建器。"""
        if isinstance(config, FBPConfig):
            if isinstance(self.geometry, ConeBeamGeometry):
                raise ValueError(
                    "FBP is not compatible with cone-beam geometry. Use `FDKConfig()` instead."
                )
            return FBPReconstructor(self.projector, config.filter_type)

        if isinstance(config, FDKConfig):
            if not isinstance(self.geometry, ConeBeamGeometry):
                raise ValueError("FDK is only compatible with cone-beam geometry")
            return FDKReconstructor(self.projector, config.filter_type)

        if isinstance(config, OSSARTConfig):
            if isinstance(self.geometry, ConeBeamGeometry):
                raise NotImplementedError("Cone-beam OS-SART is not implemented yet.")
            if isinstance(self.geometry, ParallelBeamGeometry):
                return ParallelBeamSARTReconstructor(self.projector, config)
            if isinstance(self.geometry, FanBeamGeometry):
                return FanBeamSARTReconstructor(self.projector, config)
            raise ValueError(f"Unsupported geometry for OS-SART: {type(self.geometry)}")

        raise ValueError(f"Unknown reconstruction config type: {type(config)}")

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
        """清理资源（torch/taichi 的缓存由各自运行时管理）。"""
        return


# ==================== Export ====================

__all__ = [
    "GeometryType",
    "ReconstructionMethod",
    "FilterType",
    "ReconstructionConfig",
    "FBPConfig",
    "FDKConfig",
    "OSSARTConfig",
    "ParallelBeamGeometry",
    "FanBeamGeometry",
    "ConeBeamGeometry",
    "ParallelBeamProjector",
    "FanBeamProjector",
    "ConeBeamProjector",
    "FBPReconstructor",
    "FDKReconstructor",
    "SARTReconstructor",
    "ParallelBeamSARTReconstructor",
    "FanBeamSARTReconstructor",
    "ConeBeamSARTReconstructor",
    "CTSimulator",
    "ParallelBeamFilter",
    "TensorUtils",
    "TaichiFieldManager",
]
