"""
Geometry sampling validation utilities.

This module contains only geometry/sampling diagnostics and recommendations.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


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
