from dataclasses import replace
from math import pi

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import ConeBeamGeometry, ConeBeamProjector, FanBeamGeometry, ParallelBeamGeometry
from tactomo.ct.geometry import SamplingValidator


def test_periodic_sampling_and_legacy_endpoint():
    periodic = ParallelBeamGeometry([6, 8], 5, 12)
    legacy = replace(periodic, angle_endpoint=True)
    assert periodic.img_size_2d == (6, 8)
    np.testing.assert_allclose(periodic.angles, np.arange(5) * pi / 5)
    np.testing.assert_allclose(periodic.angular_weights, pi / 5)
    np.testing.assert_allclose(legacy.angles, np.arange(5) * pi / 4)
    np.testing.assert_allclose(legacy.angular_weights, np.array([0.5, 1, 1, 1, 0.5]) * pi / 4)


def test_cone_endpoint_and_offset_use_consistent_scan_definition():
    centered = ConeBeamGeometry((5, 7, 3), 7, (12, 6), (0.5, 0.5), 30, 15)
    offset = replace(centered, detector_offset=(1, 0), angle_range=(0, -2 * pi))
    assert offset.scan_mode == "full"
    assert offset.min_short_scan_angle > centered.min_short_scan_angle
    assert offset.angles[-1] > offset.angle_range[1]
    np.testing.assert_allclose(offset.angular_weights.sum(), 2 * pi)


def test_cone_vertical_offset_leaves_every_view_off_panel():
    with pytest.warns(UserWarning, match="Detector coverage: off panel"):
        geometry = ConeBeamGeometry(
            (24, 24, 12), 96, (128, 96), (0.7, 0.7), 200, 100,
            detector_offset=(0, 100), voxel_size=(0.8, 0.8, 0.8), auto_validate_sampling=True,
        )
    diagnostics = SamplingValidator.validate_conebeam(geometry)
    coverage = diagnostics["checks"]["detector_coverage"]
    assert not diagnostics["valid"]
    assert not coverage["passed"]
    assert coverage["status"] == "off_panel"
    assert coverage["off_panel_views"] == 96
    np.testing.assert_allclose(coverage["detector_bounds"][1], (66.4, 133.6))
    assert coverage["ratio_v"] < 1

    projector = ConeBeamProjector(geometry, layout="XYZ", execution=ExecutionConfig(device="cpu"))
    projections = projector(torch.ones(geometry.volume_size))
    assert torch.count_nonzero(projections).item() == 0


@pytest.mark.parametrize("descending", [False, True])
def test_cone_coverage_reports_each_view_with_offsets(descending):
    angles = (0.0, pi / 2)
    if descending:
        angles = angles[::-1]
    geometry = ConeBeamGeometry(
        (10, 28, 8), 2, (40, 40), (0.8, 0.8), 100, 50,
        detector_offset=(1.5, -1.2), angle_range=angles,
    )
    check = SamplingValidator.validate_conebeam(geometry)["checks"]["detector_coverage"]
    assert check["status"] == "partial"
    assert check["full_views"] == check["partial_views"] == 1
    expected = ("full", "partial") if descending else ("partial", "full")
    assert check["view_status"] == expected

    wider = replace(geometry, detector_size=(80, 40))
    check = SamplingValidator.validate_conebeam(wider)["checks"]["detector_coverage"]
    assert check["passed"]
    assert check["status"] == "full"
    assert check["view_status"] == ("full", "full")


def test_cone_detector_corner_checks_joint_uv_overlap():
    geometry = ConeBeamGeometry(
        (8, 8, 8), 1, (4, 2), (0.1, 0.1), 50, 25,
        detector_offset=(8.0, 6.6), angle_range=(pi / 4, pi / 3),
    )
    check = SamplingValidator.validate_conebeam(geometry)["checks"]["detector_coverage"]
    # Near corners reach high V, whereas the large U coordinates are farther
    # from the source and cannot reach the V interval of this panel.
    for support, detector in zip(check["projected_bounds"], check["detector_bounds"]):
        assert support[0] < detector[1] and support[1] > detector[0]
    assert check["status"] == "off_panel"
    lower_v = replace(geometry, detector_offset=(8.0, 6.08))
    check = SamplingValidator.validate_conebeam(lower_v)["checks"]["detector_coverage"]
    assert check["status"] == "partial"


@pytest.mark.parametrize("source,detector", [(100, 4.9), (4.9, 100)])
def test_cone_coverage_limits_physical_source_to_detector_segment(source, detector):
    geometry = ConeBeamGeometry(
        (10, 8, 8), 1, (64, 64), (1.0, 1.0), source, detector,
        angle_range=(0, pi / 6),
    )
    diagnostics = SamplingValidator.validate_conebeam(geometry)
    check = diagnostics["checks"]["detector_coverage"]
    assert check["status"] == "partial"
    assert check["depth_clipped_views"] == 1
    assert "between the source and detector" in diagnostics["recommendations"]["detector_coverage"]["note"]


def test_parallel_coverage_uses_detector_cell_edges_and_sampled_views():
    geometry = ParallelBeamGeometry((4, 8), 1, 8, angle_range=(0, pi / 3))
    edges = SamplingValidator.validate_parallel_beam(geometry)["checks"]["detector_coverage"]
    assert edges["status"] == "full"
    assert edges["detector_bounds"] == ((-4.0, 4.0),)
    assert edges["projected_bounds"] == ((-4.0, 4.0),)

    tiny_roundoff = replace(geometry, detector_offset=1e-7)
    cropped = replace(geometry, detector_offset=1e-4)
    off_panel = replace(geometry, detector_offset=8.0)
    ninety = replace(cropped, n_detectors=6, angle_range=(pi / 2, pi / 3))
    for test_geometry, status in (
        (tiny_roundoff, "full"), (cropped, "partial"), (off_panel, "off_panel"), (ninety, "full"),
    ):
        check = SamplingValidator.validate_parallel_beam(test_geometry)["checks"]["detector_coverage"]
        assert check["status"] == status


def test_fan_coverage_uses_magnification_of_the_near_edge():
    # The Y extreme is at ±4 mm and the closest X edge is 5 mm nearer
    # the source. Using isocentric magnification would predict only 6 mm.
    u_max = 4 * (100 + 50) / (100 - 5)
    geometry = FanBeamGeometry(
        (8, 10), 1, 14, 100, 50, detector_spacing=2 * u_max / 14,
        angle_range=(0, pi / 6),
    )
    exact = SamplingValidator.validate_fanbeam(geometry)["checks"]["detector_coverage"]
    assert exact["status"] == "full"
    np.testing.assert_allclose(exact["projected_bounds"], ((-u_max, u_max),))
    shifted = replace(geometry, detector_offset=1e-4)
    partial = SamplingValidator.validate_fanbeam(shifted)["checks"]["detector_coverage"]
    assert partial["status"] == "partial"
    off_panel = replace(geometry, detector_offset=2 * u_max + 0.01)
    invisible = SamplingValidator.validate_fanbeam(off_panel)["checks"]["detector_coverage"]
    assert invisible["status"] == "off_panel"


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("image_size", (1, 2, 3)), ("image_size", (3, -1)), ("n_angles", 2.5),
        ("n_detectors", True), ("angle_range", (0, 0)), ("angle_range", (0, 7)),
        ("angle_range", (0, np.nan)), ("detector_spacing", np.inf),
    ],
)
def test_invalid_geometry_fails_at_construction(parameter, value):
    args = {"image_size": 8, "n_angles": 5, "n_detectors": 12, parameter: value}
    with pytest.raises(ValueError, match=parameter):
        ParallelBeamGeometry(**args)
