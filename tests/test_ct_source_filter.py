import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from tactomo.ct.geometry import ConeBeamGeometry, FanBeamGeometry, ParallelBeamGeometry
from tactomo.ct.source_filter import BowtieFilter


ANGLES = (-17, -10, 0, 11, 25)
LENGTHS = (8, 5, 1, 2, 20)
COEFFICIENTS = (0.0, 0.04, 0.24)


def _transverse_paths(columns, spacing, offset, distance):
    u = np.arange(columns) * spacing - (columns - 1) * spacing / 2 + offset
    angles = np.degrees(np.arctan2(u, distance))
    return u, np.interp(angles, ANGLES, LENGTHS)


def test_fan_filter_interpolates_signed_angular_ray_lengths_at_shifted_cells():
    fan = FanBeamGeometry((5, 7), 5, 6, 93.0, 57.0, 16.0, detector_offset=10.0)
    bowtie = BowtieFilter(ANGLES, LENGTHS, COEFFICIENTS)
    _, expected = _transverse_paths(6, 16.0, 10.0, 150.0)
    paths = bowtie.path_lengths_mm(fan)
    assert paths.device.type == "cpu" and paths.dtype == torch.float64
    torch.testing.assert_close(paths, torch.from_numpy(expected), atol=1e-14, rtol=0)
    torch.testing.assert_close(
        bowtie.transmission(fan), torch.tensor(np.exp(-expected[:, None] * COEFFICIENTS), dtype=torch.float32),
    )
    fan_cm = replace(
        fan, unit="cm", source_distance=9.3, detector_distance=5.7, detector_spacing=1.6,
        detector_offset=1.0, pixel_size=0.1,
    )
    torch.testing.assert_close(bowtie.path_lengths_mm(fan_cm), paths)


@pytest.mark.parametrize("axial_path_scaling", [False, True])
def test_cone_filter_applies_only_axial_path_correction_for_an_extruded_shape(axial_path_scaling):
    cone = ConeBeamGeometry(
        (5, 7, 3), 5, (6, 4), (16.0, 9.0), 93.0, 57.0, detector_offset=(10.0, -20.0),
    )
    bowtie = BowtieFilter(ANGLES, LENGTHS, COEFFICIENTS, axial_path_scaling=axial_path_scaling)
    u, transverse = _transverse_paths(6, 16.0, 10.0, 150.0)
    v = np.array([-33.5, -24.5, -15.5, -6.5])
    expected = np.repeat(transverse[:, None], len(v), axis=1)
    if axial_path_scaling:
        expected *= np.sqrt(150.0**2 + u[:, None]**2 + v**2) / np.hypot(150.0, u[:, None])
    torch.testing.assert_close(bowtie.path_lengths_mm(cone), torch.from_numpy(expected), atol=1e-14, rtol=0)
    observed = bowtie.transmission(cone)
    assert observed.shape == (6, 4, 3) and observed.device.type == "cpu" and observed.dtype == torch.float32
    torch.testing.assert_close(observed, torch.tensor(np.exp(-expected[..., None] * COEFFICIENTS), dtype=torch.float32))


def test_filter_allows_endpoint_roundoff_and_rejects_uncovered_detector_cells():
    fan = FanBeamGeometry(7, 5, 3, 60.0, 40.0, 10.0)
    endpoint = math.degrees(math.atan2(10.0, 100.0)) - 5e-9
    bowtie = BowtieFilter((-endpoint, 0, endpoint), (4.0, 1.0, 6.0), (0.1,))
    torch.testing.assert_close(bowtie.path_lengths_mm(fan), torch.tensor([4.0, 1.0, 6.0], dtype=torch.float64))
    with pytest.raises(ValueError, match="coverage"):
        bowtie.path_lengths_mm(replace(fan, detector_offset=1e-4))
    with pytest.raises(ValueError, match="flat fan-beam or cone-beam"):
        bowtie.path_lengths_mm(ParallelBeamGeometry(7, 5, 3))


@pytest.mark.parametrize(("name", "value"), [
    ("fan_angles_deg", [0]), ("fan_angles_deg", [-90, 0, 89]), ("fan_angles_deg", [-80, 0, 90]),
    ("fan_angles_deg", [-5, -5, 0]), ("fan_angles_deg", [0, 6, 5]), ("fan_angles_deg", [0, math.nan]),
    ("ray_lengths_mm", [0, 1]), ("ray_lengths_mm", [0, -2, 1]), ("ray_lengths_mm", [0, True, 1]),
    ("ray_lengths_mm", [0, math.inf, 1]), ("attenuation_mm_inv", []), ("attenuation_mm_inv", [-0.1]),
    ("attenuation_mm_inv", torch.tensor([True])), ("attenuation_mm_inv", torch.tensor([[1.0]])),
    ("attenuation_mm_inv", torch.tensor([1j])), ("axial_path_scaling", 1),
])
def test_invalid_filter_calibration_is_rejected(name, value):
    args = dict(fan_angles_deg=(-8, 0, 8), ray_lengths_mm=(4, 1, 4), attenuation_mm_inv=(0.1,))
    with pytest.raises(ValueError, match=name):
        BowtieFilter(**(args | {name: value}))


def test_filter_copies_calibration_and_remains_static():
    angles = torch.tensor([-30.0, 0.0, 26.0], requires_grad=True)
    lengths = np.array([8.0, 1.0, 5.0])[::-1]
    attenuation = torch.tensor([0.24], dtype=torch.float64, requires_grad=True)
    bowtie = BowtieFilter(angles, lengths, attenuation)
    with torch.no_grad():
        angles.zero_()
        lengths.fill(0)
        attenuation.zero_()
    assert bowtie.fan_angles_deg == (-30.0, 0.0, 26.0)
    assert bowtie.ray_lengths_mm == (5.0, 1.0, 8.0)
    assert bowtie.attenuation_mm_inv == (0.24,)
    fan = FanBeamGeometry(7, 5, 1, 60.0, 40.0, 10.0)
    torch.testing.assert_close(bowtie.transmission(fan), torch.tensor([[math.exp(-0.24)]]))
