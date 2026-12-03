import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from tactomo.ct import ConeBeamGeometry, FanBeamGeometry, ParallelBeamGeometry
from tactomo.ct.source_field import AnodeHeelEffect


def _scalar_fluence(distance, u, v, angle, depth, attenuation, *, axis="u", falloff=False):
    # Form the ray direction and the planar target normal independently at each pixel.
    tilt = math.radians(abs(angle))
    lateral_normal = math.copysign(math.cos(tilt), angle) if abs(angle) < 90 else 0.0
    ray_length = math.sqrt(distance**2 + u**2 + v**2)
    normal = (math.sin(tilt), lateral_normal if axis == "u" else 0.0, lateral_normal if axis == "v" else 0.0)
    dot = sum(normal_component * ray_component for normal_component, ray_component in zip(normal, (distance, u, v)))
    if dot <= 0:
        return 0.0
    ray_path = depth * ray_length / dot
    central_path = depth / normal[0]
    solid_angle = (distance / ray_length) ** 3 if falloff else 1.0
    return math.exp(-attenuation * (ray_path - central_path)) * solid_angle


@pytest.mark.parametrize("angle", [16.0, -16.0, 90.0])
@pytest.mark.parametrize("falloff", [False, True])
def test_fan_heel_effect_matches_independent_shifted_panel_rays(angle, falloff):
    geometry = FanBeamGeometry(8, 3, 8, 120.0, 80.0, 13.0, detector_offset=7.3)
    coefficients = [1.1, 0.3, 0.0]
    heel = AnodeHeelEffect(angle, 0.12, coefficients, include_geometric_falloff=falloff)
    actual = heel.relative_fluence(geometry)
    expected = torch.tensor([
        [_scalar_fluence(200, (pixel - 3.5) * 13 + 7.3, 0, angle, 0.12, mu, falloff=falloff) for mu in coefficients]
        for pixel in range(8)
    ], dtype=torch.float32)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    assert actual.shape == (8, 3)
    assert actual.device.type == "cpu"


@pytest.mark.parametrize("axis", ["u", "v"])
def test_cone_heel_effect_matches_independent_panel_rays_and_geometry_units(axis):
    geometry_mm = ConeBeamGeometry(
        (4, 5, 6), 5, (7, 4), (8.0, 11.0), 140.0, 70.0, detector_offset=(2.0, -5.0),
    )
    geometry_cm = replace(
        geometry_mm, source_distance=14.0, detector_distance=7.0,
        detector_spacing=(0.8, 1.1), detector_offset=(0.2, -0.5), voxel_size=(0.1, 0.1, 0.1), unit="cm",
    )
    coefficients = np.array([2.0, 1.0])
    heel = AnodeHeelEffect(15.0, 0.19, coefficients, axis=axis, include_geometric_falloff=True)
    actual = heel.relative_fluence(geometry_mm)
    expected = torch.tensor([
        [
            [_scalar_fluence(210, (u - 3) * 8 + 2, (v - 1.5) * 11 - 5, 15, 0.19, mu, axis=axis, falloff=True)
             for mu in coefficients]
            for v in range(4)
        ]
        for u in range(7)
    ], dtype=torch.float32)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(actual, heel.relative_fluence(geometry_cm), rtol=1e-6, atol=1e-7)
    assert actual.shape == (7, 4, 2)


@pytest.mark.parametrize("axis", ["u", "v"])
def test_sign_mirrors_the_cathode_direction_on_centered_panel(axis):
    geometry = ConeBeamGeometry((3, 5, 7), 4, (5, 5), (35.0, 35.0), 300.0, 200.0)
    positive = AnodeHeelEffect(13, 0.20, (1.6, 0.4), axis=axis).relative_fluence(geometry)
    negative = AnodeHeelEffect(-13, 0.20, (1.6, 0.4), axis=axis).relative_fluence(geometry)
    dim = 0 if axis == "u" else 1
    torch.testing.assert_close(positive.flip(dim), negative, rtol=0, atol=0)
    assert torch.equal(positive[2, 2], torch.ones(2))
    centerline = positive[:, 2] if axis == "u" else positive[2]
    assert torch.all(centerline.diff(dim=0) > 0)
    assert centerline[-1, 0] > centerline[-1, 1] > 1
    assert centerline[0, 0] < centerline[0, 1] < 1


def test_anode_blocks_rays_at_and_beyond_the_plane_even_with_zero_emission_depth():
    geometry = FanBeamGeometry(7, 5, 5, 70.0, 30.0, 100.0)
    heel = AnodeHeelEffect(45, 0.0, torch.tensor([0.0, 2.0]))
    expected = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    torch.testing.assert_close(heel.relative_fluence(geometry), expected, rtol=0, atol=0)


def test_unattenuated_field_and_flat_panel_solid_angle():
    geometry = FanBeamGeometry(7, 5, 5, 70.0, 30.0, 20.0, detector_offset=2.0)
    coefficients = torch.tensor([0.0, 0.0], dtype=torch.float64)
    heel = AnodeHeelEffect(90, 0.5, coefficients)
    coefficients[0] = 1000.0
    torch.testing.assert_close(heel.relative_fluence(geometry), torch.ones(5, 2), rtol=0, atol=0)
    geometric = replace(heel, include_geometric_falloff=True).relative_fluence(geometry)
    expected = torch.tensor([
        (100 / math.hypot(100, (pixel - 2) * 20 + 2)) ** 3 for pixel in range(5)
    ], dtype=torch.float32)
    torch.testing.assert_close(geometric, expected[:, None].expand_as(geometric))


@pytest.mark.parametrize(("changes", "message"), [
    ({"anode_angle_deg": 0}, "anode_angle_deg"),
    ({"anode_angle_deg": -91}, "anode_angle_deg"),
    ({"anode_angle_deg": math.nan}, "anode_angle_deg"),
    ({"emission_depth_mm": -0.01}, "emission_depth_mm"),
    ({"emission_depth_mm": math.inf}, "emission_depth_mm"),
    ({"attenuation_mm_inv": []}, "attenuation_mm_inv"),
    ({"attenuation_mm_inv": [[1.0]]}, "attenuation_mm_inv"),
    ({"attenuation_mm_inv": [1.0, math.nan]}, "attenuation_mm_inv"),
    ({"attenuation_mm_inv": [-1.0]}, "attenuation_mm_inv"),
    ({"attenuation_mm_inv": torch.tensor([1.0j])}, "attenuation_mm_inv"),
    ({"axis": "x"}, "axis"),
    ({"include_geometric_falloff": 1}, "include_geometric_falloff"),
])
def test_invalid_anode_field_configuration(changes, message):
    parameters = {"anode_angle_deg": 13, "emission_depth_mm": 0.1, "attenuation_mm_inv": (2.0,)}
    with pytest.raises(ValueError, match=message):
        AnodeHeelEffect(**(parameters | changes))


def test_anode_field_rejects_parallel_beam_axial_fan_and_overflow():
    fan = FanBeamGeometry(7, 5, 5, 70.0, 30.0, 15.0)
    with pytest.raises(ValueError, match="flat fan-beam or cone-beam"):
        AnodeHeelEffect(13, 0.2, (1.0,)).relative_fluence(ParallelBeamGeometry(7, 5, 5))
    with pytest.raises(ValueError, match="axis='v'"):
        AnodeHeelEffect(13, 0.2, (1.0,), axis="v").relative_fluence(fan)
    with pytest.raises(ValueError, match="finite float32"):
        AnodeHeelEffect(13, 1.0, (1000.0,)).relative_fluence(fan)
