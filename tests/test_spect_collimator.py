import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.spect import ParallelHoleCollimator, ParallelHoleGeometry, ParallelHoleSPECT


@pytest.mark.parametrize(
    ("collimator", "response"),
    [(None, (0.15, 0.6, 0.25)), (ParallelHoleCollimator(2.0, 30.0), None)],
)
def test_spect_composes_with_torch_func_and_double_backward(device, collimator, response):
    geometry = ParallelHoleGeometry((4, 4), 12, 1.0, (0.0, 0.7, 1.4), orbit_radius_mm=(18, 21, 19))
    model = ParallelHoleSPECT(
        geometry, layout="HW", collimator=collimator, detector_response=response,
        execution=ExecutionConfig(device=device, differentiable=True),
    )
    rng = torch.Generator().manual_seed(102)
    image = torch.randn(geometry.image_shape, generator=rng).to(device).requires_grad_()
    tangent = torch.randn(geometry.image_shape, generator=rng).to(device)
    predicted, jvp = torch.func.jvp(model, (image,), (tangent,))
    torch.testing.assert_close(jvp, model(tangent), atol=3e-6, rtol=3e-5)
    packed = torch.stack((image, tangent))
    torch.testing.assert_close(torch.func.vmap(model)(packed), torch.stack((predicted, jvp)), atol=3e-6, rtol=3e-5)
    (gradient,) = torch.autograd.grad(model(image).square().sum(), image, create_graph=True)
    (hessian_vector,) = torch.autograd.grad((gradient * tangent).sum(), image)
    torch.testing.assert_close(hessian_vector, 2 * model.adjoint(jvp), atol=3e-6, rtol=3e-5)


def test_nonnegative_simulation_can_be_used_directly_by_mlem(device):
    geometry = ParallelHoleGeometry((12, 12), 48, 1.0, (0.0, 0.5, 1.2), orbit_radius_mm=15)
    model = ParallelHoleSPECT(
        geometry, layout="HW", collimator=ParallelHoleCollimator(1.4, 34.0),
        execution=ExecutionConfig(device=device),
    )
    image = torch.zeros(geometry.image_shape, device=device)
    image[3:6, 4:7] = 2.0
    data = model(image)
    assert (data >= 0).all() and (data == 0).any()
    reconstruction = model.reconstruct(data, iterations=3)
    assert torch.isfinite(reconstruction).all() and (reconstruction >= 0).all()


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return torch.device(request.param)


def _collimator():
    return ParallelHoleCollimator(1.45, 12.0, intrinsic_fwhm_mm=1.1, crystal_gap_mm=0.9, depth_step_mm=0.25)


def _bin_probabilities(geometry, collimator, distance, ray_position=0.0):
    # The ideal transverse ray coordinates do not magnify in parallel-hole SPECT.
    geometric = collimator.hole_diameter_mm * (
        collimator.hole_length_mm + collimator.crystal_gap_mm + distance
    ) / collimator.hole_length_mm
    sigma = math.hypot(geometric, collimator.intrinsic_fwhm_mm) / (2 * math.sqrt(2 * math.log(2)))
    pitch = geometry.detector_spacing
    edges = (np.arange(geometry.n_detectors + 1) - geometry.n_detectors / 2) * pitch + geometry.detector_offset
    return 0.5 * np.diff([math.erf((edge - ray_position) / (math.sqrt(2) * sigma)) for edge in edges])


def test_non_circular_orbit_uses_signed_emission_depth_and_bin_integrated_resolution(device):
    geometry = ParallelHoleGeometry(
        (1, 3), 49, 1.0, (0.0, math.pi), pixel_spacing=(1.0, 4.0), rays_per_bin=1,
        dwell_time=(1.4, 2.1), detector_efficiency=0.7, orbit_radius_mm=(11.0, 17.0),
    )
    collimator = _collimator()
    scanner = ParallelHoleSPECT(geometry, collimator=collimator, execution=ExecutionConfig(device=device))
    sources = torch.eye(3, device=device).reshape(3, 1, 1, 3)
    observed = scanner.simulate(sources)[:, 0]

    # Each pixel lies on the center ray for both views; the intersected
    # segment midpoint is x, viewed from +X first and -X second.
    expected = np.asarray([
        [0.98 * _bin_probabilities(geometry, collimator, 11.0 - x),
         1.47 * _bin_probabilities(geometry, collimator, 17.0 + x)]
        for x in (-4.0, 0.0, 4.0)
    ])
    torch.testing.assert_close(observed, observed.new_tensor(expected), rtol=2e-5, atol=8e-7)
    torch.testing.assert_close(observed.sum(-1), observed.new_tensor([[0.98, 1.47]]).expand(3, 2))


@pytest.mark.parametrize("measured_response", [None, (0.15, 0.2, 0.65)])
def test_subray_location_sets_response_centroid_on_shifted_detector(device, measured_response):
    geometry = ParallelHoleGeometry(
        (1, 1), 19, 2.0, (0.0,), detector_offset=-0.5, orbit_radius_mm=14.0, rays_per_bin=2,
    )
    collimator = _collimator()
    scanner = ParallelHoleSPECT(
        geometry, layout="HW", collimator=collimator, detector_response=measured_response,
        execution=ExecutionConfig(device=device),
    )
    observed = scanner(torch.ones((1, 1), device=device))[0]
    # The nominal center of the active detector cell is -0.5, but only
    # its subray through u=0 intersects the emitting pixel.
    expected = _bin_probabilities(geometry, collimator, 14.0, ray_position=0.0)
    if measured_response is not None:
        negative, centered, positive = measured_response
        expected = (
            negative * np.pad(expected[1:], (0, 1)) + centered * expected + positive * np.pad(expected[:-1], (1, 0))
        )
    torch.testing.assert_close(observed, observed.new_tensor(expected), rtol=2e-5, atol=8e-7)
    torch.testing.assert_close(observed.sum(), observed.new_tensor(1.0))


def test_depth_interpolation_mixes_two_detector_profiles_at_the_clipped_segment_midpoint(device):
    geometry = ParallelHoleGeometry(
        (1, 1), 31, 1.0, (0.0,), pixel_spacing=(1.0, 4.0), orbit_radius_mm=1.0, rays_per_bin=1,
    )
    collimator = replace(_collimator(), depth_step_mm=4.0)
    attenuation = 0.38
    scanner = ParallelHoleSPECT(
        geometry, layout="HW", collimator=collimator, attenuation=attenuation, execution=ExecutionConfig(device=device),
    )
    counts = scanner(torch.ones((1, 1), device=device))[0]
    # The detector at x=1 clips the segment to [-2,1]. Its midpoint is
    # 1.5 mm from the detector, halfway between the 0 and 3 mm depth knots.
    weight = -math.expm1(-3 * attenuation) / (4 * attenuation)
    expected = 0.5 * weight * (
        _bin_probabilities(geometry, collimator, 0) + _bin_probabilities(geometry, collimator, 3)
    )
    torch.testing.assert_close(counts, counts.new_tensor(expected), rtol=2e-5, atol=8e-7)


@pytest.mark.parametrize("blurred", [False, True])
def test_orbit_plane_clips_emitting_and_attenuating_segments(device, blurred):
    geometry = ParallelHoleGeometry(
        (1, 3), 31, 1.0, (0.0, math.pi), pixel_spacing=(1.0, 2.0), rays_per_bin=1, orbit_radius_mm=(0.5, 1.5),
    )
    mu_left, mu_middle, mu_right = 0.31, 0.49, 0.9
    scanner = ParallelHoleSPECT(
        geometry, attenuation=np.array([[mu_left, mu_middle, mu_right]]),
        collimator=_collimator() if blurred else None, execution=ExecutionConfig(device=device),
    )
    sources = torch.eye(3, device=device).reshape(3, 1, 1, 3)

    def survival(length, mu):
        return -math.expm1(-length * mu) / mu

    # Intersect x∈[-3,3] with x≤0.5 first and x≥-1.5 second.
    # Photon survival stops at each detector plane, including the cut pixel.
    expected = 0.5 * np.array([
        [survival(2, mu_left) * math.exp(-1.5 * mu_middle), survival(0.5, mu_left)],
        [survival(1.5, mu_middle), survival(2, mu_middle) * math.exp(-0.5 * mu_left)],
        [0.0, survival(2, mu_right) * math.exp(-2.0 * mu_middle - 0.5 * mu_left)],
    ])
    observed = scanner(sources)[:, 0].sum(-1)
    torch.testing.assert_close(observed, observed.new_tensor(expected), rtol=2e-6, atol=2e-7)


def test_detector_edges_truncate_mass_and_collect_tails_from_outside_rays(device):
    wide = ParallelHoleGeometry((7, 1), 41, 1.0, (0.0,), rays_per_bin=1, orbit_radius_mm=22.0)
    narrow = replace(wide, n_detectors=3)
    execution = ExecutionConfig(device=device)
    collimator = _collimator()
    wide_scanner = ParallelHoleSPECT(wide, collimator=collimator, execution=execution)
    narrow_scanner = ParallelHoleSPECT(narrow, collimator=collimator, execution=execution)
    points = torch.zeros((2, 1, 7, 1), device=device)
    points[0, 0, 4, 0] = 1  # Ideal ray u=1 reaches the last acquired detector cell.
    points[1, 0, 5, 0] = 1  # Ideal ray u=2 is beyond the narrow detector.
    reference = wide_scanner(points)
    observed = narrow_scanner(points)
    torch.testing.assert_close(reference.sum(-1), torch.ones_like(reference[..., 0]), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(observed, reference[..., 19:22], atol=1e-6, rtol=1e-6)
    mass = observed.sum(-1).flatten()
    assert 0 < mass[1] < mass[0] < 0.9


def test_depth_dependent_response_has_a_matched_adjoint_under_autocast(device):
    geometry = ParallelHoleGeometry(
        (3, 5), 11, 0.76, (0.18, 1.02, 2.7, 4.2), pixel_spacing=(0.8, 1.15), detector_offset=0.51,
        orbit_radius_mm=(10.0, 16.3, 9.7, 14.1), rays_per_bin=3,
    )
    scanner = ParallelHoleSPECT(
        geometry, collimator=_collimator(), attenuation=np.linspace(0.0, 0.25, num=15).reshape(3, 5),
        execution=ExecutionConfig(device="cpu", differentiable=True),
    ).to(device)
    rng = torch.Generator().manual_seed(5524)
    activity = torch.randn((2, 3, 5, 3), generator=rng).transpose(-2, -1).to(device).requires_grad_()
    probe = torch.randn((2, 3, *geometry.measurement_shape), generator=rng).to(device)
    with torch.autocast(device.type, dtype=torch.float16 if device.type == "cuda" else torch.bfloat16):
        forward, adjoint = scanner(activity), scanner.adjoint(probe)
        objective = (forward * probe).sum()
    assert forward.dtype == adjoint.dtype == torch.float32
    torch.testing.assert_close(objective, (activity * adjoint).sum(), atol=3e-6, rtol=3e-5)
    gradient, = torch.autograd.grad(objective, activity)
    torch.testing.assert_close(gradient, adjoint, atol=3e-6, rtol=3e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_direct_cuda_calibration_matches_cpu_with_attenuation_and_depth_response():
    geometry = ParallelHoleGeometry(
        (9, 7), 13, 0.8, (0.0, 0.37, math.pi / 2, 2.7, 4.2), pixel_spacing=(0.9, 1.15),
        detector_offset=(-0.5, 0.2, 0.6, -0.3, 1.1), orbit_radius_mm=(16, 19, 3, 17, 20), rays_per_bin=3,
    )
    pixels = math.prod(geometry.image_shape)
    attenuation = torch.linspace(0, 0.25, steps=pixels).reshape(geometry.image_shape)
    response = torch.tensor([0.15, 0.4, 0.45])
    activity = torch.linspace(1 / pixels, 1, steps=pixels).reshape(geometry.image_shape)
    probe = torch.linspace(-1, 1, steps=math.prod(geometry.measurement_shape)).reshape(geometry.measurement_shape)
    options = dict(layout="HW", collimator=_collimator())
    cpu = ParallelHoleSPECT(
        geometry, **options, attenuation=attenuation, detector_response=response,
        execution=ExecutionConfig(device="cpu"),
    )
    cuda = ParallelHoleSPECT(
        geometry, **options, attenuation=attenuation.cuda(), detector_response=response.cuda(),
        execution=ExecutionConfig(device="cuda"),
    )
    torch.testing.assert_close(cuda.simulate(activity.cuda()).cpu(), cpu.simulate(activity), rtol=2e-6, atol=5e-7)
    torch.testing.assert_close(cuda.adjoint(probe.cuda()).cpu(), cpu.adjoint(probe), rtol=2e-6, atol=5e-7)


@pytest.mark.parametrize("radius", [0.0, -2.0, math.inf, math.nan, True, (10.0,), (10.0, -0.5)])
def test_rejects_invalid_orbit_radii(radius):
    with pytest.raises(ValueError, match="orbit_radius_mm"):
        ParallelHoleGeometry((2, 3), 9, 1.0, (0.0, math.pi), orbit_radius_mm=radius)


@pytest.mark.parametrize(("name", "value"), [
    ("hole_diameter_mm", 0), ("hole_length_mm", -1), ("intrinsic_fwhm_mm", -0.1), ("crystal_gap_mm", math.inf),
    ("crystal_gap_mm", -0.5), ("depth_step_mm", 0), ("depth_step_mm", math.nan),
])
def test_rejects_invalid_collimator_dimensions(name, value):
    with pytest.raises(ValueError, match=name):
        replace(_collimator(), **{name: value})


def test_collimator_requires_orbit_radius_and_accepts_constant_orbit_as_a_scalar():
    geometry = ParallelHoleGeometry((1, 2), 11, 1.0, (0.0, math.pi / 2))
    collimator = _collimator()
    with pytest.raises(ValueError, match="orbit_radius_mm"):
        ParallelHoleSPECT(geometry, collimator=collimator)
    execution = ExecutionConfig(device="cpu")
    scalar = ParallelHoleSPECT(replace(geometry, orbit_radius_mm=14.0), collimator=collimator, execution=execution)
    pair = ParallelHoleSPECT(replace(geometry, orbit_radius_mm=(14.0, 14.0)), collimator=collimator, execution=execution)
    source = torch.tensor([[[[0.6, 0.2]]]])
    torch.testing.assert_close(scalar(source), pair(source), rtol=0, atol=0)
