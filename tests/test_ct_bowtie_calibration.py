import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    AnodeHeelEffect,
    BowtieFilter,
    CTSimulator,
    FanBeamGeometry,
    PhotonCountingDetector,
    SpectralCT,
    XRayFilter,
    XRaySpectrum,
    fit_bowtie_profiles,
)


@pytest.mark.parametrize("angular_spectra", [False, True])
def test_two_material_calibration_recovers_paths_with_boundaries(angular_spectra):
    angles = np.array([-24.0, -10.0, 2.0, 12.0, 27.0])
    paths = np.array([[16.2, 0.0], [2.3, 6.7], [1.4, 1.8], [0.0, 3.0], [18.6, 16.4]])
    attenuation = np.array([[0.66, 0.31, 0.13, 0.085], [0.16, 0.073, 0.057, 0.046]])
    weights = np.array([[0.60, 0.35, 0.05, 0.0], [0.15, 0.25, 0.45, 0.15], [0.0, 0.10, 0.35, 0.55]])
    if angular_spectra:
        factor = np.exp(angles[:, None] * np.array([0.03, 0.02, 0.005, 0.0004]))
        weights = weights[None, ...] * factor[:, None, :]
    transmission = (weights * np.exp(-(paths @ attenuation)[:, None, :])).sum(-1) / weights.sum(-1)
    result = fit_bowtie_profiles(angles, transmission, attenuation, weights)
    actual = np.array([layer.ray_lengths_mm for layer in result.filters]).T
    np.testing.assert_allclose(actual, paths, atol=2e-5, rtol=1e-6)
    np.testing.assert_allclose(result.predicted_transmissions, transmission, atol=1e-8)
    assert result.transmission_rmse < 1e-8
    assert result.maximum_open_beam_condition_number > 1


def test_calibration_converges_when_one_material_is_active_at_zero():
    angles = (-12.0, 0.0, 12.0)
    mu = np.array([[0.4, 0.14, 0.055], [0.13, 0.082, 0.044]])
    weights = np.array([[0.70, 0.25, 0.05], [0.04, 0.26, 0.70], [0.11, 0.18, 0.71]])
    impossible = np.exp(-np.array([3.8, -1.4]) @ mu) @ weights.T
    measured = np.broadcast_to(impossible, (len(angles), len(impossible))).copy()
    result = fit_bowtie_profiles(angles, measured, mu, weights)
    length = np.asarray(result.filters[0].ray_lengths_mm)
    np.testing.assert_allclose(result.filters[1].ray_lengths_mm, 0, atol=1e-7)
    candidates = np.arange(0.0, 8.0, 0.0005)
    predicted = np.exp(-candidates[:, None] * mu[0]) @ weights.T
    closest = candidates[np.argmin(((np.log(predicted) - np.log(impossible)) ** 2).sum(-1))]
    np.testing.assert_allclose(length, closest, atol=0.0003)
    with pytest.raises(ValueError, match="distinguish all filter materials"):
        fit_bowtie_profiles(angles, measured, mu, np.broadcast_to(weights[0], weights.shape).copy())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_numerical_fit_does_not_regularize_away_a_resolvable_material(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    angles = np.linspace(-25, 25, 5)
    paths = np.array([[5.0, 0.0], [3.0, 2.0], [2.0, 5.0], [0.0, 8.0], [18.0, 14.0]])
    al = np.array([0.3, 0.14, 0.081])
    mu = np.stack((al, 0.7 * al + 0.01 * np.array([0.2, 0.08, 0.06])))
    weights = np.array([[0.60, 0.30, 0.10], [0.30, 0.30, 0.40], [0.10, 0.30, 0.60]])
    exact = torch.as_tensor(np.exp(-(paths @ mu)) @ weights.T, device=device)
    fit = fit_bowtie_profiles(angles, exact, mu, weights)
    fitted = np.array([layer.ray_lengths_mm for layer in fit.filters]).T
    assert fit.maximum_open_beam_condition_number > 30_000
    np.testing.assert_allclose(fitted, paths, atol=1e-7, rtol=1e-8)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_stacked_bowties_heel_and_uniform_layer_share_one_air_calibration_and_gradient(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    geometry = FanBeamGeometry((5, 6), 5, 7, 25.0, 15.0, 2.0, detector_offset=0.43, pixel_size=0.9)
    execution = ExecutionConfig(device=device, differentiable=True)
    energy = np.array([25.0, 45.0, 70.0])
    photons = np.array([[67.0, 30.0, 6.0], [8.0, 38.0, 55.0]])
    layers = (
        BowtieFilter((-15.0, 0.0, 18.0), (12.0, 1.5, 9.8), (0.3, 0.14, 0.08)),
        XRayFilter(np.array([2.0, 0.65, 0.17]), 0.15),
        BowtieFilter((-13.0, 0.0, 13.0), (4.0, 0.9, 3.1), (0.14, 0.083, 0.058)),
    )
    mu = torch.tensor([[0.23, 0.10, 0.065]], device=device)
    heel_coefficients = np.array([18.0, 8.0, 4.0])
    scanner = SpectralCT(
        geometry, spectrum=XRaySpectrum(energy, photons, layers, field=AnodeHeelEffect(23, 0.002, heel_coefficients)),
        detector=PhotonCountingDetector(), attenuation_mm_inv=mu, execution=execution, ray_chunk_size=6,
    )
    fan = np.arctan(((np.arange(7) - 3) * geometry.detector_spacing + geometry.detector_offset) / 40.0)
    angle = np.rad2deg(fan)
    path_al = np.interp(angle, [-15, 0, 18], [12, 1.5, 9.8])
    path_pmma = np.interp(angle, [-13, 0, 13], [4, 0.9, 3.1])
    relative_heel_path = 0.002 * (1 / np.sin(np.deg2rad(23) + fan) - 1 / np.sin(np.deg2rad(23)))
    optical = (
        path_al[:, None] * np.array([0.3, 0.14, 0.08])
        + path_pmma[:, None] * np.array([0.14, 0.083, 0.058])
        + 0.15 * np.array([2.0, 0.65, 0.17]) + relative_heel_path[:, None] * heel_coefficients
    )
    incident = torch.as_tensor(photons[:, None, :] * np.exp(-optical), dtype=torch.float32, device=device)
    air = incident.sum(-1)[None, :, None, None, :]
    torch.testing.assert_close(scanner.air_scan(), air)
    image = torch.full((1, 1, 5, 6), 0.62, device=device, requires_grad=True)
    paths = CTSimulator(geometry, execution=execution).project(image)[0, 0]
    reference = (incident[:, None, :, :] * torch.exp(-paths[..., None] * mu)).sum(-1)[None, :, None, :, :]
    measured = scanner.simulate(image)
    torch.testing.assert_close(measured, reference, atol=1e-5, rtol=3e-6)
    actual_grad, = torch.autograd.grad(measured.square().mean(), image)
    ref_grad, = torch.autograd.grad(reference.square().mean(), image)
    torch.testing.assert_close(actual_grad, ref_grad, atol=3e-5, rtol=3e-6)
