"""Independent raw-count spectral covariance and material path checks."""

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    FlatFieldCalibration,
    ParallelBeamGeometry,
    PhotonCountingDetector,
    PulsePileup,
    SpectralCT,
    XRaySpectrum,
)


@pytest.fixture(params=("cpu", "cuda"))
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


def to_measurements(channel_last):
    batches, views, detectors, _ = channel_last.shape
    return channel_last.movedim(-1, 1).reshape(batches, 2, 2, views, detectors)


@pytest.mark.parametrize("spatial", (False, True))
def test_count_covariance_matches_closed_form_two_energy_gls(device, spatial):
    attenuation = torch.tensor([[0.027, 0.014], [0.051, 0.019]], dtype=torch.float64, device=device)
    photons = torch.tensor([[1000, 700], [650, 1400]], dtype=torch.float64, device=device)
    response = torch.tensor([[0.75, 0.20], [0.20, 0.70]], dtype=torch.float64, device=device)
    field = torch.tensor([[1.0, 0.8], [0.75, 1.2], [1.12, 0.92]], dtype=torch.float64, device=device)
    matrix = (photons[:, None, :] * response).reshape(4, 2)
    if spatial:
        matrix = matrix * field[:, None, :]
    else:
        matrix = matrix.expand(3, -1, -1)
    gain = torch.tensor([[0.8, 1.3, 1.1, 1.5], [0.5, 0.9, 1.4, 0.7], [1.2, 1.1, 0.85, 0.6]],
                        dtype=torch.float64, device=device)
    design = gain.unsqueeze(-1) * matrix
    dark = torch.arange(12, dtype=torch.float64, device=device).reshape(1, 1, 3, 4) + 17
    scatter = torch.arange(24, dtype=torch.float64, device=device).reshape(1, 2, 3, 4) * 0.11 + 25
    flat = (design.sum(-1) + dark).expand(1, 1, 3, 4)
    random = np.random.default_rng(811)
    paths = torch.as_tensor(random.uniform(5, 14, (2, 2, 3, 2)), device=device)
    perturbation = torch.as_tensor(random.normal(0, 4, (2, 2, 3, 4)), device=device)
    native = (design @ torch.exp(-paths @ attenuation).unsqueeze(-1)).squeeze(-1)
    readings = to_measurements(native + perturbation + scatter + dark).contiguous().requires_grad_()

    chol = torch.tensor([[10, 0, 0, 0], [-6, 9, 0, 0], [2, 0, 6, 0], [7, -1, 2, 20]],
                        dtype=torch.float64, device=device)
    covariance = chol @ chol.mT
    if spatial:
        extra = torch.tensor([[1.2, 0.7, 1.5, 0.8], [1., 1., 1., 1.], [1.5, 0.8, 0.7, 1.8]],
                             dtype=torch.float64, device=device)
        covariance = covariance * extra.unsqueeze(-1) * extra.unsqueeze(-2)

    observed = readings.reshape(2, 4, 2, 3).movedim(1, -1) - scatter - dark
    weighted_transpose = torch.linalg.solve(covariance, design).mT
    transmission = torch.linalg.solve(weighted_transpose @ design, weighted_transpose @ observed.unsqueeze(-1))
    exact = (-transmission.squeeze(-1).log() @ torch.linalg.inv(attenuation)).movedim(-1, 1)
    assert exact.min() > 0
    model = SpectralCT(
        ParallelBeamGeometry((3, 3), 2, 3, pixel_size=1.0),
        spectrum=XRaySpectrum(torch.tensor([40., 80.]), photons, field=field if spatial else None),
        attenuation_mm_inv=attenuation, detector=PhotonCountingDetector(response=response),
        execution=ExecutionConfig(device=device, differentiable=True), ray_chunk_size=2,
    )
    calibration = FlatFieldCalibration(flat=to_measurements(flat), dark=to_measurements(dark))
    actual = model.decompose_material_paths(
        readings, count_covariance=covariance, scatter=to_measurements(scatter), calibration=calibration, iterations=15,
    )
    torch.testing.assert_close(actual.double(), exact, atol=2e-4, rtol=3e-5)
    probe = torch.as_tensor(random.normal(size=exact.shape), device=device)
    actual_gradient, = torch.autograd.grad((actual * probe).sum(), readings)
    expected_gradient, = torch.autograd.grad((exact * probe).sum(), readings)
    torch.testing.assert_close(actual_gradient, expected_gradient, atol=5e-5, rtol=2e-3)


def test_count_covariance_validation_and_detector_gain(device):
    model = SpectralCT(
        ParallelBeamGeometry((1, 1), 1, 1, pixel_size=5.0),
        spectrum=XRaySpectrum(torch.tensor([45., 80.]), torch.tensor([[1800., 1000.]])),
        attenuation_mm_inv=torch.tensor([[0.04, 0.018]]),
        detector=PhotonCountingDetector(response=torch.eye(2), gain=3.0, dark_offset=-10),
        execution=ExecutionConfig(device=device),
    )
    data = model.simulate(torch.full((1, 1, 1, 1), 2.0, device=device))
    covariance = torch.tensor([[30., 3.], [3., 14.]], device=device)
    expected = torch.full((1, 1, 1, 1), 10., device=device)
    torch.testing.assert_close(model.decompose_material_paths(data, count_covariance=covariance), expected)
    for bad, message in (
        (torch.eye(2).repeat(3, 2, 1, 1), "broadcast"),
        (torch.eye(3), "shape"),
        (torch.tensor([[1., 0.], [0.1, 1.]]), "symmetric"),
        (torch.tensor([[1., 2.], [2., 1.]]), "positive definite"),
    ):
        with pytest.raises(ValueError, match=message):
            model.decompose_material_paths(data, count_covariance=bad)


def test_covariance_fit_uses_nonlinear_readout_model(device):
    model = SpectralCT(
        ParallelBeamGeometry((1, 1), 1, 1, pixel_size=5.0),
        spectrum=XRaySpectrum(torch.tensor([40., 70.]), torch.tensor([[1800., 1400.]])),
        attenuation_mm_inv=torch.tensor([[0.033, 0.018], [0.055, 0.023]]),
        detector=PhotonCountingDetector(pileup=PulsePileup(
            dead_time_s=1e-7, exposure_time_s=0.01, energy_thresholds_kev=(20., 55.),
        )),
        execution=ExecutionConfig(device=device),
    )
    material = torch.tensor([[[[1.3]], [[2.2]]]], device=device)
    counts = model.simulate(material)
    fitted = model.decompose_material_paths(counts, count_covariance=torch.eye(2), iterations=18)
    torch.testing.assert_close(fitted, material * 5, atol=8e-4, rtol=8e-5)


def test_count_covariance_projects_a_material_out_at_zero(device):
    photons = torch.tensor([[1000., 2000.], [1600., 1200.]], device=device)
    covariance = torch.tensor([[200., 220.], [220., 700.]], device=device)
    model = SpectralCT(
        ParallelBeamGeometry((1, 1), 1, 1, pixel_size=1.),
        spectrum=XRaySpectrum(torch.tensor([40., 80.]), photons),
        attenuation_mm_inv=torch.tensor([[0.04, 0.], [0., 0.025]]), detector=PhotonCountingDetector(),
        execution=ExecutionConfig(device=device),
    )
    observed = photons @ photons.new_tensor([1.05, 0.5])
    weighted_column = torch.linalg.solve(covariance, photons[:, 1])
    transmission = weighted_column @ (observed - photons[:, 0]) / (weighted_column @ photons[:, 1])
    expected = torch.stack((transmission * 0, -transmission.log() / 0.025))
    fitted = model.decompose_material_paths(observed.reshape(1, 2, 1, 1, 1), count_covariance=covariance)
    torch.testing.assert_close(fitted.flatten(), expected, rtol=2e-5, atol=2e-5)
