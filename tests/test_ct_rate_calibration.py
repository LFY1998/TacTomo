import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    CTSimulator,
    FlatFieldCalibration,
    ParallelBeamGeometry,
    PhotonCountingDetector,
    RateDependentResponse,
    RedistributionScatter,
    ScatterTransition,
    SpectralCT,
    XRaySpectrum,
    fit_rate_dependent_response,
)


KNOTS = np.array([50_000, 250_000, 700_000], dtype=np.float64)
TABLE = np.array([
    [[0.82, 0.13, 0.02], [0.08, 0.68, 0.08], [0.01, 0.10, 0.84]],
    [[0.75, 0.16, 0.09], [0.10, 0.63, 0.12], [0.02, 0.11, 0.70]],
    [[0.61, 0.20, 0.16], [0.12, 0.51, 0.14], [0.03, 0.13, 0.62]],
])


def _numpy_readout(absorbed, dead_time):
    result = []
    for spectrum in absorbed.reshape(-1, TABLE.shape[-1]):
        rate = spectrum.sum()
        weights = np.array([
            np.interp(rate, KNOTS, curve) for curve in TABLE.reshape(len(KNOTS), -1).T
        ]).reshape(TABLE.shape[1:])
        result.append((weights @ spectrum) / (1 + rate * dead_time))
    return np.stack(result).reshape(*absorbed.shape[:-1], TABLE.shape[1])


def _execution(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return ExecutionConfig(device=device, differentiable=True)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_rate_table_fit_from_interpolated_calibration_transfers_to_new_spectra(device):
    execution = _execution(device)
    dead_time = 6.2e-7
    efficiency = torch.tensor([0.88, 0.92, 0.73])
    # No calibration exposures at the interior knot or at either endpoint.
    calibration_rates = [56_000, 110_000, 187_000, 402_000, 643_000]
    compositions = np.array([[0.76, 0.1, 0.14], [0.08, 0.8, 0.12], [0.07, 0.21, 0.72]])
    training = (np.array(calibration_rates)[:, None, None] * compositions).reshape(-1, 3)
    calibrated = fit_rate_dependent_response(
        KNOTS, torch.tensor(training, device=device), _numpy_readout(training, dead_time),
        (0.002, 0.004), dead_time_s=dead_time, efficiency=efficiency,
    )
    torch.testing.assert_close(calibrated.configuration.response.cpu(), torch.from_numpy(TABLE), atol=2e-12, rtol=1e-11)
    assert calibrated.weighted_rmse_hz < 1e-8
    assert calibrated.design_condition < 10

    requested_rates = np.array([[23_000, 104_000, 61_000], [109_000, 347_000, 290_000]])
    seconds = np.array([0.002, 0.004])
    scanner = SpectralCT(
        ParallelBeamGeometry(1, 1, 1),
        spectrum=XRaySpectrum(torch.tensor([40., 62., 89.]), torch.from_numpy(requested_rates * seconds[:, None])),
        attenuation_mm_inv=torch.tensor([[0.03, 0.025, 0.02]]),
        detector=PhotonCountingDetector(rate_response=calibrated.configuration), execution=execution,
    )
    expected = _numpy_readout(requested_rates * efficiency.numpy(), dead_time) * seconds[:, None]
    np.testing.assert_allclose(scanner.air_scan().reshape(expected.shape).cpu().numpy(), expected, rtol=4e-7)


def test_rate_table_calibration_projects_probabilities_and_rejects_unidentifiable_design():
    absorbed = (KNOTS[:, None, None] * np.eye(3)).reshape(-1, 3)
    measured = _numpy_readout(absorbed, 0)
    measured[2] *= 1.15
    fit = fit_rate_dependent_response(KNOTS, absorbed, measured, 0.002)
    assert fit.configuration.response.min() >= 0
    assert (fit.configuration.response.sum(dim=1) <= 1 + 1e-12).all()
    assert fit.weighted_rmse_hz > 0
    degenerate = np.repeat(KNOTS, 4)[:, None] * np.array([0.1, 0.7, 0.2])
    with pytest.raises(ValueError, match="distinguish all energies"):
        fit_rate_dependent_response(KNOTS, degenerate, _numpy_readout(degenerate, 0), 0.002)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_joint_material_inverse_for_nonlinear_response_with_external_flat_and_dark(device):
    execution = _execution(device)
    eta = np.array([0.92, 0.88, 0.8])
    exposures = np.array([0.002, 0.004])
    dead_time = 4.6e-7
    photons = np.array([[830, 390, 180], [230, 420, 640]], dtype=np.float32)
    attenuation = np.array([[0.027, 0.021, 0.017], [0.124, 0.062, 0.039]], dtype=np.float32)
    materials = np.array([[0.0, 0.0], [5.4, 9.2], [34.0, 4.1], [76.0, 10.8]])
    geometry = ParallelBeamGeometry((5, 6), n_angles=3, n_detectors=7)
    scanner = SpectralCT(
        geometry, spectrum=XRaySpectrum(torch.tensor([40., 62., 89.]), photons), attenuation_mm_inv=attenuation,
        detector=PhotonCountingDetector(rate_response=RateDependentResponse(
            tuple(KNOTS), TABLE, tuple(exposures), dead_time_s=dead_time, efficiency=eta,
        ), gain=1.3, dark_offset=6.0), execution=execution, ray_chunk_size=5,
    )
    absorbed = np.exp(-(materials @ attenuation))[:, None, :] * (photons * eta / exposures[:, None])
    expected_counts = _numpy_readout(absorbed, dead_time) * exposures[:, None]
    flat = torch.tensor(expected_counts[0] * 2.1 + 8.0, dtype=torch.float32, device=device)[None, :, :, None, None]
    synthetic = torch.tensor(expected_counts * 2.1 + 8.0, dtype=torch.float32, device=device)
    raw = synthetic[..., None, None].expand(-1, -1, -1, 3, 7).contiguous().requires_grad_()
    obtained = scanner.decompose_material_paths(raw, calibration=FlatFieldCalibration(flat=flat, dark=8.0))
    target = torch.tensor(materials, dtype=torch.float32, device=device)
    torch.testing.assert_close(obtained, target[:, :, None, None].expand_as(obtained), atol=2e-3, rtol=2e-4)
    gradient, = torch.autograd.grad(obtained[1, 0].mean(), raw)
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0

    phantom = torch.zeros((1, 2, 5, 6), device=device)
    phantom[:, 0, 1:4, 1:4] = 0.8
    phantom[:, 1, 2:4, 3:5] = 0.47
    linear = CTSimulator(geometry, execution=execution)
    target_image = linear.reconstruct(linear.project(phantom))
    torch.testing.assert_close(scanner.reconstruct_materials(scanner(phantom)), target_image, atol=3e-4, rtol=3e-4)


def test_redistributed_photons_contribute_to_absorbed_rate_and_bin_response():
    spectrum = XRaySpectrum(torch.tensor([40., 62., 89.]), torch.tensor([[0., 0., 550.]]))
    geometry = ParallelBeamGeometry(3, n_angles=1, n_detectors=1)
    eta = np.array([0.5, 0.75, 0.88])
    exposure, dead_time = 0.001, 6e-7
    detector = PhotonCountingDetector(rate_response=RateDependentResponse(
        tuple(KNOTS), TABLE, exposure, dead_time_s=dead_time, efficiency=eta,
    ), gain=1.7, dark_offset=4.0)
    options = dict(
        spectrum=spectrum, attenuation_mm_inv=torch.tensor([[0.7, 0.4, 0.2]]),
        detector=detector, execution=_execution("cpu"),
    )
    primary = SpectralCT(geometry, **options)
    scatter = RedistributionScatter((ScatterTransition(2, 0, 0.35),), 0.0)
    scanner = SpectralCT(geometry, **options, scatter=scatter)
    scene = torch.ones((1, 1, 3, 3), requires_grad=True)
    survival = np.exp(-0.6)
    absorbed = eta * 550 * np.array([0.35 * (1 - survival), 0, survival])
    expected = _numpy_readout(absorbed / exposure, dead_time) * exposure * 1.7 + 4
    observed = scanner.simulate(scene).flatten()
    torch.testing.assert_close(observed, torch.from_numpy(expected).float())
    torch.testing.assert_close(scanner.scatter_signal(scene), scanner(scene) - primary(scene), atol=1e-5, rtol=2e-6)
    assert scanner.sample(scene, generator=torch.Generator().manual_seed(56)).min() >= 4
    assert torch.autograd.grad(observed[0], scene)[0].isfinite().all()
