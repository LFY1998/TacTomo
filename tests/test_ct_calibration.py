import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    FlatFieldCalibration,
    ParallelBeamGeometry,
    PhotonCountingDetector,
    SpectralCT,
    XRaySpectrum,
    fit_spectral_response,
)


def _device(name, *, ct=False):
    if name == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        if ct:
            pytest.importorskip("cupy")
    return torch.device(name)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("gain", [1.0, 2.35])
def test_measured_flat_dark_and_scatter_preserve_all_inverse_paths(device, gain):
    device = _device(device, ct=True)
    spectrum = XRaySpectrum(torch.tensor([40.0, 80.0]), torch.tensor([[850.0, 150.0], [200.0, 800.0]]))
    model = SpectralCT(
        ParallelBeamGeometry((5, 7), 12, 11),
        spectrum=spectrum,
        attenuation_mm_inv=torch.tensor([[0.02683, 0.01837], [0.10, 0.040]]),
        detector=PhotonCountingDetector(dark_offset=4.0, gain=gain),
        execution=ExecutionConfig(device=device, differentiable=True),
    )
    scene = torch.zeros(1, 2, 5, 7, device=device)
    scene[:, 0, 1:4, 2:5] = 0.8
    scene[:, 1, 2:5, 5:7] = 0.3
    simulated = model.simulate(scene)
    pixel_gain = torch.linspace(0.45, 1.8, 22, device=device).reshape(2, 1, 1, 11)
    dark = torch.linspace(50.0, 160.0, 11, device=device)
    scatter = torch.linspace(3.0, 20.0, 11, device=device)
    flat = (model.air_scan() - 4.0) * pixel_gain + dark
    raw = ((simulated - 4.0) * pixel_gain + dark + scatter).requires_grad_()
    calibration = FlatFieldCalibration(flat=flat, dark=dark)
    compare = [
        (model.line_integrals, {}),
        (model.reconstruct, {}),
        (model.material_equivalent_paths, {"material_index": 0, "max_path_mm": 35.0}),
        (model.decompose_material_paths, {}),
        (model.reconstruct_materials, {}),
    ]
    for operation, options in compare:
        reference = operation(simulated, **options)
        result = operation(raw, scatter=scatter, calibration=calibration, **options)
        torch.testing.assert_close(result, reference, atol=2e-4, rtol=2e-4)
    value = model.line_integrals(raw, scatter=scatter, calibration=calibration)
    gradient, = torch.autograd.grad(value.sum(), raw)
    torch.testing.assert_close(gradient, -(raw - dark - scatter).reciprocal())


def test_calibration_requires_positive_measured_open_beam_signal():
    model = SpectralCT(
        ParallelBeamGeometry(2, 4, 5),
        spectrum=XRaySpectrum(np.array([40.0]), np.array([[120.0]])),
        attenuation_mm_inv=np.array([[0.02683]]),
        execution=ExecutionConfig(device="cpu", output="numpy"),
    )
    raw = model(np.ones((1, 1, 2, 2)))
    flat = np.array([120, 120, 1, 120, 120])
    with pytest.raises(ValueError, match="positive and finite"):
        model.line_integrals(raw, calibration=FlatFieldCalibration(flat, dark=2.0))


@pytest.mark.parametrize("execution_device", ["cpu", "cuda"])
def test_spectral_response_fit_recovers_multichannel_mixture_on_held_out_paths(execution_device):
    device = _device(execution_device, ct=True)
    attenuation = np.array([[0.05, 0.025, 0.02, 0.015], [0.18, 0.10, 0.24, 0.075]])
    candidates = np.array([[7.0, 2.0, 1.0, 0.5], [0.5, 3.0, 5.0, 1.5], [0.5, 1.0, 2.0, 7.0]])
    mixture = np.array([[[0.65, 0.25, 0.10], [0.2, 0.7, 0.1]], [[0.1, 0.25, 0.65], [0.0, 0.2, 0.8]]])
    truth = mixture @ (candidates / candidates.sum(-1, keepdims=True))
    measured_paths = np.array([[0, 0], [10, 0], [35, 0], [70, 0], [0, 2], [0, 8], [0, 18], [15, 5], [40, 12]])
    standards = np.exp(-measured_paths @ attenuation)
    measured = np.einsum("ne,ske->nsk", standards, truth)
    fitted = fit_spectral_response(
        torch.as_tensor(measured_paths, device=device),
        attenuation,
        measured,
        candidate_spectra=candidates,
        sample_weights=np.arange(1, len(measured_paths) + 1),
    ).cpu().numpy()
    np.testing.assert_allclose(fitted.sum(-1), 1, atol=1e-13)
    np.testing.assert_allclose(fitted, truth, atol=1e-7, rtol=1e-7)
    held_out_paths = np.array([[23, 4], [62, 20], [110, 0]])
    holdout = np.exp(-held_out_paths @ attenuation)
    reference = np.einsum("ne,ske->nsk", holdout, truth)
    np.testing.assert_allclose(
        np.einsum("ne,ske->nsk", holdout, fitted), reference, atol=1e-8,
    )
    open_beam_counts = np.array([[230.0, 30.0], [310.0, 50.0]])
    detected_weights = fitted * open_beam_counts[..., None]
    photons = detected_weights.sum(axis=1)
    scanner = SpectralCT(
        ParallelBeamGeometry((120, 1), 3, 1),
        spectrum=XRaySpectrum(np.array([25.0, 40.0, 65.0, 95.0]), photons),
        attenuation_mm_inv=attenuation,
        detector=PhotonCountingDetector(detected_weights / photons[:, None, :]),
        execution=ExecutionConfig(device=device),
    )
    fractions = torch.as_tensor(held_out_paths / 120, device=device)[..., None, None].expand(-1, -1, 120, 1)
    counts = scanner.simulate(fractions)[..., 0, 0].cpu().numpy()
    np.testing.assert_allclose(counts, reference * open_beam_counts, rtol=1e-5, atol=1e-4)


def test_spectral_response_fit_constrains_solution_and_validates_weights():
    fitted = fit_spectral_response(
        np.array([[0.0], [20.0], [40.0]]),
        np.array([[0.03, 0.05]]),
        np.array([1.0, 1.0, 1.0]),
    )
    torch.testing.assert_close(fitted, torch.tensor([1.0, 0.0], dtype=torch.float64))
    with pytest.raises(ValueError, match="at least one positive"):
        fit_spectral_response(
            np.array([[0.0], [20.0]]), np.array([[0.03, 0.05]]),
            np.array([1.0, 0.55]), sample_weights=np.zeros(2),
        )
