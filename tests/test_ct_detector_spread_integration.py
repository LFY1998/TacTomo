import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    ConeBeamGeometry,
    DetectorSpread,
    EnergyIntegratingDetector,
    FlatFieldCalibration,
    FocalSpot,
    GaussianScatter,
    ParallelBeamGeometry,
    PhotonCountingDetector,
    RedistributionScatter,
    ScatterTransition,
    SpectralCT,
    XRaySpectrum,
)


def _execution(device, differentiable=False):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        pytest.importorskip("cupy")
    return ExecutionConfig(device=device, differentiable=differentiable)


def _convolution_matrix(shape, kernel):
    """Zero-extended discrete convolution using independent explicit indices."""
    size = int(np.prod(shape))
    matrix = np.zeros((size, size), dtype=np.float32)
    center = np.asarray(kernel.shape) // 2
    for source in np.ndindex(shape):
        for index in np.ndindex(kernel.shape):
            target = np.asarray(source) + np.asarray(index) - center
            if np.all(target >= 0) and np.all(target < shape):
                row = np.ravel_multi_index(target, shape)
                column = np.ravel_multi_index(source, shape)
                matrix[row, column] = kernel[index] / kernel.sum()
    return matrix


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("volumetric", [False, True])
def test_detector_spread_applies_after_primary_and_scatter_and_before_gain_and_offset(device, volumetric):
    if volumetric:
        geometry = ConeBeamGeometry((5, 4, 3), 4, (7, 5), (1.0, 1.2), source_distance=30, detector_distance=16)
        pitch = geometry.detector_spacing
        panel = geometry.detector_size
        kernel = np.array([[0.00, 0.09, 0.01], [0.16, 0.49, 0.04], [0.02, 0.15, 0.04]])
        material_shape, layout = geometry.volume_size, "BCXYZ"
        scatter = RedistributionScatter((ScatterTransition(1, 0, 0.07),), sigma_mm=0.5)
        focus = FocalSpot.rectangle(0.8, height_mm=0.4, samples_u=3, samples_v=2)
    else:
        geometry = ParallelBeamGeometry((6, 5), 4, 7)
        pitch = geometry.detector_spacing
        panel = (geometry.n_detectors,)
        kernel = np.array([0.12, 0.60, 0.28])
        material_shape, layout = geometry.image_size, "BCHW"
        scatter = GaussianScatter(0.08, 0.6)
        focus = None

    energy = torch.tensor([32.0, 70.0])
    counts = torch.tensor([[500.0, 230.0], [190.0, 480.0]])
    field = torch.linspace(0.6, 1.1, int(np.prod(panel)) * len(energy)).reshape(*panel, -1)
    execution = _execution(device, differentiable=True)
    common = dict(
        spectrum=XRaySpectrum(energy, counts, field=field),
        attenuation_mm_inv=torch.tensor([[0.055, 0.026]]),
        layout=layout,
        scatter=scatter,
        focal_spot=focus,
        execution=execution,
        ray_chunk_size=3,
    )
    sharp = SpectralCT(geometry, **common, detector=EnergyIntegratingDetector())
    blurred = SpectralCT(
        geometry, **common,
        detector=EnergyIntegratingDetector(spread=DetectorSpread(kernel, pitch), gain=1.7, dark_offset=17.0),
    )
    raw = torch.linspace(0.12, 0.73, 2 * int(np.prod(material_shape)), device=device)
    scene = raw.reshape(2, 1, *material_shape).requires_grad_()
    matrix = torch.tensor(_convolution_matrix(panel, kernel), device=device)

    def apply(raw):
        return (raw.flatten(4) @ matrix.T).reshape_as(raw)

    expected = 1.7 * apply(sharp(scene)) + 17.0
    actual = blurred(scene)
    torch.testing.assert_close(actual, expected, rtol=3e-6, atol=0.012)
    torch.testing.assert_close(blurred.air_scan(), 1.7 * apply(sharp.air_scan()) + 17.0, rtol=3e-6, atol=0.012)
    torch.testing.assert_close(blurred.scatter_signal(scene), 1.7 * apply(sharp.scatter_signal(scene)), rtol=4e-6, atol=0.001)
    probe = torch.sin(torch.linspace(0, 6, actual.numel(), device=device)).reshape_as(actual)
    reverse = torch.autograd.grad(actual, scene, probe)[0]
    reference = torch.autograd.grad(expected, scene, probe)[0]
    torch.testing.assert_close(reverse, reference, rtol=1e-5, atol=0.02)
    air = blurred(torch.zeros_like(scene))
    torch.testing.assert_close(blurred.line_integrals(air), torch.zeros_like(air), atol=1e-6, rtol=0)
    with pytest.raises(ValueError, match="spatial spread"):
        blurred.decompose_material_paths(actual)
    with pytest.raises(ValueError, match="spatial spread"):
        blurred.material_equivalent_paths(actual, material_index=0, max_path_mm=10)


@pytest.mark.parametrize("localized, spatial_incident", [(0.0, False), (0.23, True), (1.0, False)])
def test_detector_spread_transfers_poisson_covariance_and_adds_white_electronics_last(localized, spatial_incident):
    kernel = np.array([0.10, 0.63, 0.27])
    energy = np.array([32.0, 65.0])
    counts = np.array([9.0, 2.2])
    efficiency = np.array([0.86, 0.91])
    gain, offset, read = 1.28, 17.0, 16.0
    geometry = ParallelBeamGeometry(1, 1, 7)
    field = np.linspace(0.6, 1.15, 14).reshape(7, 2) if spatial_incident else None
    model = SpectralCT(
        geometry,
        spectrum=XRaySpectrum(energy, counts[None], field=field),
        attenuation_mm_inv=np.array([[0.045, 0.017]]),
        execution=ExecutionConfig(device="cpu"),
        detector=EnergyIntegratingDetector(
            efficiency, gain=gain, dark_offset=offset, read_noise_std=read,
            spread=DetectorSpread(kernel, 1.0), localized_fraction=localized,
        ),
    )
    draws = model.sample(torch.zeros((24000, 1, 1, 1)), generator=torch.Generator().manual_seed(623)).reshape(-1, 7)
    matrix = _convolution_matrix((7,), kernel).astype(np.float64)
    rates = (counts * efficiency) * (np.ones((7, 2)) if field is None else field)
    mean = gain * (matrix @ (rates @ energy)) + offset
    variance = rates @ energy**2
    shared_covariance = (matrix * variance) @ matrix.T
    localized_covariance = np.diag(matrix @ variance)
    covariance = gain**2 * ((1 - localized) * shared_covariance + localized * localized_covariance)
    covariance += read ** 2 * np.eye(7)
    empirical = np.cov(draws.numpy(), rowvar=False)
    np.testing.assert_allclose(draws.mean(0), mean, rtol=0.012)
    assert np.linalg.norm(empirical - covariance) / np.linalg.norm(covariance) < 0.03


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_joint_reconstruction_from_independent_raw_observations_under_inference_mode(device):
    geometry = ParallelBeamGeometry(1, 1, 1, pixel_size=3.0)
    true = np.array([0.65, 0.24])
    attenuation = np.array([[0.21, 0.029], [0.044, 0.19]])
    spectra = np.array([[1100.0, 50.0], [90.0, 1200.0]])
    weights = np.array([1.0, 2.0])
    reference = spectra @ np.exp(-3 * (true @ attenuation)) / spectra.sum(-1)
    net, dark = np.array([1400.0, 2600.0]), np.array([50.0, 27.0])
    raw = (net * reference + dark).reshape(1, 2, 1, 1, 1)
    calibration = FlatFieldCalibration(flat=(net + dark).reshape(1, 2, 1, 1, 1), dark=dark.reshape(1, 2, 1, 1, 1))
    with torch.inference_mode():
        model = SpectralCT(
            geometry,
            spectrum=XRaySpectrum(np.array([30.0, 80.0]), spectra),
            attenuation_mm_inv=attenuation,
            detector=PhotonCountingDetector(dark_offset=37.0, gain=1.7),
            execution=_execution(device),  # The numerical solve differentiates internally.
        )
        result = model.reconstruct_materials_joint(raw, calibration=calibration, weights=weights.reshape(2, 1, 1, 1))
    np.testing.assert_allclose(result.cpu().numpy().ravel(), true, atol=3e-5, rtol=1e-4)
    assert not result.requires_grad


def test_joint_reconstruction_excludes_dead_cells_with_zero_weight():
    geometry = ParallelBeamGeometry(1, 1, 3, pixel_size=2.0)
    with torch.inference_mode():
        model = SpectralCT(
            geometry, spectrum=XRaySpectrum(np.array([45.0]), np.array([[1000.0]])),
            attenuation_mm_inv=np.array([[0.1]]), execution=ExecutionConfig(device="cpu"),
            detector=EnergyIntegratingDetector(spread=DetectorSpread(np.array([0.0, 0.0, 1.0]), 1.0)),
        )
        initial = torch.zeros(1, 1, 1, 1)
        raw = model(torch.full_like(initial, 0.72))
        raw[..., 0] = torch.nan
        actual = model.reconstruct_materials_joint(raw, initial=initial, weights=torch.tensor([0.0, 1.0, 1.0]))
        torch.testing.assert_close(actual, torch.full_like(initial, 0.72), atol=2e-5, rtol=1e-4)
