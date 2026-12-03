import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    AnodeHeelEffect,
    ConeBeamGeometry,
    CTSimulator,
    EnergyIntegratingDetector,
    FanBeamGeometry,
    FlatFieldCalibration,
    FocalSpot,
    GaussianScatter,
    PhotonCountingDetector,
    PulsePileup,
    RateDependentResponse,
    SpectralCT,
    XRayFilter,
    XRaySpectrum,
)


def _execution(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return ExecutionConfig(device=device, differentiable=True)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("cone", [False, True])
def test_spatial_spectrum_matches_filtered_photon_counts_and_gradient(device, cone):
    execution = _execution(device)
    if cone:
        geometry = ConeBeamGeometry((4, 5, 3), 5, (4, 3), (1.1, 1.2), 18.0, 9.0, voxel_size=(0.8, 1.0, 0.9))
        layout, image, panel = "BCXYZ", geometry.volume_size, geometry.detector_size
    else:
        geometry = FanBeamGeometry((5, 4), 5, 7, 18.0, 9.0, 1.1, pixel_size=0.8)
        layout, image, panel = "BCHW", geometry.img_size_2d, (geometry.n_detectors,)
    generator = torch.Generator().manual_seed(128)
    factors = 0.3 + torch.rand((2, *panel, 3), generator=generator)
    energy = torch.tensor([25.0, 44.0, 67.0])
    photons = torch.tensor([[36.0, 21.0, 5.0], [8.0, 40.0, 51.0]])
    filtration = torch.tensor([0.17, 0.07, 0.03])
    response = torch.tensor([[[0.9, 0.3, 0.05], [0.02, 0.6, 0.8]], [[0.7, 0.4, 0.1], [0.1, 0.5, 0.8]]])
    attenuation = torch.tensor([[0.24, 0.14, 0.06], [0.08, 0.04, 0.035]])
    spectrum = XRaySpectrum(energy, photons, (XRayFilter(filtration, 2.0),), field=factors)
    detectors = factors[0, ..., 0].numel()
    projector = CTSimulator(geometry, layout=layout, execution=execution)
    params = dict(
        layout=layout, spectrum=spectrum, attenuation_mm_inv=attenuation, execution=execution,
        detector=PhotonCountingDetector(response=response, gain=2.5, dark_offset=13.0),
    )
    source = torch.rand((2, 2, *image), generator=generator).to(device).requires_grad_(True)
    paths = projector.project(source).movedim(1, -1)
    spectral_response = (photons * (-2.0 * filtration).exp())[:, None, :] * response
    incident = factors.to(device).movedim(0, -2)
    weights = incident.unsqueeze(-2) * spectral_response.to(device)

    def readout(transmission):
        result = (transmission[..., None, None, :] * weights).sum(-1).movedim((-2, -1), (1, 2))
        return result * 2.5 + 13.0

    predicted = readout((-(paths @ attenuation.to(device))).exp())
    open_beam = readout(torch.ones((1, 1, *panel, 3), device=device))
    observed = []
    for chunk in (detectors - 2, 3 * detectors + 2):
        scanner = SpectralCT(geometry, ray_chunk_size=chunk, **params)
        actual, air = scanner.simulate(source), scanner.air_scan()
        torch.testing.assert_close(actual, predicted, atol=6e-5, rtol=8e-6)
        torch.testing.assert_close(air, open_beam, atol=4e-5, rtol=3e-6)
        logs = -((predicted - 13.0) / (open_beam - 13.0)).log()
        torch.testing.assert_close(scanner.line_integrals(actual), logs, atol=4e-6, rtol=2e-5)
        observed.append(torch.autograd.grad(actual.square().mean(), source)[0])
    expected = torch.autograd.grad(predicted.square().mean(), source)[0]
    for gradient in observed:
        torch.testing.assert_close(gradient, expected, atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("rate_dependent", [False, True])
def test_spatial_spectral_material_inverse_uses_each_detector_cells_calibration(device, rate_dependent):
    execution = _execution(device)
    geometry = FanBeamGeometry((4, 5), 5, 7, 14.0, 9.0, 1.0, pixel_size=0.8)
    energy = torch.tensor([24.0, 48.0, 68.0])
    photons = torch.tensor([[125.0, 50.0, 20.0], [20.0, 60.0, 181.0]])
    attenuation = torch.tensor([[0.27, 0.12, 0.08], [0.12, 0.105, 0.085]])
    response = torch.tensor([[0.91, 0.34, 0.04], [0.04, 0.57, 0.9]])
    if rate_dependent:
        table = torch.stack((response, response * torch.tensor([[0.80], [0.68]])))
        config = RateDependentResponse((5.0, 400.0), table, 1, efficiency=torch.tensor([0.95, 0.85, 0.75]),
                                       dead_time_s=0.001)
        detector = PhotonCountingDetector(rate_response=config, gain=2.1, dark_offset=3.0)
    else:
        detector = PhotonCountingDetector(response=response, gain=2.1, dark_offset=3.0)
    heel = AnodeHeelEffect(14, 0.012, [7.3, 2.3, 0.8])
    scanner = SpectralCT(
        geometry, spectrum=XRaySpectrum(energy, photons, field=heel), attenuation_mm_inv=attenuation,
        detector=detector, execution=execution, ray_chunk_size=4,
    )
    material = torch.rand((2, 2, 4, 5), generator=torch.Generator().manual_seed(33)).to(device)
    raw = scanner.simulate(material)
    # An independent acquisition can change the gain and dark level per pixel.
    scale = torch.linspace(0.6, 1.8, geometry.n_detectors, device=device)
    extra_dark = torch.linspace(20.0, 41.0, geometry.n_detectors, device=device)
    calibrated = FlatFieldCalibration(flat=(scanner.air_scan() - 3.0) * scale + extra_dark, dark=extra_dark)
    external = ((raw - 3.0) * scale + extra_dark).detach().requires_grad_(True)
    expected = CTSimulator(geometry, execution=execution).project(material)
    recovered = scanner.decompose_material_paths(external, calibration=calibrated, iterations=9)
    torch.testing.assert_close(recovered, expected, atol=2e-4, rtol=7e-5)
    gradient, = torch.autograd.grad(recovered.sum(), external)
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0

    material[:, 1] = 0
    raw = scanner.simulate(material)
    equivalent = scanner.material_equivalent_paths(raw, material_index=0, max_path_mm=6.0, table_size=129)
    path = expected[:, :1, None].expand_as(equivalent)
    torch.testing.assert_close(equivalent, path, atol=1.1e-4, rtol=2e-5)


def test_heel_and_finite_source_share_panel_coordinates_and_keep_compound_poisson_noise():
    geometry = FanBeamGeometry((3, 4), 1, 5, 40.0, 40.0, 2.0)
    execution = _execution("cpu")
    energy = torch.tensor([26.0, 57.0])
    photons = torch.tensor([[12.0, 30.0]])
    factors = torch.tensor([[0.4, 0.6], [0.5, 0.65], [1, 1], [1.6, 1.15], [1.75, 1.25]])
    scanner = SpectralCT(
        geometry, spectrum=XRaySpectrum(energy, photons, field=factors), attenuation_mm_inv=torch.tensor([[0.15, 0.05]]),
        detector=EnergyIntegratingDetector(efficiency=torch.tensor([0.85, 0.7])),
        focal_spot=FocalSpot.tilted_rectangle(3.0, 18), execution=execution,
    )
    air_counts = photons[0] * factors * torch.tensor([0.85, 0.7])
    scene = torch.zeros((4096, 1, 3, 4), device="cpu")
    sample = scanner.sample(scene, generator=torch.Generator().manual_seed(32)).reshape(-1, geometry.n_detectors)
    torch.testing.assert_close(sample.mean(dim=0), air_counts @ energy, atol=13, rtol=0.015)
    torch.testing.assert_close(sample.var(dim=0), air_counts @ energy.square(), atol=0, rtol=0.08)


def test_detector_uses_local_photon_rates_for_pileup_and_reference():
    geometry = FanBeamGeometry((3, 3), 1, 3, 20.0, 20.0, 1.0)
    factors = torch.tensor([[0.26], [1.0], [1.65]])
    scanner = SpectralCT(
        geometry, spectrum=XRaySpectrum(torch.tensor([60.0]), torch.tensor([[80.0]]), field=factors),
        attenuation_mm_inv=torch.tensor([[0.1]]), execution=_execution("cpu"), ray_chunk_size=2,
        detector=PhotonCountingDetector(pileup=PulsePileup(
            dead_time_s=0.001, exposure_time_s=0.05, energy_thresholds_kev=(20.0,),
            integration_time_s=0.0, efficiency=torch.tensor([0.65]),
        )),
    )
    incident = 80.0 * 0.65 * factors.squeeze(-1)
    expected = incident / (1 + incident * (0.001 / 0.05))
    torch.testing.assert_close(scanner.air_scan().flatten(), expected)
    torch.testing.assert_close(scanner.simulate(torch.zeros((1, 1, 3, 3))).flatten(), expected)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_spatial_gaussian_scatter_uses_illuminated_origin_before_flat_field_calibration(device):
    geometry = FanBeamGeometry((3, 3), 1, 5, 60.0, 60.0, 2.0)
    # Photons enter only the center cell. A neighboring pixel can still
    # detect scatter even though it receives no primary illumination.
    factors = torch.tensor([[0.0], [0.0], [3.0], [0.0], [0.0]])
    scanner = SpectralCT(
        geometry, spectrum=XRaySpectrum(torch.tensor([45.0]), torch.tensor([[20.0]]), field=factors),
        attenuation_mm_inv=torch.tensor([[0.4]]), detector=PhotonCountingDetector(gain=2.0, dark_offset=2.5),
        scatter=GaussianScatter(fraction=0.5, sigma_mm=1.6), execution=_execution(device),
    )
    scene = torch.ones((1, 1, 3, 3), device=device)
    raw, scatter, air = scanner.simulate(scene), scanner.scatter_signal(scene), scanner.air_scan()
    assert air[0, 0, 0, 0, 1].item() == 2.5
    assert scatter[0, 0, 0, 0, 1].item() > 0
    corrected = raw - scatter
    torch.testing.assert_close(corrected[..., :2], air[..., :2])
    torch.testing.assert_close(corrected[..., 3:], air[..., 3:])
    with pytest.raises(ValueError, match="flat field minus the dark field"):
        scanner.line_integrals(raw, scatter=scatter)
