import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    ConeBeamGeometry,
    CTSimulator,
    EnergyIntegratingDetector,
    GaussianScatter,
    ParallelBeamGeometry,
    PhotonCountingDetector,
    SpectralCT,
    XRayFilter,
    XRaySpectrum,
)


def _execution(device, *, differentiable=False, output="torch"):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        pytest.importorskip("cupy")
    return ExecutionConfig(device=device, differentiable=differentiable, output=output)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("unit,spacing", [("mm", 0.5), ("cm", 0.05)])
def test_filtered_dual_exposure_beer_lambert_and_gradient(device, unit, spacing):
    geometry = ParallelBeamGeometry((4, 6), 4, 7, spacing, pixel_size=spacing, unit=unit)
    # NIST water mass attenuation at 40/80 keV, converted with rho = 1 g/cm³.
    water = (0.02683, 0.01837)
    other = (0.095, 0.035)
    photons = torch.tensor([[800.0, 200.0], [250.0, 750.0]])
    filtration = torch.tensor([0.15, 0.04])
    response = torch.tensor([[0.80, 0.10], [0.05, 0.70]])
    system = SpectralCT(
        geometry,
        spectrum=XRaySpectrum(torch.tensor([40.0, 80.0]), photons, (XRayFilter(filtration, 1.5),)),
        attenuation_mm_inv=torch.tensor([water, other]),
        detector=PhotonCountingDetector(response, dark_offset=3.0),
        execution=_execution(device, differentiable=True),
        ray_chunk_size=3,
    )
    scene = torch.tensor([0.4, 0.2], device=device)[None, :, None, None].expand(1, 2, 4, 6).clone()
    scene.requires_grad_()
    signal = system(scene)
    assert system.measurement_layout == "BSKAU"
    assert signal.shape == (1, 2, 2, 4, 7)
    air = system.air_scan()[0, :, :, 0, 0]

    reference = torch.empty_like(air)
    open_beam = torch.empty_like(air)
    expected_water_gradient = 0.0
    for exposure in range(2):
        for channel in range(2):
            total = base = 0.0
            for energy in range(2):
                incident = float(photons[exposure, energy] * response[channel, energy])
                incident *= math.exp(-1.5 * float(filtration[energy]))
                transmitted = incident * math.exp(-2 * (0.4 * water[energy] + 0.2 * other[energy]))
                total += transmitted
                base += incident
                if exposure == channel == 0:
                    expected_water_gradient -= 2 * water[energy] * transmitted
            reference[exposure, channel] = total + 3
            open_beam[exposure, channel] = base + 3

    torch.testing.assert_close(signal[0, :, :, 0, 3], reference)
    torch.testing.assert_close(air, open_beam)
    integrals = system.line_integrals(signal)
    torch.testing.assert_close(integrals[0, :, :, 0, 3], -torch.log((reference - 3) / (air - 3)))
    derivative = torch.autograd.grad(signal[0, 0, 0, 0, 3], scene)[0]
    torch.testing.assert_close(derivative[:, 0].sum(), derivative.new_tensor(expected_water_gradient))
    assert system.reconstruct(signal).shape == (1, 2, 2, 4, 6)


@pytest.mark.parametrize("integrating", [False, True])
@pytest.mark.parametrize("gain", [1.0, 3.5])
def test_shot_noise_mean_and_variance(integrating, gain):
    geometry = ParallelBeamGeometry((1, 1), 2, 1)
    noise = 20 if integrating else 2
    readout = {"dark_offset": 4, "read_noise_std": noise, "gain": gain}
    detector = (
        EnergyIntegratingDetector(efficiency=torch.tensor([1., .5]), **readout)
        if integrating else PhotonCountingDetector(response=torch.tensor([[.8, .2], [.1, .6]]), **readout)
    )
    system = SpectralCT(
        geometry,
        spectrum=XRaySpectrum(torch.tensor([20., 60.]), torch.tensor([[12., 24.]])),
        attenuation_mm_inv=torch.zeros(1, 2),
        detector=detector,
        execution=_execution("cpu"),
    )
    scene = torch.zeros(12000, 1, 1, 1)
    sample = system.sample(scene, generator=torch.Generator().manual_seed(53))[:, 0, :, 0, 0]
    if integrating:
        native_mean = sample.new_tensor([12 * 20 + 12 * 60])
        native_variance = sample.new_tensor([12 * 20**2 + 12 * 60**2])
    else:
        native_mean = native_variance = sample.new_tensor([12 * .8 + 24 * .2, 12 * .1 + 24 * .6])
    expected = gain * native_mean + 4
    variance = gain**2 * native_variance + noise**2
    torch.testing.assert_close(system.air_scan().flatten(), expected)
    torch.testing.assert_close(system.simulate(scene[:1]).flatten(), expected.repeat_interleave(2))
    torch.testing.assert_close(sample.mean(0), expected, rtol=0.012, atol=0.08)
    torch.testing.assert_close(sample.var(0), variance, rtol=0.04, atol=0.2)
    again = system.sample(scene, generator=torch.Generator().manual_seed(53))[:, 0, :, 0, 0]
    assert torch.equal(sample, again)


@pytest.mark.parametrize(("mode", "default_generator"), [
    ("counting", False), ("field", False), ("scatter", False), ("integrating", False), ("counting", True),
])
def test_cuda_shot_and_electronic_variances_add_independently(mode, default_generator):
    execution = _execution("cuda")
    geometry = ParallelBeamGeometry((1, 1), 2, 1)
    native_scale = 60. if mode == "integrating" else 1.
    read_noise = math.sqrt(30.) * native_scale
    detector = (
        EnergyIntegratingDetector(read_noise_std=read_noise) if mode == "integrating"
        else PhotonCountingDetector(read_noise_std=read_noise)
    )
    field = torch.ones(1, 1) if mode in ("field", "scatter") else None
    scanner = SpectralCT(
        geometry,
        spectrum=XRaySpectrum(torch.tensor([60.]), torch.tensor([[30.]]), field=field),
        attenuation_mm_inv=torch.zeros((1, 1)),
        detector=detector,
        scatter=GaussianScatter(.1, 1.) if mode == "scatter" else None,
        execution=execution,
    )
    scene = torch.zeros((75_000, 1, 1, 1), device="cuda")
    if default_generator:
        with torch.random.fork_rng(devices=[scene.device]):
            torch.cuda.manual_seed(31)
            sample = scanner.sample(scene)
            torch.cuda.manual_seed(31)
            repeat = scanner.sample(scene)
    else:
        generator = torch.Generator(device="cuda").manual_seed(31)
        sample = scanner.sample(scene, generator=generator)
        repeat = scanner.sample(scene, generator=generator.manual_seed(31))
    variance = sample.var() / native_scale**2
    torch.testing.assert_close(variance, variance.new_tensor(60.), rtol=.025, atol=0)
    torch.testing.assert_close(sample, repeat)


def test_cone_numpy_environment_returns_air_for_empty_scene():
    geometry = ConeBeamGeometry((2, 3, 2), 5, (6, 5), (1, 1), 30, 20)
    system = SpectralCT(
        geometry,
        layout="BCXYZ",
        spectrum=XRaySpectrum(np.array([50.0]), np.array([[20.0]])),
        attenuation_mm_inv=np.array([[0.08]]),
        execution=_execution("cpu", output="numpy"),
    )
    scene = np.zeros((2, 1, 2, 3, 2), np.float32)
    result = system.simulate(scene)
    assert system.measurement_layout == "BSKAUV"
    assert isinstance(result, np.ndarray) and result.shape == (2, 1, 1, 5, 6, 5)
    np.testing.assert_array_equal(result, np.full(result.shape, 1000, np.float32))
    np.testing.assert_array_equal(system.line_integrals(result), np.zeros_like(result))


def test_spectral_rejects_malformed_detector_calibration():
    geometry = ParallelBeamGeometry((2, 2), 3, 4)
    with pytest.raises(ValueError, match="summing to at most one"):
        SpectralCT(
            geometry,
            spectrum=XRaySpectrum(torch.tensor([20.0]), torch.tensor([[20.0]])),
            attenuation_mm_inv=torch.tensor([[0.01]]),
            detector=PhotonCountingDetector(torch.tensor([[0.6], [0.6]])),
            execution=_execution("cpu"),
        )


@pytest.mark.parametrize("detector_type", [PhotonCountingDetector, EnergyIntegratingDetector])
@pytest.mark.parametrize("gain", [0, -1, 1e-100, 1e100, float("inf"), float("nan"), True])
def test_detector_gain_must_be_positive_finite_float32(detector_type, gain):
    with pytest.raises(ValueError, match="gain"):
        SpectralCT(
            ParallelBeamGeometry((1, 1), 2, 1),
            spectrum=XRaySpectrum(torch.tensor([20.0]), torch.tensor([[20.0]])),
            attenuation_mm_inv=torch.tensor([[0.01]]),
            detector=detector_type(gain=gain),
            execution=_execution("cpu"),
        )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("cone", [False, True])
def test_gaussian_scatter_projects_to_neighboring_pixels_and_is_removable(device, cone):
    if cone:
        geometry = ConeBeamGeometry((5, 4, 3), 7, (7, 5), (0.5, 1.5), 25, 12)
        layout, image_shape, pitches = "BCXYZ", geometry.volume_size, (0.5, 1.5)
    else:
        geometry = ParallelBeamGeometry((4, 5), 5, 7, 0.5)
        layout, image_shape, pitches = "BCHW", (4, 5), (0.5,)
    options = {
        "spectrum": XRaySpectrum(torch.tensor([35., 80.]), torch.tensor([[400., 100.], [50., 450.]])),
        "attenuation_mm_inv": torch.tensor([[0.07, 0.031]]),
        "layout": layout,
        "detector": EnergyIntegratingDetector(dark_offset=11.0, gain=2.25),
        "execution": _execution(device, differentiable=True),
        "ray_chunk_size": 2,
    }
    scene = torch.zeros((2, 1, *image_shape), device=device)
    scene[(0, 0, *(size // 2 for size in image_shape))] = 1.0
    scene.requires_grad_()
    direct = SpectralCT(geometry, **options)
    system = SpectralCT(geometry, **options, scatter=GaussianScatter(fraction=0.3, sigma_mm=1.0))
    primary = direct(scene)
    scatter = system.scatter_signal(scene)
    total = system(scene)
    removed = (direct.air_scan() - primary).detach().cpu().numpy()
    reference = removed.astype(np.float64)
    for axis, pitch in enumerate(pitches, start=4):
        size = removed.shape[axis]
        radius = min(size - 1, math.ceil(4 / pitch))
        position = np.arange(-radius, radius + 1) * pitch
        kernel = np.exp(-0.5 * position**2)
        reference = np.apply_along_axis(
            lambda row: np.convolve(row, kernel / kernel.sum(), mode="full")[radius:radius + size],
            axis, reference,
        )
    torch.testing.assert_close(scatter, scatter.new_tensor(reference * 0.3), atol=8e-4, rtol=2e-4)
    torch.testing.assert_close(total, primary + scatter)
    torch.testing.assert_close(system.line_integrals(total, scatter=scatter), direct.line_integrals(primary))
    grad, = torch.autograd.grad(total.square().mean(), scene)
    assert torch.isfinite(grad).all()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_single_material_correction_linearizes_polychromatic_response(device):
    geometry = ParallelBeamGeometry((120, 2), 3, 1)
    system = SpectralCT(
        geometry,
        spectrum=XRaySpectrum(torch.tensor([40., 80.]), torch.tensor([[700., 300.], [300., 700.]])),
        attenuation_mm_inv=torch.tensor([[0.04, 0.016]]),
        detector=PhotonCountingDetector(dark_offset=50.0),
        execution=_execution(device, differentiable=True),
    )
    thickness = torch.tensor([0., 40., 100.], device=device)
    scene = thickness[:, None, None, None].div(120).expand(3, 1, 120, 2).clone().requires_grad_()
    primary = system(scene)
    scatter = primary.new_tensor([7., 13.])[None, :, None, None, None]
    raw = primary + scatter
    torch.testing.assert_close(system.line_integrals(raw, scatter=scatter), system.line_integrals(primary))

    effective = system.line_integrals(raw, scatter=scatter)[:, 0, 0, 0, 0]
    assert effective[2] / thickness[2] < effective[1] / thickness[1]
    paths = system.material_equivalent_paths(raw, material_index=0, max_path_mm=120, scatter=scatter)
    center = paths[:, :, 0, 0, 0]
    torch.testing.assert_close(center, thickness[:, None].expand(-1, 2), rtol=1e-4, atol=2e-4)
    gradient, = torch.autograd.grad(center[1, 0], scene)
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_dual_exposure_resolves_materials_and_reconstructs_their_maps(device):
    execution = _execution(device)
    geometry = ParallelBeamGeometry((9, 11), 26, 17, 0.06, pixel_size=0.05, unit="cm")
    spectrum = XRaySpectrum(torch.tensor([40., 80.]), torch.tensor([[850., 150.], [200., 800.]]))
    attenuation = torch.tensor([[0.02683, 0.01837], [0.10, 0.040]])
    detector = PhotonCountingDetector(dark_offset=7.0)
    scanner = SpectralCT(
        geometry, spectrum=spectrum, attenuation_mm_inv=attenuation, detector=detector,
        execution=execution, ray_chunk_size=14,
    )
    lengths = [(0.0, 0.0), (12.0, 6.0), (56.0, 8.0)]
    manual = []
    for water, dense in lengths:
        transmitted = [
            math.exp(-water * attenuation[0, e].item() - dense * attenuation[1, e].item())
            for e in range(2)
        ]
        manual.append([
            sum(rate.item() * factor for rate, factor in zip(photons, transmitted)) + 7
            for photons in spectrum.photons
        ])
    signal = torch.tensor(manual, device=device).reshape(3, 2, 1, 1, 1).expand(3, 2, 1, 26, 17)
    recovered = scanner.decompose_material_paths(signal)
    torch.testing.assert_close(recovered[:, :, 0, 8], recovered.new_tensor(lengths), atol=2e-3, rtol=2e-4)

    scene = torch.zeros(1, 2, 9, 11, device=device)
    scene[:, 0, 1:5, 2:8] = 0.75
    scene[:, 1, 4:8, 5:9] = 0.25
    linear = CTSimulator(geometry, execution=execution)
    projected = linear.project(scene)
    raw = scanner(scene)
    torch.testing.assert_close(scanner.decompose_material_paths(raw), 10 * projected, atol=2e-3, rtol=2e-4)
    torch.testing.assert_close(scanner.reconstruct_materials(raw), linear.reconstruct(projected), atol=1e-4, rtol=4e-4)


def test_material_decomposition_requires_spectral_independence():
    scanner = SpectralCT(
        ParallelBeamGeometry((2, 2), 3, 4),
        spectrum=XRaySpectrum(torch.tensor([40., 80.]), torch.tensor([[120., 20.], [240., 40.]])),
        attenuation_mm_inv=torch.tensor([[0.03, 0.02], [0.08, 0.04]]),
        execution=_execution("cpu"),
    )
    with pytest.raises(ValueError, match="distinguish all materials"):
        scanner.decompose_material_paths(scanner(torch.ones(1, 2, 2, 2)))


def test_training_through_spectral_ct_uses_fp32_readout_under_autocast():
    execution = _execution("cuda", differentiable=True)
    simulator = SpectralCT(
        ParallelBeamGeometry((3, 3), 4, 5),
        spectrum=XRaySpectrum(torch.tensor([40., 80.]), torch.tensor([[1e4, 2e4]])),
        attenuation_mm_inv=torch.tensor([[0.1, 0.05]]),
        execution=execution,
    )
    air = simulator.air_scan().clone()
    simulator.half()
    torch.testing.assert_close(simulator.air_scan(), air)
    model = torch.nn.Conv2d(1, 1, 1, bias=False, device="cuda")
    with torch.no_grad():
        model.weight.fill_(-1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.15)
    source = torch.ones(1, 1, 3, 3, device="cuda")
    target = simulator(torch.full_like(source, 0.8))

    losses = []
    for _ in range(12):
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            measured = simulator(torch.nn.functional.softplus(model(source)))
            assert measured.dtype == torch.float32
            loss = ((measured - target) / 1e6).square().mean()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0] and all(math.isfinite(loss) for loss in losses)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_expected_counts_backward_retains_material_paths_instead_of_energy_activations(device):
    execution = _execution(device, differentiable=True)
    energy = torch.linspace(30.0, 100.0, 31)
    system = SpectralCT(
        ParallelBeamGeometry((5, 7), 9, 11),
        spectrum=XRaySpectrum(energy, torch.ones(1, energy.numel())),
        attenuation_mm_inv=torch.stack((1 / energy, 3 / energy)),
        detector=PhotonCountingDetector(),
        execution=execution,
        ray_chunk_size=13,
    )
    scene = torch.full((1, 2, 5, 7), 0.35, device=device, requires_grad=True)
    saved = []

    def pack(value):
        saved.append(tuple(value.shape))
        return value

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
        counts = system(scene)
    gradient, = torch.autograd.grad(counts.sum(), scene)
    assert torch.isfinite(gradient).all() and (gradient < 0).all()
    assert (1, 13, 2) in saved
    assert not any(len(shape) == 3 and shape[-1] == energy.numel() for shape in saved)
