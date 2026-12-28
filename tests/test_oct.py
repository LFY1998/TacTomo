import cmath
import copy
import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig, LinearImagingSystem
from tactomo.oct import OCTCalibration, OCTFFTReconstructor, SpectralDomainOCT, SpectralGeometry


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


def _matched_grid():
    index, count, step = 1.42, 48, 12.5
    wavenumbers = 4300.0 + step * np.arange(count)
    depth_spacing = math.pi / (index * count * step)
    depths = depth_spacing * np.arange(1, 8)
    return SpectralGeometry(wavenumbers, depths, refractive_index=index)


def test_oct_constructors_generate_dense_phase_on_the_execution_device(device, monkeypatch):
    geometry = _matched_grid()
    execution = ExecutionConfig(device=device)
    original = torch.polar
    calls = []

    def check_polar(amplitude, phase):
        assert amplitude.device.type == phase.device.type == device.type
        assert phase.dtype == torch.float64
        calls.append(tuple(phase.shape))
        return original(amplitude, phase)

    monkeypatch.setattr(torch, "polar", check_polar)
    direct = SpectralDomainOCT(geometry, layout="Z", execution=execution)
    calibration = OCTCalibration(
        geometry.wavenumbers, dispersion_phase_rad=0.0, refractive_index=geometry.refractive_index,
    )
    calibrated = SpectralDomainOCT.from_calibration(calibration, geometry.depths, layout="Z", execution=execution)
    field_shape = geometry.n_wavenumbers, geometry.n_depths
    assert calls == [field_shape, (geometry.n_wavenumbers,), field_shape]
    for dtype in (torch.complex64, torch.complex128):
        scene = torch.ones(geometry.n_depths, dtype=dtype, device=device)
        result = direct.simulate(scene)
        assert result.dtype == dtype and result.device == scene.device
        torch.testing.assert_close(result, calibrated.simulate(scene))


def test_point_reflector_fringe_and_recovery(device):
    geometry = _matched_grid()
    reference = 0.93 + 0.25j
    model = SpectralDomainOCT(
        geometry, layout="XZ", reference=reference, execution=ExecutionConfig(device=device),
    )
    amplitude = 0.035 - 0.081j
    layer_indices = (2, 5)
    reflector = torch.zeros((2, geometry.n_depths), dtype=torch.complex128, device=device)
    for line, layer in enumerate(layer_indices):
        reflector[line, layer] = amplitude

    expected_field, expected_intensity = [], []
    for layer in layer_indices:
        path = 2 * geometry.refractive_index * geometry.depths[layer]
        field = [amplitude * cmath.exp(1j * wavenumber * path) for wavenumber in geometry.wavenumbers]
        expected_field.append(field)
        expected_intensity.append([
            abs(reference)**2 + abs(amplitude)**2
            + 2 * (reference.conjugate() * val).real
            for val in field
        ])
    expected_field = torch.tensor(expected_field, dtype=torch.complex128, device=device)
    expected_intensity = torch.tensor(expected_intensity, dtype=torch.float64, device=device)

    assert isinstance(model, LinearImagingSystem)
    assert model.measurement_layout == "XK"
    spectrum = model(reflector)
    intensity = model.interferogram(reflector)
    torch.testing.assert_close(spectrum, expected_field, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(intensity, expected_intensity, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(model.reconstruct(spectrum), reflector, rtol=1e-10, atol=1e-12)
    # A single reflector's self-power is constant, orthogonal to this
    # grid's nonzero positive sub-Nyquist depth bins.
    torch.testing.assert_close(model.reconstruct_interferogram(intensity), reflector, rtol=1e-10, atol=1e-12)


def test_nonuniform_spectral_operator_adjoint_and_gradient(device):
    geometry = SpectralGeometry(
        (4592.0, 4562.0, 4548.0, 4498.0, 4464.0, 4426.0, 4374.0),
        (0.014, 0.028, 0.048), refractive_index=1.33,
    )
    model = SpectralDomainOCT(
        geometry, layout="BXZ", execution=ExecutionConfig(device="cpu", differentiable=True),
    ).to(device)
    kernel = torch.tensor([
        [cmath.exp(1j * 2 * geometry.refractive_index * k * z) for z in geometry.depths]
        for k in geometry.wavenumbers
    ], dtype=torch.complex64, device=device)
    generator = torch.Generator(device=device).manual_seed(42)
    scatterers = torch.randn((2, 3, 4), dtype=torch.complex64, device=device, generator=generator)
    scatterers = scatterers.transpose(-2, -1).requires_grad_()
    spectra = torch.randn((2, 4, 7), dtype=torch.complex64, device=device, generator=generator)
    field = model(scatterers)
    adjoint = model.adjoint(spectra)
    torch.testing.assert_close(field, scatterers @ kernel.T)
    torch.testing.assert_close(adjoint, spectra @ kernel.conj())
    product = torch.vdot(field.flatten(), spectra.flatten())
    torch.testing.assert_close(product, torch.vdot(scatterers.flatten(), adjoint.flatten()))
    torch.testing.assert_close(torch.autograd.grad(product.real, scatterers)[0], adjoint)


@pytest.mark.parametrize("count,descending", [(512, False), (513, True)])
def test_matched_oct_grid_with_missing_depth_bins_and_complex_response(count, descending, device):
    index, dk = 1.36, 2.5
    k = 4732.8 + np.arange(count) * dk
    if descending:
        k = k[::-1]
    depths = np.arange(1, 241)[np.arange(240) % 4 != 2] * (math.pi / (index * count * dk))
    geometry = SpectralGeometry(k, depths, refractive_index=index)
    reference, transfer = 1.1 + 0.7j, 0.87 - 0.49j
    background = np.linspace(1.1, 1.2, count)
    model = SpectralDomainOCT(
        geometry, layout="BXZ", reference=reference, sample_transfer=transfer, background=background,
        execution=ExecutionConfig(device="cpu", differentiable=True),
    ).to(device)
    assert model._bins is not None
    matrix = torch.tensor(transfer * np.exp(2j * index * np.outer(k, depths)), device=device)
    generator = torch.Generator(device=device).manual_seed(303)
    image = torch.randn((2, len(depths), 3), dtype=matrix.dtype, generator=generator, device=device)
    image = image.transpose(-1, -2).requires_grad_()
    probe = torch.randn((2, 3, count), dtype=matrix.dtype, generator=generator, device=device)
    expected = image @ matrix.T
    field = model(image)
    torch.testing.assert_close(field, expected, rtol=1e-10, atol=1e-10)
    grad, = torch.autograd.grad((probe.conj() * field).real.sum(), image)
    torch.testing.assert_close(grad, probe @ matrix.conj(), rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(model.adjoint(probe), grad)
    bg = torch.tensor(background, device=device)
    measured = (bg + 2 * (reference.conjugate() * expected).real).detach().requires_grad_()
    torch.testing.assert_close(model.interferogram(image), measured + expected.abs().square())
    recovered = model.reconstruct_interferogram(measured)
    torch.testing.assert_close(recovered, image, rtol=1e-10, atol=1e-10)
    gradient, = torch.autograd.grad((recovered * image.detach().conj()).real.sum(), measured)
    oracle = (reference.conjugate() * expected).real / (count * abs(reference * transfer)**2)
    torch.testing.assert_close(gradient, oracle, rtol=1e-10, atol=1e-10)
    assert model(image[:0]).shape == (0, 3, count)
    assert model.adjoint(measured[:0]).shape == model.reconstruct_interferogram(measured[:0]).shape == image[:0].shape


def test_matched_oct_rejects_detector_jitter_mirror_alias_and_nonflat_gain():
    count = 512
    wave = 4560.0 + 3.0 * np.arange(count)
    depths = np.arange(1, 129) * (math.pi / (count * 3))
    jittered = wave.copy()
    jittered[250] += 1e-5
    aliased = depths.copy()
    aliased[-1] = math.pi / 6
    for axis, locations, gain in (
        (jittered, depths, 1.0), (wave, aliased, 1.0), (wave, depths, np.linspace(1.0, 1.1, count)),
    ):
        model = SpectralDomainOCT(
            SpectralGeometry(axis, locations), sample_transfer=gain, execution=ExecutionConfig(device="cpu"),
        )
        assert model._bins is None


def test_weak_interferogram_reconstruction_matches_calibrated_linear_data(device):
    geometry = _matched_grid()
    phase = torch.linspace(-0.1, 0.2, steps=geometry.n_wavenumbers, dtype=torch.float64, device=device)
    reference = torch.polar(torch.linspace(0.8, 1.1, phase.numel(), dtype=phase.dtype, device=device), phase)
    model = SpectralDomainOCT(
        geometry, layout="Z", reference=reference, execution=ExecutionConfig(device=device, differentiable=True),
    )
    scatterers = torch.zeros(geometry.n_depths, dtype=torch.complex128, device=device)
    scatterers[0] = 0.005 - 0.003j
    scatterers[-1] = 0.002 + 0.007j
    sample = model.simulate(scatterers)
    measured = (reference.abs().square() + 2 * (reference.conj() * sample).real).requires_grad_()
    estimate = model.reconstruct_interferogram(measured)
    torch.testing.assert_close(estimate, scatterers, rtol=1e-10, atol=1e-12)
    (gradient,) = torch.autograd.grad(estimate.abs().square().sum(), measured)
    assert torch.isfinite(gradient).all()


def test_measured_calibration_preserves_detector_order_phase_and_zero_sample_readout(device):
    pixels = np.linspace(-1, 1, 49)
    wave = 7600 - 150 * (pixels + 0.02 * pixels**2)
    phase = 2.0 * pixels**2 - pixels**3
    background = 1e-4 * pixels
    reference = 0.8 + 0.2 * pixels**2
    sample_amplitude = 0.6 + 0.35 * pixels
    depths = (0.036, 0.124)
    index = 1.35
    calibration = OCTCalibration(wave, background=background, dispersion_phase_rad=phase, refractive_index=index)
    # Exercise moving the calibrated detector constants with the same module.
    model = SpectralDomainOCT.from_calibration(
        calibration, depths, layout="Z", reference_amplitude=reference, sample_amplitude=sample_amplitude,
        execution=ExecutionConfig(device="cpu", differentiable=True),
    ).to(device)
    scene = torch.tensor([0.003j, 0.001 - 0.002j], dtype=torch.complex128, device=device, requires_grad=True)
    basis = sample_amplitude[:, None] * np.exp(1j * (2 * index * np.outer(wave, depths) + phase[:, None]))
    field = basis @ scene.detach().cpu().numpy()
    weak_readout = background + 2 * (reference * field).real
    raw = background + abs(field)**2 + 2 * (reference * field).real
    assert (weak_readout < 0).any()
    torch.testing.assert_close(model.interferogram(torch.zeros_like(scene)), scene.real.new_tensor(background))
    actual = model.interferogram(scene)
    torch.testing.assert_close(actual, scene.real.new_tensor(raw), rtol=1e-10, atol=1e-13)
    torch.testing.assert_close(model.simulate(scene), scene.new_tensor(field), rtol=1e-10, atol=1e-13)
    torch.testing.assert_close(model.reconstruct_interferogram(scene.real.new_tensor(weak_readout)), scene)
    gradient, = torch.autograd.grad(actual.square().sum(), scene)
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0


def test_same_calibration_drives_ideal_fringe_and_fft_depth_grid(device):
    geometry = _matched_grid()
    wave = np.array(geometry.wavenumbers[::-1])
    calibration = OCTCalibration(
        wave, background=np.linspace(1.0, 1.5, wave.size), refractive_index=geometry.refractive_index,
    )
    execution = ExecutionConfig(device=device)
    simulator = SpectralDomainOCT.from_calibration(calibration, geometry.depths, layout="Z", execution=execution)
    reconstructor = OCTFFTReconstructor(calibration, layout="Z", window="boxcar", execution=execution)
    reflector = torch.zeros(geometry.n_depths, dtype=torch.complex128, device=device)
    reflector[3] = 0.04 + 0.07j
    expected = torch.zeros(reconstructor.image_shape[0] - 1, dtype=reflector.dtype, device=device)
    expected[3] = reflector[3]
    # A single reflector contributes constant self-power only to zero depth.
    reconstructed = reconstructor(simulator.interferogram(reflector))[1:]
    torch.testing.assert_close(reconstructed, expected, rtol=1e-10, atol=1e-12)


def test_oct_validates_sample_grids_layout_and_interferogram_rank():
    execution = ExecutionConfig(device="cpu")
    with pytest.raises(ValueError, match="wavenumbers must be positive"):
        SpectralGeometry((4300.0, 0.0), (0.01,))
    with pytest.raises(ValueError, match="strictly monotonic"):
        SpectralGeometry((4350.0, 4330.0, 4330.0), (0.01,))
    with pytest.raises(ValueError, match="strictly increasing"):
        SpectralGeometry((4350.0, 4330.0), (0.02, 0.01))
    geometry = SpectralGeometry((4300.0, 4310.0, 4320.0), (0.01, 0.02))
    model = SpectralDomainOCT(geometry, layout="Z", execution=execution)
    with pytest.raises(ValueError, match="Z layout"):
        model(torch.zeros((1, 2)))
    with pytest.raises(TypeError, match="real-valued"):
        model.reconstruct_interferogram(torch.ones(3, dtype=torch.complex64))
    with pytest.raises(ValueError, match="two wavenumbers per depth"):
        model.reconstruct_interferogram(torch.ones(3))

    rank_deficient = SpectralDomainOCT(_matched_grid(), layout="Z", reference=0.0, execution=execution)
    with pytest.raises(ValueError, match="resolve both reflectivity quadratures"):
        rank_deficient.reconstruct_interferogram(torch.ones(rank_deficient.measurement_shape))


def test_numpy_complex_roundtrip_preserves_precision():
    geometry = _matched_grid()
    x = np.arange(14, dtype=np.float64).reshape(2, 7)[..., ::-1]
    model = SpectralDomainOCT(
        geometry, reference=torch.tensor(1.0), execution=ExecutionConfig(device="cpu", output="numpy")
    )
    actual = model(x)
    assert isinstance(actual, np.ndarray)
    assert actual.dtype == np.complex128
    np.testing.assert_allclose(model.reconstruct(actual), x, rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(x[0], np.arange(6, -1, -1))


def test_interferogram_plan_reuses_calibration_and_matches_heldout_least_squares(device, monkeypatch):
    steps = np.arange(48)
    geometry = SpectralGeometry(
        4350.0 + 13.0 * steps + 0.8 * np.sin(0.46 * steps),
        (0.017, 0.033, 0.061, 0.094), refractive_index=1.38,
    )
    reference = (0.86 + 0.22 * steps / steps[-1]) * np.exp(0.17j * np.cos(steps * 0.12))
    wave = np.array(geometry.wavenumbers)
    depths = np.array(geometry.depths)
    basis = np.exp(2j * geometry.refractive_index * np.outer(wave, depths))
    model = SpectralDomainOCT(
        geometry, reference=reference, execution=ExecutionConfig(device=device, differentiable=True),
    )
    state_before = model.state_dict()
    count = 0
    svd = torch.linalg.svd

    def observe_svd(*arguments, **options):
        nonlocal count
        count += 1
        return svd(*arguments, **options)

    def intensity_oracle(scatterers, reference):
        raw = np.abs(scatterers @ basis.T + reference)**2
        response = 2 * reference.conj()[:, None] * basis
        design = np.concatenate((response.real, -response.imag), axis=-1)
        packed = np.linalg.lstsq(design, (raw - np.abs(reference)**2).T, rcond=None)[0].T
        recovered = packed[..., :len(depths)] + 1j * packed[..., len(depths):]
        return raw, recovered, design

    monkeypatch.setattr(torch.linalg, "svd", observe_svd)
    low, expected, _ = intensity_oracle(np.array([[0.005j, 0.006, -0.001j, 0.0]]), reference)
    with torch.inference_mode():
        warm = model.reconstruct_interferogram(torch.tensor(low, dtype=torch.float32, device=device))
    torch.testing.assert_close(
        warm, torch.tensor(expected, dtype=torch.complex64, device=device), rtol=1e-5, atol=1e-7,
    )
    assert count == 1

    scatterers = np.array([[0.0, 0.008j, 0.006 - 0.002j, 0.001], [0.002j, 0.0, -0.007, 0.003]])
    raw, expected, design = intensity_oracle(scatterers, reference)
    measured = torch.tensor(raw, device=device, requires_grad=True)
    result = model.reconstruct_interferogram(measured)
    torch.testing.assert_close(result, torch.from_numpy(expected).to(device), rtol=1e-11, atol=1e-13)
    probe = torch.tensor([0.3 - 0.2j, -0.5j, 0.4, 0.1 + 0.3j], device=device, dtype=torch.complex128)
    (gradient,) = torch.autograd.grad((result.conj() * probe).sum().real, measured)
    design_adjoint = np.linalg.pinv(design).T
    packed_probe = np.concatenate((probe.cpu().numpy().real, probe.cpu().numpy().imag))
    expected_gradient = torch.tensor(design_adjoint @ packed_probe, device=device).expand_as(measured)
    torch.testing.assert_close(gradient, expected_gradient, rtol=1e-11, atol=1e-13)
    assert count == 1

    assert list(model.state_dict()) == list(state_before)
    model.load_state_dict(state_before)
    torch.testing.assert_close(model.reconstruct_interferogram(measured), result)
    assert count == 1
    duplicate = copy.deepcopy(model)
    assert duplicate._cached_interferogram is None
    torch.testing.assert_close(duplicate.reconstruct_interferogram(measured), result)
    assert count == 2

    # A change to the internal reference invalidates the projection factors
    # and updates the background subtraction together.
    model._reference[1].mul_(1.1)
    updated, expected, _ = intensity_oracle(scatterers, 1.1 * reference)
    result = model.reconstruct_interferogram(torch.from_numpy(updated).to(device))
    torch.testing.assert_close(result, torch.from_numpy(expected).to(device), rtol=1e-11, atol=1e-13)
    assert count == 3

    cpu_model = model.to("cpu")
    assert cpu_model._cached_interferogram is None
    torch.testing.assert_close(cpu_model.reconstruct_interferogram(torch.from_numpy(updated)), result.cpu())
    assert count == 4


def test_cached_interferogram_rank_check_remains_input_precision_dependent(device, monkeypatch):
    geometry = _matched_grid()
    reference = np.full(geometry.n_wavenumbers, 1e-8)
    reference[::4] = 1
    model = SpectralDomainOCT(
        geometry, layout="Z", reference=reference, execution=ExecutionConfig(device=device),
    )
    measured = torch.tensor(reference**2, device=device)
    with pytest.raises(ValueError, match="resolve both reflectivity quadratures"):
        model.reconstruct_interferogram(measured.float())

    def unexpected_svd(*arguments, **options):
        pytest.fail("Both precision checks should reuse the original factorization.")

    monkeypatch.setattr(torch.linalg, "svd", unexpected_svd)
    high = model.reconstruct_interferogram(measured)
    torch.testing.assert_close(high, torch.zeros_like(high))
    with pytest.raises(ValueError, match="resolve both reflectivity quadratures"):
        model.reconstruct_interferogram(measured.float())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_interferogram_cache_is_reusable_across_cuda_streams():
    geometry = _matched_grid()
    device = torch.device("cuda")
    model = SpectralDomainOCT(geometry, layout="Z", execution=ExecutionConfig(device=device))
    image = torch.zeros(geometry.n_depths, dtype=torch.complex128, device=device)
    image[2] = 0.04 - 0.02j
    raw = model.interferogram(image)
    current = torch.cuda.current_stream(device)
    producer = torch.cuda.Stream(device)
    consumer = torch.cuda.Stream(device)
    producer.wait_stream(current)
    consumer.wait_stream(current)
    with torch.cuda.stream(producer):
        model.reconstruct_interferogram(raw)
    with torch.cuda.stream(consumer):
        recovered = model.reconstruct_interferogram(raw)
    current.wait_stream(consumer)
    torch.testing.assert_close(recovered, image, rtol=1e-10, atol=1e-12)
