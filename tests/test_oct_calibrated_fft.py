import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.oct import OCTCalibration, OCTFFTReconstructor, SpectralDomainOCT, SpectralGeometry
from tactomo.oct import _fft_cuda


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


def _depth_grid(wavenumbers, index, fft_size):
    step = (max(wavenumbers) - min(wavenumbers)) / (len(wavenumbers) - 1)
    return np.arange((fft_size + 1) // 2) * (np.pi / (index * fft_size * step))


def _reference_matrix(wavenumbers, phase, index, fft_size, window):
    """Compose scalar interpolation with a direct physical depth summation."""
    wavenumbers = np.asarray(wavenumbers)
    order = np.argsort(wavenumbers)
    native = wavenumbers[order]
    uniform = np.linspace(native[0], native[-1], len(native))
    identity = np.eye(len(native))
    interpolation = np.stack([np.interp(uniform, native, column[order]) for column in identity.T], axis=1)
    uniform_phase = interpolation @ np.broadcast_to(phase, (len(native),))
    depths = _depth_grid(native, index, fft_size)
    kernel = np.exp(-2j * index * uniform[:, None] * depths[None, :])
    weighting = np.asarray(window) * np.exp(-1j * uniform_phase)
    matrix = interpolation.T @ (weighting[:, None] * kernel) / np.sum(window)
    return depths, matrix


@pytest.mark.parametrize("samples", [47, 48])
def test_uniform_grid_recovers_physical_phase_and_one_sided_amplitude(device, samples):
    index = 1.41
    wave = 7380.55 + 3.25 * np.arange(samples)
    depths = _depth_grid(wave, index, samples)
    selected = 8
    amplitude = 0.06 + 0.031j
    dc = 0.075
    background = np.linspace(-0.2, 0.3, samples)
    field = amplitude * np.exp(2j * index * wave * depths[selected])
    measured = background + dc + 2 * field.real
    if samples % 2 == 0:
        measured += 0.4 * (-1.0)**np.arange(samples)
    # Descending is a common detector order because wavelength increases with pixel index.
    calibration = OCTCalibration(wave[::-1], background=background[::-1], refractive_index=index)
    model = OCTFFTReconstructor(calibration, window="boxcar", layout="Z", execution=ExecutionConfig(device=device))
    raw = torch.from_numpy(measured[::-1].copy()).to(device)
    actual = model(raw)
    expected = torch.zeros(len(depths), dtype=torch.complex128, device=device)
    expected[0], expected[selected] = dc, amplitude
    assert actual.device == raw.device and model.depths_mm.device == raw.device
    assert model.depths_mm.dtype == torch.float64
    torch.testing.assert_close(model.depths_mm, raw.new_tensor(depths), rtol=1e-13, atol=1e-14)
    torch.testing.assert_close(actual, expected, rtol=2e-11, atol=4e-13)

    # A mirror at the opposite delay with conjugated reflectivity gives the same real fringe.
    opposite = measured + 2 * ((amplitude.conjugate() * np.exp(-2j * index * wave * depths[selected])).real - field.real)
    opposite = raw.new_tensor(opposite[::-1].copy())
    torch.testing.assert_close(model.reconstruct(opposite), actual, rtol=2e-11, atol=4e-13)


@pytest.mark.parametrize("window_name", ["hann", "custom"])
def test_calibrated_nonuniform_fft_matches_direct_summation_and_raw_gradient(device, window_name):
    random = np.random.default_rng(181)
    samples, fft_size, index = 33, 75, 1.36
    sensor = np.linspace(-1, 1, samples)
    wavenumbers = 8210 + 27 * (sensor + 0.1 * sensor**2) + 0.4 * np.cos(sensor * 3.9)
    phase = 1.8 + 10.5 * sensor**2 - 3.1 * sensor**3
    background = 0.45 - 0.2 * np.sin(2 * sensor) + 0.4 * sensor**2
    native = wavenumbers[::-1].copy()
    phase, background = phase[::-1].copy(), background[::-1].copy()
    window = np.hanning(samples) if window_name == "hann" else 0.3 + 0.15 * (sensor + 1) + np.exp(-sensor**2 / 0.17)
    setting = "hann" if window_name == "hann" else window
    depths, reference = _reference_matrix(native, phase, index, fft_size, window)

    calibration = OCTCalibration(native, background=background, dispersion_phase_rad=phase, refractive_index=index)
    model = OCTFFTReconstructor(
        calibration, fft_size=fft_size, window=setting, layout="BXZ", line_chunk_size=3,
        execution=ExecutionConfig(device="cpu", differentiable=True),
    ).to(device)
    values = random.normal(size=(2, samples, 5))
    raw = torch.from_numpy(values).to(device).transpose(-2, -1).requires_grad_()
    probe = random.normal(size=(2, 5, len(depths))) + 1j * random.normal(size=(2, 5, len(depths)))
    expected = (values.swapaxes(-2, -1) - background) @ reference
    actual = model(raw)
    assert actual.shape == (2, 5, (fft_size + 1) // 2)
    torch.testing.assert_close(actual, torch.from_numpy(expected).to(device), rtol=2e-10, atol=3e-12)
    torch.testing.assert_close(model.depths_mm, raw.new_tensor(depths), rtol=1e-13, atol=1e-14)
    derivative = torch.autograd.grad((actual * actual.new_tensor(probe.conj())).real.sum(), raw)[0]
    expected_derivative = (probe.conj() @ reference.T).real
    torch.testing.assert_close(derivative, raw.new_tensor(expected_derivative), rtol=2e-10, atol=3e-12)
    torch.testing.assert_close(model(raw[:0]), actual[:0])


def test_dispersion_compensation_refocuses_a_heldout_mirror_depth(device):
    samples, fft_size, index = 256, 1024, 1.36
    q = np.linspace(0, 1, samples)
    wave = 7250 + 680 * (q + 0.022 * np.sin(2 * np.pi * q))
    signed = 2 * (wave - wave[0]) / (wave[-1] - wave[0]) - 1
    phase = 19 * signed**2 - 5 * signed**3
    depths = _depth_grid(wave, index, fft_size)
    target_index = 190
    amplitude = 0.075 + 0.021j
    raw = 2 * (amplitude * np.exp(1j * (2 * index * wave * depths[target_index] + phase))).real
    execution = ExecutionConfig(device=device)
    without = OCTFFTReconstructor(
        OCTCalibration(wave, refractive_index=index), fft_size=fft_size, layout="Z", execution=execution,
    )
    compensated = OCTFFTReconstructor(
        OCTCalibration(wave, dispersion_phase_rad=phase, refractive_index=index),
        fft_size=fft_size, layout="Z", execution=execution,
    )
    values = torch.from_numpy(raw).to(device)
    base = without(values).abs()
    focused = compensated(values)
    assert focused.abs().argmax().item() == target_index
    assert focused[target_index].abs() > 1.8 * base.max()
    torch.testing.assert_close(focused[target_index], focused.new_tensor(amplitude), rtol=0.28, atol=3e-4)


def test_two_samples_support_the_default_window():
    calibration = OCTCalibration([7130.0, 7140.0], background=0.2)
    model = OCTFFTReconstructor(calibration, layout="Z", execution=ExecutionConfig(device="cpu"))
    profile = model(torch.tensor([0.2, 1.2], dtype=torch.float64))
    torch.testing.assert_close(profile, torch.tensor([0.5], dtype=torch.complex128))


def test_fft_chunked_vmap_and_jvp_preserve_leading_axes(device):
    wave = 7460 + 7 * np.arange(11) + 0.8 * np.sin(np.arange(11))
    calibration = OCTCalibration(wave, background=np.linspace(-0.1, 0.2, len(wave)))
    model = OCTFFTReconstructor(
        calibration, fft_size=16, layout="BXZ", line_chunk_size=2,
        execution=ExecutionConfig(device=device, differentiable=True),
    )
    generator = torch.Generator(device=device).manual_seed(704)
    raw = torch.randn(2, 4, 3, len(wave), generator=generator, device=device)
    result = torch.func.vmap(model.reconstruct, in_dims=1, out_dims=1)(raw)
    expected = torch.stack([model.reconstruct(block) for block in raw.unbind(1)], dim=1)
    torch.testing.assert_close(result, expected)

    direction = torch.randn(raw[:, 0].shape, generator=generator, device=device)
    _, tangent = torch.func.jvp(model.reconstruct, (raw[:, 0],), (direction,))
    _, matrix = _reference_matrix(wave, 0, 1.0, 16, np.hanning(len(wave)))
    expected_tangent = direction.cpu().numpy() @ matrix
    torch.testing.assert_close(tangent, tangent.new_tensor(expected_tangent), rtol=7e-6, atol=3e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_fft_uses_the_callers_stream_and_matches_the_torch_path(monkeypatch):
    if not _fft_cuda.available("cuda"):
        pytest.skip("Native CUDA regridding unavailable")
    wave = 7350 + 11 * np.arange(43) + np.cos(np.arange(43)) * 4.3
    calibration = OCTCalibration(wave[::-1], background=0.4, dispersion_phase_rad=np.sin(np.arange(43)))
    execution = ExecutionConfig(device="cuda", differentiable=True)
    native = OCTFFTReconstructor(calibration, fft_size=65, execution=execution, line_chunk_size=2)
    monkeypatch.setattr(_fft_cuda, "available", lambda device: False)
    fallback = OCTFFTReconstructor(calibration, fft_size=65, execution=execution, line_chunk_size=2)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        raw = torch.linspace(-0.1, 0.8, 5 * len(wave), device="cuda").reshape(5, -1).requires_grad_()
        actual, expected = native(raw), fallback(raw)
        probe = torch.linspace(-1, 0.3, actual.numel(), device="cuda").reshape(actual.shape) + 0.2j
        actual_gradient = torch.autograd.grad(actual, raw, probe)[0]
        reference_gradient = torch.autograd.grad(expected, raw, probe)[0]
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=3e-7)
    torch.testing.assert_close(actual_gradient, reference_gradient, rtol=1e-5, atol=3e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_regridding_transpose_respects_rounded_forward_fractions():
    if not _fft_cuda.available("cuda"):
        pytest.skip("Native CUDA regridding unavailable")
    fraction = np.array([0.0, 1 - 1e-8, 1.0])
    plan = _fft_cuda.CUDARegridding(np.array([0, 0, 1]), np.array([1, 1, 2]), fraction, torch.device("cuda"))
    probe = torch.tensor([[0.0, 1.0, 0.0]], device="cuda", dtype=torch.complex64)
    weight = torch.ones(3, device="cuda")
    output = torch.empty_like(probe.real, memory_format=torch.contiguous_format)
    plan.transpose(probe, weight, output)
    torch.testing.assert_close(output, probe.real, rtol=0, atol=0)


def test_fft_numpy_output_uses_input_precision_and_copies_calibration_values():
    wave = 7100 + 17 * np.arange(16, dtype=np.float64)
    background = np.linspace(0.11, 0.3, wave.size)
    phase = np.linspace(-1, 1, wave.size)**2
    calibration = OCTCalibration(wave, background=background, dispersion_phase_rad=phase)
    window = np.linspace(0.3, 0.95, wave.size)
    _, matrix = _reference_matrix(wave, phase, 1.0, wave.size, window)
    model = OCTFFTReconstructor(
        calibration, window=window, execution=ExecutionConfig(device="cpu", output="numpy"),
    )
    raw = np.linspace(-1, 2, 2 * wave.size, dtype=np.float32).reshape(2, -1)[..., ::-1]
    expected = (raw - background) @ matrix
    wave[:] = 0
    background[:] = 18
    phase[:] = 14
    window[:] = 0
    output = model.reconstruct(raw)
    assert isinstance(output, np.ndarray) and output.dtype == np.complex64
    np.testing.assert_allclose(output, expected, rtol=8e-6, atol=3e-7)


def test_wavelength_constructor_converts_vacuum_units_and_keeps_pixel_order():
    wavelengths = torch.tensor([775.0, 806.0, 833.0, 879.0], dtype=torch.float64)
    background = (0.8, 0.9, 1.0, 1.3)
    phase = (-0.25, 0.15, 0.22, 0.41)
    calibration = OCTCalibration.from_wavelengths_nm(
        wavelengths, background=background, dispersion_phase_rad=phase, refractive_index=1.37,
    )
    expected = 2 * np.pi * 1e6 / wavelengths.numpy()
    np.testing.assert_allclose(calibration.wavenumbers, expected, rtol=2e-15)
    assert tuple(calibration.background) == background and tuple(calibration.dispersion_phase_rad) == phase
    assert calibration.refractive_index == 1.37


def test_sample_transfer_changes_complex_forward_adjoint_and_weak_inverse(device):
    index = 1.32
    wave = 7650 + 0.9 * np.arange(39)[::-1]**1.4
    depths = np.array([0.022, 0.037, 0.064, 0.087])
    spectral = np.linspace(-1, 1, wave.size)
    transfer = (0.7 + 0.16 * spectral) * np.exp(1j * (1.4 * spectral**2 - 0.5 * spectral**3))
    reference = (0.92 + 0.08 * spectral**2) * np.exp(0.16j * spectral)
    basis = np.exp(2j * index * np.outer(wave, depths)) * transfer[:, None]
    scene = np.array([0.001 - 0.002j, 0.005j, -0.002 + 0.003j, -0.0035 - 0.0018j])
    detector = 0.3 - 0.4j * np.sin(spectral * 3.2)
    model = SpectralDomainOCT(
        SpectralGeometry(wave, depths, refractive_index=index), sample_transfer=transfer, reference=reference,
        layout="Z", execution=ExecutionConfig(device=device, differentiable=True),
    )
    source = torch.from_numpy(scene).to(device).requires_grad_()
    predicted = basis @ scene
    actual = model.simulate(source)
    torch.testing.assert_close(actual, source.new_tensor(predicted), rtol=3e-11, atol=1e-13)
    torch.testing.assert_close(model.adjoint(source.new_tensor(detector)), source.new_tensor(detector @ basis.conj()))
    derivative = torch.autograd.grad(torch.vdot(source.new_tensor(detector), actual).real, source)[0]
    torch.testing.assert_close(derivative, source.new_tensor(detector @ basis.conj()))
    raw = abs(reference)**2 + 2 * (reference.conj() * predicted).real
    torch.testing.assert_close(
        model.reconstruct_interferogram(source.real.new_tensor(raw)), source, rtol=3e-10, atol=2e-12,
    )


def _mirror_fixture():
    samples = 1024
    p = np.linspace(0, 1, samples)
    wavenumbers = 7260 + 570 * (p + 0.075 * p * (1 - p) + 0.02 * p * (1 - p) * (2 * p - 1))
    optical = 2 * (wavenumbers - wavenumbers[0]) / (wavenumbers[-1] - wavenumbers[0]) - 1
    dispersion = 5.2 * optical**2 - 2.5 * optical**3 + 0.8 * optical**4
    background = 0.5 + 0.14 * np.cos(3.1 * p) + 0.05 * p
    envelope = 0.10 + 0.075 * np.exp(-0.5 * (optical / 0.36)**2)
    return wavenumbers, optical, dispersion, background, envelope


@pytest.mark.parametrize("sides, descending", [((1, 1), False), ((1, -1), False), ((1, -1), True)])
def test_mirror_fit_separates_k_chirp_and_dispersion_on_independent_depth(sides, descending, device):
    from tactomo.oct import fit_mirror_calibration

    wave, optical, dispersion, background, envelope = _mirror_fixture()
    bandwidth = wave[-1] - wave[0]
    index = 1.36

    def frame(cycles, side, initial_phase):
        depth = side * np.pi * cycles / (index * bandwidth)
        phase = 2 * index * wave * depth + dispersion + initial_phase
        return depth, background + envelope * np.cos(phase)

    _, first = frame(72.2, sides[0], 0.54)
    _, second = frame(192.6, sides[1], -1.11)
    order = slice(None, None, -1) if descending else slice(None)
    bounds = tuple(wave[order][[0, -1]])
    measured = np.stack((first[order], second[order]))
    if device.type == "cuda":
        measured = torch.tensor(measured, device=device)
    calibration = fit_mirror_calibration(
        measured, wavenumber_bounds=bounds, background=background[order],
        mirror_sides=sides, refractive_index=index, wavenumber_degree=3, dispersion_degree=4, edge_fraction=0.12,
    )
    calibrated_wave = np.asarray(calibration.wavenumbers)[order]
    np.testing.assert_allclose(calibrated_wave[[0, -1]], wave[[0, -1]], rtol=1e-12)
    keep = np.abs(optical) < 0.66
    assert np.sqrt(np.mean((calibrated_wave[keep] - wave[keep])**2)) / bandwidth < 0.0018
    difference = dispersion - np.asarray(calibration.dispersion_phase_rad)[order]
    affine = np.stack((np.ones_like(optical), optical), axis=-1)
    gauge = np.linalg.lstsq(affine[keep], difference[keep], rcond=None)[0]
    error = difference[keep] - affine[keep] @ gauge
    assert np.sqrt(np.mean(error**2)) < 0.15

    true_depth, heldout = frame(156.4, 1, -0.39)
    fft_size = 4096
    execution = ExecutionConfig(device=device)
    system = OCTFFTReconstructor(calibration, fft_size=fft_size, layout="Z", execution=execution)
    uniform = OCTCalibration(np.linspace(*bounds, len(wave)), background=background[order], refractive_index=index)
    baseline = OCTFFTReconstructor(uniform, fft_size=fft_size, layout="Z", execution=execution)
    estimate = system(heldout[order]).abs()
    peak = estimate.argmax()
    resolution = system.depths_mm[1]
    # An affine phase difference is indistinguishable from a constant phase and depth offset.
    gauge_shifted_depth = true_depth + gauge[1] / (index * bandwidth)
    assert abs(system.depths_mm[peak] - gauge_shifted_depth) <= 2 * resolution
    assert estimate[peak] > 1.4 * baseline(heldout[order]).abs().max()


def test_mirror_fit_runs_fft_and_linear_algebra_on_the_requested_device(device, monkeypatch):
    from tactomo.oct import fit_mirror_calibration

    wave, _, dispersion, background, envelope = _mirror_fixture()
    carrier = 2 * np.pi * np.array([72.2, 192.6])[:, None] * (wave - wave[0]) / (wave[-1] - wave[0])
    interferograms = background + envelope * np.cos(carrier + dispersion)
    options = dict(wavenumber_bounds=(wave[0], wave[-1]), background=background)
    expected = fit_mirror_calibration(interferograms, **options)

    calls = set()

    def check_device(operation, name):
        def checked(data, *args, **kwargs):
            assert data.device.type == device.type
            calls.add(name)
            return operation(data, *args, **kwargs)
        return checked

    monkeypatch.setattr(torch.fft, "fft", check_device(torch.fft.fft, "fft"))
    monkeypatch.setattr(torch.linalg, "svd", check_device(torch.linalg.svd, "svd"))
    monkeypatch.setattr(torch.linalg, "pinv", check_device(torch.linalg.pinv, "pinv"))
    actual = fit_mirror_calibration(interferograms, **options, device=device)
    assert calls == {"fft", "svd", "pinv"}
    assert actual.background == expected.background
    np.testing.assert_allclose(actual.wavenumbers, expected.wavenumbers, rtol=0, atol=1e-8)
    np.testing.assert_allclose(actual.dispersion_phase_rad, expected.dispersion_phase_rad, rtol=0, atol=1e-8)


def test_mirror_fit_rejects_duplicate_carriers():
    from tactomo.oct import fit_mirror_calibration

    wave, _, dispersion, background, envelope = _mirror_fixture()
    carrier = 2 * np.pi * 104.2 * (wave - wave[0]) / (wave[-1] - wave[0])
    fringe = envelope * np.cos(carrier + dispersion)
    with pytest.raises(ValueError):
        fit_mirror_calibration(
            np.stack((background + fringe, background + 1.02 * fringe)),
            wavenumber_bounds=(wave[0], wave[-1]), background=background,
        )


def test_fft_rejects_invalid_calibration_windows_and_raw_layout():
    for wave in ((7100.0,), (0.0, 7100.0), (7100.0, 7110.0, 7100.0), (7100.0, math.inf)):
        with pytest.raises((TypeError, ValueError)):
            OCTCalibration(wave)
    wave = 7100 + 17 * np.arange(6, dtype=np.float64)
    for values in ({"background": np.zeros(5)}, {"dispersion_phase_rad": math.nan}, {"refractive_index": 0}):
        with pytest.raises((TypeError, ValueError)):
            OCTCalibration(wave, **values)
    calibration = OCTCalibration(wave)
    config = ExecutionConfig(device="cpu")
    for inputs in ({"fft_size": 5}, {"window": np.zeros(6)}, {"window": -np.ones(6)}, {"window": np.ones(5)}):
        with pytest.raises((TypeError, ValueError)):
            OCTFFTReconstructor(calibration, execution=config, **inputs)
    system = OCTFFTReconstructor(calibration, layout="Z", execution=config)
    for raw in (torch.zeros((1, 6)), torch.zeros(6, dtype=torch.complex64)):
        with pytest.raises((TypeError, ValueError)):
            system(raw)
