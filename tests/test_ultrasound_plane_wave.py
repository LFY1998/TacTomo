import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ultrasound import PlaneWaveGeometry, PlaneWaveUltrasound, rf_envelope
from tactomo.ultrasound import _plane_wave_delays


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


def _coordinates(geometry):
    height, width = geometry.image_shape
    dz, dx = geometry.pixel_spacing
    x0, z0 = geometry.image_origin
    return [(x0 + column * dx, z0 + row * dz) for row in range(height) for column in range(width)]


def _travel_time(x, z, angle, receive, sound_speed):
    distance_to_wavefront = x * math.sin(angle) + z * math.cos(angle)
    distance_to_receiver = math.dist((x, z), receive)
    return (distance_to_wavefront + distance_to_receiver) / sound_speed


def _rf_reference(geometry, pulse, pulse_start):
    """Evaluate the piecewise-linear physical pulse at each recording time."""
    tx, rx, samples = geometry.measurement_shape
    origins = np.broadcast_to(geometry.time_origin, (tx,))
    padded_pulse = np.pad(np.asarray(pulse, dtype=np.float64), 1)
    sample_locations = np.arange(-1, len(pulse) + 1)
    coordinates = _coordinates(geometry)
    latency = geometry.receive_delay or (0.0,) * rx
    weights = np.empty((tx, rx, samples, len(coordinates)))
    for firing, angle in enumerate(geometry.transmit_angles):
        recorded = origins[firing] + np.arange(samples) / geometry.sample_rate
        for receiver, position in enumerate(geometry.receive_positions):
            for pixel, (x, z) in enumerate(coordinates):
                travel = _travel_time(x, z, angle, position, geometry.sound_speed)
                locations = (recorded - travel - pulse_start - latency[receiver]) * geometry.sample_rate
                weights[firing, receiver, :, pixel] = np.interp(
                    locations, sample_locations, padded_pulse, left=0.0, right=0.0,
                )
    return torch.from_numpy(weights.reshape(-1, len(coordinates))).float()


def _das_reference(geometry, rf, *, f_number, window):
    """Collect triangular interpolation weights directly from measured sample coordinates."""
    tx, _, samples = geometry.measurement_shape
    origins = np.broadcast_to(geometry.time_origin, (tx,))
    latency = geometry.receive_delay or (0.0,) * len(geometry.receive_positions)
    output = []
    for x, z in _coordinates(geometry):
        numerator = np.zeros(rf.shape[:-3])
        denominator = 0.0
        for firing, angle in enumerate(geometry.transmit_angles):
            for receiver, position in enumerate(geometry.receive_positions):
                weight = 1.0
                if f_number is not None:
                    rx_x, rx_z = position
                    radius = (z - rx_z) / (2 * f_number)
                    lateral = abs(x - rx_x)
                    if lateral > radius:
                        continue
                    if radius > 0 and window == "hann":
                        weight = 0.5 * (1 + math.cos(math.pi * lateral / radius))
                    if radius > 0 and window == "tukey25" and lateral > 0.75 * radius:
                        weight = 0.5 * (1 + math.cos(math.pi * (lateral / radius - 0.75) / 0.25))
                travel = _travel_time(x, z, angle, position, geometry.sound_speed)
                position_in_record = (travel + latency[receiver] - origins[firing]) * geometry.sample_rate
                interpolation = np.maximum(0.0, 1 - abs(np.arange(samples) - position_in_record))
                numerator += weight * (rf[..., firing, receiver, :] @ interpolation)
                denominator += weight * interpolation.sum()
        output.append(numerator / denominator if denominator > 0 else numerator)
    return np.stack(output, axis=-1).reshape(*rf.shape[:-3], *geometry.image_shape)


def test_steered_arrival_times_and_per_wave_recording_origins(device):
    angle = math.atan2(4, 3)
    geometry = PlaneWaveGeometry(
        image_shape=(1, 1), pixel_spacing=(0.001, 0.001), image_origin=(0.003, 0.004),
        transmit_angles=(-angle, 0.0, angle), receive_positions=((0.0, 0.0), (0.003, 0.0)),
        sample_rate=1e6, n_samples=12, sound_speed=1000.0, time_origin=(1e-6, 2e-6, 1.05e-6),
    )
    model = PlaneWaveUltrasound(geometry, pulse_start=0.25e-6, layout="HW", execution=ExecutionConfig(device=device))
    assert model.measurement_layout == "TRS"
    assert model.measurement_shape == (3, 2, 12)
    point = torch.tensor([[2.0]], device=device)
    expected = torch.zeros((3, 2, 12), device=device)
    # Outbound physical lengths are 0, 4, and 4.8 mm. The two return legs are 5 and 4 mm.
    expected[0, 0, 4:6] = expected[0, 1, 3:5] = point.new_tensor([1.5, 0.5])
    expected[1, 0, 7:9] = expected[1, 1, 6:8] = point.new_tensor([1.5, 0.5])
    expected[2, 0, 9] = expected[2, 1, 8] = 2.0
    torch.testing.assert_close(model(point), expected)
    torch.testing.assert_close(model.reconstruct(expected), point)


def test_plane_wave_forward_adjoint_and_energy_match_reference(device):
    geometry = PlaneWaveGeometry(
        image_shape=(3, 4), pixel_spacing=(0.0013, 0.0009), image_origin=(-0.0016, 0.0006),
        transmit_angles=(0.43, -0.37, 0.81),
        receive_positions=((-0.0014, 0.0), (0.0002, 0.0), (0.0015, -0.0004), (0.0029, 0.0001)),
        sample_rate=2.6e6, n_samples=11, time_origin=(1.1e-6, 4.2e-6, -0.9e-6), sound_speed=1480.0,
        receive_delay=(0.68e-6, -0.24e-6, 0, 0.15e-6),
    )
    pulse = (-0.25, 1.0, -0.5, 0.15)
    pulse_start = -0.38e-6
    model = PlaneWaveUltrasound(
        geometry, pulse, pulse_start=pulse_start, execution=ExecutionConfig(device="cpu", differentiable=True),
    ).to(device)
    assert model.measurement_layout == "BCTRS"
    reference = _rf_reference(geometry, pulse, pulse_start).to(device)
    generator = torch.Generator(device=device).manual_seed(593)
    image = torch.randn((2, 3, 4, 3), generator=generator, device=device).transpose(-2, -1).requires_grad_()
    tx, rx, samples = geometry.measurement_shape
    rf = torch.randn((2, 3, tx, samples, rx), generator=generator, device=device).transpose(-2, -1)
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    with torch.autocast(device_type=device.type, dtype=dtype):
        projected = model(image)
        adjoint = model.adjoint(rf)
    expected = (image.flatten(-2) @ reference.T).reshape(rf.shape)
    expected_adjoint = (rf.flatten(-3) @ reference).reshape(image.shape)
    torch.testing.assert_close(projected, expected, rtol=3e-5, atol=3e-6)
    torch.testing.assert_close(adjoint, expected_adjoint, rtol=3e-5, atol=3e-6)
    inner = (projected * rf).sum()
    torch.testing.assert_close(inner, (image * adjoint).sum(), rtol=3e-5, atol=3e-6)
    torch.testing.assert_close(torch.autograd.grad(inner, image)[0], adjoint)

    energy = reference.square().sum(0).reshape(geometry.image_shape)
    expected_image = torch.where(energy > 0, expected_adjoint / energy, 0.0)
    torch.testing.assert_close(model.reconstruct(rf), expected_image, rtol=4e-5, atol=3e-6)
    assert model(image[:0]).shape == (0, 3, tx, rx, samples)
    assert model.adjoint(rf[:0]).shape == (0, 3, *geometry.image_shape)
    assert model.beamform(rf[:0]).shape == (0, 3, *geometry.image_shape)


def test_clipping_retains_received_tail_energy_and_zeros_unseen_pixels(device):
    geometry = PlaneWaveGeometry(
        image_shape=(2, 1), pixel_spacing=(0.03, 0.001), image_origin=(0.0, 0.005),
        transmit_angles=(0.0,), receive_positions=((0.0, 0.0),), sample_rate=1e6,
        n_samples=1, time_origin=12e-6, sound_speed=1000.0,
    )
    model = PlaneWaveUltrasound(
        geometry, (1e12, 0.0, 1.0), layout="HW", execution=ExecutionConfig(device=device),
    )
    source = torch.tensor([[3.0], [9.0]], device=device)
    rf = model(source)
    torch.testing.assert_close(rf, source.new_tensor([[[3.0]]]))
    torch.testing.assert_close(model.reconstruct(rf), source.new_tensor([[3.0], [0.0]]))


def test_beamform_counts_only_live_fraction_at_both_recording_edges(device):
    geometry = PlaneWaveGeometry(
        image_shape=(1, 1), pixel_spacing=(0.001, 0.001), image_origin=(0.0, 0.002),
        transmit_angles=(0.0, 0.0, 0.0), receive_positions=((0.0, 0.0),), sample_rate=1e6,
        n_samples=3, time_origin=(4.25e-6, 1.5e-6, 10e-6), sound_speed=1000.0,
    )
    model = PlaneWaveUltrasound(
        geometry, (-3.0, 2.0, 10.0), pulse_start=0.7e-6, layout="HW", execution=ExecutionConfig(device=device),
    )
    traces = torch.tensor([[[8.0, 100.0, 100.0]], [[-54.0, 100.0, 2.0]], [[100.0, 100.0, 100.0]]], device=device)
    # Delay indices are -0.25, 2.5 and -6. Zero padding leaves live weights 0.75, 0.5 and 0.
    weighted_signal = 0.75 * 8 + 0.5 * 2
    torch.testing.assert_close(model.beamform(traces), traces.new_tensor([[weighted_signal / 1.25]]))
    torch.testing.assert_close(model.beamform(traces, normalize=False), traces.new_tensor([[weighted_signal]]))


@pytest.mark.parametrize("f_number, window", [(None, "boxcar"), (0.8, "boxcar"), (0.8, "hann"), (0.8, "tukey25")])
def test_beamform_apodization_matches_independent_das(device, f_number, window):
    geometry = PlaneWaveGeometry(
        image_shape=(3, 4), pixel_spacing=(0.002, 0.001), image_origin=(-0.001, 0.0),
        transmit_angles=(0.15, -0.37, 0.61),
        receive_positions=((-0.001, -0.00025), (0.0, 0.0), (0.002, 0.0004), (0.004, -0.001)),
        sample_rate=1.4e6, n_samples=8, time_origin=(-0.5e-6, 0.09e-6, 1.5e-6), sound_speed=1500.0,
        receive_delay=(0.22e-6, -0.68e-6, -0.31e-6, 0.17e-6),
    )
    model = PlaneWaveUltrasound(geometry, execution=ExecutionConfig(device=device, differentiable=True))
    generator = np.random.default_rng(36)
    traces = generator.normal(size=(2, 3, *geometry.measurement_shape)).astype(np.float32)
    traces = torch.from_numpy(traces).to(device).requires_grad_()
    options = {"receive_f_number": f_number, "receive_window": window}
    expected = _das_reference(geometry, traces.detach().cpu().numpy(), f_number=f_number, window=window)
    result = model.beamform(traces, **options)
    torch.testing.assert_close(result, torch.from_numpy(expected).to(device=device, dtype=torch.float32))
    grad = torch.autograd.grad(result.square().sum(), traces)[0]
    assert grad.abs().max() > 0 and torch.isfinite(grad).all()


def test_coincident_receiver_remains_live_at_zero_aperture_radius(device):
    geometry = PlaneWaveGeometry(
        image_shape=(1, 1), pixel_spacing=(0.001, 0.001), transmit_angles=(0.0,),
        receive_positions=((0.0, 0.0), (0.0, 0.001), (0.001, 0.0)),
        sample_rate=1e6, n_samples=2, sound_speed=1000.0,
    )
    model = PlaneWaveUltrasound(geometry, layout="HW", execution=ExecutionConfig(device=device))
    traces = torch.tensor([[[12.0, 1.0], [600.0, 500.0], [-300.0, 40.0]]], device=device)
    for window in ("boxcar", "hann"):
        expected = traces.new_tensor([[12.0]])
        torch.testing.assert_close(model.beamform(traces, receive_f_number=1.0, receive_window=window), expected)


@pytest.mark.parametrize("samples", [7, 8])
def test_rf_envelope_preserves_dc_and_even_nyquist_components(device, samples):
    phase = 2 * np.pi * np.arange(samples) / samples
    high = 0.4 * np.cos(np.pi * np.arange(samples)) if samples % 2 == 0 else np.full(samples, 0.4)
    traces = np.stack((1 + 2 * np.cos(phase), high + np.cos(phase)), axis=-1)
    analytic = np.stack((1 + 2 * np.exp(1j * phase), high + np.exp(1j * phase)), axis=-1)
    np.testing.assert_allclose(rf_envelope(traces), np.abs(analytic), atol=1e-13)

    tensor = torch.from_numpy(traces.T.copy()).to(device).requires_grad_()
    actual = rf_envelope(tensor, axis=-1)
    torch.testing.assert_close(actual, tensor.new_tensor(np.abs(analytic).T))
    derivative = torch.autograd.grad(actual.square().sum(), tensor)[0]
    assert torch.isfinite(derivative).all() and derivative.abs().max() > 0


def test_beamform_analytic_trace_components_compound_before_magnitude(device):
    geometry = PlaneWaveGeometry(
        image_shape=(1, 1), pixel_spacing=(0.001, 0.001), image_origin=(0.0, 0.002),
        transmit_angles=(0.0,), receive_positions=((0.0, 0.0), (0.0, 0.0)), sample_rate=1e6,
        n_samples=8, time_origin=2.5e-6, sound_speed=1000.0,
    )
    model = PlaneWaveUltrasound(geometry, execution=ExecutionConfig(device=device, differentiable=True))
    phase = torch.arange(8, device=device) * (2 * math.pi / 8)
    traces = torch.stack((torch.stack((phase.cos(), phase.sin())), torch.stack((phase.cos(), -phase.cos()))))
    traces = traces.reshape(2, 1, *geometry.measurement_shape).requires_grad_()
    # At sample 1.5, linear interpolation of each analytic sinusoid scales its amplitude by cos(pi/8).
    # The two equal-frequency traces sum coherently, in quadrature for the first image and in antiphase for the second.
    result = model.beamform(traces, envelope=True)
    expected = traces.new_tensor([math.cos(math.pi / 8) / math.sqrt(2), 0.0]).reshape(2, 1, 1, 1)
    torch.testing.assert_close(result, expected)
    gradient = torch.autograd.grad(result.sum(), traces)[0]
    assert torch.isfinite(gradient).all() and gradient[0].abs().max() > 0


def test_beamform_envelope_derivatives_match_independent_quadrature(device):
    geometry = PlaneWaveGeometry(
        image_shape=(2, 3), pixel_spacing=(0.001, 0.001), image_origin=(-0.001, 0.002),
        transmit_angles=(-0.43, 0.24), receive_positions=((-0.0014, 0.0), (0.002, 0.0)),
        sample_rate=1.6e6, n_samples=11, time_origin=(0.4e-6, 1.2e-6),
    )
    model = PlaneWaveUltrasound(geometry, execution=ExecutionConfig(device=device, differentiable=True))
    random = np.random.default_rng(823)
    shape = (2, 1, *geometry.measurement_shape)
    traces, direction = (random.normal(size=shape).astype(np.float32) for _ in range(2))
    frequencies = np.fft.fftfreq(geometry.n_samples)

    def complex_reference(data):
        quadrature = np.fft.ifft(-1j * np.sign(frequencies) * np.fft.fft(data, axis=-1), axis=-1).real
        components = [_das_reference(geometry, value, f_number=0.8, window="hann") for value in (data, quadrature)]
        return components[0] + 1j * components[1]

    reference = complex_reference(traces)
    difference = complex_reference(direction)
    magnitude = np.abs(reference)
    expected = np.divide((reference.conj() * difference).real, magnitude, out=np.zeros_like(magnitude), where=magnitude > 0)
    source = torch.from_numpy(traces).to(device).requires_grad_()
    tangent = torch.from_numpy(direction).to(device)

    def beamform(data):
        return model.beamform(data, envelope=True, receive_f_number=0.8, receive_window="hann")

    image, jvp = torch.func.jvp(beamform, (source,), (tangent,))
    torch.testing.assert_close(image, source.new_tensor(magnitude), rtol=3e-5, atol=1e-6)
    torch.testing.assert_close(jvp, source.new_tensor(expected), rtol=3e-5, atol=1e-6)
    weights = image.new_tensor(random.normal(size=image.shape))
    gradient = torch.autograd.grad((beamform(source) * weights).sum(), source)[0]
    torch.testing.assert_close((gradient * tangent).sum(), (jvp * weights).sum(), atol=3e-6, rtol=3e-5)


def test_megahertz_probe_localizes_an_independently_simulated_point(device):
    geometry = PlaneWaveGeometry(
        image_shape=(17, 19), pixel_spacing=(0.00018, 0.00018), image_origin=(-0.00162, 0.010),
        transmit_angles=tuple(np.deg2rad([-10, 0, 10])),
        receive_positions=tuple((float(x), 0.0) for x in np.linspace(-0.003, 0.003, 9)),
        sample_rate=20e6, n_samples=400,
    )
    index = (11, 6)
    flat = index[0] * geometry.image_shape[1] + index[1]
    point = replace(geometry, image_shape=(1, 1), image_origin=_coordinates(geometry)[flat])
    samples = np.arange(-8, 9)
    pulse = np.cos(2 * np.pi * samples / 4) * np.exp(-0.5 * (samples / 3.0)**2)
    pulse_start = samples[0] / geometry.sample_rate
    data = 0.8 * _rf_reference(point, pulse, pulse_start).reshape(geometry.measurement_shape).to(device)
    model = PlaneWaveUltrasound(
        geometry, pulse, pulse_start=pulse_start, layout="HW", execution=ExecutionConfig(device=device),
    )
    das = model.beamform(data, receive_f_number=1.2, receive_window="hann")
    estimate = model.reconstruct(data)
    assert das.abs().argmax().item() == flat
    assert estimate.abs().argmax().item() == flat
    assert estimate[index].item() == pytest.approx(0.8, rel=4e-6)


def test_plane_wave_jvp_vmap_and_second_backward(device):
    geometry = PlaneWaveGeometry(
        image_shape=(2, 3), pixel_spacing=(0.001, 0.001), image_origin=(-0.001, 0.002), transmit_angles=(-0.3, 0.1),
        receive_positions=((0.0, 0.0), (0.002, 0.0)), sample_rate=2e6, n_samples=20,
    )
    model = PlaneWaveUltrasound(geometry, (1.0, -0.4), execution=ExecutionConfig(device=device, differentiable=True))
    generator = torch.Generator(device=device).manual_seed(432)
    images = torch.randn((2, 4, 3, *geometry.image_shape), generator=generator, device=device, requires_grad=True)
    count = torch.func.vmap(model.simulate, in_dims=1, out_dims=1)(images)
    expected = torch.stack([model.simulate(item) for item in images.unbind(1)], dim=1)
    torch.testing.assert_close(count, expected)
    mapped_adjoint = torch.func.vmap(model.adjoint, in_dims=1, out_dims=1)(count)
    torch.testing.assert_close(mapped_adjoint, torch.stack([model.adjoint(item) for item in count.unbind(1)], dim=1))

    activity = images[:, 0]
    direction = torch.randn(activity.shape, generator=generator, device=device)
    _, tangent = torch.func.jvp(model.simulate, (activity,), (direction,))
    torch.testing.assert_close(tangent, model.simulate(direction))
    objective = 0.5 * model.simulate(activity).square().sum()
    derivative = torch.autograd.grad(objective, activity, create_graph=True)[0]
    curvature = torch.autograd.grad((derivative * direction).sum(), activity)[0]
    torch.testing.assert_close(curvature, model.adjoint(tangent))


def test_plane_wave_uses_logical_values_of_contiguous_negative_views(device):
    geometry = PlaneWaveGeometry(
        image_shape=(1, 1), pixel_spacing=(0.001, 0.001), image_origin=(0.0, 0.002),
        transmit_angles=(0.0,), receive_positions=((0.0, 0.0),), sample_rate=1e6,
        n_samples=1, time_origin=4e-6, sound_speed=1000.0,
    )
    model = PlaneWaveUltrasound(geometry, layout="HW", execution=ExecutionConfig(device=device, differentiable=True))
    positive_image = torch.ones(geometry.image_shape, device=device, requires_grad=True)
    image = torch.complex(torch.zeros_like(positive_image), positive_image).conj().imag
    positive_trace = torch.ones(geometry.measurement_shape, device=device, requires_grad=True)
    trace = torch.complex(torch.zeros_like(positive_trace), positive_trace).conj().imag
    assert image.is_contiguous() and image.is_neg() and trace.is_contiguous() and trace.is_neg()
    signal = model.simulate(image)
    torch.testing.assert_close(signal, -torch.ones_like(positive_trace))
    torch.testing.assert_close(model.adjoint(trace), -torch.ones_like(positive_image))
    torch.testing.assert_close(model.beamform(trace), -torch.ones_like(positive_image))
    gradient = torch.autograd.grad(signal.sum(), positive_image)[0]
    torch.testing.assert_close(gradient, -torch.ones_like(positive_image))


def test_plane_wave_zero_weights_ignore_nonfinite_values_outside_support(device):
    geometry = PlaneWaveGeometry(
        image_shape=(2, 1), pixel_spacing=(0.02, 0.001), image_origin=(0.0, 0.002),
        transmit_angles=(0.0, 0.0), receive_positions=((0.0, 0.0),), sample_rate=1e6,
        n_samples=3, time_origin=(4e-6, 100e-6), sound_speed=1000.0,
    )
    model = PlaneWaveUltrasound(geometry, layout="HW", execution=ExecutionConfig(device=device))
    image = torch.tensor([[2.0], [math.nan]], device=device)
    rf = torch.tensor([[[3.0, math.inf, math.nan]], [[math.nan, math.inf, -math.inf]]], device=device)
    torch.testing.assert_close(model.simulate(image), image.new_tensor([[[2.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]]]))
    torch.testing.assert_close(model.adjoint(rf), image.new_tensor([[3.0], [0.0]]))
    torch.testing.assert_close(model.beamform(rf), image.new_tensor([[3.0], [0.0]]))


def test_plane_wave_small_workspace_partial_tiles_match_reference(device, monkeypatch):
    geometry = PlaneWaveGeometry(
        image_shape=(3, 3), pixel_spacing=(0.00045, 0.00062), image_origin=(-0.0007, 0.001),
        transmit_angles=(-0.29, 0.15, 0.37),
        receive_positions=tuple((float(x), 0.0) for x in np.linspace(-0.003, 0.003, 47)),
        sample_rate=2.6e6, n_samples=9, time_origin=(-0.6e-6, 1.1e-6, 2.1e-6),
    )
    pulse, pulse_start = (1.0, -0.4, 0.2), -0.13e-6
    # With batch size 6, this forces two-pixel and 128-pair tiles. Both final tiles are partial.
    monkeypatch.setattr(_plane_wave_delays, "_MAX_TILE_VALUES", 6 * 2 * 128)
    monkeypatch.setattr(_plane_wave_delays._plane_wave_cuda, "available", lambda transpose, device_index: False)
    model = PlaneWaveUltrasound(geometry, pulse, pulse_start=pulse_start, execution=ExecutionConfig(device=device))
    reference = _rf_reference(geometry, pulse, pulse_start).to(device)
    generator = torch.Generator(device=device).manual_seed(323)
    activity = torch.randn((2, 3, *geometry.image_shape), generator=generator, device=device)
    data = torch.randn((2, 3, *geometry.measurement_shape), generator=generator, device=device)
    projected = (activity.flatten(-2) @ reference.T).reshape_as(data)
    backprojected = (data.flatten(-3) @ reference).reshape_as(activity)
    torch.testing.assert_close(model(activity), projected, rtol=3e-5, atol=4e-6)
    torch.testing.assert_close(model.adjoint(data), backprojected, rtol=3e-5, atol=4e-6)
    options = {"receive_f_number": 1.1, "receive_window": "hann"}
    expected = _das_reference(geometry, data.cpu().numpy(), f_number=1.1, window="hann")
    torch.testing.assert_close(model.beamform(data, **options), activity.new_tensor(expected), rtol=3e-5, atol=4e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_plane_wave_native_das_and_adjoint_run_on_current_cuda_stream(monkeypatch):
    native = _plane_wave_delays._plane_wave_cuda
    if not native.available(False):
        pytest.skip("Native CUDA plane-wave scatter unavailable")
    geometry = PlaneWaveGeometry(
        image_shape=(4, 11), pixel_spacing=(0.0005, 0.0007), image_origin=(-0.0017, 0.0024),
        transmit_angles=(-0.57, 0.29, -0.12),
        receive_positions=tuple((float(x), 0.0) for x in np.linspace(-0.002, 0.003, 7)),
        sample_rate=2.8e6, n_samples=19, time_origin=(1.0e-6, 2.25e-6, -0.4e-6),
        receive_delay=tuple(np.linspace(-0.21e-6, 0.89e-6, 7)),
    )
    device = torch.device("cuda")
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        model = PlaneWaveUltrasound(geometry, (0.2, 1.0, -0.4), execution=ExecutionConfig(device=device, differentiable=True))
        generator = torch.Generator(device=device).manual_seed(42)
        image = torch.randn((2, 2, *geometry.image_shape), generator=generator, device=device)
        rf = torch.randn((2, 2, *geometry.measurement_shape), generator=generator, device=device).requires_grad_()
        projected = model(image)
        das = model.beamform(rf, receive_f_number=0.9, receive_window="tukey25")
        das_transpose = torch.autograd.grad((das * image).sum(), rf)[0]
        adjoint = model.adjoint(rf)
        monkeypatch.setattr(native, "available", lambda transpose, device_index: False)
        reference = model.beamform(rf, receive_f_number=0.9, receive_window="tukey25")
        reference_transpose = torch.autograd.grad((reference * image).sum(), rf)[0]
        expected = (model(image), model.adjoint(rf), reference, reference_transpose)
    torch.cuda.current_stream(device).wait_stream(stream)
    for actual, item in zip((projected, adjoint, das, das_transpose), expected):
        torch.testing.assert_close(actual, item, rtol=4e-5, atol=4e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("normalize", [False, True])
def test_cuda_partial_tiles_compound_both_components_and_match_gradients(monkeypatch, normalize):
    native = _plane_wave_delays._plane_wave_cuda
    if not native.available(False):
        pytest.skip("Native CUDA plane-wave scatter unavailable")
    geometry = PlaneWaveGeometry(
        image_shape=(13, 21), pixel_spacing=(0.00043, 0.00032), image_origin=(-0.0032, 0.0003),
        transmit_angles=(-0.42, -0.09, 0.0, 0.21, 0.31),
        receive_positions=tuple((float(x), 0.0) for x in np.linspace(-0.0024, 0.0024, 9)),
        sample_rate=3.6e6, n_samples=27, time_origin=(0.7e-6, -1.5e-6, 0.0, 0.4e-6, 1.2e-6),
        receive_delay=tuple(np.linspace(-0.76e-6, 0.24e-6, 9)),
    )
    # Two full 128-pixel tiles followed by a 17-pixel remainder.
    monkeypatch.setattr(native, "_PATH_ELEMENTS", (5 + 9) * 128)
    model = PlaneWaveUltrasound(geometry, (0.3, 1.0, -0.5), execution=ExecutionConfig(device="cuda", differentiable=True))
    rng = torch.Generator(device="cuda").manual_seed(43)
    image = torch.randn((2, 2, *geometry.image_shape), generator=rng, device="cuda")
    rf = torch.randn((2, 2, 5, 27, 9), generator=rng, device="cuda").transpose(-1, -2).requires_grad_()

    def operations():
        das = model.beamform(rf, receive_f_number=1.4, receive_window="tukey25", envelope=True, normalize=normalize)
        grad, = torch.autograd.grad((das * image).sum(), rf)
        return das, grad, model(image), model.adjoint(rf)

    actual = operations()
    monkeypatch.setattr(native, "available", lambda transpose, device_index: False)
    for output, reference in zip(actual, operations()):
        torch.testing.assert_close(output, reference, rtol=4e-5, atol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("taps", [2, 13, 128, 129])
def test_cuda_pulse_filter_matches_valid_correlation_and_transpose(monkeypatch, taps):
    native = _plane_wave_delays._plane_wave_cuda
    if not native.available(True):
        pytest.skip("Native CUDA plane-wave filter unavailable")
    geometry = PlaneWaveGeometry(
        image_shape=(1, 1), pixel_spacing=(0.001, 0.001), transmit_angles=(0.0, 0.2),
        receive_positions=((0.0, 0.0),), sample_rate=2e6, n_samples=19,
    )
    rng = torch.Generator(device="cuda").manual_seed(taps)
    pulse = torch.randn(taps, generator=rng, device="cuda")
    model = PlaneWaveUltrasound(geometry, pulse, execution=ExecutionConfig(device="cuda"))
    padded = torch.randn((9, 2, 19 + taps - 1), device="cuda", generator=rng)
    probe = torch.randn((9, 2, 19), device="cuda", generator=rng)
    negative = torch.complex(torch.zeros_like(probe), probe).conj().imag
    assert negative.is_neg()
    projected = model._operator._filter(padded, False)
    adjoint = model._operator._filter(negative, True)
    expected = (padded.double().unfold(-1, taps, 1) @ pulse.double().flip(0)).float()
    torch.testing.assert_close(projected, expected, rtol=1e-5, atol=1e-5)
    monkeypatch.setattr(native, "available", lambda transpose, device_index: False)
    torch.testing.assert_close(adjoint, model._operator._filter(-probe, True), rtol=1e-5, atol=1e-5)


def test_plane_wave_validation_and_numpy_io():
    args = dict(
        image_shape=(2, 3), pixel_spacing=(0.001, 0.001), transmit_angles=(0.0, 0.15),
        receive_positions=((0.0, 0.0),), sample_rate=1e6, n_samples=8,
    )
    for angles in ((), (math.nan,), (math.pi / 2,), (-math.pi / 2,), (False,)):
        with pytest.raises(ValueError):
            PlaneWaveGeometry(**{**args, "transmit_angles": angles})
    for time_origin in ((0.0,), (0.0, math.inf), False):
        with pytest.raises(ValueError):
            PlaneWaveGeometry(**args, time_origin=time_origin)
    for delay in ((), (False,), (math.inf,), (0.0, 0.0), 0.0):
        with pytest.raises(ValueError, match="receive_delay"):
            PlaneWaveGeometry(**args, receive_delay=delay)

    geometry = PlaneWaveGeometry(**args)
    pulse = np.array([1.0, -0.2], dtype=np.float32)
    model = PlaneWaveUltrasound(geometry, pulse, execution=ExecutionConfig(device="cpu", output="numpy"))
    image = np.ones((2, 3, *geometry.image_shape), dtype=np.float32)[..., ::-1]
    traces = model(image)
    assert isinstance(traces, np.ndarray)
    assert traces.shape == (2, 3, *geometry.measurement_shape)
    pulse[:] = 10
    np.testing.assert_array_equal(model(image), traces)
    np.testing.assert_array_equal(image, 1.0)
    for options in ({"receive_f_number": 0.0}, {"receive_window": "hann"}, {"receive_window": "hamming"}):
        with pytest.raises((TypeError, ValueError)):
            model.beamform(traces, **options)
