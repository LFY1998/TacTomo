import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig, LinearImagingSystem
from tactomo.ultrasound import PulseEchoGeometry, PulseEchoUltrasound


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return torch.device(request.param)


def _reference_matrix(geometry, pulse, pulse_start):
    """Evaluate continuous, linearly interpolated pulse independently."""
    height, width = geometry.image_shape
    dz, dx = geometry.pixel_spacing
    x0, z0 = geometry.image_origin
    coordinates = [
        (x0 + x * dx, z0 + z * dz) for z in range(height) for x in range(width)
    ]
    recorded_times = geometry.time_origin + np.arange(geometry.n_samples) / geometry.sample_rate
    waveform = np.pad(np.asarray(pulse, dtype=np.float64), (1, 1))
    sample_locations = np.arange(-1, len(pulse) + 1)
    response = []
    latency = geometry.receive_delay or (0.0,) * len(geometry.receive_positions)
    for tx_x, tx_z in geometry.transmit_positions:
        for (rx_x, rx_z), receive_delay in zip(geometry.receive_positions, latency):
            columns = []
            for x, z in coordinates:
                length = math.hypot(x - tx_x, z - tx_z) + math.hypot(x - rx_x, z - rx_z)
                travel = length / geometry.sound_speed
                times = (recorded_times - travel - pulse_start - receive_delay) * geometry.sample_rate
                columns.append(np.interp(times, sample_locations, waveform, left=0.0, right=0.0))
            response.append(np.stack(columns, axis=-1))
    return torch.tensor(np.concatenate(response), dtype=torch.float32)


def test_analytic_monostatic_and_bistatic_arrival_times(device):
    # 4 mm outbound, 4 mm for the monostatic return, and 5 mm for
    # the bistatic return from the 3-4-5 distance triangle.
    geometry = PulseEchoGeometry(
        image_shape=(1, 1), pixel_spacing=(0.001, 0.001),
        transmit_positions=((0.0, 0.0),), receive_positions=((0.0, 0.0), (0.003, 0.0)),
        image_origin=(0.0, 0.004), sound_speed=1000.0, sample_rate=1e6, n_samples=12,
    )
    system = PulseEchoUltrasound(geometry, [1.0], layout="HW", execution=ExecutionConfig(device=device))
    point = torch.tensor([[2.0]], device=device)
    rf = system.simulate(point)
    expected = torch.zeros((1, 2, 12), device=device)
    expected[0, 0, 8] = 2.0
    expected[0, 1, 9] = 2.0
    torch.testing.assert_close(rf, expected)
    torch.testing.assert_close(system.reconstruct(rf), point)


def test_fractional_delay_with_pulse_and_recording_origins(device):
    # First row: 10 us two-way delay and 11.5 us recording start give
    # -1.5 samples. Second row lies entirely beyond the acquisition window.
    geometry = PulseEchoGeometry(
        image_shape=(2, 1), pixel_spacing=(0.02, 0.001), image_origin=(0.0, 0.005),
        transmit_positions=((0.0, 0.0),), sample_rate=1e6, n_samples=2,
        time_origin=11.5e-6, sound_speed=1000.0,
    )
    system = PulseEchoUltrasound(geometry, [1.0, 2.0, 4.0], layout="HW", execution=ExecutionConfig(device=device))
    source = torch.tensor([[2.0], [9.0]], device=device)
    expected = torch.tensor([[[6.0, 4.0]]], device=device)
    torch.testing.assert_close(system(source), expected)
    torch.testing.assert_close(system.adjoint(expected), torch.tensor([[26.0], [0.0]], device=device))
    torch.testing.assert_close(system.reconstruct(expected), torch.tensor([[2.0], [0.0]], device=device))

    delayed_pulse = PulseEchoUltrasound(
        geometry, [1.0, 2.0, 4.0], pulse_start=0.5e-6, layout="HW", execution=ExecutionConfig(device=device)
    )
    torch.testing.assert_close(delayed_pulse(source), torch.tensor([[[4.0, 8.0]]], device=device))


def test_forward_and_matched_adjoint_against_independent_rf_reference(device):
    geometry = PulseEchoGeometry(
        image_shape=(3, 4), pixel_spacing=(0.0013, 0.0009), image_origin=(-0.0016, 0.0002),
        transmit_positions=((-0.002, 0.0), (0.0001, -0.0005)),
        receive_positions=((-0.0014, 0.0), (0.0015, -0.0004), (0.0029, 0.0001)),
        sample_rate=2.2e6, n_samples=9, time_origin=1.1e-6, sound_speed=1480.0,
        receive_delay=(0.73e-6, -0.15e-6, 0.0),
    )
    pulse = (-0.25, 1.0, -0.5, 0.15)
    pulse_start = -0.38e-6
    model = PulseEchoUltrasound(
        geometry, pulse, pulse_start=pulse_start,
        execution=ExecutionConfig(device=device, differentiable=True),
    )
    assert isinstance(model, LinearImagingSystem)
    assert model.measurement_layout == "BCTRS"
    reference = _reference_matrix(geometry, pulse, pulse_start).to(device)
    generator = torch.Generator(device=device).manual_seed(19)
    image = torch.randn((2, 2, 4, 3), device=device, generator=generator).transpose(-1, -2).requires_grad_()
    measurements = torch.randn((2, 2, *geometry.measurement_shape), device=device, generator=generator)
    expected = (image.flatten(-2) @ reference.T).reshape(measurements.shape)
    expected_adjoint = (measurements.flatten(-3) @ reference).reshape(image.shape)

    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    with torch.autocast(device.type, dtype=amp_dtype):
        rf = model(image)
        backprojection = model.adjoint(measurements)
    assert rf.dtype == torch.float32
    torch.testing.assert_close(rf, expected, atol=4e-6, rtol=4e-5)
    torch.testing.assert_close(backprojection, expected_adjoint, atol=4e-6, rtol=4e-5)
    lhs = (rf * measurements).sum()
    torch.testing.assert_close(lhs, (image * backprojection).sum(), atol=4e-6, rtol=4e-5)
    torch.testing.assert_close(torch.autograd.grad(lhs, image)[0], backprojection, atol=4e-6, rtol=4e-5)

    sensitivity = reference.square().sum(0).reshape(geometry.image_shape)
    expected_reconstruction = torch.where(sensitivity > 0, expected_adjoint / sensitivity, 0.0)
    torch.testing.assert_close(model.reconstruct(measurements), expected_reconstruction, atol=4e-6, rtol=5e-5)


def test_array_localizes_an_isolated_reflector(device):
    sensors = tuple((float(x), 0.0) for x in np.linspace(-0.005, 0.005, 5))
    geometry = PulseEchoGeometry(
        image_shape=(11, 13), pixel_spacing=(0.00055, 0.0006), image_origin=(-0.0036, 0.0048),
        transmit_positions=sensors, sample_rate=12e6, n_samples=280,
    )
    sample_offsets = np.arange(-5, 6)
    pulse = np.cos(2 * np.pi * sample_offsets / 4) * np.exp(-0.5 * (sample_offsets / 2.1)**2)
    system = PulseEchoUltrasound(
        geometry, pulse, pulse_start=-5 / geometry.sample_rate, layout="HW",
        execution=ExecutionConfig(device=device),
    )
    point = torch.zeros(geometry.image_shape, device=device)
    index = (6, 4)
    point[index] = 0.8
    reference = _reference_matrix(geometry, pulse, -5 / geometry.sample_rate).to(device)
    recorded = (reference @ point.flatten()).reshape(geometry.measurement_shape)
    image = system.reconstruct(recorded)
    assert int(image.abs().argmax()) == index[0] * geometry.image_shape[1] + index[1]
    assert image[index].item() == pytest.approx(0.8, rel=3e-6)


def test_pulse_echo_delay_pair_supports_jvp_vmap_and_hessian(device):
    geometry = PulseEchoGeometry(
        image_shape=(3, 4), pixel_spacing=(0.0007, 0.0009), image_origin=(-0.001, 0.002),
        transmit_positions=((-0.001, 0.0), (0.001, 0.0)), sample_rate=2e6, n_samples=13,
        receive_delay=(0.13e-6, -0.19e-6),
    )
    pulse = (1.0, -0.35, 0.15)
    model = PulseEchoUltrasound(
        geometry, pulse, layout="HW", execution=ExecutionConfig(device=device, differentiable=True),
    )
    reference = _reference_matrix(geometry, pulse, 0.0).to(device)
    generator = torch.Generator(device=device).manual_seed(401)
    images = torch.randn((2, *geometry.image_shape), generator=generator, device=device)
    measured = torch.func.vmap(model.simulate)(images)
    expected = images.flatten(1) @ reference.T
    torch.testing.assert_close(measured.flatten(1), expected)
    torch.testing.assert_close(torch.func.vmap(model.adjoint)(measured).flatten(1), expected @ reference)

    image, direction = images.unbind()
    image = image.detach().requires_grad_()
    _, tangent = torch.func.jvp(model.simulate, (image,), (direction,))
    torch.testing.assert_close(tangent.flatten(), expected[1])
    gradient, = torch.autograd.grad(0.5 * model(image).square().sum(), image, create_graph=True)
    curvature, = torch.autograd.grad((gradient * direction).sum(), image)
    torch.testing.assert_close(curvature.flatten(), expected[1] @ reference)


def test_numpy_output_empty_batches_and_fixed_pulse():
    geometry = PulseEchoGeometry(
        image_shape=(2, 3), pixel_spacing=(0.001, 0.001),
        transmit_positions=((0.0, 0.0),), n_samples=8, sample_rate=1e6,
    )
    pulse = np.array([1.0, -0.2], dtype=np.float32)
    model = PulseEchoUltrasound(geometry, pulse, execution=ExecutionConfig(device="cpu", output="numpy"))
    image = np.ones((2, 3, 2, 3), dtype=np.float32)[..., ::-1]
    measurements = model(image)
    assert isinstance(measurements, np.ndarray)
    assert measurements.shape == (2, 3, 1, 1, 8)
    pulse[:] = 10
    np.testing.assert_array_equal(model(image), measurements)
    np.testing.assert_array_equal(image, 1)
    assert model(image[:0]).shape == (0, 3, 1, 1, 8)
    assert model.adjoint(measurements[:0]).shape == (0, 3, 2, 3)


def test_clipped_strong_pulse_peak_does_not_erase_received_tail_energy():
    geometry = PulseEchoGeometry(
        image_shape=(1, 1), pixel_spacing=(0.001, 0.001), image_origin=(0.0, 0.005),
        transmit_positions=((0.0, 0.0),), sample_rate=1e6, n_samples=1,
        time_origin=12e-6, sound_speed=1000.0,
    )
    system = PulseEchoUltrasound(
        geometry, [1e12, 0.0, 1.0], layout="HW", execution=ExecutionConfig(device="cpu")
    )
    source = torch.tensor([[3.0]])
    torch.testing.assert_close(system(source), torch.tensor([[[3.0]]]))
    torch.testing.assert_close(system.reconstruct(system(source)), source)


def test_invalid_samples_positions_layout_and_pulse():
    args = dict(image_shape=(2, 3), pixel_spacing=(0.001, 0.001), n_samples=8, sample_rate=1e6)
    with pytest.raises(ValueError, match="at least one"):
        PulseEchoGeometry(**args, transmit_positions=())
    for delay in ((), (math.nan,), (0.0, 0.0), 0.0):
        with pytest.raises(ValueError, match="receive_delay"):
            PulseEchoGeometry(**args, transmit_positions=((0.0, 0.0),), receive_delay=delay)
    geometry = PulseEchoGeometry(**args, transmit_positions=((0.0, 0.0),))
    with pytest.raises(ValueError, match="positive"):
        PulseEchoGeometry(**{**args, "sample_rate": 0.0}, transmit_positions=((0.0, 0.0),))
    execution = ExecutionConfig(device="cpu")
    with pytest.raises(ValueError, match="at least one nonzero value"):
        PulseEchoUltrasound(geometry, [0.0, 0.0], execution=execution)
    with pytest.raises(ValueError, match="Pulse must"):
        PulseEchoUltrasound(geometry, [float("inf")], execution=execution)
    device = PulseEchoUltrasound(geometry, [1.0], layout="HW", execution=execution)
    with pytest.raises(ValueError, match="TRS"):
        device.adjoint(torch.zeros(8))
    with pytest.raises(TypeError, match="real"):
        device.simulate(torch.ones((2, 3), dtype=torch.complex64))
