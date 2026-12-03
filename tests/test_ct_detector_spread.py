import math

import numpy as np
import pytest
import torch

from tactomo.ct import DetectorSpread
from tactomo.ct.detector_spread import _DetectorSpread


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


def _dense_spread(weights, native_pitch, target_pitch, panel):
    mass = weights / weights.sum()
    overlaps = []
    for size, extent, native, target in zip(weights.shape, panel, native_pitch, target_pitch):
        source = (np.arange(size) - size // 2)[None, :] * native
        destination = np.arange(-extent + 1, extent)[:, None] * target
        left = np.maximum(source - native / 2, destination - target / 2)
        right = np.minimum(source + native / 2, destination + target / 2)
        overlaps.append(np.maximum(right - left, 0) / native)
    rebinned = overlaps[0] @ mass
    if len(panel) == 2:
        rebinned = rebinned @ overlaps[1].T
    coordinates = np.asarray(tuple(np.ndindex(panel)))
    indices = coordinates[:, None, :] - coordinates[None, :, :] + np.asarray(panel) - 1
    return rebinned[tuple(indices[..., axis] for axis in range(len(panel)))]


def test_detector_spread_configuration_owns_immutable_unit_masses():
    raw = torch.tensor([3.0, 5.0, 2.0], dtype=torch.float64, requires_grad=True)
    configuration = DetectorSpread(raw, 0.8)
    saved = configuration.weights
    deltas = configuration.weights
    deltas.zero_()
    with torch.no_grad():
        raw.fill_(30)
    assert not saved.requires_grad and configuration.pitch_mm == 0.8
    torch.testing.assert_close(configuration.weights, torch.tensor([0.3, 0.5, 0.2], dtype=torch.float64))
    with pytest.raises(AttributeError):
        configuration.pitch_mm = 2.0


def test_asymmetric_spread_sends_mass_to_positive_detector_offsets_and_loses_edges(device):
    configuration = DetectorSpread(np.array([1.0, 1.0, 2.0]), 0.7)
    operator = _DetectorSpread(configuration, (3,), (0.7,)).to(device)
    central = torch.tensor([0.0, 1.0, 0.0], device=device)
    right = torch.tensor([0.0, 0.0, 1.0], device=device)
    torch.testing.assert_close(operator(central), central.new_tensor([0.25, 0.25, 0.50]))
    torch.testing.assert_close(operator(right), central.new_tensor([0.0, 0.25, 0.25]))
    torch.testing.assert_close(operator.adjoint(central), central.new_tensor([0.50, 0.25, 0.25]))
    single = _DetectorSpread(configuration, (1,), (0.7,)).to(device)
    torch.testing.assert_close(single(right[-1:]), central.new_tensor([0.25]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("panel, shape, native, target", [
    ((6,), (7,), (1.2,), (0.7,)),
    ((5, 4), (3, 5), (0.82, 2.2), (0.4, 1.6)),
    ((12, 13), (15, 17), (0.82, 2.2), (0.82, 2.2)),
])
def test_spread_and_covariance_match_dense_overlap_operator(device, dtype, panel, shape, native, target):
    random = np.random.default_rng(422)
    raw = random.uniform(0, 1, size=shape)
    matrix = torch.as_tensor(_dense_spread(raw, native, target, panel), dtype=dtype, device=device)
    operator = _DetectorSpread(DetectorSpread(raw, native), panel, target).to(device)
    source = torch.tensor(random.normal(size=(2, 3, *panel)), dtype=dtype, device=device)
    image = torch._neg_view(source.transpose(0, 1)).requires_grad_()
    probe = source.new_tensor(random.normal(size=image.shape))
    variance = source.new_tensor(random.uniform(0.2, 1.8, size=panel))
    cells = math.prod(panel)
    expected_forward = (image.reshape(-1, cells) @ matrix.T).reshape_as(image)
    expected_adjoint = (probe.reshape(-1, cells) @ matrix).reshape_as(image)
    expected_covariance = ((expected_adjoint.reshape(-1, cells) * variance.flatten()) @ matrix.T).reshape_as(probe)

    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    with torch.autocast(device_type=device.type, dtype=amp_dtype):
        actual = operator(image)
        adjoint = operator.adjoint(probe)
    tol = {torch.float32: dict(rtol=3e-5, atol=1e-6), torch.float64: dict(rtol=1e-12, atol=5e-14)}[dtype]
    torch.testing.assert_close(actual, expected_forward, **tol)
    torch.testing.assert_close(adjoint, expected_adjoint, **tol)
    torch.testing.assert_close(operator.covariance_multiply(variance, probe), expected_covariance, **tol)
    gradient = torch.autograd.grad((actual * probe).sum(), image)[0]
    torch.testing.assert_close(gradient, expected_adjoint, **tol)


def test_spread_supports_empty_batches_and_pytorch_function_transforms(device):
    operator = _DetectorSpread(DetectorSpread(np.array([1.0, 2.0, 0.3]), 1.0), (4,), (1.0,)).to(device)
    source = torch.arange(24, device=device, dtype=torch.float64).reshape(2, 3, 4)
    direction = source.cos()
    _, tangent = torch.func.jvp(operator, (source,), (direction,))
    torch.testing.assert_close(tangent, operator(direction))
    actual = torch.func.vmap(operator, in_dims=1, out_dims=1)(source)
    torch.testing.assert_close(actual, operator(source))
    empty = source[:0].requires_grad_()
    result = operator(empty)
    assert result.shape == empty.shape
    assert torch.autograd.grad(result.sum(), empty)[0].shape == empty.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@torch.no_grad()
def test_spread_kernel_lives_until_side_stream_finishes():
    panel = (12, 11)
    configuration = DetectorSpread(torch.arange(1, 26, dtype=torch.float32).reshape(5, 5), 1.0)
    source = torch.ones((2, *panel), device="cuda")
    operator = _DetectorSpread(configuration, panel, 1.0).cuda()
    reference = operator(source)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        operator(source)  # Warm convolution before the delayed dispatch.
    side.synchronize()
    with torch.cuda.stream(side):
        torch.cuda._sleep(350_000_000)
        delayed = operator(source)
    del operator
    # Request same-size blocks on the allocation stream while the side
    # stream still has an outstanding read of the original calibration.
    replacement = [torch.full((5, 5), 8.0, device="cuda") for _ in range(16)]
    side.synchronize()
    del replacement
    torch.testing.assert_close(delayed, reference)


@pytest.mark.parametrize("weights, pitch", [
    (np.ones(2), 1.0), (np.ones((3, 0)), 1.0), (np.zeros(3), 1.0),
    (np.array([1, -1, 1]), 1.0), (np.ones((3, 3)), (1.0, 0.0)),
])
def test_invalid_detector_spread_calibration(weights, pitch):
    with pytest.raises(ValueError):
        DetectorSpread(weights, pitch)
