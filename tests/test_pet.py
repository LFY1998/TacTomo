import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig, LinearImagingSystem
from tactomo.pet import RingGeometry, RingPET


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


def _independent_matrix(geometry, attenuation, pair_sensitivity):
    """Intersect each LOR independently with each cell's two coordinate slabs."""
    height, width = geometry.image_shape
    dy, dx = geometry.pixel_spacing
    positions = []
    for detector in range(geometry.n_detectors):
        angle = geometry.angle_offset + detector * math.tau / geometry.n_detectors
        positions.append(geometry.detector_radius * np.array((math.cos(angle), math.sin(angle))))
    lengths = np.zeros((geometry.n_lors, height, width), dtype=np.float64)
    for ray, (first, second) in enumerate(geometry.detector_pairs):
        start, stop = positions[first], positions[second]
        delta = stop - start
        for row in range(height):
            for column in range(width):
                low = np.array(((column - width / 2) * dx, (row - height / 2) * dy))
                high = low + (dx, dy)
                enter, leave = 0.0, 1.0
                for axis in range(2):
                    if abs(delta[axis]) <= 1e-13:
                        if not low[axis] <= start[axis] < high[axis]:
                            leave = enter
                            break
                        continue
                    t0, t1 = sorted((
                        (low[axis] - start[axis]) / delta[axis],
                        (high[axis] - start[axis]) / delta[axis],
                    ))
                    enter, leave = max(enter, t0), min(leave, t1)
                lengths[ray, row, column] = max(0.0, leave - enter) * np.linalg.norm(delta)
    weights = np.asarray(pair_sensitivity) * geometry.dwell_time
    weights = weights * np.exp(-(lengths * np.asarray(attenuation)).sum(axis=(1, 2)))
    return torch.from_numpy((lengths * weights[:, None, None]).reshape(geometry.n_lors, -1)).float()


def test_coincidence_attenuation_is_shared_by_pixels_on_the_lor(device):
    geometry = RingGeometry(
        (1, 2), 4, 5.0, pixel_spacing=(2.0, 1.0),
        detector_pairs=((2, 0),), dwell_time=2.5,
    )
    assert geometry.detector_pairs == ((0, 2),)
    model = RingPET(
        geometry, layout="HW", attenuation=np.log([[2.0, 4.0]]), sensitivity=(0.8,),
        execution=ExecutionConfig(device=device),
    )
    # Both 1 mm cells lie on the same LOR. The event survival factor is
    # 1/2 * 1/4 = 1/8, irrespective of which cell contains the emission.
    activity = torch.tensor([[2.0, 6.0]], device=device)
    torch.testing.assert_close(model(activity), torch.tensor([2.0], device=device))
    weights = model.adjoint(torch.ones(1, device=device))
    torch.testing.assert_close(weights, torch.tensor([[0.25, 0.25]], device=device))


def test_ray_is_finite_between_detectors():
    geometry = RingGeometry((1, 1), 2, 2.0, pixel_spacing=(20.0, 20.0))
    model = RingPET(geometry, layout="HW", execution=ExecutionConfig(device="cpu"))
    torch.testing.assert_close(model(torch.ones(1, 1)), torch.tensor([4.0]))


def test_forward_and_adjoint_match_independent_oracle_with_autograd(device):
    geometry = RingGeometry(
        (4, 5), 12, 4.1, pixel_spacing=(0.81, 0.99), angle_offset=0.129, dwell_time=2.1,
        detector_pairs=((11, 4), (0, 6), (2, 5), (9, 1), (5, 8), (7, 3), (3, 11)),
    )
    attenuation = np.linspace(0, 0.24, num=20).reshape(4, 5)
    sensitivity = np.array([0.65, 1.1, 0.7, 0.0, 0.32, 1.0, 0.58])
    reference = _independent_matrix(geometry, attenuation, sensitivity).to(device)
    model = RingPET(
        geometry, attenuation=attenuation, sensitivity=sensitivity,
        execution=ExecutionConfig(device="cpu", differentiable=True),
    ).to(device)
    assert isinstance(model, LinearImagingSystem)
    generator = torch.Generator(device=device).manual_seed(412)
    source = torch.randn((2, 3, 5, 4), generator=generator, device=device).transpose(-2, -1).requires_grad_()
    measurement = torch.randn((2, 3, geometry.n_lors), generator=generator, device=device)
    lo = torch.float16 if device.type == "cuda" else torch.bfloat16
    with torch.autocast(device_type=device.type, dtype=lo):
        actual = model(source)
    adjoint = model.adjoint(measurement)

    torch.testing.assert_close(actual, source.flatten(-2) @ reference.T)
    torch.testing.assert_close(adjoint.flatten(-2), measurement @ reference)
    inner = (actual * measurement).sum()
    torch.testing.assert_close(inner, (source * adjoint).sum())
    torch.testing.assert_close(torch.autograd.grad(inner, source)[0], adjoint)


def test_mlem_reduces_poisson_objective_for_independent_data(device):
    geometry = RingGeometry((5, 6), 20, 6.1, angle_offset=0.197, dwell_time=2.6)
    attenuation = np.linspace(0, 0.15, num=30).reshape(5, 6)
    sensitivity = np.linspace(0.4, 1.2, num=geometry.n_lors)
    reference = _independent_matrix(geometry, attenuation, sensitivity).to(device)
    model = RingPET(
        geometry, layout="HW", attenuation=attenuation, sensitivity=sensitivity,
        execution=ExecutionConfig(device=device),
    )
    truth = torch.full((5, 6), 0.25, device=device)
    truth[1:4, 1:3] = 3.2
    truth[2:4, 4:6] = 1.45
    background = 0.3
    observed = reference @ truth.flatten() + background

    def objective(image):
        expectation = reference @ image.flatten() + background
        return (expectation - observed * expectation.log()).sum()

    initial = torch.ones_like(truth)
    one = model.reconstruct(observed, iterations=1, background=background)
    result = model.reconstruct(observed, iterations=24, background=background)
    assert objective(result) < objective(one) < objective(initial)
    assert (result - truth).square().mean() < 0.20 * (initial - truth).square().mean()
    assert torch.all(torch.isfinite(result) & (result >= 0))


def test_poisson_rate_includes_known_background(device):
    geometry = RingGeometry((1, 1), 2, 2.0)
    model = RingPET(geometry, execution=ExecutionConfig(device=device, differentiable=True))
    activity = torch.full((8192, 1, 1, 1), 2.0, device=device, requires_grad=True)
    first = model.observe(activity, background=1.0, generator=torch.Generator(device=device).manual_seed(3))
    second = model.observe(activity, background=1.0, generator=torch.Generator(device=device).manual_seed(3))
    assert torch.equal(first, second)
    assert not first.requires_grad
    assert torch.equal(first, first.round())
    assert first.mean().item() == pytest.approx(3.0, abs=0.10)
    assert first.var().item() == pytest.approx(3.0, abs=0.20)


def test_pet_validation_and_numpy_io():
    geometry = RingGeometry((3, 3), 4, 2.0)
    config = ExecutionConfig(device="cpu", output="numpy")
    model = RingPET(geometry, sensitivity=0.0, execution=config)
    activity = np.ones((2, 1, *geometry.image_shape), dtype=np.float32)[..., ::-1]
    values = model(activity)
    assert isinstance(values, np.ndarray)
    assert values.shape == (2, 1, geometry.n_lors)
    np.testing.assert_array_equal(activity, 1.0)
    np.testing.assert_array_equal(model.reconstruct(values), np.zeros_like(activity))
    assert model(activity[:0]).shape == (0, 1, geometry.n_lors)

    with pytest.raises(ValueError, match="unique, undirected"):
        RingGeometry((3, 3), 4, 2.0, detector_pairs=((1, 2), (2, 1)))
    with pytest.raises(ValueError, match="within the ring"):
        RingGeometry((3, 3), 4, 2.0, detector_pairs=((-1, 2),))
    with pytest.raises(ValueError, match="Sensitivity must be finite and nonnegative"):
        RingPET(geometry, sensitivity=-1.0, execution=config)
    with pytest.raises(ValueError, match="Attenuation must be"):
        RingPET(geometry, attenuation=np.ones((4, 4)), execution=config)
    with pytest.raises(ValueError, match="positive prediction"):
        model.reconstruct(np.ones_like(values))
