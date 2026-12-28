"""Check the optional CUDA Joseph ray records, including fractional end slabs."""

import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.acceleration import autotune, prepare
from tactomo.ct import CTSimulator, FanBeamGeometry, ParallelBeamGeometry
from tactomo.ct.kernels import _planar
from tactomo.ct.kernels._operators import apply_linear


def test_workspace_limits_and_allocation_failure(monkeypatch):
    small = torch.empty(1, 60, 912)
    large = torch.empty(1, 1200, 912)
    assert _planar._pack_workspace(small, 512, 512) is None
    assert _planar._pack_workspace(large.expand(2, -1, -1), 512, 512) is None

    def exhausted(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("Insufficient memory for ray records")

    monkeypatch.setattr(torch.Tensor, "new_empty", exhausted)
    assert _planar._pack_workspace(large, 512, 512) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("beam", ["fan", "parallel", "calibrated", "focal"])
def test_packed_matches_direct_with_tails_and_misses(monkeypatch, beam):
    shape = (257, 311)
    fan = FanBeamGeometry(shape, 337, 401, 480, 220, detector_spacing=2.2, detector_offset=-0.38)
    geometry = fan
    if beam == "parallel":
        geometry = ParallelBeamGeometry(shape, 337, 401, detector_spacing=1.5, detector_offset=-0.38)
    if beam == "calibrated":
        vectors = fan.view_vectors.copy()
        vectors[::2, 3] += 0.37
        geometry = FanBeamGeometry.from_vectors(shape, 401, vectors)
    scanner = CTSimulator(geometry, layout="BHW", execution=ExecutionConfig(device="cuda", differentiable=True))
    project = scanner.project
    if beam == "focal":
        plan = _planar.make_plan(geometry)
        settings = (shape, plan.detector_shape, (*plan.ray_parameters, -0.7, 1.8))
        angles = torch.as_tensor(geometry.angles, device="cuda")

        def project(image):
            return apply_linear(_planar.FOCAL_RAYS, image, settings, False, angles.cos(), angles.sin())

    rng = torch.Generator(device="cuda").manual_seed(119)
    x = torch.randn(2, *shape, device="cuda", generator=rng, requires_grad=True)
    y = torch.randn(2, 337, 401, device="cuda", generator=rng)
    y[:, ::7] = 0
    assert _planar._pack_workspace(y, *shape) is not None
    prediction = project(x)
    gradient, = torch.autograd.grad(prediction, x, y)
    torch.testing.assert_close((prediction.double() * y).sum(), (x.double() * gradient).sum(), rtol=3e-5, atol=3e-4)
    monkeypatch.setattr(_planar, "_pack_workspace", lambda *args: None)
    fallback, = torch.autograd.grad(project(x), x, y)
    monkeypatch.setattr(_planar, "_adjoint_choices", lambda *args: ())
    direct, = torch.autograd.grad(project(x), x, y)
    for value in (gradient, fallback):
        assert (value - direct).norm() < 5e-6 * direct.norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_tuning_graph_and_zero_inputs(monkeypatch, tmp_path):
    monkeypatch.setenv("TACTOMO_CACHE_DIR", str(tmp_path))
    model = CTSimulator(FanBeamGeometry(384, 401, 487, 600, 400), layout="HW",
                        execution=ExecutionConfig(device="cuda", differentiable=True))
    data = torch.ones(model.projection_shape, device="cuda")
    expected = model.adjoint(data)
    with autotune(refresh=True) as records:
        result = model.adjoint(data)
    assert len(records) == 1
    assert (result - expected).norm() < 5e-6 * expected.norm()
    with prepare(model, batch_shape=(), backend="cuda_graph") as graph:
        x = torch.ones(model.image_shape, device="cuda", requires_grad=True)
        grad, = torch.autograd.grad(graph(x), x, data)
        assert (grad - expected).norm() < 5e-6 * expected.norm()
        zero, = torch.autograd.grad(graph(x), x, torch.zeros_like(data))
        assert not zero.any()
