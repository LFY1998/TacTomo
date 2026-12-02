"""Integration tests for public configuration and registered CT operators."""

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, FanBeamGeometry, FBPConfig, FDKConfig, ParallelBeamGeometry


_GEOMETRIES = (
    ParallelBeamGeometry((5, 7), 8, 12),
    FanBeamGeometry((5, 7), 8, 12, 30.0, 10.0),
    ConeBeamGeometry((5, 7, 3), 8, (12, 7), (1.0, 1.0), 30.0, 10.0),
)

_CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))


def test_public_api_rejects_legacy_calls_and_snapshots_configuration():
    geometry = _GEOMETRIES[0]
    cfg = FBPConfig("hann")
    simulator = CTSimulator(
        geometry, layout="HW", reconstruction=cfg, execution=ExecutionConfig(device="cpu", output="numpy")
    )
    cfg.filter_type = "ramp"
    image = np.ones(geometry.img_size_2d, np.float32)
    np.testing.assert_array_equal(simulator.project(image), simulator(image))
    assert simulator.reconstruction_config.filter_type.value == "hann"
    for kwargs in ({"config": cfg}, {"device": "cpu"}, {"backend": "numpy"}, {"grad_enabled": True}, {"inplace": False}):
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            CTSimulator(geometry, **kwargs)
    with pytest.raises(TypeError):
        CTSimulator(geometry, cfg)
    for method in ("forward_project", "backward_project", "fbp", "full_pipeline", "print_timing"):
        assert not hasattr(simulator, method)


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@pytest.mark.parametrize("geometry", _GEOMETRIES)
def test_fullgraph_training_with_dynamic_batches(device, geometry):
    cone = isinstance(geometry, ConeBeamGeometry)
    simulator = CTSimulator(
        geometry, layout="BCXYZ" if cone else "BCHW",
        reconstruction=FDKConfig(memory_mode="full") if cone else None,
        execution=ExecutionConfig(device=device, differentiable=True),
    )
    weight = torch.nn.Parameter(torch.tensor(0.8, device=device))

    def loss(image, scale):
        projections = simulator.project(image * scale)
        return simulator.reconstruct(projections).square().mean()

    compiled = torch.compile(loss, backend="aot_eager", fullgraph=True, dynamic=True)
    for batch in (2, 3):
        image = torch.rand(batch, 1, *simulator.projector.image_shape, device=device, requires_grad=True)
        expected, actual = loss(image, weight), compiled(image, weight)
        torch.testing.assert_close(actual, expected)
        eager_grad = torch.autograd.grad(expected, (image, weight))
        compiled_grad = torch.autograd.grad(actual, (image, weight))
        torch.testing.assert_close(compiled_grad, eager_grad)


@pytest.mark.parametrize("geometry", _GEOMETRIES[::2])
def test_dispatcher_operator_contract(geometry):
    layout = "XYZ" if isinstance(geometry, ConeBeamGeometry) else "HW"
    projector = CTSimulator(geometry, layout=layout, execution=ExecutionConfig(device="cpu")).projector
    plan = projector._plan
    cos, sin = projector.angles_cos, projector.angles_sin
    inputs = (
        (projector.kernels.RAYS, plan.image_shape, plan.ray_parameters),
        (projector.kernels.PIXELS, projector.projection_shape, plan.pixel_parameters),
    )
    for op, input_shape, parameters in inputs:
        data = torch.rand(2, *input_shape, requires_grad=True)
        torch.library.opcheck(
            op, (data, cos, sin, plan.image_shape, plan.detector_shape, parameters, False)
        )


@pytest.mark.parametrize("device", [_CUDA])
def test_cuda_adjoint_respects_deterministic_algorithms(device):
    simulator = CTSimulator(_GEOMETRIES[0], layout="HW", execution=ExecutionConfig(device=device))
    projection = torch.ones(simulator.projector.projection_shape, device=device)
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with pytest.raises(RuntimeError, match="nondeterministic CUDA"):
            simulator.adjoint(projection)
        torch.use_deterministic_algorithms(True, warn_only=True)
        with pytest.warns(UserWarning, match="nondeterministic CUDA"):
            assert simulator.adjoint(projection).shape == simulator.geometry.img_size_2d
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def test_fdk_workspace_budget_preserves_values_and_gradients():
    geometry = _GEOMETRIES[-1]
    execution = ExecutionConfig(device="cpu", differentiable=True)
    baseline = CTSimulator(geometry, layout="XYZ", execution=execution, reconstruction=FDKConfig(memory_mode="full"))
    streamed = CTSimulator(geometry, layout="XYZ", reconstruction=FDKConfig(workspace_bytes=1, memory_mode="full"), execution=execution)
    projection = torch.rand(baseline.projection_shape, requires_grad=True)
    reference = baseline.reconstruct(projection)
    actual = streamed.reconstruct(projection)
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), projection),
        torch.autograd.grad(reference.sum(), projection),
    )
    with pytest.raises(ValueError, match="workspace_bytes"):
        FDKConfig(workspace_bytes=0)
