"""Training and iterative reconstruction integration regressions."""

import weakref

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    CTSimulator,
    ConeBeamGeometry,
    FanBeamGeometry,
    FDKConfig,
    OSSARTConfig,
    ParallelBeamGeometry,
)


@pytest.fixture(params=("parallel", "fan", "cone"))
def geometry(request):
    if request.param == "parallel":
        return ParallelBeamGeometry((5, 7), 12, 11, pixel_size=0.7, detector_offset=0.2)
    if request.param == "fan":
        return FanBeamGeometry(
            image_size=(5, 7),
            n_angles=12,
            n_detectors=12,
            detector_spacing=0.9,
            detector_offset=-0.2,
            source_distance=15.0,
            detector_distance=9.0,
            pixel_size=0.7,
        )
    return ConeBeamGeometry(
        volume_size=(5, 7, 4),
        n_angles=12,
        detector_size=(11, 8),
        detector_spacing=(1.0, 0.9),
        detector_offset=(0.2, -0.2),
        source_distance=15.0,
        detector_distance=9.0,
        voxel_size=(0.7, 0.9, 1.1),
    )


@pytest.fixture(params=("cpu", "cuda"))
def device(request):
    if request.param == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA is unavailable")
        pytest.importorskip("cupy")
    return torch.device(request.param)


@pytest.fixture
def layout(geometry):
    return "BCXYZ" if isinstance(geometry, ConeBeamGeometry) else "BCHW"


def test_batched_linear_operators_have_matched_gradients(geometry, layout, device):
    simulator = CTSimulator(
        geometry, layout=layout, execution=ExecutionConfig(device=device, differentiable=True)
    )
    generator = torch.Generator(device=device).manual_seed(12)
    shape = (2, 2, *simulator.image_shape)
    # Slicing makes the image non-contiguous; the native launch receives a dense tensor.
    image = torch.randn((*shape, 2), device=device, generator=generator)[..., 0].requires_grad_()
    projected = simulator(image)
    y = torch.randn(projected.shape, device=device, generator=generator).requires_grad_()
    backprojected = simulator.adjoint(y)

    left = (projected.double() * y).sum()
    right = (image.double() * backprojected).sum()
    torch.testing.assert_close(left, right, rtol=3e-5, atol=3e-5)
    torch.testing.assert_close(torch.autograd.grad(left, image)[0], backprojected)
    torch.testing.assert_close(torch.autograd.grad(right, y)[0], projected)


def test_prefiltered_backprojection_uses_the_analytical_step(geometry, layout):
    simulator = CTSimulator(
        geometry, layout=layout, execution=ExecutionConfig(device="cpu", differentiable=True)
    )
    reconstruction = simulator.reconstructor
    projection = simulator(torch.ones((1, 2, *simulator.image_shape))).requires_grad_()
    filter_geometry = geometry.detector_spacing if isinstance(geometry, ParallelBeamGeometry) else geometry
    filtered = reconstruction.filter(projection, filter_geometry, return_torch=True)
    actual = simulator.projector.filtered_backproject(filtered)
    torch.testing.assert_close(actual, reconstruction(projection))
    generator = torch.Generator().manual_seed(77)
    direction = torch.randn(projection.shape, generator=generator)
    upstream = torch.randn(actual.shape, generator=generator)
    (gradient,) = torch.autograd.grad((actual * upstream).sum(), projection)
    assert torch.isfinite(gradient).all()
    torch.testing.assert_close(
        (gradient.double() * direction).sum(),
        (reconstruction(direction).double() * upstream).sum(),
        rtol=2e-5,
        atol=2e-5,
    )


def test_sart_reduces_residual_and_preserves_batch_and_channels(geometry, layout, record_property):
    one_iteration = dict(max_iterations=1, n_subsets=1, tolerance=0.0)
    simulator = CTSimulator(
        geometry, layout=layout, reconstruction=OSSARTConfig(**one_iteration),
        execution=ExecutionConfig(device="cpu", differentiable=True),
    )
    amplitudes = torch.arange(1.0, 5.0).reshape(2, 2, *((1,) * len(simulator.image_shape)))
    truth = amplitudes.expand(2, 2, *simulator.image_shape)
    batch = simulator(truth).requires_grad_()
    reconstruction = simulator.reconstruct(batch)
    torch.testing.assert_close(reconstruction, truth, atol=5e-5, rtol=5e-5)
    initial_residual = batch.square().mean().item()
    final_residual = simulator.reconstructor.convergence_history[0]
    assert final_residual < initial_residual * 1e-5
    record_property("initial_residual_mse", initial_residual)
    record_property("final_residual_mse", final_residual)
    reconstruction.mean().backward()
    assert batch.grad is not None and torch.isfinite(batch.grad).all()

    recomputed = CTSimulator(
        geometry,
        layout=layout,
        reconstruction=OSSARTConfig(**one_iteration, sensitivity_cache_bytes=0),
        execution=ExecutionConfig(device="cpu"),
    ).reconstruct(batch)
    torch.testing.assert_close(reconstruction, recomputed)


def test_sart_nonnegative_updates_retain_gradients_on_positive_channels(geometry, layout, device):
    config = OSSARTConfig(
        max_iterations=3, n_subsets=3, tolerance=0.0, nonnegative=True, shuffle_subsets=False
    )
    simulator = CTSimulator(
        geometry, layout=layout, reconstruction=config,
        execution=ExecutionConfig(device=device, differentiable=True),
    )
    truth = torch.ones((1, 1, *simulator.image_shape), device=device)
    projection = simulator(torch.cat((truth, -truth), dim=1)).requires_grad_()
    actual = simulator.reconstruct(projection)

    assert actual[:, 0].min().item() > 0
    assert torch.count_nonzero(actual[:, 1]).item() == 0
    (gradient,) = torch.autograd.grad(actual.sum(), projection)
    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient[:, 0]).item() > 0
    assert torch.count_nonzero(gradient[:, 1]).item() == 0


@pytest.mark.parametrize("batch_channels", [(0, 2), (2, 0)])
def test_sart_empty_batch_or_channel_preserves_autograd(batch_channels):
    simulator = CTSimulator(
        ParallelBeamGeometry((5, 7), 12, 11),
        reconstruction=OSSARTConfig(nonnegative=True),
        execution=ExecutionConfig(device="cpu", differentiable=True),
    )
    projection = torch.empty((*batch_channels, *simulator.projection_shape), requires_grad=True)
    reconstruction = simulator.reconstruct(projection)
    assert reconstruction.shape == (*batch_channels, *simulator.image_shape)
    reconstruction.sum().backward()
    assert projection.grad is not None and projection.grad.shape == projection.shape
    assert simulator.reconstructor.convergence_history == []


def test_numpy_reverse_strides_and_torch_module_device(device):
    geometry = ParallelBeamGeometry((3, 5), 6, 9)
    simulator = CTSimulator(geometry, execution=ExecutionConfig(device="cpu", output="numpy")).to(device)
    image = np.arange(15, dtype=np.float32).reshape(1, 1, 3, 5)[..., ::-1]
    np.testing.assert_allclose(simulator(image), simulator(image.copy()))
    assert simulator.device.type == device.type
    assert not simulator.state_dict()
    assert set(dict(simulator.projector.named_buffers())) == {"_placement"}
    simulator.half()
    assert simulator.projector.angles.dtype == torch.float32


def test_inference_mode_construction_allows_later_training(device):
    geometry = ParallelBeamGeometry(5, 8, 9)
    with torch.inference_mode():
        simulator = CTSimulator(
            geometry, execution=ExecutionConfig(device="cpu", differentiable=True)
        ).to(device)
        simulator(torch.ones(1, 1, 5, 5, device=device))

    image = torch.ones(1, 1, 5, 5, device=device, requires_grad=True)
    simulator.reconstruct(simulator(image)).sum().backward()
    assert image.grad is not None and torch.isfinite(image.grad).all()


def test_cuda_training_on_non_default_stream():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    pytest.importorskip("cupy")
    geometry = ParallelBeamGeometry((11, 13), 17, 19)
    simulator = CTSimulator(geometry, execution=ExecutionConfig(device="cpu", differentiable=True))
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 1, 3, padding=1), simulator).cuda()
    source = torch.randn(2, 1, 11, 13, device="cuda")

    with torch.autocast("cuda", dtype=torch.float16):
        reference = simulator.reconstruct(model(source))
    reference.sum().backward()
    reference_grad = model[0].weight.grad.clone()
    model.zero_grad(set_to_none=True)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with torch.autocast("cuda", dtype=torch.float16):
            result = simulator.reconstruct(model(source))
        result.sum().backward()

    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(result, reference, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(model[0].weight.grad, reference_grad, rtol=2e-3, atol=2e-3)


def test_optimizer_trains_through_projector_and_reconstruction(geometry, layout, device, record_property):
    cone = isinstance(geometry, ConeBeamGeometry)
    amp = device.type == "cuda"
    simulator = CTSimulator(
        geometry, layout=layout,
        reconstruction=FDKConfig(memory_mode="stream", workspace_bytes=8 * 1024) if cone and amp else None,
        execution=ExecutionConfig(device=device, differentiable=True),
    )
    conv = torch.nn.Conv3d if cone else torch.nn.Conv2d
    model = conv(1, 2, 3, padding=1, bias=False, device=device)
    with torch.no_grad():
        model.weight.zero_()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.04)
    scaler = torch.amp.GradScaler(device.type, enabled=amp, init_scale=128.0)
    generator = torch.Generator(device=device).manual_seed(41)
    inputs = torch.randn((2, 1, *simulator.image_shape), device=device, generator=generator)
    with torch.no_grad():
        target = simulator.reconstruct(simulator(torch.cat((0.6 * inputs, -0.35 * inputs), dim=1)))

    losses = []
    allocated = []
    for _ in range(12):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            projection = simulator(model(inputs))
            predicted = simulator.reconstruct(projection)
            loss = (predicted - target).square().mean()
        projection_ref = weakref.ref(projection)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        assert torch.isfinite(model.weight.grad).all()
        assert (model.weight.grad.flatten(1).norm(dim=1) > 0).all()
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.detach().item())
        del loss, predicted, projection
        assert projection_ref() is None
        if amp:
            torch.cuda.synchronize(device)
            allocated.append(torch.cuda.memory_allocated(device))

    assert losses[-1] < 0.4 * losses[0], losses
    record_property("initial_loss", losses[0])
    record_property("final_loss", losses[-1])
    if amp:
        steady_memory_span = max(allocated[3:]) - min(allocated[3:])
        assert steady_memory_span <= 256 * 1024, allocated
        record_property("steady_cuda_allocated_span_bytes", steady_memory_span)
