"""PyTorch transformations and rank-local CT acquisition."""

from datetime import timedelta
from io import BytesIO

import pytest
import torch
from torch import distributed, nn
from torch.nn.parallel import DistributedDataParallel

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, FanBeamGeometry, FDKConfig, ParallelBeamGeometry


_GEOMETRIES = (
    ParallelBeamGeometry((4, 5), 8, 10, detector_offset=0.25),
    FanBeamGeometry((4, 5), 8, 10, 18.0, 8.0, detector_offset=-0.2),
    ConeBeamGeometry((4, 5, 3), 8, (10, 7), (0.9, 1.1), 18.0, 8.0, voxel_size=(0.8, 1.0, 1.2)),
)


def _simulator(geometry, device="cpu"):
    cone = isinstance(geometry, ConeBeamGeometry)
    return CTSimulator(
        geometry,
        layout="BCXYZ" if cone else "BCHW",
        reconstruction=FDKConfig(memory_mode="full") if cone else None,
        execution=ExecutionConfig(device=device, differentiable=True),
    )


@pytest.mark.parametrize("geometry", _GEOMETRIES, ids=("parallel", "fan", "cone"))
def test_linear_ct_transforms_match_eager_operators(geometry):
    simulator = _simulator(geometry)
    generator = torch.Generator().manual_seed(35)
    image = torch.randn(2, 2, *simulator.image_shape, generator=generator)
    projection = torch.randn(2, 2, *simulator.projection_shape, generator=generator)
    operations = (
        (simulator.project, image),
        (simulator.adjoint, projection),
        (simulator.reconstruct, projection),
    )
    for operation, data in operations:
        direction = torch.randn(data.shape, generator=generator)
        expected = operation(data)
        probe = torch.randn(expected.shape, generator=generator)

        primal, tangent = torch.func.jvp(operation, (data,), (direction,))
        torch.testing.assert_close(primal, expected)
        torch.testing.assert_close(tangent, operation(direction))
        torch.testing.assert_close(
            torch.vdot(tangent.flatten(), probe.flatten()),
            torch.vdot(direction.flatten(), torch.func.vjp(operation, data)[1](probe)[0].flatten()),
            rtol=2e-5,
            atol=2e-5,
        )
        torch.testing.assert_close(
            torch.func.vmap(operation)(torch.stack((data, direction))),
            torch.stack((expected, tangent)),
        )


@pytest.mark.xfail(
    torch.__version__.startswith("2.4."),
    raises=RuntimeError,
    reason="PyTorch 2.4 custom-op dispatcher cannot compile nested forward AD.",
)
def test_jvp_inside_fullgraph_matches_projection():
    simulator = _simulator(_GEOMETRIES[0])

    def tangent(image, direction):
        return torch.func.jvp(simulator.project, (image,), (direction,))[1]

    compiled = torch.compile(tangent, backend="aot_eager", fullgraph=True)
    image = torch.zeros(2, 2, *simulator.image_shape)
    direction = torch.ones_like(image)
    torch.testing.assert_close(compiled(image, direction), simulator.project(direction))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_serialized_module_restores_native_dispatch_and_remaps_device(device):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        pytest.importorskip("cupy")
    simulator = _simulator(_GEOMETRIES[0], device=device)
    archive = BytesIO()
    torch.save(simulator, archive)
    archive.seek(0)
    restored = torch.load(archive, map_location="cpu", weights_only=False)
    image = torch.ones(1, 2, *simulator.image_shape)
    assert restored.execution.device == restored.device == torch.device("cpu")
    torch.testing.assert_close(restored.project(image), simulator.project(image))


def _distributed_geometry_worker(rank, rendezvous):
    distributed.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=20),
    )
    try:
        start = 0.25 * rank
        geometry = ParallelBeamGeometry((4, 5), 8, 10, angle_range=(start, start + torch.pi))
        simulator = _simulator(geometry)
        conv = nn.Conv2d(1, 1, 1, bias=False)
        with torch.no_grad():
            conv.weight.fill_(1.0)
        model = nn.Sequential(conv, simulator)
        image = torch.arange(20, dtype=torch.float32).reshape(1, 1, 4, 5)
        expected_angles = simulator.projector.angles.clone()
        expected = model(image).detach()
        wrapped = DistributedDataParallel(model)

        actual = wrapped(image)
        torch.testing.assert_close(simulator.projector.angles, expected_angles)
        torch.testing.assert_close(actual, expected)
        actual.square().mean().backward()
        gradients = [torch.empty_like(conv.weight) for _ in range(2)]
        distributed.all_gather(gradients, conv.weight.grad)
        torch.testing.assert_close(gradients[0], gradients[1])
    finally:
        distributed.destroy_process_group()


@pytest.mark.skipif(
    not distributed.is_available() or not distributed.is_gloo_available(), reason="requires PyTorch with Gloo"
)
def test_ddp_preserves_rank_local_ct_geometry(tmp_path):
    rendezvous = (tmp_path / "ct-ddp").as_uri()
    torch.multiprocessing.spawn(_distributed_geometry_worker, args=(rendezvous,), nprocs=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("geometry", _GEOMETRIES, ids=("parallel", "fan", "cone"))
def test_native_projection_and_adjoint_agree_between_cpu_and_cuda(geometry):
    pytest.importorskip("cupy")
    cpu = _simulator(geometry)
    cuda = _simulator(geometry).cuda()
    generator = torch.Generator().manual_seed(41)
    image = torch.randn(2, 2, *cpu.image_shape, generator=generator)
    projection = torch.randn(2, 2, *cpu.projection_shape, generator=generator)
    for name, value in (("project", image), ("adjoint", projection)):
        reference = getattr(cpu, name)(value)
        actual = getattr(cuda, name)(value.cuda()).cpu()
        torch.testing.assert_close(actual, reference, rtol=5e-5, atol=3e-5)
