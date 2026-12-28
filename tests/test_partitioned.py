"""Streaming, direct acquisition subsets, replicas and matching transposes."""

import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.acceleration import partition
from tactomo.core import _partition
from tactomo.ct import CTSimulator, FanBeamGeometry
from tactomo.mri import NonCartesianMRI
from tactomo.solvers import cgls


def _system(kind, device="cpu"):
    execution = ExecutionConfig(device=device, differentiable=True)
    if kind == "ct":
        geometry = FanBeamGeometry((12, 17), 19, 31, 50, 28, detector_offset=0.03)
        return CTSimulator(geometry, layout="BHW", execution=execution)
    gen = torch.Generator().manual_seed(51)
    return NonCartesianMRI((12, 17), torch.rand((19, 2), generator=gen) - 0.5,
                           coil_sensitivities=torch.randn(2, 12, 17, generator=gen, dtype=torch.complex64),
                           backend=kind, execution=execution)


def _compare(kind, axis, devices):
    torch.manual_seed(145)
    source = _system(kind)
    system = partition(source, axis=axis, devices=devices, chunk_size=2 if axis == "B" else 7)
    batch = (3,) if kind == "ct" else (3, 1)
    plan = system.plan(batch)
    sections = list(plan)
    assert len(sections) == len(plan) and sections[-1][1].stop == plan.size
    assert {device for device, _ in sections} == set(map(torch.device, devices))
    dtype = torch.float32 if kind == "ct" else torch.complex64
    x = torch.randn(*source.image_spec.full_shape(batch), dtype=dtype, requires_grad=True)
    y = torch.randn(*source.measurement_spec.full_shape(batch), dtype=dtype, requires_grad=True)
    ref = source(x)
    ref_adj = source.adjoint(y)
    z = system(x)
    adj = system.adjoint(y)
    opts = dict(rtol=5e-5, atol=5e-5)
    torch.testing.assert_close(z, ref, **opts)
    torch.testing.assert_close(adj, ref_adj, **opts)
    torch.testing.assert_close(torch.autograd.grad(z, x, y)[0], ref_adj, **opts)
    torch.testing.assert_close(torch.autograd.grad(adj, y, x)[0], ref, **opts)
    streamed = torch.cat([block for _, block in system.iter_forward(x)], dim=source.measurement_layout.index(axis))
    torch.testing.assert_close(streamed, ref, **opts)
    torch.testing.assert_close(torch.autograd.grad(streamed, x, y)[0], ref_adj, **opts)
    assert source.device.type == "cpu"
    torch.testing.assert_close(cgls(system, y, max_iterations=2), cgls(source, y, max_iterations=2), **opts)


@pytest.mark.parametrize("kind,axis", [("ct", "A"), ("ct", "B"), ("direct", "N"), ("nufft", "N"), ("nufft", "B")])
@pytest.mark.parametrize("devices", [["cpu"], ["cuda:0"], ["cuda:0", "cuda:1"]])
def test_partitioned_systems(kind, axis, devices):
    if devices[0] != "cpu" and torch.cuda.device_count() < len(devices):
        pytest.skip("insufficient visible GPUs")
    _compare(kind, axis, devices)


def test_budget_snapshot_empty_and_invalid_axis():
    source = _system("ct")
    system = partition(source, axis="A", workspace_bytes=4 * (12 * 17 + 31 * 3))
    assert system.plan((1,)).chunk_size == 3
    with pytest.raises(ValueError, match="at least"):
        system.plan((2,))
    assert system(torch.empty(0, 12, 17)).shape == (0, 19, 31)
    model = _system("direct")
    split = partition(model, axis="N", chunk_size=4)
    image = torch.randn(1, 1, 12, 17)
    before = split(image)
    model.trajectory.zero_()
    torch.testing.assert_close(split(image), before)
    assert not torch.allclose(model(image), before)
    for kwargs in (dict(axis="U"), dict(axis="X"), dict(axis="A", devices=()),
                   dict(axis="A", chunk_size=True), dict(axis="A", devices=["cpu", "cpu"])):
        with pytest.raises(ValueError):
            partition(source, **kwargs)


def test_automatic_budget_respects_process_limit_and_reusable_blocks(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (1000, 2000))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 500)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 800)
    monkeypatch.setattr(torch.cuda.memory, "get_per_process_memory_fraction", lambda _: 0.5, raising=False)
    assert _partition.budget_bytes([torch.device("cuda:0")], None) == 375
    assert _partition.budget_bytes([torch.device("cuda:0")], 100) == 100


def test_partition_with_mapped_axes_and_second_derivative():
    system = partition(_system("ct"), axis="A", chunk_size=6)
    torch.manual_seed(64)
    x = torch.randn(3, 2, 12, 17, requires_grad=True)
    result = torch.vmap(system)(x)
    expected = torch.stack([system(item) for item in x])
    torch.testing.assert_close(result, expected)
    first, = torch.autograd.grad(result.square().sum(), x, create_graph=True)
    second, = torch.autograd.grad(first, x, torch.ones_like(x))
    torch.testing.assert_close(second, 2 * torch.vmap(system.adjoint)(torch.vmap(system)(torch.ones_like(x))))
    torch.testing.assert_close(torch.func.jvp(system, (x[0],), (x[1],))[1], expected[1])
    assert torch.vmap(system)(x[:0]).shape == (0, 2, 19, 31)
