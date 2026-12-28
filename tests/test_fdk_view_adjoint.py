"""The FDK transpose is a filtered view operation, distinct from physical rays."""

import math

import pytest
import torch

from tactomo import BlockSource, ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, FDKConfig, iter_fdk_adjoint


def _scanner(layout="XYZ", short=False):
    geom = ConeBeamGeometry((12, 16, 11), 19, (131, 37), (0.78, 0.91), 300, 120,
                            voxel_size=(1, 1.1, 0.9), detector_offset=(-0.21, 0.45),
                            angle_endpoint=True, angle_range=(0.1, 0.1 - (4.2 if short else math.tau)))
    return CTSimulator(geom, layout=layout, execution=ExecutionConfig(device="cpu", differentiable=True),
                       reconstruction=FDKConfig(memory_mode="full", filter_type="hann"))


@pytest.mark.parametrize("layout,batch,short", [("XYZ", (), False), ("BXYZ", (2,), True), ("BCXYZ", (1, 2), False)])
@pytest.mark.parametrize("devices", ["cpu", "cuda:0", ("cuda:0", "cuda:1")])
def test_viewwise_fdk_vjp_and_its_gradient(layout, batch, short, devices):
    if devices != "cpu" and torch.cuda.device_count() < (1 if isinstance(devices, str) else 2):
        pytest.skip("insufficient devices")
    model = _scanner(layout, short)
    torch.manual_seed(124)
    y = torch.randn(*batch, *model.projection_shape, requires_grad=True)
    x = torch.randn(*batch, 16, 12, 11, dtype=torch.float64).transpose(-3, -2).requires_grad_()
    image = model.reconstruct(y)
    expected, = torch.autograd.grad(image, y, x)
    opts = dict(devices=devices, slab_depth=3, view_chunk_size=6, workspace_bytes=1 << 20)
    pairs = list(iter_fdk_adjoint(model, x, **opts))
    assert [k for k, _ in pairs] == [slice(0, 6), slice(6, 12), slice(12, 18), slice(18, 19)]
    views = torch.cat([value for _, value in pairs], dim=-3)
    torch.testing.assert_close(views, expected, rtol=1e-4, atol=1e-5)
    actual, = torch.autograd.grad(views, x, y)
    torch.testing.assert_close(actual, image.double(), rtol=1e-4, atol=1e-5)

    def read(indices):
        assert indices[-1].stop - indices[-1].start <= 3
        return x.detach()[indices]

    source = BlockSource(x.shape, read, dtype=x.dtype)
    blocked = torch.cat([value for _, value in iter_fdk_adjoint(model, source, **opts)], dim=-3)
    torch.testing.assert_close(blocked, expected, rtol=1e-4, atol=1e-5)


def test_invalid_and_empty():
    model = _scanner()
    x = torch.zeros(model.image_shape)
    for option in (dict(slab_depth=True), dict(view_chunk_size=-1), dict(workspace_bytes=100)):
        with pytest.raises(ValueError):
            next(iter_fdk_adjoint(model, x, **option))
    with pytest.raises(ValueError, match="shape|layout"):
        next(iter_fdk_adjoint(model, x.transpose(0, 1)))
    empty = next(iter_fdk_adjoint(_scanner("BXYZ"), x.new_empty(0, *x.shape), view_chunk_size=1))[1]
    assert empty.shape == (0, 1, 131, 37)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_viewwise_rechecks_budget_after_output_allocation(monkeypatch):
    from tactomo.core import _partition
    model = _scanner()
    image = torch.randn(model.image_shape, requires_grad=True)
    views = iter_fdk_adjoint(model, image, devices="cuda", view_chunk_size=2)
    _, value = next(views)
    monkeypatch.setattr(_partition, "available_bytes", lambda device: 1)
    with pytest.raises(torch.OutOfMemoryError, match="workspace"):
        value.sum().backward()
    with pytest.raises(torch.OutOfMemoryError, match="workspace"):
        next(views)
