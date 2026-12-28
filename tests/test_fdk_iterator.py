"""The output slab iterator returns each physical Z slice exactly once."""

import math

import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, FDKConfig, iter_fdk


def _model(layout="XYZ", short=False):
    geometry = ConeBeamGeometry((12, 15, 11), 21, (129, 35), (0.76, 0.95), 300, 120,
                                detector_offset=(0.21, -0.33), angle_endpoint=True,
                                angle_range=(0.2, 0.2 - (4.1 if short else math.tau)))
    return CTSimulator(geometry, layout=layout, execution=ExecutionConfig(device="cpu", differentiable=True),
                       reconstruction=FDKConfig(memory_mode="full"))


@pytest.mark.parametrize("layout,batch,short", [("XYZ", (), False), ("BXYZ", (2,), True),
                                                ("BCXYZ", (1, 2), False)])
@pytest.mark.parametrize("devices", [["cpu"], ["cuda:0"], ["cuda:0", "cuda:1"]])
def test_iter_fdk_matches_full_with_uneven_slabs_and_gradients(layout, batch, short, devices):
    if devices[0] != "cpu" and torch.cuda.device_count() < len(devices):
        pytest.skip("insufficient visible GPUs")
    torch.manual_seed(33)
    model = _model(layout, short)
    data = torch.randn(*batch, 21, 35, 129, dtype=torch.float64).transpose(-2, -1).requires_grad_()
    reference = model.reconstruct(data)
    pieces = list(iter_fdk(model, data, devices=devices, slab_depth=4, workspace_bytes=144 * 1024))
    assert [part for part, _ in pieces] == [slice(0, 4), slice(4, 8), slice(8, 11)]
    output = torch.cat([value for _, value in pieces], -1)
    torch.testing.assert_close(output, reference, rtol=1e-4, atol=1e-5)
    probe = torch.randn_like(reference)
    grad, = torch.autograd.grad(output, data, probe)
    expected, = torch.autograd.grad(reference, data, probe)
    torch.testing.assert_close(grad, expected, rtol=1e-4, atol=1e-5)


def test_iter_fdk_budget_and_output_ownership():
    model = _model()
    data = torch.randn(21, 129, 35)
    with pytest.raises(ValueError, match="at least"):
        next(iter_fdk(model, data, workspace_bytes=128))
    with pytest.raises(ValueError):
        next(iter_fdk(model, data, slab_depth=False))
    blocks = iter_fdk(model, data, slab_depth=3)
    part, first = next(blocks)
    saved = first.clone()
    assert part == slice(0, 3)
    for _ in blocks:
        pass
    torch.testing.assert_close(saved, first)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_slab_backward_rechecks_available_memory(monkeypatch):
    from tactomo.core import _partition
    model = _model()
    data = torch.randn(21, 129, 35, device="cuda", requires_grad=True)
    _, slab = next(iter_fdk(model, data, devices="cuda", slab_depth=3))
    monkeypatch.setattr(_partition, "available_bytes", lambda _: 1)
    with pytest.raises(torch.OutOfMemoryError, match="slab_depth"):
        slab.sum().backward()


def test_calibrated_iterator_preserves_fitted_scan_and_execution_policy():
    model = _model()
    g = model.geometry
    calibrated = ConeBeamGeometry.from_vectors(g.volume_size, g.detector_size, g.view_vectors,
                                                voxel_size=g.voxel_size)
    scanner = CTSimulator(calibrated, layout="XYZ", execution=ExecutionConfig(device="cpu"),
                          reconstruction=FDKConfig())
    data = torch.randn(21, 129, 35, requires_grad=True)
    result = torch.cat([x for _, x in iter_fdk(scanner, data, slab_depth=4)], -1)
    assert not result.requires_grad
    torch.testing.assert_close(result, scanner.reconstruct(data), rtol=1e-4, atol=1e-5)
