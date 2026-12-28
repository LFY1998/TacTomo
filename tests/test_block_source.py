"""Data streaming through fixed adjoints, data fidelity and out-of-core FDK."""

import numpy as np
import pytest
import torch

from tactomo import BlockSource, ExecutionConfig
from tactomo.acceleration import partition
from tactomo.ct import CTSimulator, ConeBeamGeometry, FanBeamGeometry, iter_fdk
from tactomo.mri import NonCartesianMRI


@pytest.fixture(params=[("cpu",), ("cuda:0",), ("cuda:0", "cuda:1")])
def devices(request):
    values = request.param
    if values[0] != "cpu" and torch.cuda.device_count() < len(values):
        pytest.skip("insufficient CUDA devices")
    return values


def _model(kind):
    exec_config = ExecutionConfig(device="cpu", differentiable=True)
    if kind == "ct":
        return CTSimulator(FanBeamGeometry(13, 23, 27, 50, 35), layout="BHW", execution=exec_config)
    generator = torch.Generator().manual_seed(25)
    return NonCartesianMRI(
        (10, 13), torch.rand(23, 2, generator=generator) - 0.5, backend=kind,
        coil_sensitivities=torch.randn(2, 10, 13, generator=generator, dtype=torch.complex64),
        execution=exec_config,
    )


@pytest.mark.parametrize("kind,axis", [("ct", "A"), ("ct", "B"), ("nufft", "N"), ("direct", "B")])
def test_file_backed_loss_matches_full_and_hessian(tmp_path, devices, kind, axis):
    torch.manual_seed(45)
    model = _model(kind)
    system = partition(model, axis=axis, devices=devices, chunk_size=2 if axis == "B" else 7)
    batch = (3,) if kind == "ct" else (3, 1)
    dtype = model.compute_dtype(torch.float32)
    x = torch.randn(model.image_spec.full_shape(batch), dtype=dtype, requires_grad=True)
    y = torch.randn(model.measurement_spec.full_shape(batch), dtype=dtype)
    path = tmp_path / "data.npy"
    np.save(path, y.numpy())
    mapped = np.load(path, mmap_mode="r")
    counters = []

    def read(key):
        array = mapped[key]
        assert array.size < y.numel()
        counters.append(key)
        return array

    observed = BlockSource(mapped.shape, read, dtype=dtype)
    opts = dict(atol=3e-4, rtol=1e-4)
    torch.testing.assert_close(system.adjoint(observed), model.adjoint(y), **opts)
    counters.clear()
    w = torch.rand(y.shape[-1])
    w[3::5] = 0
    expected = ((model(x) - y).abs().square() * w).sum() / 2
    actual = system.data_loss(x, observed, weights=BlockSource.from_array(w))
    torch.testing.assert_close(actual, expected, **opts)
    assert len(counters) == len(system.plan(batch))
    actual_grad, = torch.autograd.grad(actual, x, create_graph=True)
    expected_grad, = torch.autograd.grad(expected, x, create_graph=True)
    torch.testing.assert_close(actual_grad, expected_grad, **opts)
    direction = torch.randn_like(x)
    hessian, = torch.autograd.grad(actual_grad, x, direction)
    torch.testing.assert_close(hessian, model.adjoint(w * model(direction)), **opts)
    assert len(counters) == len(system.plan(batch))
    masked = y.masked_fill(w == 0, torch.nan)
    with torch.no_grad():
        torch.testing.assert_close(system.data_loss(x, masked, weights=w), expected, **opts)
        torch.testing.assert_close(system.data_loss(x, mapped), (model(x) - y).abs().square().sum() / 2, **opts)


@pytest.mark.parametrize("layout,batch", [("XYZ", ()), ("BXYZ", (2,)), ("BCXYZ", (1, 2))])
def test_block_fdk_reads_only_requested_view_ranges(devices, layout, batch):
    geometry = ConeBeamGeometry((8, 12, 9), 19, (33, 27), (1, 1), 90, 70)
    scanner = CTSimulator(geometry, layout=layout, execution=ExecutionConfig(device="cpu"))
    data = np.random.default_rng(8).standard_normal(batch + scanner.projection_shape).astype(">f4")
    data.flags.writeable = False
    seen = []

    def read(key):
        array = data[key]
        assert 0 < array.shape[0] < geometry.n_angles
        seen.append(key)
        return array

    source = BlockSource(data.shape, read)
    blocks = iter_fdk(scanner, source, devices=devices, workspace_bytes=48 * 1024, slab_depth=4)
    actual = torch.cat([image for _, image in blocks], dim=-1)
    expected = scanner.reconstruct(data)
    assert seen and not actual.requires_grad
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


def test_block_validation_and_streamed_forward_ad():
    data = torch.randn(2, 23, 27)
    x = torch.randn(2, 13, 13)
    system = partition(_model("ct"), axis="A", chunk_size=5)
    source = BlockSource.from_array(data)
    dx = torch.randn_like(x)
    primal, tangent = torch.func.jvp(lambda value: system.data_loss(value, source), (x,), (dx,))
    reference = system(x) - data
    torch.testing.assert_close(primal, reference.square().sum() / 2)
    torch.testing.assert_close(tangent, (reference * system(dx)).sum(), atol=1e-3, rtol=5e-5)
    with pytest.raises(ValueError, match="shape"):
        system.adjoint(BlockSource(data.shape, lambda _: data))
    with pytest.raises(TypeError, match="real"):
        system.adjoint(BlockSource.from_array(data.to(torch.complex64)))
    with pytest.raises(ValueError, match="finite"):
        system.data_loss(x, data * torch.nan)
    with pytest.raises(TypeError, match="fixed"):
        system.data_loss(x, data.clone().requires_grad_())
    for w in (torch.tensor(-1), torch.tensor(torch.nan), torch.zeros(4, 4)):
        with pytest.raises(ValueError):
            system.data_loss(x, source, weights=w)
    assert system.data_loss(x, data * torch.nan, weights=torch.zeros_like(data)).item() == 0
    assert system.data_loss(x[:0], data[:0]).item() == 0
    with pytest.raises(IndexError):
        source[::2]


def test_mixed_derivatives_weights_version_and_underflow():
    system = partition(_model("ct"), axis="A", chunk_size=8)
    x = torch.randn(2, 13, 13, requires_grad=True)
    dx = torch.randn_like(x)
    y = torch.randn(2, 23, 27)
    weights = torch.rand(23, 27)

    def function(image):
        return system.data_loss(image, y, weights=weights)

    expected = system.adjoint(weights * system(dx))
    _, product = torch.func.jvp(torch.func.grad(function), (x,), (dx,))
    torch.testing.assert_close(product, expected, rtol=2e-5, atol=2e-4)
    _, tangent = torch.func.jvp(function, (x,), (dx,))
    torch.testing.assert_close(torch.autograd.grad(tangent, x)[0], expected, rtol=2e-5, atol=2e-4)
    grad, = torch.autograd.grad(function(x), x, create_graph=True)
    weights.add_(1)
    with pytest.raises(RuntimeError, match="modified|version"):
        torch.autograd.grad(grad, x, dx)
    with pytest.raises(ValueError, match="finite"):
        system.data_loss(x, y, weights=torch.tensor(1e-200, dtype=torch.float64))


def test_fixed_observations_and_mapped_hessian():
    scanner = CTSimulator(
        FanBeamGeometry((2, 3), 5, 7, 50, 35), layout="HW",
        execution=ExecutionConfig(device="cpu", differentiable=True),
    )
    system = partition(scanner, axis="A", chunk_size=3)
    x = torch.randn(2, 3)
    y = torch.randn(5, 7)
    source = BlockSource.from_array(y)

    def loss(image):
        return system.data_loss(image, source, weights=np.asarray(0.5, dtype=">f4"))

    inputs = torch.stack((x, 2 * x))
    expected = torch.stack([(scanner(item) - y).square().sum() / 4 for item in inputs])
    torch.testing.assert_close(torch.vmap(loss)(inputs), expected)
    rows = scanner(torch.zeros_like(x)).numel()
    matrix = torch.stack([scanner(v).reshape(rows) for v in torch.eye(6).view(6, 2, 3)], dim=1)
    for transform in (torch.func.hessian(loss), torch.func.jacrev(torch.func.grad(loss))):
        torch.testing.assert_close(transform(x).reshape(6, 6), matrix.T @ matrix / 2)
    with torch.autograd.forward_ad.dual_level():
        data = torch.autograd.forward_ad.make_dual(y, torch.ones_like(y))
        with pytest.raises(TypeError, match="fixed"):
            system.data_loss(x, data)
        with pytest.raises(TypeError, match="fixed"):
            system.data_loss(x, source, weights=data)
        with pytest.raises(ValueError, match="fixed"):
            BlockSource.from_array(data)
        with pytest.raises(TypeError, match="fixed"):
            BlockSource(y.shape, lambda key: data[key])[0]
