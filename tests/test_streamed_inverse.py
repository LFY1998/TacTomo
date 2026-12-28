"""Regularized iterations using only image-sized state and bounded reads."""

import threading

import numpy as np
import pytest
import torch

from tactomo import BlockSource, ExecutionConfig
from tactomo.acceleration import partition
from tactomo.ct import CTSimulator, FanBeamGeometry
from tactomo.mri import NonCartesianMRI
from tactomo.solvers import FISTA, L1, PDHG, TV, Poisson, WeightedLeastSquares, solve


@pytest.fixture(params=[["cpu"], ["cuda:0"], ["cuda:0", "cuda:1"]])
def devices(request):
    cards = request.param
    if cards[0] != "cpu" and torch.cuda.device_count() < len(cards):
        pytest.skip("not enough CUDA devices")
    return cards


def _system(kind):
    execution = ExecutionConfig(device="cpu", differentiable=True)
    if kind == "ct":
        return CTSimulator(FanBeamGeometry((8, 10), 17, 21, 50, 35), layout="BHW", execution=execution)
    gen = torch.Generator().manual_seed(7)
    return NonCartesianMRI(
        (9, 11), torch.rand(17, 2, generator=gen) - 0.5, layout="BCHW",
        coil_sensitivities=torch.randn(2, 9, 11, generator=gen, dtype=torch.complex64),
        backend=kind, execution=execution,
    )


@pytest.mark.parametrize("kind,axis", [("ct", "A"), ("ct", "B"), ("direct", "N"), ("nufft", "B")])
@pytest.mark.parametrize("algorithm,penalty", [(PDHG(4, power_iterations=4), TV(0.05)), (FISTA(5), L1(0.02))])
def test_disk_iterations_match_resident(tmp_path, devices, kind, axis, algorithm, penalty):
    system = _system(kind)
    op = partition(system, axis=axis, devices=devices, chunk_size=2 if axis == "B" else 6, prefetch=True)
    torch.manual_seed(11)
    dtype = system.compute_dtype(torch.float32)
    batch = (3,) if kind == "ct" else (3, 1)
    x = torch.randn(*batch, *system.image_shape, dtype=dtype, requires_grad=True)
    weights = torch.rand(*batch, *system.measurement_shape)
    weights[1] = 0
    weights[::2, ..., 2::5] = 0
    y = torch.randn(weights.shape, dtype=dtype).masked_fill(weights == 0, torch.nan)
    np.save(tmp_path / "observed", y.numpy())
    data = np.load(tmp_path / "observed.npy", mmap_mode="r")
    calls = []

    def read(key):
        block = data[key]
        assert block.size < data.size
        calls.append(threading.get_ident())
        return block

    def run(model, observed, w):
        image, info = solve(model, observed, algorithm=algorithm, regularizer=penalty,
                            fidelity=WeightedLeastSquares(w), initial=x, return_info=True, checkpoint_interval=2)
        grad, = torch.autograd.grad(image.abs().square().mean(), x)
        return image, grad, *info

    source = BlockSource(data.shape, read, dtype=dtype)
    dense = run(system, y, weights)
    streamed = run(op, source, BlockSource.from_array(weights))
    for a, b in zip(streamed, dense):
        torch.testing.assert_close(a, b, atol=3e-5, rtol=2e-4)
    # Once to form A* W y, once for diagnostics. Checkpointing, power
    # iteration, differentiation and projected dual updates never reread y.
    assert len(calls) == 2 * len(op.plan(batch, dtype=dtype))
    assert threading.get_ident() not in calls
    calls.clear()
    plain = solve(op, source, algorithm=algorithm, regularizer=penalty,
                  fidelity=WeightedLeastSquares(weights), initial=x)
    torch.testing.assert_close(plain, dense[0], atol=3e-5, rtol=2e-4)
    assert len(calls) == len(op.plan(batch, dtype=dtype))


def test_disk_input_contract_and_empty_results():
    system = _system("ct")
    op = partition(system, axis="A", chunk_size=4)
    empty = BlockSource((0, 17, 21), lambda _: pytest.fail("empty data read"))
    image, info = solve(op, empty, return_info=True)
    assert image.shape == (0, *system.image_shape) and info.objective.shape == (0,)
    with pytest.raises(TypeError, match="partition"):
        solve(system, empty)
    with pytest.raises(ValueError, match="least squares"):
        solve(op, empty, algorithm=PDHG(nonnegative=True), fidelity=Poisson())
    with pytest.raises(TypeError, match="BlockSource"):
        solve(op, torch.ones(1, 17, 21), fidelity=WeightedLeastSquares(empty))
    y = BlockSource.from_array(torch.ones(1, 17, 21))
    with pytest.raises(ValueError, match="finite"):
        solve(op, y, fidelity=WeightedLeastSquares(torch.tensor(-1.0)))
    with pytest.raises(ValueError, match="finite"):
        solve(op, BlockSource.from_array(torch.full(y.shape, torch.nan)))
    with pytest.raises(ValueError, match="operator_norm"):
        solve(op, y, algorithm=PDHG(iterations=3, operator_norm=0.01))
    with pytest.raises(TypeError, match="prefetch"):
        partition(system, axis="A", prefetch="yes")


def test_prefetch_overlaps_and_propagates_failure(monkeypatch):
    op = partition(_system("ct"), axis="A", chunk_size=6, prefetch=True)
    original = op._apply_block
    entered = threading.Event()
    advance = threading.Event()
    y = torch.randn(2, 17, 21)

    def read(key):
        if key[1].start == 6:
            assert entered.wait(5)
            advance.set()
        elif key[1].start == 12:
            raise OSError("broken acquisition")
        return y[key]

    def apply(*args):
        entered.set()
        assert advance.wait(5)
        return original(*args)

    monkeypatch.setattr(op, "_apply_block", apply)
    with pytest.raises(OSError, match="broken acquisition"):
        op.adjoint(BlockSource(y.shape, read))
    torch.testing.assert_close(op.adjoint(BlockSource.from_array(y)), op.adjoint(y))


def test_prefetched_data_loss_and_shared_mask(devices):
    system = _system("ct")
    op = partition(system, axis="A", devices=devices, chunk_size=4, prefetch=True)
    y, x = torch.randn(2, 17, 21), torch.randn(2, 8, 10, requires_grad=True)
    mask = torch.rand(21)
    value = op.data_loss(x, BlockSource.from_array(y), weights=BlockSource.from_array(mask))
    reference = 0.5 * (mask * (system(x) - y).square()).sum()
    torch.testing.assert_close(value, reference)
    torch.testing.assert_close(torch.autograd.grad(value, x)[0], torch.autograd.grad(reference, x)[0],
                               atol=3e-4, rtol=3e-5)


@pytest.mark.parametrize("budget,cached", [(1 << 20, True), (4500, False)])
def test_mask_cache_respects_budget(budget, cached):
    system = _system("ct")
    op = partition(system, axis="A", chunk_size=1, workspace_bytes=budget)
    x = torch.randn(2, 8, 10, requires_grad=True)
    y = BlockSource.from_array(torch.randn(2, 17, 21))
    mask = torch.rand(17, 21)
    reads = []

    def read(key):
        reads.append(key)
        return mask[key]

    result = solve(op, y, algorithm=PDHG(3, operator_norm=50), initial=x,
                   fidelity=WeightedLeastSquares(BlockSource(mask.shape, read)))
    result.mean().backward()
    assert (len(reads) == 17) if cached else (len(reads) > 17)
    reference = solve(op, y, algorithm=PDHG(3, operator_norm=50), initial=x, fidelity=WeightedLeastSquares(mask))
    torch.testing.assert_close(reference, result)
    mask.add_(1)
    with pytest.raises(RuntimeError, match="modified|version"):
        reference.mean().backward()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pinned_endian_and_nondefault_stream():
    system = _system("ct")
    y = torch.randn(2, 17, 21)
    array = y.numpy().astype(">f4")[..., ::-1]
    array.flags.writeable = False
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for prefetch in (True, False):
            op = partition(system, axis="A", devices="cuda", chunk_size=2, prefetch=prefetch)
            actual = op.adjoint(BlockSource.from_array(array))
            torch.testing.assert_close(actual, system.adjoint(y.flip(-1)), atol=1e-4, rtol=1e-4)
