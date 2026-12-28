"""Shape policy, persistent launch decisions and matched CUDA transposes."""

from collections import OrderedDict
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.acceleration import TuningResult, autotune, prepare
from tactomo.core import _tuning
from tactomo.ct import CTSimulator, FanBeamGeometry, ParallelBeamGeometry
from tactomo.ct.kernels import _planar


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("TACTOMO_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(_tuning, "_RECENT", OrderedDict())
    return tmp_path


def test_marginal_timing_differences_keep_hardware_default():
    assert _tuning._winner((10.0, 9.5, 11.0)) == 0
    assert _tuning._winner((10.0, 11.0, 8.0)) == 2


def test_planning_uses_device_occupancy_and_shared_memory(monkeypatch):
    def choices(sms, shared, shape=(512, 512)):
        props = SimpleNamespace(multi_processor_count=sms, shared_memory_per_block=shared)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
        return _planar._adjoint_choices.__wrapped__(0, 1, *shape, 60, 912)

    assert not choices(128, 8192)
    assert not choices(128, 49152, (1, 512))
    assert not choices(128, 49152, (2048, 2048))
    assert choices(32, 49152)[0].views > choices(128, 49152)[0].views
    for shape in ((512, 512), (511, 305), (1024, 2048)):
        for config in choices(128, 49152, shape):
            assert 1 <= config.rows and config.rows * sum(shape) <= 6144
            assert 128 <= config.threads <= 512 and config.threads % 32 == 0


def test_measure_only_in_scope_validate_disk_and_recover_on_readonly(monkeypatch, isolated):
    calls = []
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(_tuning, "_identity", lambda m, d: (m, "gpu-a"))
    monkeypatch.setattr(_tuning, "_measure", lambda choices, fn: calls.append(1) or (2.0, 1.0))
    choices = (_planar._Launch(64), _planar._Launch(128))

    def select(shape=(32,)):
        return _tuning.select("ct/planar", "fan", torch.device("cuda:0"), shape, choices, None)

    assert select() == choices[0] and not calls
    with autotune() as results:
        assert select() == select() == choices[1]
    assert len(results) == len(calls) == 1
    assert results[0].configuration["threads"] == 128
    results[0].configuration["threads"] = 0
    _tuning._RECENT.clear()
    with autotune() as reused:
        assert select() == choices[1]
    assert reused[0].source == "cache" and not reused[0].timings_ms
    assert select((40,)) == choices[0]
    path, = (isolated / "tuning").glob("*.json")
    for invalid in ("-1", "true", "128", "not json", "{}"):
        path.write_text(invalid)
        _tuning._RECENT.clear()
        assert select() == choices[0]
    path.write_text("1")
    _tuning._RECENT.clear()
    monkeypatch.setattr(_tuning, "_identity", lambda m, d: (m, "gpu-b"))
    assert select() == choices[0]
    monkeypatch.setenv("TACTOMO_CACHE_DIR", str(path))
    with autotune(refresh=True) as fresh:
        assert select() == choices[1]
        _tuning._RECENT.clear()
        assert select() == choices[1] and len(fresh) == 1
    assert fresh[0].source == "memory"
    assert len(calls) == 2
    with pytest.raises(TypeError, match="boolean"), autotune(refresh=1):
        pass


def test_no_events_in_capture_or_after_failure(monkeypatch, isolated):
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(_tuning, "_identity", lambda *args: "gpu")
    choices = (_planar._Launch(64), _planar._Launch(128))

    def fail(launch):
        raise RuntimeError("kernel failed")

    def launch():
        return _tuning.select("ct/planar", "parallel", torch.device("cuda:0"), (), choices, fail)

    with autotune(refresh=True) as results:
        assert launch() == choices[0]
    assert not results
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    before = torch.autograd.is_multithreading_enabled()
    with pytest.raises(RuntimeError, match="kernel failed"), autotune():
        assert not torch.autograd.is_multithreading_enabled()
        launch()
    assert torch.autograd.is_multithreading_enabled() == before
    assert launch() == choices[0]
    assert not list(isolated.iterdir())


def _model(device="cuda"):
    return CTSimulator(FanBeamGeometry((273, 311), 273, 411, 410, 200, detector_offset=-0.15),
                       layout="HW", execution=ExecutionConfig(device=device, differentiable=True))


def test_cpu_calls_leave_tuning_empty(isolated):
    model = _model("cpu")
    with autotune() as results:
        assert torch.isfinite(model(torch.zeros(*model.image_shape))).all()
    assert results == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_autotune_repeated_scatter_is_private_and_graph_safe(isolated):
    model = _model()
    rng = torch.Generator(device="cuda").manual_seed(111)
    x = torch.randn(model.image_shape, device="cuda", generator=rng)
    y = torch.randn(model.projection_shape, device="cuda", generator=rng)
    original = (x.clone(), y.clone())
    ref_y, ref_x = model(x), model.adjoint(y)
    with autotune(refresh=True) as records:
        output = model(x)
        adjoint = model.adjoint(y)
        zeros = model.adjoint(y * 0)
    assert len(records) == 2 and all(isinstance(r, TuningResult) for r in records)
    assert all(r.source == "measured" and len(r.timings_ms) > 1 for r in records)
    assert torch.equal(x, original[0]) and torch.equal(y, original[1]) and not zeros.any()
    assert torch.equal(output, ref_y)
    assert (adjoint - ref_x).norm() < 5e-6 * ref_x.norm()
    torch.testing.assert_close((output.double() * y).sum(), (adjoint.double() * x).sum(), rtol=2e-5, atol=1e-4)
    with prepare(model, batch_shape=(), backend="cuda_graph") as graph:
        x = x.requires_grad_()
        prediction = graph(x)
        (grad,) = torch.autograd.grad(prediction, x, y)
        torch.testing.assert_close(prediction, ref_y)
        assert (grad - ref_x).norm() < 5e-6 * ref_x.norm()
        graph(torch.zeros_like(x))
        assert torch.equal(prediction, ref_y)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_many_strips_ragged_last_batch_matches_direct(monkeypatch):
    # Force the CTA grid-stride loop with image and acquisition tails.
    model = CTSimulator(ParallelBeamGeometry((161, 209), 117, 243, detector_offset=0.4),
                        layout="BHW", execution=ExecutionConfig(device="cuda", differentiable=True))
    probe = torch.randn(4, 117, 243, device="cuda")
    monkeypatch.setattr(_planar, "_adjoint_choices", lambda *args: (_planar._Launch(192, 1, 1),))
    tiled = model.adjoint(probe)
    monkeypatch.setattr(_planar, "_adjoint_choices", lambda *args: ())
    reference = model.adjoint(probe)
    assert (tiled - reference).norm() < 5e-6 * reference.norm()


def test_compact_strips_preserve_a_direct_path_for_tiny_inputs(monkeypatch):
    props = SimpleNamespace(multi_processor_count=142, shared_memory_per_block=49152)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    choices = _planar._adjoint_choices.__wrapped__
    assert not choices(0, 1, 128, 128, 60, 256)
    assert not choices(0, 1, 64, 64, 180, 256)
    assert choices(0, 1, 128, 128, 90, 256)[0].rows == 8
    default = choices(0, 1, 128, 128, 180, 256)[0]
    assert default.rows == 8 and default.views == 2
    assert choices(0, 1, 512, 512, 1200, 912)[0].rows == 6
