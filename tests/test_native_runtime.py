from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from time import sleep

import numpy as np
import pytest
import torch

from tactomo.ct.kernels import _cuda


def _ray_args():
    image = torch.ones(1, 2, 2)
    projection = torch.empty(1, 1, 3)
    cos = torch.ones(1)
    sin = torch.zeros(1)
    return (
        image, projection, cos, sin, np.int64(1), 2, 2, 1, 3,
        1.5, 1.0, 0.0, 0.0, 0.0, 1.0, 0,
    )


@pytest.mark.parametrize(
    ("index", "value", "error", "match"),
    [
        (0, torch.ones(1, 2, 2, dtype=torch.float64), TypeError, "float32 tensors"),
        (0, torch.ones(1, 2, 2).transpose(-1, -2), TypeError, "contiguous"),
        (0, torch.ones(1, 2, 2).to_sparse(), TypeError, "dense"),
        (0, torch._neg_view(torch.ones(1, 2, 2)), TypeError, "resolved negative"),
        (4, np.int32(1), TypeError, "int64 scalar"),
        (5, np.int64(2), TypeError, "int32 scalar"),
        (5, 2**31, ValueError, "int32 range"),
        (9, np.float64(1), TypeError, "float32 scalar"),
        (9, 1e100, ValueError, "finite float32 range"),
        (9, float("nan"), ValueError, "finite float32 range"),
    ],
)
def test_native_abi_rejects_incompatible_arguments(index, value, error, match):
    args = list(_ray_args())
    args[index] = value
    with pytest.raises(error, match=match):
        _cuda.launch("planar.cu", "planar_rays", 3, tuple(args))


def test_zero_work_does_not_load_native_library(monkeypatch):
    def unexpected_load(filename):
        pytest.fail(f"Library loaded for empty launch: {filename}")

    monkeypatch.setattr(_cuda, "_cpu_functions", unexpected_load)
    _cuda.launch("planar.cu", "planar_rays", 0, _ray_args())


def test_native_abi_requires_a_single_device():
    args = list(_ray_args())
    args[3] = torch.zeros(1, device="meta")
    with pytest.raises(ValueError, match="same device"):
        _cuda.launch("planar.cu", "planar_rays", 3, tuple(args))


def test_concurrent_first_launch_loads_the_cpu_source_once(monkeypatch, tmp_path):
    monkeypatch.setenv("TACTOMO_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(_cuda, "_CPU_KERNELS", {})
    worker_count = 4
    rendezvous = Barrier(worker_count)
    original_load = _cuda._cpu_library
    loads = []

    def instrumented_load(filename):
        loads.append(filename)
        sleep(0.02)
        return original_load(filename)

    monkeypatch.setattr(_cuda, "_cpu_library", instrumented_load)

    def project(_):
        args = _ray_args()
        rendezvous.wait(timeout=5)
        _cuda.launch("planar.cu", "planar_rays", 3, args)
        return args[1]

    with ThreadPoolExecutor(max_workers=worker_count) as workers:
        for projection in workers.map(project, range(worker_count)):
            torch.testing.assert_close(projection, torch.tensor([[[0.0, 2.0, 0.0]]]))

    assert loads == ["planar.cu"]


@pytest.mark.parametrize("bad_shape", [(1, 2, 3), (1, 3, 2), (2, 2)])
def test_planar_workspace_checks_transposed_shape_before_launch(bad_shape):
    with pytest.raises(ValueError, match="transposed image workspace"):
        _cuda.launch("planar.cu", "planar_rays", 0, _ray_args(), workspace=torch.empty(bad_shape))
