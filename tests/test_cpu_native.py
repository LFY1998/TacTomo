"""Exercise the optional CPU bundle, parallel work distribution and scatter order."""

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, FanBeamGeometry
from tactomo.ct.kernels import _cpu_backend as cpu
from tactomo.ct.kernels import _cuda


def test_openmp_auto_falls_back_and_caches_serial(monkeypatch, tmp_path):
    attempts = []

    def compile_stub(command, source, output):
        attempts.append(command)
        if "-fopenmp" in command:
            raise subprocess.CalledProcessError(1, command, stderr="compiler has no OpenMP support")
        output.write_bytes(b"serial")

    monkeypatch.delenv("TACTOMO_CPU_LIBRARY_DIR", raising=False)
    monkeypatch.setenv("TACTOMO_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("CXX", "test-compiler")
    monkeypatch.setenv("TACTOMO_CPU_OPENMP", "auto")
    monkeypatch.setattr(cpu, "_compile", compile_stub)
    monkeypatch.setattr(cpu, "ctypes", SimpleNamespace(
        CDLL=lambda path: Path(path).read_bytes(), sizeof=lambda _: 8, c_void_p=None,
    ))
    assert cpu.library("planar.cu", "source") == b"serial"
    assert cpu.library("planar.cu", "source") == b"serial"
    assert len(attempts) == 2
    monkeypatch.setenv("TACTOMO_CPU_OPENMP", "on")
    with pytest.raises(RuntimeError, match="no OpenMP"):
        cpu.library("planar.cu", "source")
    monkeypatch.setenv("TACTOMO_CPU_OPENMP", "off")
    assert cpu.library("planar.cu", "source") == b"serial"
    assert cpu.library("planar.cu", "different source") == b"serial"
    assert len(attempts) == 5


def test_portable_cpu_bundle_does_not_compile_or_write_cache(monkeypatch, tmp_path):
    directory = tmp_path / "distribution"
    external = os.environ.get("TACTOMO_CPU_LIBRARY_DIR")
    if external:
        # The test suite itself can run on a target with no build tools.
        directory.mkdir()
        for filename in ("manifest.json", "planar.so", "cone.so"):
            (directory / filename).write_bytes((Path(external) / filename).read_bytes())
    else:
        cpu.build_bundle(directory)
    monkeypatch.setenv("TACTOMO_CPU_LIBRARY_DIR", str(directory))
    monkeypatch.setenv("CXX", "")
    monkeypatch.setenv("TACTOMO_CACHE_DIR", str(tmp_path / "no-cache"))
    monkeypatch.setattr(_cuda, "_CPU_KERNELS", {})
    for filename in ("planar.cu", "cone.cu"):
        assert _cuda._cpu_functions(filename)
    assert not (tmp_path / "no-cache").exists()

    source = _cuda._source("planar.cu")
    with pytest.raises(RuntimeError, match="Incompatible or corrupt"):
        cpu.library("planar.cu", source + "\n")
    manifest = directory / "manifest.json"
    contents = json.loads(manifest.read_text())
    contents["target"]["machine"] = "other"
    manifest.write_text(json.dumps(contents))
    with pytest.raises(RuntimeError, match="Incompatible or corrupt"):
        cpu.library("cone.cu", _cuda._source("cone.cu"))
    contents["target"] = cpu._target()
    contents["kernels"]["planar.cu"]["binary_sha256"] = "invalid"
    manifest.write_text(json.dumps(contents))
    with pytest.raises(RuntimeError, match="Incompatible or corrupt"):
        cpu.library("planar.cu", source)
    manifest.unlink()
    with pytest.raises(RuntimeError, match="Missing or invalid CPU bundle"):
        cpu.library("planar.cu", source)


@pytest.mark.parametrize("cone", [False, True])
def test_parallel_projection_and_transpose_match_serial_bitwise(monkeypatch, cone):
    geometry = (
        ConeBeamGeometry((17, 18, 13), 21, (27, 23), (1.1, 1.0), 40, 30)
        if cone else FanBeamGeometry((53, 51), 45, 69, 100, 70, detector_spacing=1.2)
    )
    scanner = CTSimulator(
        geometry, layout="BXYZ" if cone else "BHW", execution=ExecutionConfig(device="cpu", differentiable=True),
    )
    rng = torch.Generator().manual_seed(972)
    image = torch.randn((5, *scanner.image_shape), generator=rng, requires_grad=True)
    data = torch.randn((5, *scanner.projection_shape), generator=rng, requires_grad=True)

    def run(threads):
        monkeypatch.setattr(cpu, "thread_budget", lambda: threads)
        projected = scanner.project(image)
        backprojected = scanner.projector.filtered_backproject(data)
        (adjoint,) = torch.autograd.grad(projected, image, data)
        (transpose,) = torch.autograd.grad(backprojected, data, image)
        return projected, backprojected, adjoint, transpose

    serial = run(1)
    for observed in [run(3), run(4)]:
        for result, expected in zip(observed, serial):
            assert torch.equal(result, expected)


def test_forked_child_uses_single_worker(monkeypatch):
    monkeypatch.setattr(cpu, "_FORKED", False)
    assert cpu.thread_budget() == torch.get_num_threads()
    cpu._after_fork()
    assert cpu.thread_budget() == 1
