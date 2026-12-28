"""Verify the standalone CUDA wheel builder on hosts without CUDA."""

import hashlib
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from tactomo.core import _nvrtc

_BUILDER = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "build_cuda_images.py"))
_build = _BUILDER["build"]


@pytest.mark.parametrize(("platform", "major", "relative"), [
    ("posix", 12, "nvidia/cuda_nvrtc/lib/libnvrtc.so.12"),
    ("posix", 13, "nvidia/cu13/lib/libnvrtc.so.13"),
    ("nt", 12, "nvidia/cuda_nvrtc/bin/nvrtc64_120_0.dll"),
    ("nt", 12, "torch/lib/nvrtc64_120_0.dll"),
    ("nt", 13, "nvidia/cu13/bin/x86_64/nvrtc64_130_0.dll"),
])
def test_nvrtc_uses_cuda_major_and_wheel_layout(monkeypatch, tmp_path, platform, major, relative):
    torch = SimpleNamespace(version=SimpleNamespace(cuda=f"{major}.0"))
    monkeypatch.setattr(_nvrtc, "os", SimpleNamespace(name=platform, environ={}))
    monkeypatch.setattr(_nvrtc, "sys", SimpleNamespace(path=[str(tmp_path)], modules={"torch": torch}))
    for name in (relative, "nvidia/cuda_nvrtc/lib/libnvrtc.so.11", "nvidia/cuda_nvrtc/bin/nvrtc64_120_0.alt.dll"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert _nvrtc.find_nvrtc() == str((tmp_path / relative).resolve())


def test_nvrtc_failure_reports_module_target_and_log_and_releases_program(monkeypatch):
    destroyed = []
    compiler = _nvrtc.NVRTC.__new__(_nvrtc.NVRTC)
    compiler.lib = SimpleNamespace(
        nvrtcCreateProgram=lambda *args: 0,
        nvrtcCompileProgram=lambda *args: 6,
        nvrtcGetErrorString=lambda code: b"NVRTC_ERROR_COMPILATION",
        nvrtcDestroyProgram=lambda program: destroyed.append(program),
    )
    monkeypatch.setattr(compiler, "read", lambda program, kind: b"bad source")
    with pytest.raises(RuntimeError, match=r"ct/planar \(sm_89\).*NVRTC_ERROR_COMPILATION\nbad source"):
        compiler.compile("ct/planar", b"invalid kernel", "sm_89")
    assert len(destroyed) == 1


class FakeCompiler:
    version = "12.8"
    supported = {75, 80, 89}

    def compile(self, module, source, target):
        assert b'#include "_portability.h"' not in source
        if module in ("ct/planar", "ct/cone"):
            assert b"#define TACTOMO_GLOBAL" in source
        names = {name: "_" + name for name in _BUILDER["NUFFT"]} if module == "mri/nufft" else {}
        return (module + target).encode(), names


def test_cuda_wheel_manifest_and_rebuild(tmp_path):
    output = tmp_path / "images"
    _build(output, [89, 80, 89], FakeCompiler())
    index = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert index["version"] == 1 and index["nvrtc"] == "12.8"
    assert index["options"] == ["--std=c++17"]
    assert set(index["modules"]) == {
        "ct/planar", "ct/cone", "ct/fdk_filter", "ct/sart_masks", "mri/nufft", "oct/fft_regridding", "ultrasound/plane_wave",
    }
    for module, record in index["modules"].items():
        assert record["source_sha256"] == hashlib.sha256(_BUILDER["source_bytes"](module)).hexdigest()
        assert set(record["images"]) == {"sm_80", "sm_89", "compute_75"}
        assert bool(record["symbols"]) == (module == "mri/nufft")
        for target, image in record["images"].items():
            data = (output / image["file"]).read_bytes()
            assert image["sha256"] == hashlib.sha256(data).hexdigest()
            assert data == (module + target).encode()
    _build(output, [89], FakeCompiler())
    assert not list(output.glob("*sm80.cubin"))
    assert len(list(output.glob("*.cubin"))) == len(list(output.glob("*.ptx"))) == len(index["modules"])


def test_cuda_wheel_builder_preserves_previous_images_on_failure(tmp_path):
    class BadCompiler(FakeCompiler):
        def compile(self, module, source, target):
            if target == "compute_75":
                raise RuntimeError("compilation failed")
            return super().compile(module, source, target)

    _build(tmp_path, [89], FakeCompiler())
    original = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(RuntimeError, match="compilation failed"):
        _build(tmp_path, [80], BadCompiler())
    with pytest.raises(ValueError, match="does not support"):
        _build(tmp_path, [120], FakeCompiler())
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == original


def test_cuda_wheel_builder_rejects_mixed_output_directory(tmp_path):
    _build(tmp_path, [89], FakeCompiler())
    unrelated = tmp_path / "independent.cubin"
    unrelated.write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="unmanaged"):
        _build(tmp_path, [80], FakeCompiler())
    assert unrelated.read_bytes() == b"unrelated"


def test_offline_image_selection_and_integrity(tmp_path):
    from tactomo.core._cuda_cache import offline_image

    _build(tmp_path, [80, 89], FakeCompiler())

    def load(sm):
        return offline_image(tmp_path, "ct/planar", sm)

    assert load(89)[0] == b"ct/planarsm_89"
    assert load(86)[2] == "sm_80"
    assert load(90)[2] == "compute_75"
    with pytest.raises(RuntimeError, match="no image"):
        load(70)
    (tmp_path / "ct_planar.sm89.cubin").write_bytes(b"not the correct kernel")
    with pytest.raises(RuntimeError, match="checksum"):
        load(89)
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["modules"]["ct/planar"]["source_sha256"] = "old"
    path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="source mismatch"):
        load(86)
