"""Load portable CT CPU libraries, or build a host cache on first use."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import shlex
import subprocess
import tempfile
from pathlib import Path

import torch


_FLAGS = ("-std=c++17", "-O3", "-shared", "-fPIC", "-x", "c++")
_MODULES = ("planar.cu", "cone.cu")
_FORKED = False


def _after_fork():
    global _FORKED
    _FORKED = True


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def thread_budget() -> int:
    # The original OpenMP team does not survive fork. Children started with
    # spawn have a fresh runtime and can use the full PyTorch thread budget.
    return 1 if _FORKED else torch.get_num_threads()


def _target():
    return {
        "abi": 1,
        "system": platform.system(),
        "machine": platform.machine(),
        "pointer_bytes": ctypes.sizeof(ctypes.c_void_p),
    }


def _build_options():
    compiler = tuple(shlex.split(os.environ.get("CXX", "c++")))
    if not compiler:
        raise RuntimeError("CXX must name a C++17 compiler.")
    mode = os.environ.get("TACTOMO_CPU_OPENMP", "auto")
    variants = {"auto": (True, False), "on": (True,), "off": (False,)}
    if mode not in variants:
        raise ValueError("TACTOMO_CPU_OPENMP must be auto, on, or off.")
    for parallel in variants[mode]:
        yield mode, compiler + _FLAGS + (("-fopenmp",) if parallel else ()), parallel


def _compile(command, source, output):
    try:
        subprocess.run(
            [*command, "-o", str(output), "-"], input=source, text=True, capture_output=True, check=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Set TACTOMO_CPU_LIBRARY_DIR to a prebuilt directory or install a C++17 compiler and set CXX."
        ) from exc


def _build(filename, source, directory, *, cache):
    options = []
    for mode, command, parallel in _build_options():
        # An explicitly serial cache must not suppress a future OpenMP probe.
        identity = repr((_target(), mode, command, source)).encode()
        key = "-" + hashlib.sha256(identity).hexdigest() if cache else ""
        output = directory / f"{Path(filename).stem}{key}.so"
        if cache and output.is_file():
            try:
                return ctypes.CDLL(str(output)), parallel
            except OSError:
                pass  # The cached object's host runtime may have changed.
        options.append((command, parallel, output))

    for command, parallel, output in options:
        # Separate processes may compile concurrently. Publish complete
        # shared objects only, without overwriting a mapped file in place.
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            candidate = Path(temp) / output.name
            try:
                _compile(command, source, candidate)
                loaded = ctypes.CDLL(str(candidate))
            except (subprocess.CalledProcessError, OSError) as exc:
                if parallel and len(options) > 1:
                    continue
                detail = exc.stderr if isinstance(exc, subprocess.CalledProcessError) else str(exc)
                raise RuntimeError(f"Failed to build {filename} for CPU:\n{detail}") from exc
            candidate.replace(output)
            return loaded, parallel


def _prebuilt(directory, filename, source):
    # The directory is explicitly trusted by the caller. Both the file name
    # and the target ABI come from this package, never from the manifest.
    path = directory / (Path(filename).stem + ".so")
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        entry = manifest["kernels"][filename]
        target_matches = manifest["target"] == _target()
        source_matches = entry["source_sha256"] == hashlib.sha256(source.encode()).hexdigest()
        binary_matches = entry["binary_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise RuntimeError(f"Missing or invalid CPU bundle at {directory}: {exc}") from exc
    if not (target_matches and source_matches and binary_matches):
        raise RuntimeError(f"Incompatible or corrupt CPU bundle for {filename} at {directory}. Rebuild it.")
    try:
        return ctypes.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError(f"Cannot load {path}. Check the host ABI and OpenMP runtime: {exc}") from exc


def library(filename: str, source: str):
    if filename not in _MODULES:
        raise ValueError(f"Unknown CT CPU module {filename!r}.")
    if os.name == "nt":
        raise RuntimeError("Native CPU operators currently require Linux or macOS.")
    prebuilt = os.environ.get("TACTOMO_CPU_LIBRARY_DIR")
    if prebuilt:
        return _prebuilt(Path(prebuilt), filename, source)
    default_cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "tactomo"
    directory = Path(os.environ.get("TACTOMO_CACHE_DIR") or default_cache) / "cpu"
    directory.mkdir(parents=True, exist_ok=True)
    return _build(filename, source, directory, cache=True)[0]


def build_bundle(directory: Path) -> None:
    """Prebuild both CPU modules on a compatible build host."""
    from ._cuda import _source

    if os.name == "nt":
        raise RuntimeError("Native CPU operators currently require Linux or macOS.")
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise ValueError(f"Expected a new or empty output directory, got {directory}.")
    kernels = {}
    with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
        stage = Path(temp)
        for filename in _MODULES:
            source = _source(filename)
            _, parallel = _build(filename, source, stage, cache=False)
            path = stage / (Path(filename).stem + ".so")
            kernels[filename] = {
                "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "binary_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "openmp": parallel,
            }
        manifest = json.dumps({"target": _target(), "kernels": kernels}, indent=2)
        (stage / "manifest.json").write_text(manifest + "\n", encoding="utf-8")
        stage.replace(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New or empty directory for trusted CPU artifacts")
    build_bundle(parser.parse_args().output)
