"""Content-addressed NVRTC cache. Device binaries never enter a wheel."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from ._cuda_sources import NUFFT, OPTIONS, source_bytes


def target_for(sm, supported):
    """Prefer native code. For future hardware the driver can translate PTX."""
    if sm in supported:
        return f"sm_{sm}"
    older = [arch for arch in supported if arch <= sm]
    if older:
        return f"compute_{max(older)}"
    return None


def _cache_path(module, target, compiler, source):
    root = os.environ.get("TACTOMO_CACHE_DIR")
    if not root:
        root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "tactomo"
    expressions = NUFFT if module == "mri/nufft" else ()
    identity = (1, module, target, compiler.version, OPTIONS, expressions)
    key = hashlib.sha256(repr(identity).encode() + source).hexdigest()
    return Path(root) / "cuda" / f"{module.replace('/', '_')}-{target}-{key}.bin"


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _valid_symbols(module, symbols):
    expected = NUFFT if module == "mri/nufft" else ()
    return (
        isinstance(symbols, dict) and symbols.keys() == set(expected)
        and all(isinstance(v, str) and v and "\0" not in v for v in symbols.values())
    )


def _read(path, module):
    # One file per entry so a concurrent reader never sees mixed generations.
    try:
        checksum, payload = path.read_bytes().split(b"\n", 1)
        if checksum.decode("ascii") != _digest(path.name.encode() + payload):
            return None
        metadata, image = payload.split(b"\n", 1)
        symbols = json.loads(metadata)
        if image and _valid_symbols(module, symbols):
            return image, symbols
    except (OSError, ValueError):
        pass
    return None


def _write(path, image, symbols):
    payload = json.dumps(symbols, sort_keys=True).encode() + b"\n" + image
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        candidate = Path(tmp) / "entry"
        candidate.write_bytes(_digest(path.name.encode() + payload).encode() + b"\n" + payload)
        candidate.replace(path)


def jit_image(module, target, compiler):
    source = source_bytes(module)
    path = _cache_path(module, target, compiler, source)
    cached = _read(path, module)
    if cached is not None:
        return cached[0], cached[1], "cache"
    image, symbols = compiler.compile(module, source, target)
    if not image:
        raise RuntimeError(f"NVRTC produced an empty image for {module} ({target})")
    try:
        _write(path, image, symbols)
    except OSError:
        # Read-only containers can still JIT once per process.
        return image, symbols, "memory"
    return image, symbols, "jit"


def offline_image(directory, module, sm):
    """An explicit, trusted offline bundle must match the installed sources."""
    directory = Path(directory)
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        record = manifest["modules"][module]
        if (manifest["version"] != 1 or tuple(manifest["options"]) != OPTIONS
                or record["source_sha256"] != _digest(source_bytes(module))):
            raise ValueError("version, compiler options or source mismatch")
        if not _valid_symbols(module, record["symbols"]):
            raise ValueError("invalid symbol mapping")
        images = record["images"]
        # Portable non-architecture-specific cubins also run on higher
        # minor versions in the same compute capability family.
        targets = [f"sm_{i}" for i in range(sm, sm // 10 * 10 - 1, -1)]
        if sm >= 75:
            targets.append("compute_75")
        target = next((t for t in targets if t in images), None)
        if target is None:
            raise ValueError(f"no image for sm_{sm}")
        image = images[target]
        extension = "ptx" if target.startswith("compute_") else "cubin"
        name = f"{module.replace('/', '_')}.{target.replace('_', '')}.{extension}"
        data = (directory / name).read_bytes()
        if not data or image["file"] != name or image["sha256"] != _digest(data):
            raise ValueError("image checksum or filename mismatch")
        return data, record["symbols"], target
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise RuntimeError(f"Invalid CUDA bundle for {module} at {directory}: {exc}. Rebuild it.") from exc
