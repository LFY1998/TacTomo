"""Build an optional, offline TacTomo CUDA image bundle without a GPU.

The default runtime uses JIT. Offline builds need only Python and NVRTC
(e.g. nvidia-cuda-nvrtc-cu12), no TacTomo install, PyTorch or CuPy.
"""

import argparse
import hashlib
import json
import runpy
import tempfile
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1] / "src" / "tactomo"
# Load the stdlib-only catalog without importing the installed package.
_compiler = runpy.run_path(str(PACKAGE / "core" / "_nvrtc.py"))
NVRTC, _catalog = _compiler["NVRTC"], _compiler["_catalog"]
SOURCES, OPTIONS = _catalog["SOURCES"], _catalog["OPTIONS"]
NUFFT, source_bytes = _catalog["NUFFT"], _catalog["source_bytes"]
ARCHITECTURES = (70, 75, 80, 86, 89, 90, 100, 120)


def managed_files(output):
    if output.is_symlink():
        raise ValueError(f"Refusing to replace a symlink at {output}")
    if not output.exists() or not any(output.iterdir()):
        return set()
    try:
        previous = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if previous["version"] == 1:
            names = {"manifest.json"}
            for module, record in previous["modules"].items():
                for target, image in record["images"].items():
                    if module in SOURCES and image["file"] == filename(module, target):
                        names.add(image["file"])
            if all(p.is_file() and p.name in names for p in output.iterdir()):
                return names
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        pass
    raise ValueError(f"Refusing to overwrite unmanaged files in {output}")


def filename(module, target):
    prefix, _, number = target.partition("_")
    if prefix not in ("sm", "compute") or not number.isdecimal():
        raise ValueError(f"Invalid CUDA target {target}")
    extension = "cubin" if prefix == "sm" else "ptx"
    return f"{module.replace('/', '_')}.{prefix}{number}.{extension}"


def build(output, arch, compiler):
    unsupported = (set(arch) | {75}) - compiler.supported
    if unsupported:
        raise ValueError(f"NVRTC {compiler.version} does not support {sorted(unsupported)}")
    old = managed_files(output)
    targets = [f"sm_{n}" for n in sorted(set(arch))] + ["compute_75"]
    modules = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    # Never publish partial results on a compilation error.
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary)
        for module in SOURCES:
            source = source_bytes(module)
            images = {}
            symbols = None
            for target in targets:
                data, names = compiler.compile(module, source, target)
                if not data or (symbols is not None and symbols != names):
                    raise RuntimeError(f"Empty image or inconsistent CUDA symbols for {module} ({target})")
                symbols = names
                path = stage / filename(module, target)
                path.write_bytes(data)
                images[target] = {"file": path.name, "sha256": hashlib.sha256(data).hexdigest()}
            modules[module] = {
                "source_sha256": hashlib.sha256(source).hexdigest(), "images": images, "symbols": symbols,
            }
        manifest = {"version": 1, "nvrtc": compiler.version, "options": OPTIONS, "modules": modules}
        output.mkdir(exist_ok=True)
        for path in stage.iterdir():
            old.discard(path.name)
            path.replace(output / path.name)
        for name in old - {"manifest.json"}:
            (output / name).unlink(missing_ok=True)
        index = stage / "manifest.json"
        index.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        index.replace(output / index.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", type=int, nargs="+", help="CUDA SM numbers (e.g. 80 89)")
    parser.add_argument("--output", type=Path, default=Path("build/cuda_images"))
    parser.add_argument("--nvrtc", help="NVRTC shared library path")
    args = parser.parse_args()
    compiler = NVRTC(args.nvrtc)
    arch = args.arch or [n for n in ARCHITECTURES if n in compiler.supported]
    build(args.output, arch, compiler)
    print(f"Built {len(SOURCES)} CUDA modules with NVRTC {compiler.version} in {args.output}")


if __name__ == "__main__":
    main()
