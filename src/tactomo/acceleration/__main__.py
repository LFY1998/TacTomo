"""Inspect the CUDA runtime and optionally compile kernels before a workload."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from time import perf_counter

import torch

from ..core._cuda_driver import load_module
from ..core._cuda_sources import JIT_GROUPS, SOURCES, source_module


def _units(requested, offline):
    # Existing group names still prewarm every entry point in that group.
    # Offline bundles always store a single complete image per source.
    units = {}
    for name in requested or SOURCES:
        if offline:
            units[source_module(name)] = None
        else:
            units.update(dict.fromkeys(JIT_GROUPS.get(name, (name,))))
    return tuple(units)


def _warmup(module, index):
    start = perf_counter()
    handle, _, detail = load_module(module, index)
    if handle is None:
        # Mirror the runtime's CuPy fallback, including MRI templates.
        from ..core._cuda_sources import NUFFT, OPTIONS, source_bytes

        try:
            import cupy
        except (ImportError, OSError) as exc:
            raise RuntimeError(f"Cannot warm up {module} ({detail}). CuPy fallback unavailable.") from exc
        with cupy.cuda.Device(index):
            cupy.RawModule(
                code=source_bytes(module).decode(), options=OPTIONS,
                name_expressions=tuple(NUFFT) if module == "mri/nufft" else None,
            ).compile()
        detail = f"cupy ({detail})"
    return f"{module:24} {detail}  {1000 * (perf_counter() - start):.2f} ms"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", help="CUDA device, e.g. cuda:1")
    choices = (*SOURCES, *(name for group in JIT_GROUPS.values() for name in group))
    parser.add_argument("--warmup", nargs="*", choices=choices, metavar="MODULE",
                        help="load selected CUDA modules, or all if no names are given")
    parser.add_argument("--jobs", type=int, default=4, help="maximum concurrent warmup tasks (default 4)")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda or 'unavailable'}")
    if not torch.cuda.is_available():
        if args.warmup is not None:
            parser.error("CUDA warmup requires an available CUDA device")
        print("No CUDA device available. CPU operation is independent of NVRTC.")
        return
    device = torch.device(args.device)
    if device.type != "cuda":
        parser.error("--device must select a CUDA device")
    index = torch.cuda.current_device() if device.index is None else device.index
    major, minor = torch.cuda.get_device_capability(index)
    print(f"cuda:{index} {torch.cuda.get_device_name(index)}, sm_{major}{minor}")
    print("CUDA backend preference", os.getenv("TACTOMO_CUDA_BACKEND", "auto"))
    if args.warmup is None:
        print("Use --warmup to load kernels. Modules and specializations:", *choices)
        return
    offline = bool(os.getenv("TACTOMO_CUDA_IMAGE_DIR")) and os.getenv("TACTOMO_CUDA_BACKEND") != "cupy"
    units = _units(args.warmup, offline)
    jobs = min(args.jobs, len(units))
    start = perf_counter()
    if jobs == 1:
        for module in units:
            print(_warmup(module, index))
    else:
        # Parallelism is confined to the explicit CLI. Normal operator calls
        # compile just their own unit and never start any background work.
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for report in pool.map(lambda name: _warmup(name, index), units):
                print(report)
    print(f"Warmup elapsed {1000 * (perf_counter() - start):.2f} ms")


if __name__ == "__main__":
    main()
