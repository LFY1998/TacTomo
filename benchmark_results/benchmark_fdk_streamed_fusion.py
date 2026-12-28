"""Measure bounded FDK on seeded inputs and compare two source snapshots.

Run once with --write-reference DIR, then repeat with --compare-reference DIR.
Use --pressure in a fresh process for a separate forward/gradient memory check.
"""

import argparse
import json
from pathlib import Path
import statistics
from time import perf_counter

import numpy as np
import torch

import tactomo
from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, FDKConfig


MIB = 2**20
# XY, Z, views, U, V, workspace MiB, input device, CPU offload
CASES = {
    "small": (128, 72, 120, 365, 157, 8, "cuda", False),
    "tight": (192, 96, 240, 634, 293, 16, "cuda", False),
    "crop": (256, 128, 180, 541, 267, 32, "cuda", True),
    "host": (192, 96, 240, 634, 293, 16, "cpu", True),
    "medium": (288, 345, 236, 672, 672, 64, "cuda", False),
    "wide": (320, 160, 240, 1301, 312, 64, "cuda", False),
    "large": (384, 192, 320, 915, 498, 128, "cuda", False),
}


def geometry(case):
    xy, depth, angles, nu, nv = CASES[case][:5]
    return ConeBeamGeometry(
        (xy, xy, depth), angles, (nu, nv), (0.75, 0.75), 800, 400, detector_offset=(-0.44, 0.92),
    )


@torch.no_grad()
def measure(case, args):
    _, _, views, nu, nv, mib, device, offload = CASES[case]
    scanner = CTSimulator(
        geometry(case), layout="XYZ", execution=ExecutionConfig(device="cuda"),
        reconstruction=FDKConfig(memory_mode="stream", workspace_bytes=mib * MIB, offload_output=offload),
    )
    source = torch.randn(views, nu, nv, generator=torch.Generator().manual_seed(489)).to(device)
    for _ in range(args.warmup):
        scanner.reconstruct(source)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start_bytes = torch.cuda.memory_allocated()
    samples = []
    for index in range(args.repeat):
        start = perf_counter()
        result = scanner.reconstruct(source)
        torch.cuda.synchronize()
        samples.append((perf_counter() - start) * 1000)
        if index + 1 < args.repeat:
            del result
    record = {
        "case": case, "input": device, "output": result.device.type, "workspace_mib": mib,
        "median_ms": statistics.median(samples), "samples_ms": samples,
        "peak_extra_mib": (torch.cuda.max_memory_allocated() - start_bytes) / MIB,
    }
    if args.write_reference:
        args.write_reference.mkdir(parents=True, exist_ok=True)
        with (args.write_reference / f"{case}.npy").open("xb") as file:
            np.save(file, result.cpu().numpy(), allow_pickle=False)
    if args.compare_reference:
        reference = torch.from_numpy(np.load(args.compare_reference / f"{case}.npy", allow_pickle=False))
        error = (result.cpu() - reference).double()
        record.update(relative_l2=float(error.norm() / reference.double().norm()), max_abs=float(error.abs().max()))
    return record


def pressure_check():
    """Constrain only this process after warming the independent full-volume reference."""
    def scanner(mode):
        return CTSimulator(
            geometry("small"), layout="XYZ", execution=ExecutionConfig(device="cuda", differentiable=True),
            reconstruction=FDKConfig(memory_mode=mode, workspace_bytes=512 * MIB),
        )

    rng = torch.Generator(device="cuda").manual_seed(25)
    source = torch.randn(120, 365, 157, device="cuda", generator=rng, requires_grad=True)
    full, stream = scanner("full"), scanner("stream")
    reference = full.reconstruct(source)
    probe = torch.randn(reference.shape, device="cuda", generator=rng)
    expected, = torch.autograd.grad(reference, source, probe)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    total = torch.cuda.mem_get_info()[1]
    limit = torch.cuda.memory_reserved() + 72 * MIB
    original = torch.cuda.memory.get_per_process_memory_fraction()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    try:
        torch.cuda.set_per_process_memory_fraction(min(original, limit / total))
        result = stream.reconstruct(source)
        actual, = torch.autograd.grad(result, source, probe)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
    finally:
        torch.cuda.set_per_process_memory_fraction(original)
    return {
        "limit_mib": min(original * total, limit) / MIB,
        "peak_extra_mib": (peak - before) / MIB,
        "relative_l2": float((reference.detach() - result.detach()).norm() / reference.detach().norm()),
        "gradient_relative_l2": float((expected - actual).norm() / expected.norm()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write-reference", type=Path)
    mode.add_argument("--compare-reference", type=Path)
    mode.add_argument("--pressure", action="store_true")
    args = parser.parse_args()
    if args.warmup < 0 or args.repeat < 1:
        parser.error("Use a nonnegative warmup count and at least one repetition.")
    if not torch.cuda.is_available():
        parser.error("CUDA is required.")
    print(json.dumps({"source": tactomo.__file__, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__}))
    if args.pressure:
        if not hasattr(torch.cuda.memory, "get_per_process_memory_fraction"):
            parser.error("The pressure check needs PyTorch's get_per_process_memory_fraction().")
        print(json.dumps(pressure_check(), allow_nan=False))
        return
    for case in args.case or CASES:
        print(json.dumps(measure(case, args), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
