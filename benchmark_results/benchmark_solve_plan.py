"""Compare repeated four-step CT and MRI solves with the same inputs and arithmetic."""

import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FanBeamGeometry
from tactomo.mri import CartesianMRI
from tactomo.solvers import cgls


def cases():
    execution = ExecutionConfig(device="cuda", differentiable=True)
    for name, side, views, detectors in [("small", 128, 180, 256), ("sparse", 512, 60, 912),
                                         ("dense", 512, 1200, 912)]:
        scanner = FanBeamGeometry(side, views, detectors, side * 600 / 512, side * 400 / 512,
                                  detector_spacing=1.2)
        yield name, CTSimulator(scanner, layout="HW", execution=execution)
    yield "mri", CartesianMRI((128, 128), layout="HW", execution=execution)


def measure(system, repeats, eager_only, name, saved, reference):
    rng = torch.Generator().manual_seed(409)
    dtype = system.compute_dtype(torch.float32)
    data = torch.randn(system.measurement_shape, dtype=dtype, generator=rng).cuda()
    options = dict(max_iterations=4, tolerance=0, regularization=0.25)
    methods = {"eager": lambda: cgls(system, data, **options)}
    if name != "mri":
        methods["adjoint"] = lambda: system.adjoint(data)
    expected = methods["eager"]()
    if saved is not None:
        saved[name] = expected.cpu().numpy()
    if reference is not None:
        expected = torch.from_numpy(reference[name]).cuda()
    torch.cuda.synchronize()
    result = {}
    if not eager_only:
        from tactomo.acceleration import prepare_cgls
        before = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        plan = prepare_cgls(system, backend="cuda_graph", **options)
        torch.cuda.synchronize()
        result["setup_ms"] = (time.perf_counter() - start) * 1000
        result["resident_mib"] = (torch.cuda.memory_allocated() - before) / 2**20
        result["reserved_delta_mib"] = (torch.cuda.memory_reserved() - reserved) / 2**20
        result["setup_peak_mib"] = (torch.cuda.max_memory_allocated() - before) / 2**20
        methods["prepared"] = lambda: plan(data)
    times = {key: [] for key in methods}
    order = list(methods)
    for iteration in range(repeats + 4):
        for key in order:
            start = time.perf_counter_ns()
            methods[key]()
            torch.cuda.synchronize()
            if iteration >= 4:
                times[key].append((time.perf_counter_ns() - start) / 1e6)
        order.reverse()
    for key, fn in methods.items():
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        value = fn()
        peak = torch.cuda.max_memory_allocated() - base
        result[key] = dict(ms=statistics.median(times[key]), peak_mib=peak / 2**20)
        if key != "adjoint":
            error = float((value - expected).norm() / expected.norm())
            if not error < 5e-5:
                raise ArithmeticError(f"{name} relative L2 error {error}")
            result[key]["relative_l2"] = error
        del value
    if not eager_only:
        plan.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eager-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=21)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save-reference", type=Path)
    group.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    saved = {} if args.save_reference else None
    reference = np.load(args.reference, allow_pickle=False) if args.reference else None
    results = {name: measure(system, args.repeats, args.eager_only, name, saved, reference)
               for name, system in cases()}
    if saved is not None:
        np.savez(args.save_reference, **saved)
    if reference is not None:
        reference.close()
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                          repeats=args.repeats, results=results), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
