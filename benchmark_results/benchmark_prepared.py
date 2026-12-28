"""Compare eager and fixed-shape graph execution at the public operator boundary."""

import argparse
import gc
import json
import math
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from benchmark_mri_noncartesian import _phantom, _trajectory
from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FanBeamGeometry
from tactomo.mri import CartesianMRI, NonCartesianMRI
from tactomo.operators import select_measurements
from tactomo.solvers import cgls


_CASES = ("small", "sparse", "full", "cartesian", "nufft")
_MIB = 1024**2


def _system(case):
    options = dict(layout="HW", execution=ExecutionConfig(device="cuda", differentiable=True))
    if case in ("cartesian", "nufft"):
        _, coils = _phantom(128, 4)
        if case == "cartesian":
            return CartesianMRI((128, 128), coil_sensitivities=coils, **options)
        return NonCartesianMRI(
            (128, 128), _trajectory(128, 256), coil_sensitivities=coils, backend="nufft", **options,
        )
    params = (128, 180, 256, 150, 100) if case == "small" else (512, 1200, 912, 600, 400)
    scanner = CTSimulator(FanBeamGeometry(*params, detector_spacing=1.2), **options)
    if case == "sparse":
        order = torch.randperm(1200, generator=torch.Generator().manual_seed(105))[:60]
        return select_measurements(scanner, order, axis="A")
    return scanner


def _tasks(system, image, observations):
    trainable = image.detach().requires_grad_()

    def train():
        loss = (system(trainable) - observations).abs().square().mean()
        return torch.autograd.grad(loss, trainable)[0]

    return {
        "forward": lambda: system(image),
        "adjoint": lambda: system.adjoint(observations),
        "mse_gradient": train,
        "cgls4": lambda: cgls(
            system, observations, max_iterations=4, regularization=0.25, tolerance=0.0,
        ),
    }


def _check(actual, reference):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise ArithmeticError("Unexpected output shape or dtype")
    error = (actual - reference).abs().double().norm() / reference.abs().double().norm().clamp_min(1e-30)
    if not error < 1e-4:
        raise ArithmeticError(f"Unexpected relative L2 error {error}")
    return float(error)


def _capture(scanner, dtype, preparations):
    from tactomo.acceleration import prepare

    timings, peak, reserved_deltas = [], [], []
    for index in range(preparations):
        gc.collect()
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        plan = prepare(scanner, batch_shape=(), dtype=dtype, backend="cuda_graph")
        torch.cuda.synchronize()
        timings.append(1000 * (perf_counter() - start))
        if plan.backend != "cuda_graph":
            raise RuntimeError(f"CUDA Graph unavailable: {plan.reason}")
        peak.append((torch.cuda.max_memory_allocated() - baseline) / _MIB)
        reserved_deltas.append((torch.cuda.memory_reserved() - reserved) / _MIB)
        if index + 1 != preparations:
            plan.close()
            del plan
    return plan, {
        "first_ms": timings[0], "median_ms": statistics.median(timings),
        "resident_mib": (torch.cuda.memory_allocated() - baseline) / _MIB,
        "first_reserved_delta_mib": reserved_deltas[0], "reserved_delta_mib": reserved_deltas[-1],
        "peak_mib": max(peak),
    }


def _measure(operations, repeats):
    names = list(operations)
    timings = {name: [] for name in names}
    peaks = {name: 0 for name in names}
    for operation in operations.values():
        for _ in range(4):
            operation()
    torch.cuda.synchronize()
    for index in range(repeats):
        # Alternate which implementation runs first. Each latency includes
        # completion of the result, but excludes clearing allocator counters.
        for name in names if index % 2 == 0 else reversed(names):
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            result = operations[name]()
            torch.cuda.synchronize()
            timings[name].append(1000 * (perf_counter() - start))
            peaks[name] = max(peaks[name], torch.cuda.max_memory_allocated() - baseline)
            del result
    return {
        name: {"median_ms": statistics.median(times), "peak_mib": peaks[name] / _MIB}
        for name, times in timings.items()
    }


def _run(case, args, saved, reference):
    system = _system(case)
    dtype = system.compute_dtype(torch.float32)
    rng = torch.Generator().manual_seed(409)
    image = torch.randn(system.image_shape, generator=rng, dtype=dtype).cuda()
    observations = torch.randn(system.measurement_shape, generator=rng, dtype=dtype).cuda()
    tasks = {"eager": _tasks(system, image, observations)}
    report = {"image_shape": list(image.shape), "measurement_shape": list(observations.shape)}
    # Initialize the eager kernels, FFT plans and backward before measuring
    # incremental graph preparation. References stay off the GPU.
    expected = {name: op().detach().cpu() for name, op in tasks["eager"].items()}
    for name, value in expected.items():
        if not torch.isfinite(value).all():
            raise ArithmeticError(f"Nonfinite reference for {case}/{name}")
        if saved is not None:
            saved[f"{case}_{name}"] = value.numpy()
    plan = None
    if not args.eager_only:
        torch.cuda.synchronize()
        initial_live, initial_reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
        plan, report["prepare"] = _capture(system, dtype, args.preparations)
        tasks["cuda_graph"] = _tasks(plan, image, observations)
    try:
        for label, ref in expected.items():
            calls = {name: operations[label] for name, operations in tasks.items()}
            metrics = _measure(calls, args.repeats)
            archived = torch.from_numpy(reference[f"{case}_{label}"]) if reference is not None else None
            for name, call in calls.items():
                actual = call().detach().cpu()
                metrics[name]["relative_l2_vs_eager"] = _check(actual, ref)
                if archived is not None:
                    metrics[name]["relative_l2_vs_archive"] = _check(actual, archived)
            if plan is not None:
                eager, replay = metrics["eager"]["median_ms"], metrics["cuda_graph"]["median_ms"]
                metrics["speedup"] = eager / replay
                metrics["break_even_calls"] = (
                    math.ceil(report["prepare"]["median_ms"] / (eager - replay)) if eager > replay else None
                )
            report[label] = metrics
    finally:
        if plan is not None:
            plan.close()
            torch.cuda.synchronize()
            report["after_close"] = {
                "allocated_delta_mib": (torch.cuda.memory_allocated() - initial_live) / _MIB,
                "reserved_delta_mib": (torch.cuda.memory_reserved() - initial_reserved) / _MIB,
            }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=_CASES, action="append")
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--preparations", type=int, default=3)
    parser.add_argument("--eager-only", action="store_true", help="Usable with a checkout predating prepare()")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save-reference", type=Path)
    group.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if min(args.repeats, args.preparations) <= 0:
        parser.error("counts must be positive")
    torch.set_num_threads(4)
    saved = {} if args.save_reference else None
    reference = np.load(args.reference, allow_pickle=False) if args.reference else None
    try:
        results = {case: _run(case, args, saved, reference) for case in args.case or _CASES}
    finally:
        if reference is not None:
            reference.close()
    if saved is not None:
        np.savez(args.save_reference, **saved)
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "repeats": args.repeats,
        "preparations": 0 if args.eager_only else args.preparations, "results": results,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
