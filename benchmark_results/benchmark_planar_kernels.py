"""Measure warmed CUDA calls through the public CT API and compare saved arrays."""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FanBeamGeometry, ParallelBeamGeometry


def _cases():
    fan = FanBeamGeometry(512, 1200, 912, 600.0, 400.0, detector_spacing=1.2)
    yield "fan", fan
    yield "parallel", ParallelBeamGeometry(512, 1200, 912, detector_spacing=0.8)
    yield "sparse", FanBeamGeometry(512, 60, 912, 600.0, 400.0, detector_spacing=1.2)
    yield "small", FanBeamGeometry(128, 180, 256, 150.0, 100.0, detector_spacing=1.2)
    yield "tail", ParallelBeamGeometry((191, 257), 359, 471, detector_spacing=0.7, detector_offset=0.23)
    vectors = fan.view_vectors.copy()
    vectors[:, 2:4] += 0.3 * np.sin(np.arange(fan.n_angles))[:, None] * vectors[:, 4:6]
    yield "calibrated", FanBeamGeometry.from_vectors((512, 512), 912, vectors)


def _measure(operation, repeats):
    torch.cuda.synchronize()
    start = time.perf_counter()
    operation()
    torch.cuda.synchronize()
    first = 1000 * (time.perf_counter() - start)
    for _ in range(3):
        operation()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = operation()
        torch.cuda.synchronize()
        timings.append(1000 * (time.perf_counter() - start))
        del result
    return {
        "first_ms": first,
        "median_ms": statistics.median(timings),
        "peak_mib": (torch.cuda.max_memory_allocated() - baseline) / 2**20,
    }


def _run(geometry, repeats, name, arrays, reference):
    scanner = CTSimulator(geometry, layout="HW", execution=ExecutionConfig(device="cuda", differentiable=True))
    rng = torch.Generator().manual_seed(1741)
    image = torch.randn(scanner.image_shape, generator=rng).cuda()
    data = torch.randn(scanner.projection_shape, generator=rng).cuda()
    trainable = image.detach().requires_grad_()

    def train():
        loss = (scanner.project(trainable) - data).square().mean()
        return torch.autograd.grad(loss, trainable)[0]

    calls = {
        "project": lambda: scanner.project(image),
        "adjoint": lambda: scanner.adjoint(data),
        "train": train,
    }
    if not geometry.is_calibrated:
        calls["fbp"] = lambda: scanner.reconstruct(data)
    results = {}
    for label, operation in calls.items():
        metrics = _measure(operation, repeats)
        value = operation().detach().cpu()
        if not torch.isfinite(value).all():
            raise ArithmeticError(f"Nonfinite result in {name}/{label}")
        key = f"{name}_{label}"
        if arrays is not None:
            arrays[key] = value.numpy()
        if reference is not None:
            expected = torch.from_numpy(reference[key])
            if value.shape != expected.shape:
                raise ValueError(f"Unexpected shape for {key}")
            error = (value.double() - expected).norm() / expected.double().norm()
            if not error < 1e-5:
                raise ArithmeticError(f"Relative error for {key} is {error}")
            metrics["relative_l2"] = float(error)
        results[label] = metrics
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=21)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save-reference", type=Path, help="Write an NPZ of predictions and gradients")
    group.add_argument("--reference", type=Path, help="Compare with an NPZ from the same script")
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    torch.set_num_threads(4)
    arrays = {} if args.save_reference else None
    reference = np.load(args.reference, allow_pickle=False) if args.reference else None
    try:
        results = {
            name: _run(geometry, args.repeats, name, arrays, reference)
            for name, geometry in _cases()
        }
    finally:
        if reference is not None:
            reference.close()
    if arrays is not None:
        np.savez(args.save_reference, **arrays)
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "repeats": args.repeats,
        "results": results,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
