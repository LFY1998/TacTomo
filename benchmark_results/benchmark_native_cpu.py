"""Benchmark warmed CT CPU calls. Run with the same affinity on both builds."""

import argparse
import hashlib
import json
from statistics import median
from time import perf_counter

import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, FanBeamGeometry


def measure(operation, tensor, repeats):
    operation(tensor)
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        result = operation(tensor)
        samples.append((perf_counter() - start) * 1000)
    if not result.isfinite().all():
        raise ArithmeticError("Nonfinite CT output")
    return {
        "median_ms": median(samples),
        "sha256": hashlib.sha256(result.contiguous().numpy()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.threads, args.repeats) < 1:
        parser.error("threads and repeats must be positive")
    torch.set_num_threads(args.threads)
    rng = torch.Generator().manual_seed(67)
    execution = ExecutionConfig(device="cpu")
    results = {}
    for name, geometry, layout in [
        ("fan", FanBeamGeometry(512, 1200, 912, 600, 400, detector_spacing=1.2), "HW"),
        ("cone", ConeBeamGeometry((64, 64, 32), 120, (128, 64), (1.2, 1.2), 160, 96), "XYZ"),
    ]:
        scanner = CTSimulator(geometry, layout=layout, execution=execution)
        image = torch.randn(scanner.image_shape, generator=rng)
        data = torch.randn(scanner.projection_shape, generator=rng)
        results[name] = {
            "project": measure(scanner.project, image, args.repeats),
            "reconstruct": measure(scanner.reconstruct, data, args.repeats),
        }
    print(json.dumps({"threads": args.threads, "repeats": args.repeats, "cases": results}, indent=2))


if __name__ == "__main__":
    main()
