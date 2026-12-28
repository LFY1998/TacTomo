"""Warmed CGLS wall time and peak live CUDA memory at the public boundary."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FanBeamGeometry
from tactomo.mri import CartesianMRI
from tactomo.solvers import cgls


def run(case, args):
    rng = torch.Generator().manual_seed(105)
    config = ExecutionConfig(device=args.device, differentiable=True)
    if case == "ct":
        model = CTSimulator(FanBeamGeometry(512, 1200, 912, 600, 400, detector_spacing=1.2),
                            layout="HW", execution=config)
        data = torch.randn(model.measurement_shape, generator=rng).to(args.device)
        weights = None
    else:
        width = 128 if case == "mri" else 512
        coils = torch.randn(4, width, width, dtype=torch.complex64, generator=rng)
        model = CartesianMRI((width, width), coil_sensitivities=coils, execution=config)
        data = torch.randn(2, 1, 4, width, width, dtype=torch.complex64, generator=rng).to(args.device)
        weights = torch.rand((4, width, width), generator=rng).to(args.device)
    data.requires_grad_(args.train)

    def action():
        result = cgls(model, data, weights=weights, regularization=0.25,
                      tolerance=0.0, max_iterations=args.iterations)
        if args.train:
            return torch.autograd.grad(result.abs().square().mean(), data)[0]
        return result

    for _ in range(3):
        action()
    times = []
    peak = 0
    for _ in range(args.repeats):
        if data.is_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
        start = perf_counter()
        result = action()
        if data.is_cuda:
            torch.cuda.synchronize()
        times.append(1000 * (perf_counter() - start))
        if data.is_cuda:
            peak = max(peak, torch.cuda.max_memory_allocated() - baseline)
        if not result.isfinite().all():
            raise ArithmeticError("Nonfinite reconstruction or gradient")
        del result
    return dict(median_ms=median(times), peak_mib=peak / 2**20 if data.is_cuda else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--cases", nargs="+", choices=("ct", "mri", "mri-large"), default=("ct", "mri", "mri-large"))
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if min(args.iterations, args.repeats) < 1:
        parser.error("Iterations and repeats must be positive")
    print(json.dumps(dict(settings=vars(args), results={case: run(case, args) for case in args.cases}), indent=2))


if __name__ == "__main__":
    main()
