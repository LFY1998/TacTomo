"""Compare measurement VJPs and CUDA peak allocations for one CT ridge problem."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FanBeamGeometry
from tactomo.solvers import cgls, ridge


def run(device, side, steps, repeat):
    torch.manual_seed(73)
    scanner = CTSimulator(
        FanBeamGeometry(side, side, 2 * side, 4 * side, 2 * side),
        layout="HW", execution=ExecutionConfig(device=device, differentiable=True),
    )
    device = scanner.device
    y = torch.randn(scanner.projection_shape, device=device, requires_grad=True)
    probe = torch.randn(scanner.image_shape, device=device)
    valid = torch.arange(2 * side, device=device) % 9 != 0
    # A well-conditioned positive ridge makes the exact and finite-step
    # derivatives comparable. A small penalty may need many more steps.
    opts = dict(weights=valid, regularization=0.25 * side**2, tolerance=1e-5, max_iterations=steps)

    def evaluate(name):
        if name == "implicit":
            x = ridge(scanner, y, **opts)
        else:
            interval = 4 if name == "checkpoint" else None
            x = cgls(scanner, y, checkpoint_interval=interval, **opts)
        grad, = torch.autograd.grad(x, y, probe)
        return x.detach(), grad

    reference = evaluate("unrolled")
    results = {}
    for method in ("unrolled", "checkpoint", "implicit"):
        evaluate(method)
        elapsed = []
        peaks = []
        for _ in range(repeat):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                before = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            image, gradient = evaluate(method)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed.append((perf_counter() - start) * 1000)
            if device.type == "cuda":
                peaks.append((torch.cuda.max_memory_allocated(device) - before) / 2**20)
            errors = [float((v - ref).norm() / ref.norm()) for v, ref in zip((image, gradient), reference)]
            if (not all(e < 1e-3 for e in errors) or gradient[:, ~valid].count_nonzero()):
                raise ArithmeticError(f"Check convergence for {method}: {errors}")
            del image, gradient
        results[method] = dict(median_ms=median(elapsed), times_ms=elapsed, image_relative_l2=errors[0],
                               vjp_relative_l2=errors[1], peak_mib=max(peaks, default=None))
    return dict(torch=torch.__version__, device=str(device), image=scanner.image_shape,
                measurement=scanner.projection_shape, max_iterations=steps,
                regularization=opts["regularization"], tolerance=opts["tolerance"], results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--side", type=int, default=256)
    parser.add_argument("--max-iterations", type=int, default=32)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.side, args.max_iterations, args.repeat), indent=2, allow_nan=False))
