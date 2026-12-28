"""Time eager CUDA CT calls, optionally isolating the cost of metadata packing."""

import argparse
import json
import statistics
import time
from contextlib import contextmanager

import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FanBeamGeometry
from tactomo.ct.kernels import _cuda, _operators


@contextmanager
def _uncached():
    # This single-process diagnostic disables only the two metadata caches.
    # Keep normal Torch dispatch, validation, memory ownership and autograd.
    forward = _operators._LinearTransform.forward
    signature = forward.__signature__
    pack = _cuda._pack_scalars
    try:
        del forward.__signature__
        _cuda._pack_scalars = _cuda._validate_scalars
        yield
    finally:
        _cuda._pack_scalars = pack
        forward.__signature__ = signature


def _measure(operation, count, rounds, compare):
    def block():
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        for _ in range(count):
            operation()
        torch.cuda.synchronize()
        return (time.perf_counter_ns() - start) / (1000 * count)

    for _ in range(max(24, 4 * count)):
        operation()
    cached, uncached = [], []
    for index in range(rounds):
        if compare and index % 2 == 0:
            with _uncached():
                uncached.append(block())
        cached.append(block())
        if compare and index % 2:
            with _uncached():
                uncached.append(block())

    results = {"median_us": statistics.median(cached)}
    if compare:
        actual = operation().detach()
        with _uncached():
            reference = operation().detach()
        error = float((actual - reference).norm() / reference.norm())
        if not error < 1e-5:
            raise ArithmeticError(f"Relative L2 error {error} exceeds tolerance")
        results.update(
            uncached_median_us=statistics.median(uncached),
            faster_blocks=sum(a < b for a, b in zip(cached, uncached)),
            relative_l2=error,
        )
    return results


def _run(size, views, detectors, count, rounds, compare):
    model = CTSimulator(
        FanBeamGeometry(size, views, detectors, 600, 400, detector_spacing=1.2),
        layout="HW", execution=ExecutionConfig(device="cuda", differentiable=True),
    )
    image = torch.randn(size, size, device="cuda")
    trainable = image.detach().requires_grad_()
    data = torch.randn(views, detectors, device="cuda")
    operations = {
        "project": lambda: model.project(image),
        "adjoint": lambda: model.adjoint(data),
        "forward_backward": lambda: torch.autograd.grad(model.project(trainable), trainable, data)[0],
    }
    return {
        "image": [size, size], "projection": [views, detectors], "calls_per_block": count,
        "operations": {key: _measure(op, count, rounds, compare) for key, op in operations.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=14)
    parser.add_argument("--compare-uncached", action="store_true")
    args = parser.parse_args()
    if args.rounds <= 0:
        parser.error("--rounds must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(25)
    cases = [(128, 90, 256, 64), (512, 60, 912, 24), (512, 1200, 912, 2)]
    results = [_run(*case, args.rounds, args.compare_uncached) for case in cases]
    print(json.dumps({
        "device": torch.cuda.get_device_name(), "torch": torch.__version__, "rounds": args.rounds,
        "cases": results,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
