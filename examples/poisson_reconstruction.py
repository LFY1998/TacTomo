"""Masked PET and SPECT reconstruction with Poisson counts and a known background."""

import argparse
import json
import math

import torch

from tactomo import ExecutionConfig
from tactomo.pet import RingGeometry, RingPET
from tactomo.solvers import PDHG, TV, Poisson, solve
from tactomo.spect import ParallelHoleGeometry, ParallelHoleSPECT


def reconstruct(scanner, truth, device):
    # Draw the same synthetic acquisition on the host for both benchmarks.
    # observe also accepts a generator on the scanner's CUDA device.
    background = 0.5 + torch.linspace(0, 1, scanner.measurement_shape[-1])
    valid = torch.arange(background.numel()) % 13 != 0
    measured = scanner.observe(truth, background=background, generator=torch.Generator().manual_seed(33))
    counts = measured.masked_fill(~valid, torch.nan).to(device).requires_grad_()
    scanner = scanner.to(device)
    truth = truth.to(device)
    options = dict(algorithm=PDHG(iterations=60, nonnegative=True), fidelity=Poisson(background, valid))
    with torch.no_grad():
        baseline = solve(scanner, counts, **options)
    image, info = solve(scanner, counts, regularizer=TV(4.), checkpoint_interval=10, return_info=True, **options)
    error = (image - truth).square().mean()
    dy, = torch.autograd.grad(error, counts)
    if not torch.isfinite(dy).all() or dy[..., ~valid.to(device)].count_nonzero():
        raise ArithmeticError("Expected finite gradients and zero gradient at missing bins.")
    return dict(active_counts=counts.nansum().item(), kl=info.data_fidelity.item(),
                unregularized_rmse=(baseline - truth).square().mean().sqrt().item(),
                tv_rmse=error.sqrt().item(), count_gradient=dy.norm().item())


def run(device):
    execution = ExecutionConfig(device="cpu", differentiable=True)
    y, x = torch.meshgrid(torch.linspace(-1, 1, 32), torch.linspace(-1, 1, 40), indexing="ij")
    body = (x / 0.82).square() + (y / 0.78).square() <= 1
    hot = ((x - 0.31) / 0.2).square() + ((y + 0.28) / 0.21).square() < 1
    truth = 0.26 * body + 0.62 * hot
    pet = RingPET(RingGeometry((32, 40), 64, 33, dwell_time=5), layout="HW", sensitivity=0.7, execution=execution)
    angles = tuple(i * math.tau / 36 for i in range(36))
    spect = ParallelHoleSPECT(ParallelHoleGeometry((32, 40), 52, 1., angles, dwell_time=5),
                              layout="HW", execution=execution)
    return {name: reconstruct(model, truth, device) for name, model in (("pet", pet), ("spect", spect))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    results = run(args.device)
    if args.verify:
        for name, stats in results.items():
            if not (stats["tv_rmse"] < stats["unregularized_rmse"] and stats["count_gradient"] > 0):
                raise ArithmeticError(f"{name} reconstruction or gradient check failed")
    print(json.dumps(dict(device=args.device, results=results), indent=2, allow_nan=False))
