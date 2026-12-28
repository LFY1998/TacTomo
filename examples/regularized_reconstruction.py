"""Sparse-view CT with missing channels, TV and differentiable warm starts."""

import argparse
import json

import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ParallelBeamGeometry
from tactomo.solvers import PDHG, TV, WeightedLeastSquares, solve


def run(device, iterations=60):
    geometry = ParallelBeamGeometry((64, 80), 27, 104)
    scanner = CTSimulator(geometry, layout="HW", execution=ExecutionConfig(device=device, differentiable=True))
    y, x = torch.meshgrid(torch.linspace(-1, 1, 64), torch.linspace(-1, 1, 80), indexing="ij")
    truth = ((x / .63).square() + (y / .78).square() < 1).float()
    truth += 0.55 * ((x + .24).square() + (y + .28).square() < .027)
    truth = truth.to(device)
    clean = scanner(truth)
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(42)).to(device)
    valid = torch.arange(clean.size(-1), device=device) % 13 != 0
    observed = (clean + 1.5 * noise).masked_fill(~valid, torch.nan).requires_grad_()
    start = scanner.reconstruct(observed.detach().nan_to_num()).clamp_min(0).requires_grad_()
    options = dict(algorithm=PDHG(iterations=iterations, nonnegative=True),
                   fidelity=WeightedLeastSquares(valid), initial=start)
    with torch.no_grad():
        unregularized = solve(scanner, observed, **options)
    image, info = solve(scanner, observed, regularizer=TV(weight=30.), checkpoint_interval=10,
                        return_info=True, **options)
    error = (image - truth).square().mean()
    dy, dx = torch.autograd.grad(error, (observed, start))
    if not torch.isfinite(dy).all() or not torch.isfinite(dx).all() or dy[..., ~valid].count_nonzero():
        raise ArithmeticError("Expected finite gradients and zero derivative at missing measurements.")
    return dict(device=str(truth.device), iterations=iterations, objective=info.objective.item(),
                norm=info.operator_norm.item(), fbp_rmse=(start - truth).square().mean().sqrt().item(),
                unregularized_rmse=(unregularized - truth).square().mean().sqrt().item(),
                tv_rmse=error.sqrt().item(), data_gradient=dy.norm().item(), initial_gradient=dx.norm().item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    stats = run(args.device, args.iterations)
    if args.verify:
        if not (stats["tv_rmse"] < min(stats["fbp_rmse"], stats["unregularized_rmse"])
                and min(stats["data_gradient"], stats["initial_gradient"]) > 0):
            raise ArithmeticError(f"Expected lower RMSE and usable gradients. Got {stats}")
    print(json.dumps(stats, indent=2, allow_nan=False))
