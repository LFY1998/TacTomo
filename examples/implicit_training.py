"""Train an image prior and a positive ridge weight through complex MRI data consistency."""

import argparse
import json
import math

import torch
from torch import nn
from torch.nn.functional import softplus

from tactomo import ExecutionConfig
from tactomo.mri import CartesianMRI
from tactomo.solvers import ridge


def acquisition(device):
    y, x = torch.meshgrid(torch.linspace(-1, 1, 32), torch.linspace(-1, 1, 40), indexing="ij")
    body = ((x / 0.72).square() + (y / 0.85).square() < 1).float()
    spot = ((x + 0.31).square() + (y - 0.23).square() < 0.036).float()
    magnitude = torch.stack((0.45 * body + 0.55 * spot, 0.7 * body + 0.25 * spot.flip(0)))
    phase = torch.stack((0.8 * x - 0.3 * y, y + 0.2 * x))
    truth = torch.polar(magnitude, phase).unsqueeze(1).to(device)
    # Two smoothly varying complex sensitivities with unit combined power.
    coils = torch.stack((torch.polar((0.5 + 0.4 * y).sqrt(), x), torch.polar((0.5 - 0.4 * y).sqrt(), -x)))
    mask = torch.zeros_like(body, dtype=torch.bool)
    mask[::3] = True
    mask[13:19] = True
    scanner = CartesianMRI(
        tuple(body.shape), layout="BCHW", coil_sensitivities=coils, sampling_mask=mask,
        execution=ExecutionConfig(device=device, differentiable=True),
    )
    clean = scanner(truth)
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(73), dtype=clean.dtype)
    measured = clean + 0.06 * (noise * mask).to(device)
    return scanner, measured, truth


def run(device, steps=20):
    scanner, y, truth = acquisition(device)
    initial = scanner.adjoint(y)
    inputs = torch.cat((initial.real, initial.imag), dim=1)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(73)
        prior_net = nn.Sequential(nn.Conv2d(2, 12, 3, padding=1), nn.SiLU(), nn.Conv2d(12, 2, 3, padding=1))
    prior_net.to(device)
    raw = nn.Parameter(inputs.new_tensor(-0.3))
    optimizer = torch.optim.Adam([*prior_net.parameters(), raw], lr=0.02)

    def loss():
        channels = prior_net(inputs)
        prior = torch.complex(channels[:, :1], channels[:, 1:])
        strength = 0.02 + softplus(raw)
        image = ridge(scanner, y, regularization=strength, prior=prior, tolerance=1e-5, max_iterations=32)
        return (image - truth).abs().square().mean(), strength

    history = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        error, strength = loss()
        error.backward()
        norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in prior_net.parameters()]))
        history.append(torch.stack((error.detach(), strength.detach(), norm, raw.grad.abs())))
        optimizer.step()

    with torch.no_grad():
        last_loss, last_weight = loss()
    trace = torch.stack(history)
    if not torch.isfinite(trace).all():
        raise ArithmeticError("Nonfinite MRI training loss, weight or gradient.")
    return dict(
        device=str(y.device), steps=steps, initial_mse=trace[0, 0].item(), final_mse=last_loss.item(),
        initial_weight=trace[0, 1].item(), final_weight=last_weight.item(),
        initial_network_gradient=trace[0, 2].item(), initial_raw_gradient=trace[0, 3].item(),
        adjoint_mse=(initial - truth).abs().square().mean().item(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    result = run(args.device)
    if args.verify and not (
        0 <= result["final_mse"] < min(result["initial_mse"], result["adjoint_mse"])
        and min(result["initial_network_gradient"], result["initial_raw_gradient"]) > 0
        and math.isfinite(result["final_weight"]) and result["final_weight"] > 0
        and result["initial_weight"] != result["final_weight"]
    ):
        raise ArithmeticError(f"Expected a decreasing loss and two active gradient paths. Got {result}")
    print(json.dumps(result, indent=2, allow_nan=False))
