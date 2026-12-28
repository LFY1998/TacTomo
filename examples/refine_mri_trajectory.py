"""Fit radial sample delays and one complex coil gain from a known phantom."""

import argparse
import json
import math

import torch

from tactomo import ExecutionConfig
from tactomo.mri import NonCartesianMRI, encode_with_trajectory


def run(device):
    opts = dict(device=device, dtype=torch.float64)
    height, width = 28, 34
    y = torch.linspace(-1, 1, height, **opts)[:, None]
    x = torch.linspace(-1, 1, width, **opts)[None, :]
    image = (torch.exp(-10 * (x.square() + (y + 0.3).square()))
             + 0.8j * torch.exp(-60 * ((x + 0.28).square() + (y - 0.5).square())))
    coils = torch.stack(((1 + 0.3 * y).expand_as(image), (0.8 + 0.2 * x) * torch.exp(1j * (x + y))))
    angle = torch.arange(20, **opts) * (math.pi / 20)
    directions = torch.stack((angle.sin(), angle.cos()), dim=1)
    n = 36
    samples = torch.arange(n, **opts) - n // 2
    train = torch.arange(len(angle), device=device) % 5 != 4

    def calibration(params, mask):
        points = directions[mask, None] * (samples[:, None] - params[:2]) / n
        gain = torch.exp(params[2] + 1j * params[3])
        return points.reshape(-1, 2), torch.stack((coils[0], gain * coils[1]))

    # Delays in ADC dwell periods, log-amplitude and phase in radians.
    target = torch.tensor([0.23, -0.17, 0.08, -0.13], **opts)
    trajectory, sensitivities = calibration(target, torch.ones_like(train))
    scanner = NonCartesianMRI(
        image.shape, trajectory, layout="HW", coil_sensitivities=sensitivities,
        execution=ExecutionConfig(device=device),
    )
    acquired = scanner(image).reshape(2, -1, n)
    params = torch.nn.Parameter(torch.zeros_like(target))
    optimizer = torch.optim.LBFGS([params], max_iter=30, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-11, tolerance_change=1e-15)

    def loss(mask):
        points, maps = calibration(params, mask)
        prediction = encode_with_trajectory(image, points, layout="HW", coil_sensitivities=maps)
        measured = acquired[:, mask].flatten(1)
        return (prediction - measured).abs().square().sum() / measured.abs().square().sum()

    def closure():
        optimizer.zero_grad(set_to_none=True)
        objective = loss(train)
        objective.backward()
        return objective

    with torch.no_grad():
        before = loss(~train).sqrt().item()
    optimizer.step(closure)
    with torch.no_grad():
        return dict(device=str(device), target=target.tolist(), fit=params.tolist(),
                    max_parameter_error=(target - params).abs().max().item(),
                    initial_relative_l2=before, heldout_relative_l2=loss(~train).sqrt().item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    report = run(args.device)
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.verify and not (report["max_parameter_error"] < 1e-5 and report["heldout_relative_l2"] < 1e-5):
        raise ArithmeticError("Failed to recover radial delays or receiver gain.")
