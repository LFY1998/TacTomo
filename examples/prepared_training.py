"""Train a PyTorch image model against fixed sparse or full-view CT measurements."""

import argparse
import json

import torch

from tactomo import ExecutionConfig
from tactomo.acceleration import autotune, prepare
from tactomo.ct import CTSimulator, FanBeamGeometry
from tactomo.operators import select_measurements


def run(device, backend="auto", steps=20, *, dense=False):
    geometry = (
        FanBeamGeometry(512, 1200, 912, 600.0, 400.0, detector_spacing=1.2) if dense else
        FanBeamGeometry(96, 180, 192, 180.0, 120.0, detector_spacing=1.2)
    )
    scanner = CTSimulator(
        geometry, layout="HW", execution=ExecutionConfig(device=device, differentiable=True),
    )
    axis = torch.linspace(-1, 1, scanner.image_shape[0], device=device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    target = ((x / 0.72).square() + (y / 0.88).square() < 1).float()
    target += 0.6 * ((x - 0.24).square() + (y + 0.32).square() < 0.055)
    # Keep the acquisition fixed throughout training. Tune the full-size
    # kernels once on representative data before capturing either graph.
    if dense:
        system = scanner
        with autotune() as decisions:
            observed = system(target)
            features = system.adjoint(observed)
    else:
        generator = torch.Generator().manual_seed(103)
        indices = torch.randperm(geometry.n_angles, generator=generator)[:30]
        system = select_measurements(scanner, indices, axis="A")
        observed = system.transform_measurements(scanner(target))
        features = system.adjoint(observed)
        decisions = []
    features = features[None, None] / features.amax()
    torch.manual_seed(19)
    network = torch.nn.Sequential(
        torch.nn.Conv2d(1, 8, 3, padding=1), torch.nn.SiLU(), torch.nn.Conv2d(8, 1, 3, padding=1),
    ).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.01)
    energy = observed.square().mean()

    with prepare(system, backend=backend) as plan:
        def objective():
            prediction = network(features)[0, 0]
            return (plan(prediction) - observed).square().mean() / energy

        initial = float(objective().detach())
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = objective()
            loss.backward()
            optimizer.step()
        final = float(objective().detach())
        if not all(torch.isfinite(param.grad).all() for param in network.parameters()) or not 0 <= final < initial:
            raise ArithmeticError("Training produced an invalid gradient or failed to lower the projection loss.")
        return {
            "device": device, "backend": plan.backend, "reason": plan.reason, "steps": steps,
            "tuning": {item.kernel: item.configuration for item in decisions},
            "initial_loss": initial, "final_loss": final,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--backend", choices=("auto", "cuda_graph", "eager"), default="auto")
    parser.add_argument("--dense", action="store_true", help="Tune and train on 512 x 512 CT with 1200 views")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(json.dumps(run(args.device, args.backend, dense=args.dense), indent=2, allow_nan=False))
