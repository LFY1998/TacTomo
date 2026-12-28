"""Tune a representative CT forward and transpose, then reuse the decisions."""

import argparse

import torch

from tactomo import ExecutionConfig
from tactomo.acceleration import autotune, prepare
from tactomo.ct import CTSimulator, FanBeamGeometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    geometry = FanBeamGeometry(288, 240, 416, 420.0, 240.0, detector_spacing=1.2)
    scanner = CTSimulator(
        geometry, layout="HW", execution=ExecutionConfig(device=args.device, differentiable=True),
    )
    rng = torch.Generator().manual_seed(104)
    image = torch.randn(scanner.image_shape, generator=rng).to(scanner.device)
    probe = torch.randn(scanner.projection_shape, generator=rng).to(scanner.device)
    with autotune(refresh=args.refresh) as decisions:
        expected = scanner(image)
        gradient = scanner.adjoint(probe)

    for decision in decisions:
        print(decision.kernel, decision.source, decision.configuration)
    with prepare(scanner) as plan:
        x = image.detach().requires_grad_()
        projection = plan(x)
        grad, = torch.autograd.grad(projection, x, probe)
        torch.testing.assert_close(projection, expected)
        relative_error = (grad - gradient).norm() / gradient.norm().clamp_min(1e-20)
        if not relative_error < 1e-5:
            raise ArithmeticError("Gradient does not match the transpose")
        print(plan.backend, "relative gradient error", float(relative_error))


if __name__ == "__main__":
    main()
