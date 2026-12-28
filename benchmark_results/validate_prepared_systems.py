"""Compare prepared forward, adjoint and masked CGLS gradients on six modalities."""

import argparse
import json

import torch

from benchmark_mri_noncartesian import _phantom, _trajectory
from benchmark_other_modalities import _emission_phantom, _oct, _pet, _spect, _ultrasound
from tactomo import ExecutionConfig
from tactomo.acceleration import prepare
from tactomo.ct import CTSimulator, FanBeamGeometry
from tactomo.mri import NonCartesianMRI
from tactomo.operators import select_measurements, weight_measurements
from tactomo.solvers import cgls


def _calibrated_ct(execution):
    image, _ = _emission_phantom()
    vectors = FanBeamGeometry(tuple(image.shape), 80, 128, 120.0, 80.0).view_vectors.copy()
    vectors[::2, 3] += 0.37
    calibrated = FanBeamGeometry.from_vectors(tuple(image.shape), 128, vectors)
    scanner = CTSimulator(calibrated, layout="HW", execution=execution)
    indices = [19, 27, 19, *range(0, 80, 4)]
    subset = select_measurements(scanner, indices, axis="A")
    gain = torch.linspace(0.8, 1.1, 128)
    return weight_measurements(subset, gain), image


def _radial_mri(execution):
    image, coils = _phantom(64)
    scanner = NonCartesianMRI(
        tuple(image.shape), _trajectory(120, 100), layout="HW", coil_sensitivities=coils,
        backend="nufft", execution=execution,
    )
    return scanner, image


def _masked_solution(system, acquired):
    valid = torch.arange(acquired.size(-1), device=acquired.device) % 7 != 0
    masked = acquired.masked_fill(~valid, torch.nan).requires_grad_()
    estimate = cgls(
        system, masked, weights=valid, max_iterations=3, regularization=0.01, checkpoint_interval=2,
    )
    gradient, = torch.autograd.grad(estimate.abs().square().mean(), masked)
    if not gradient.abs().max() > 0 or gradient[..., ~valid].count_nonzero():
        raise ArithmeticError("Expected nonzero measurement gradients confined to acquired samples.")
    return estimate.detach(), gradient


def _relative(actual, expected, limit):
    if actual.shape != expected.shape or actual.dtype != expected.dtype or actual.device != expected.device:
        raise ValueError("Prepared execution changed shape, dtype or device.")
    error = float((actual - expected).abs().double().norm() / expected.abs().double().norm())
    if not error < limit:
        raise ArithmeticError(f"Relative L2 difference {error} exceeds {limit}.")
    return error


def _compare(system, image, backend):
    batch = system.image_spec.validate_shape(image)
    rng = torch.Generator().manual_seed(452)
    probe = torch.randn(
        system.measurement_spec.full_shape(batch), generator=rng, dtype=image.dtype,
    ).to(image.device)
    acquired = system(image)
    reference = _masked_solution(system, acquired)
    with prepare(system, batch_shape=batch, dtype=image.dtype, backend=backend) as plan:
        if backend != "auto" and plan.backend != backend:
            raise RuntimeError("The requested backend was not used.")
        replay = _masked_solution(plan, acquired)
        # Check a new input after many replays in both directions, including
        # those made during the checkpointed backward pass.
        shifted = image.roll(3, dims=-1).requires_grad_()
        predicted = plan(shifted)
        gradient, = torch.autograd.grad(predicted, shifted, probe)
        expected = system.adjoint(probe)
        errors = {
            "forward": _relative(predicted.detach(), system(shifted.detach()), 2e-5),
            "adjoint": _relative(plan.adjoint(probe), expected, 2e-5),
            "input_gradient": _relative(gradient, expected, 2e-5),
            "cgls_image": _relative(replay[0], reference[0], 1e-4),
            "cgls_gradient": _relative(replay[1], reference[1], 1e-4),
        }
        return {"backend": plan.backend, "reason": plan.reason, "relative_l2": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--backend", choices=("auto", "eager", "cuda_graph"), default="auto")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    execution = ExecutionConfig(device=args.device, differentiable=True)
    factories = {
        "ct": _calibrated_ct, "mri": _radial_mri, "spect": _spect, "pet": _pet,
        "ultrasound": _ultrasound, "oct": _oct,
    }
    results = {}
    for name, factory in factories.items():
        system, image = factory(execution)
        results[name] = _compare(system, image.to(args.device), args.backend)
    print(json.dumps({"device": args.device, "results": results}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
