"""Check data consistency, masked inverse problems and training on six synthetic acquisitions."""

import argparse
import json
from dataclasses import asdict

import torch

from benchmark_mri_noncartesian import _phantom, _trajectory
from benchmark_other_modalities import _emission_phantom, _oct, _pet, _spect, _ultrasound
from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FanBeamGeometry
from tactomo.mri import NonCartesianMRI
from tactomo.operators import select_measurements, weight_measurements
from tactomo.solvers import FISTA, L1, PDHG, TV, WeightedLeastSquares, cgls, solve
from tactomo.tools import check_linear_system


def _fan(execution):
    image, _ = _emission_phantom()
    geometry = FanBeamGeometry(tuple(image.shape), 80, 128, 120.0, 80.0)
    return CTSimulator(geometry, layout="HW", execution=execution), image


def _radial(execution):
    image, coils = _phantom(64)
    return NonCartesianMRI(
        tuple(image.shape), _trajectory(40, 88), layout="HW", coil_sensitivities=coils,
        backend="nufft", execution=execution,
    ), image


def _train(system, reference):
    with torch.no_grad():
        measurements = system(reference)
        backprojection = system.adjoint(measurements)
        features = backprojection / backprojection.abs().amax()
        target_energy = measurements.abs().square().mean()
    # The network sees the backprojection alone. Real and imaginary parts use
    # independent input/output channels, with a shared spatial convolution.
    complex_field = features.is_complex()
    channels = 2 if complex_field else 1
    inputs = torch.view_as_real(features).movedim(-1, 0) if complex_field else features[None]
    model = torch.nn.Conv2d(channels, channels, 3, padding=1, bias=False, device=reference.device)
    torch.nn.init.zeros_(model.weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.025)
    scale = reference.abs().amax()

    def loss():
        image = model(inputs[None])[0]
        prediction = torch.complex(image[0], image[1]) if complex_field else image[0]
        residual = system(scale * prediction) - measurements
        return residual.abs().square().mean() / target_energy

    initial = float(loss().detach())
    for _ in range(12):
        optimizer.zero_grad(set_to_none=True)
        loss().backward()
        if not torch.isfinite(model.weight.grad).all():
            raise ArithmeticError("Non-finite training gradient")
        optimizer.step()
    final = float(loss().detach())
    if not 0 <= final < initial:
        raise ArithmeticError(f"Data consistency loss failed to decrease: {initial} -> {final}")
    return {"initial_loss": initial, "final_loss": final}


def _solve(system, image, axis):
    # Retain half of one named sampling axis, with one repeated observation.
    spec = system.measurement_spec
    position = spec.sample_axes.index(axis)
    count = spec.shape[position]
    order = torch.randperm(count, generator=torch.Generator().manual_seed(73))[:count // 2]
    indices = torch.cat((order, order[:1])).to(image.device)
    partial = select_measurements(system, indices, axis=axis)
    gain = torch.linspace(0.8, 1.1, partial.measurement_shape[-1], device=image.device)
    model = weight_measurements(partial, gain)
    with torch.no_grad():
        measured = model.transform_measurements(system(image))
        torch.testing.assert_close(measured, model(image), atol=1e-5, rtol=1e-5)
    # Mark missing bins in the acquired layout. They must have zero gradient.
    valid = torch.arange(measured.size(-1), device=image.device) % 9 != 0
    masked = measured.masked_fill(~valid, torch.nan).requires_grad_()
    estimate, info = cgls(
        model, masked, weights=valid, regularization=0.01, max_iterations=5, checkpoint_interval=2,
        return_info=True,
    )

    def check(name, result, steps):
        gradient, = torch.autograd.grad(result.abs().square().mean(), masked)
        if not torch.isfinite(gradient).all() or gradient[..., ~valid].count_nonzero() or not gradient.abs().max() > 0:
            raise ArithmeticError(f"Invalid reconstruction gradient through {name}")
        with torch.no_grad():
            residual = (model(result) - measured)[..., valid]
            relative = float(residual.norm() / measured[..., valid].norm())
        if not 0 <= relative < 1:
            raise ArithmeticError(f"{name} residual failed to decrease: {relative}")
        return {
            "layout": model.measurement_layout, "shape": list(measured.shape),
            "relative_data_residual": relative, "max_updates": steps,
            "gradient_norm": float(gradient.norm()),
        }

    results = {"masked_cgls": check("CGLS", estimate, int(info.iterations.max()))}
    # Scale this synthetic smoke test to the units of each acquisition.
    # The reference image is known here. This is not a tuning rule for scans.
    weight = 1e-3 * float(measured[..., valid].abs().square().sum() / image.abs().sum())
    for name, algorithm, regularizer in (
        ("masked_tv_pdhg", PDHG(iterations=5), TV(weight)),
        ("masked_l1_fista", FISTA(iterations=5), L1(weight)),
    ):
        estimate = solve(
            model, masked, fidelity=WeightedLeastSquares(valid), algorithm=algorithm,
            regularizer=regularizer, checkpoint_interval=2,
        )
        results[name] = dict(check(name, estimate, algorithm.iterations), weight=weight)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    execution = ExecutionConfig(device=args.device, differentiable=True)
    systems = {"ct": _fan, "mri": _radial, "spect": _spect, "pet": _pet, "ultrasound": _ultrasound, "oct": _oct}
    axes = {"ct": "A", "mri": "N", "spect": "A", "pet": "L", "ultrasound": "T", "oct": "K"}
    results = {}
    for name, factory in systems.items():
        model, image = factory(execution)
        image = image.to(args.device)
        report = check_linear_system(model, batch_shape=model.image_spec.validate_shape(image), seed=73)
        report.assert_valid()
        results[name] = {
            "operator": asdict(report), **_solve(model, image, axes[name]), **_train(model, image),
        }
    print(json.dumps({"device": args.device, "results": results}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
