"""Recover a detector shift and periodic drift from projections of a known calibration phantom."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from tactomo.ct import ContinuousCTProjector, FanBeamGeometry, ParallelBeamGeometry


def phantom(points):
    """Known asymmetric phantom in normalized coordinates."""
    x, y = points.unbind(dim=-1)
    first = ((x - 0.27) / 0.21).square() + ((y + 0.19) / 0.16).square()
    second = ((x + 0.38) / 0.16).square() + ((y - 0.31) / 0.22).square()
    return 0.019 * (-first).exp() + 0.012 * (-second).exp()


def refine(beam, device, *, checkpoint=False, steps=15):
    options = dict(
        image_size=(24, 28), n_angles=20, n_detectors=49, detector_spacing=1.2,
        image_center=(2.7, -4.1), pixel_size=0.9,
    )
    if beam == "parallel":
        geometry = ParallelBeamGeometry(**options)
    else:
        geometry = FanBeamGeometry(**options, source_distance=50.0, detector_distance=35.0)
    settings = dict(device=device, coordinates="normalized", dtype=torch.float64)
    projector = ContinuousCTProjector(geometry, **settings)

    # Simulate independent fixed calibration data at a finer sampling density.
    truth = np.array([0.54, -0.23])
    phase = np.sin(2.0 * geometry.angles.astype(np.float64))
    vectors = geometry.view_vectors
    vectors[:, 2:4] += (truth[0] + truth[1] * phase[:, None]) * vectors[:, 4:] / geometry.detector_spacing
    calibrated = type(geometry).from_vectors(
        geometry.image_size, geometry.n_detectors, vectors, pixel_size=geometry.pixel_size,
        image_center=geometry.image_center,
    )
    measured = ContinuousCTProjector(calibrated, **settings).project(phantom, samples_per_ray=192)
    # Hold out every fourth view from both the loss and its gradients.
    mask = torch.arange(geometry.n_views, device=device) % 4 != 3
    indices = mask[:, None].expand_as(measured).flatten().nonzero().flatten()
    target = measured.flatten().index_select(0, indices)
    baseline = torch.tensor(geometry.view_vectors, device=device)
    primary, center, step = baseline.split(2, dim=1)
    phase = torch.tensor(phase, device=device)
    coefficients = torch.nn.Parameter(baseline.new_zeros(2))
    optimizer = torch.optim.LBFGS(
        [coefficients], max_iter=steps, tolerance_grad=1e-10, tolerance_change=1e-13,
        line_search_fn="strong_wolfe",
    )

    def poses():
        offset_mm = coefficients[0] + coefficients[1] * phase
        corrected = center + offset_mm[:, None] * step / geometry.detector_spacing
        return torch.cat((primary, corrected, step), dim=1)

    def closure():
        optimizer.zero_grad(set_to_none=True)
        simulated = projector.project(
            phantom, indices, view_vectors=poses(), samples_per_ray=48, ray_chunk_size=256,
            checkpoint=checkpoint,
        )
        loss = (simulated - target).square().sum() / target.square().sum()
        loss.backward()
        return loss

    @torch.no_grad()
    def held_out_error():
        simulated = projector.project(phantom, view_vectors=poses(), samples_per_ray=96)
        return ((simulated[~mask] - measured[~mask]).norm() / measured[~mask].norm()).item()

    initial = held_out_error()
    optimizer.step(closure)
    return {
        "beam": beam,
        "device": str(projector.device),
        "truth_mm": truth.tolist(),
        "fit_mm": coefficients.detach().cpu().tolist(),
        "held_out_views": int((~mask).sum()),
        "initial_relative_l2": initial,
        "final_relative_l2": held_out_error(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beam", choices=("fan", "parallel"), default="fan")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive.")
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    result = refine(args.beam, args.device, checkpoint=args.checkpoint, steps=args.steps)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.verify:
        coefficient_error = np.max(np.abs(np.subtract(result["truth_mm"], result["fit_mm"])))
        if coefficient_error > 1e-3 or result["final_relative_l2"] >= 0.01 * result["initial_relative_l2"]:
            raise SystemExit("The recovered offsets or held-out predictions exceed the expected error.")


if __name__ == "__main__":
    main()
