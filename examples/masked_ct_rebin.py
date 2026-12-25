"""Reconstruct an incomplete fan-to-parallel rebin using the coverage mask."""

import argparse
import json
import math

import torch

from tactomo import ExecutionConfig
from tactomo.ct import CGLSConfig, CTSimulator, FanBeamGeometry, ParallelBeamGeometry
from tactomo.ct.tools import PlanarRebinPlan


def phantom(size, device):
    axis = torch.arange(size, device=device) - (size - 1) / 2
    y, x = axis[:, None], axis[None, :]
    body = (x / 21).square() + (y / 24).square() <= 1
    dense = ((x + 7) / 5).square() + ((y - 4) / 9).square() <= 1
    soft = ((x - 8) / 6).square() + ((y + 6) / 4).square() <= 1
    return 0.018 * body + 0.011 * dense - 0.006 * soft


def relative_l2(actual, expected):
    return float(torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    fan = FanBeamGeometry(
        64, 150, 116, 120.0, 80.0, detector_spacing=1.0,
        angle_range=(0.12, 0.12 + 0.83 * math.pi), angle_endpoint=True,
    )
    parallel = ParallelBeamGeometry(64, 144, 94, detector_spacing=0.8)
    execution = ExecutionConfig(device=args.device)
    source = CTSimulator(fan, layout="HW", execution=execution)
    target = CTSimulator(
        parallel, layout="HW", execution=execution,
        reconstruction=CGLSConfig(max_iterations=36, regularization=0.01),
    )
    plan = PlanarRebinPlan(fan, parallel)
    reference = phantom(64, source.device)
    rebinned, coverage = plan(source.project(reference), fill_value=math.nan, return_mask=True)

    # Both reconstructions use the same algorithm and iterations. The control
    # treats gaps as measured zero integrals. The masked fit excludes them.
    zero_filled = target.reconstruct(rebinned.nan_to_num())
    masked = target.reconstruct(rebinned, weights=coverage)
    ideal = target.project(reference)
    initial = {
        "volume_relative_l2": relative_l2(zero_filled, reference),
        "gap_relative_l2": relative_l2(target.project(zero_filled)[~coverage], ideal[~coverage]),
    }
    corrected = {
        "volume_relative_l2": relative_l2(masked, reference),
        "gap_relative_l2": relative_l2(target.project(masked)[~coverage], ideal[~coverage]),
    }
    report = {
        "device": str(source.device),
        "target_sinogram_shape": list(coverage.shape),
        "target_ray_coverage_fraction": float(coverage.float().mean()),
        "zero_filled_as_measured": initial,
        "coverage_weighted": corrected,
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.verify and not (
        0 < report["target_ray_coverage_fraction"] < 1
        and all(corrected[key] < initial[key] for key in corrected)
    ):
        raise SystemExit("Coverage-weighted reconstruction did not improve the fixed example.")


if __name__ == "__main__":
    main()
