"""Measure exact extending-dead-time sampling on a small spectral CT scan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tactomo import ExecutionConfig
from tactomo.ct import ParallelBeamGeometry, PhotonCountingDetector, PulsePileup, SpectralCT, XRaySpectrum

if __package__:
    from .benchmark_spectral_ct import measure
else:
    from benchmark_spectral_ct import measure


def benchmark(device, views, detectors, repeats):
    energy = torch.tensor([30.0, 46.0, 63.0, 80.0])
    rate_hz = torch.tensor([1e6, 8e6, 24e6])
    exposure_s, dead_time_s, integration_s = 1e-3, 1e-7, 6e-8
    weight = torch.tensor([0.28, 0.32, 0.25, 0.15])
    photons = rate_hz[:, None] * exposure_s * weight
    thresholds = (20, 45, 66, 95)
    geometry = ParallelBeamGeometry((24, 24), views, detectors)
    config = PulsePileup(
        dead_time_s, exposure_s, thresholds, dead_time_model="paralyzable", integration_time_s=integration_s,
        pulse_height_kev=(12, 29, 45, 62, 79),
        pulse_height_response=torch.tensor([
            [0.20, 0.75, 0.05, 0.00, 0.00],
            [0.04, 0.14, 0.77, 0.05, 0.00],
            [0.02, 0.04, 0.17, 0.72, 0.05],
            [0.01, 0.03, 0.04, 0.12, 0.80],
        ]),
    )
    model = SpectralCT(
        geometry, spectrum=XRaySpectrum(energy, photons), attenuation_mm_inv=torch.zeros(1, len(energy)),
        detector=PhotonCountingDetector(pileup=config), execution=ExecutionConfig(device=str(device), output="torch"),
    )
    phantom = torch.zeros((1, 1, 24, 24), device=device)
    generator = torch.Generator(device=device).manual_seed(9428)

    def sample():
        return model.sample(phantom, generator=generator)

    draws = sample().flatten(-2)[0]
    expectation = model.air_scan().reshape_as(draws[..., :1]).squeeze(-1)
    observed = draws.mean(-1)
    relative_error = (observed - expectation).norm() / expectation.norm()
    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": torch.__version__,
        "views": views, "detectors_per_view": detectors, "repeats": repeats,
        "exposure_s": exposure_s, "dead_time_s": dead_time_s, "integration_time_s": integration_s,
        "incident_rate_hz_pixel": rate_hz.tolist(), "window_thresholds_kev": list(thresholds),
        "counts_expected_per_window": expectation.tolist(), "counts_observed_per_window": observed.tolist(),
        "relative_l2_mean_error": float(relative_error),
        "sample": measure(sample, repeats, device),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--views", type=int, default=40)
    parser.add_argument("--detectors", type=int, default=36)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.views, args.detectors, args.repeats) <= 0:
        parser.error("Use positive views, detectors, and repeats.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    report = benchmark(torch.device(args.device), args.views, args.detectors, args.repeats)
    result = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
