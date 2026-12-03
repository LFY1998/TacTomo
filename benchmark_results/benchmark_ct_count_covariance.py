"""Compare raw covariance-weighted spectral material fits on independent noisy rays.

    python benchmark_results/benchmark_ct_count_covariance.py --device cpu
    python benchmark_results/benchmark_ct_count_covariance.py --device cuda --output /tmp/count-covariance.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    FanBeamGeometry, FlatFieldCalibration, PhotonCountingDetector, SpectralCT, XRaySpectrum, fit_detector_noise,
)

if __package__:
    from .benchmark_spectral_ct import measure
else:
    from benchmark_spectral_ct import measure


ENERGY_KEV = np.array([28.0, 36.0, 45.0, 58.0, 73.0, 88.0])
INCIDENT = np.array([85.0, 185.0, 240.0, 170.0, 96.0, 65.0])
ATTENUATION = np.array([[0.038, 0.029, 0.025, 0.0215, 0.019, 0.0176], [0.125, 0.36, 0.19, 0.109, 0.062, 0.038]])
RESPONSE = np.array([
    [0.72, 0.38, 0.04, 0.00, 0.00, 0.00],
    [0.18, 0.50, 0.65, 0.13, 0.02, 0.00],
    [0.02, 0.07, 0.26, 0.67, 0.31, 0.11],
    [0.00, 0.00, 0.01, 0.12, 0.62, 0.78],
])
FLUX_LEVELS = np.array([0.20, 0.50, 1.0, 1.6, 2.4])
VARIANCE_FLOOR = 0.25


def _synthetic_paths(views, cells):
    theta = np.arange(views)[:, None] * 2 * np.pi / views
    u = np.linspace(-1, 1, cells)[None]
    first = 12 + 5 * (1 - u**2) + 2.5 * np.cos(theta) + 1.3 * u * np.sin(theta)
    second = 2.7 + 1.2 * (1 - u**2) + 1.1 * np.sin(theta - 0.7) + 0.6 * u * np.cos(2 * theta)
    return np.stack((first, second), axis=-1)


def _readout(detectors, electronics):
    u = np.linspace(-1, 1, detectors)[:, None]
    offset = np.array([6.0, 12.0, -4.0, 3.0]) + u * np.array([1.8, 3.2, -1.0, 2.0])
    gain = np.array([1.2, 2.5, 1.65, 3.1]) * (1 + u * np.array([0.10, -0.085, 0.065, 0.08]))
    if electronics == "threshold_differences":
        # Differencing independently noisy cumulative thresholds correlates adjacent exclusive bins.
        difference = np.eye(4) - np.eye(4, k=1)
        variances = np.square([4.5, 11.0, 13.0, 17.0])
        read_covariance = (difference * variances) @ difference.T
    else:
        shared = np.array([5.0, 13.0, 10.0, 18.0])
        read_covariance = np.outer(shared, shared) + np.diag(np.square([3.2, 4.3, 3.6, 4.0]))
    read_covariance = read_covariance[None] * np.square(1 + 0.08 * u[..., None])
    return offset, gain, np.linalg.cholesky(read_covariance), read_covariance


def _sample_readout(random, counts, offset, gain, read_factor, shape):
    shot = gain * random.poisson(counts, size=shape)
    electronics = np.einsum("...ui,uki->...uk", random.normal(size=shape), read_factor)
    return offset + shot + electronics


def _relative_l2(actual, expected):
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def _accuracy(measured, reference):
    errors = (measured - reference).movedim(1, -1).reshape(-1, 2).cpu().numpy()
    return {
        "rmse_mm": np.sqrt(np.mean(errors**2, axis=0)).tolist(),
        "bias_mm": errors.mean(axis=0).tolist(),
        "p95_absolute_error_mm": np.quantile(abs(errors), 0.95, axis=0).tolist(),
    }


def validate(*, device, dtype, views, cells, draws, calibration_frames, doses, iterations, repeats, chunk_size, seed,
             electronics):
    offset, gain, read_factor, true_covariance = _readout(cells, electronics)
    dark_random, flat_random, air_random, scan_random = (
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(4)
    )
    truth = _synthetic_paths(views, cells)
    air_counts = INCIDENT @ RESPONSE.T
    material_counts = (np.exp(-(truth @ ATTENUATION)) * INCIDENT) @ RESPONSE.T
    # A known additive scatter mean still contributes shot noise to the acquired counts.
    scatter = np.array([4.0, 7.0, 5.0, 3.0]) * (1 + 0.12 * np.sin(np.arange(views)[:, None, None]))
    scatter = np.broadcast_to(scatter, material_counts.shape)
    channels = len(air_counts)

    darks = _sample_readout(dark_random, 0, offset, gain, read_factor, (calibration_frames, cells, channels))
    flats = _sample_readout(
        flat_random, (FLUX_LEVELS[:, None] * air_counts)[:, None, None, :], offset, gain, read_factor,
        (len(FLUX_LEVELS), calibration_frames, cells, channels),
    )
    fit = fit_detector_noise(darks, torch.from_numpy(flats).to(device), pool_detector=False)
    calibration_report = {
        "dark_offset_rmse_by_channel": np.sqrt(np.mean((fit.dark_mean.cpu().numpy() - offset)**2, axis=0)).tolist(),
        "true_dark_offset_panel_mean": offset.mean(axis=0).tolist(),
        "fitted_dark_offset_panel_mean": fit.dark_mean.mean(dim=0).cpu().tolist(),
        "shot_gain_relative_l2": _relative_l2(fit.shot_gain.cpu().numpy(), gain),
        "true_shot_gain_panel_mean": gain.mean(axis=0).tolist(),
        "fitted_shot_gain_panel_mean": fit.shot_gain.mean(dim=0).cpu().tolist(),
        "read_covariance_relative_l2": _relative_l2(fit.read_covariance.cpu().numpy(), true_covariance),
        "true_read_covariance_mid_panel": true_covariance[cells // 2].tolist(),
        "fitted_read_covariance_mid_panel": fit.read_covariance[cells // 2].cpu().tolist(),
    }
    geometry = FanBeamGeometry(24, views, cells, source_distance=70, detector_distance=40, detector_spacing=1.4)
    execution = ExecutionConfig(device=device, differentiable=True)

    def tensor(values):
        return torch.as_tensor(values, dtype=dtype, device=device)

    def layout(values):
        return values.movedim(-1, 1).unsqueeze(1)

    true_paths = tensor(truth).movedim(-1, 0).unsqueeze(0)
    dark = fit.dark_mean.mT.reshape(1, 1, channels, 1, cells)
    results = []
    for dose in doses:
        model = SpectralCT(
            geometry, spectrum=XRaySpectrum(ENERGY_KEV, (dose * INCIDENT)[None]),
            attenuation_mm_inv=ATTENUATION, detector=PhotonCountingDetector(response=RESPONSE),
            execution=execution, ray_chunk_size=chunk_size,
        )
        air_samples = _sample_readout(
            air_random, dose * air_counts, offset, gain, read_factor, (calibration_frames, cells, channels),
        )
        flat = tensor(air_samples.mean(axis=0)).mT.reshape(1, 1, channels, 1, cells)
        calibration = FlatFieldCalibration(flat=flat, dark=dark)
        sampled = _sample_readout(
            scan_random, dose * (material_counts + scatter), offset, gain, read_factor, (draws, views, cells, channels),
        )
        acquired = tensor(sampled)
        raw = layout(acquired)
        scatter_raw = layout(tensor(dose * scatter * gain).unsqueeze(0))
        # Only the measured above-dark signal and independent calibration determine these fixed weights.
        full = fit.covariance(acquired.detach() - fit.dark_mean, variance_floor=VARIANCE_FLOOR).to(dtype=dtype)
        diagonal = torch.diag_embed(full.diagonal(dim1=-2, dim2=-1))
        comparisons = {}
        for name, weights in (("legacy_log", None), ("raw_diagonal", diagonal), ("raw_full", full)):
            options = dict(iterations=iterations, calibration=calibration, scatter=scatter_raw, count_covariance=weights)

            @torch.inference_mode()
            def infer():
                return model.decompose_material_paths(raw, **options)

            def differentiate():
                data = raw.detach().requires_grad_()
                estimate = model.decompose_material_paths(data, **options)
                return torch.autograd.grad(estimate.square().mean(), data)[0]

            paths = infer()
            gradient = differentiate()
            if not bool(torch.isfinite(paths).all() and torch.isfinite(gradient).all() and gradient.norm() > 0):
                raise RuntimeError(f"Expected finite paths and a finite nonzero raw gradient for {name}.")
            comparisons[name] = {
                **_accuracy(paths, true_paths),
                "raw_gradient_l2": float(gradient.norm()),
                "inference": measure(infer, repeats, device),
                "inference_and_raw_gradient": measure(differentiate, repeats, device),
            }
        results.append({
            "relative_dose": dose,
            "mean_native_primary_counts_by_channel": (dose * material_counts.mean(axis=(0, 1))).tolist(),
            "fraction_of_corrected_readouts_at_or_below_dark": float(
                np.mean(sampled - dose * scatter * gain - fit.dark_mean.cpu().numpy() <= 0)
            ),
            "covariance_input_mib": full.numel() * full.element_size() / 1024**2,
            "methods": comparisons,
        })
    return {
        "description": (
            "Independent NumPy Beer–Lambert rays, scaled Poisson counts and correlated Gaussian read noise. "
            "Material paths and electronics are synthetic. All fits receive identical external flat/dark references "
            "and the known scatter mean. Covariance is evaluated from observed counts before scatter subtraction. "
            "Timings begin with calibrated measurements and fixed covariance on the compute device."
        ),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": torch.__version__,
        "dtype": str(dtype),
        "torch_threads": torch.get_num_threads(),
        "seed": seed,
        "ray_shape": [draws, views, cells],
        "readout_channels": channels,
        "electronic_noise_structure": electronics,
        "additive_variance_floor_in_squared_readout_units": VARIANCE_FLOOR,
        "temporal_repetitions_per_calibration_level": calibration_frames,
        "calibration_relative_flux_levels": FLUX_LEVELS.tolist(),
        "iterations": iterations,
        "ray_chunk_size": chunk_size,
        "timing_repetitions": repeats,
        "noise_calibration": calibration_report,
        "dose_results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--electronics", choices=("threshold_differences", "common_mode"), default="threshold_differences")
    parser.add_argument("--views", type=int, default=16)
    parser.add_argument("--cells", type=int, default=24)
    parser.add_argument("--draws", type=int, default=48)
    parser.add_argument("--calibration-frames", type=int, default=384)
    parser.add_argument("--doses", type=float, nargs="+", default=(0.45, 1.3))
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=92621)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    numeric = (args.views, args.cells, args.draws, args.iterations, args.repeats, args.chunk_size)
    if min(numeric) < 1 or args.calibration_frames < 2 or any(not 0 < dose < np.inf for dose in args.doses):
        parser.error("Use positive dimensions, iterations, repeats, chunk size and finite doses, with at least two calibration frames.")
    report = validate(
        device=torch.device(args.device), dtype=getattr(torch, args.dtype), views=args.views, cells=args.cells, draws=args.draws,
        calibration_frames=args.calibration_frames, doses=args.doses, iterations=args.iterations, repeats=args.repeats,
        chunk_size=args.chunk_size, seed=args.seed, electronics=args.electronics,
    )
    encoded = json.dumps(report, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
