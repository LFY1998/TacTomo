"""Compare depth-dependent SPECT blur to measured Tc-99m line responses.

    python benchmark_results/validate_spect_collimator_cecchin.py --device cpu

Use --source-archive to verify the count profiles against the authors' archive.
The default run uses only the versioned fixture and TacTomo's dependencies.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.spect import ParallelHoleCollimator, ParallelHoleGeometry, ParallelHoleSPECT


DATA = Path(__file__).with_name("data") / "cecchin_spect_line_response.json"


def extract_profiles(archive, data):
    from scipy.io import loadmat

    archive_bytes = archive.read_bytes()
    if hashlib.sha256(archive_bytes).hexdigest() != data["source_archive_sha256"]:
        raise ValueError("Source archive SHA-256 differs from the version used for the fixture.")
    first, last = data["summed_rows_matlab_inclusive"]
    half_width = data["profile_half_width_bins"]
    names = [f"r{radius}" for radius in data["source_to_collimator_mm"]]
    profiles = {}
    with ZipFile(io.BytesIO(archive_bytes)) as source:
        for condition, record in data["measurements"].items():
            source_path = f"Resolution Calculator 0.1/{record['source_mat']}"
            images = loadmat(io.BytesIO(source.read(source_path)), variable_names=names)
            rows = []
            for name in names:
                profile = images[name][first - 1:last].sum(axis=0)
                peak = int(profile.argmax())
                rows.append(profile[peak - half_width:peak + half_width + 1].tolist())
            profiles[condition] = rows
    return profiles


def predict(geometry, collimator, device):
    scanner = ParallelHoleSPECT(
        geometry, layout="HW", collimator=collimator, execution=ExecutionConfig(device=device),
    )
    impulse = torch.ones(geometry.image_shape, dtype=torch.float32, device=device)
    counts = scanner.simulate(impulse).detach().cpu().numpy().astype(np.float64)
    if not np.all(np.isfinite(counts) & (counts >= 0)):
        raise RuntimeError("A positive line source must produce finite, nonnegative counts.")
    return counts


def sample_fwhm(profile, spacing):
    peak = int(profile.argmax())
    half_maximum = 0.5 * profile[peak]
    left = int(np.flatnonzero(profile[:peak] < half_maximum)[-1])
    right = peak + int(np.flatnonzero(profile[peak:] < half_maximum)[0])
    lower = np.interp(half_maximum, profile[left:left + 2], [left, left + 1])
    upper = np.interp(half_maximum, profile[right - 1:right + 1][::-1], [right, right - 1])
    return float(spacing * (upper - lower))


def aligned_profiles(measured, distance, spacing, collimator, device):
    bins = np.arange(len(measured)) - len(measured) // 2
    center_bins = np.abs(bins) <= 4
    center_offset = float(spacing * np.average(bins[center_bins], weights=measured[center_bins]))
    rays = 64
    geometry = ParallelHoleGeometry(
        (1, 1), len(bins), spacing, (0.0,), pixel_spacing=(spacing / rays, 0.25),
        detector_offset=-center_offset, rays_per_bin=rays, orbit_radius_mm=distance,
    )
    prediction = predict(geometry, collimator, device)[0]
    prediction /= prediction.sum()
    return bins * spacing - center_offset, measured / measured.sum(), prediction, center_offset


def profile_metrics(measured, distance, spacing, collimator, device):
    position, observation, prediction, center_offset = aligned_profiles(measured, distance, spacing, collimator, device)
    wings = np.abs(position) >= 10
    return {
        "window_counts": int(measured.sum()),
        "centroid_offset_mm": center_offset,
        "profile_total_variation_pct": float(50 * np.abs(observation - prediction).sum()),
        "measured_wings_pct": float(100 * observation[wings].sum()),
        "predicted_wings_pct": float(100 * prediction[wings].sum()),
    }


def validate(data, device):
    collimator = ParallelHoleCollimator(**data["manufacturer_collimator"])
    distances = data["source_to_collimator_mm"]
    # A fine synthetic detector grid measures the continuous-model width with
    # negligible binning error. Profile comparisons below use measured pixels.
    fine_spacing = 0.25
    geometry = ParallelHoleGeometry(
        (1, 1), 241, fine_spacing, (0.0,) * len(distances),
        pixel_spacing=(fine_spacing, fine_spacing), rays_per_bin=1, orbit_radius_mm=distances,
    )
    widths = np.array([sample_fwhm(row, fine_spacing) for row in predict(geometry, collimator, device)])
    analytical = np.array([collimator.fwhm_mm(distance) for distance in distances])
    spacing = data["detector_spacing_mm"]
    conditions = {}
    for condition, measured in data["measurements"].items():
        reference = np.asarray(measured["fwhm_mm"])
        error = widths - reference
        comparison = []
        for index, distance in enumerate(distances):
            profile = np.asarray(measured["counts"][index])
            comparison.append({
                "distance_mm": distance,
                "measured_fwhm_mm": float(reference[index]),
                "measured_fwhm_row_std_mm": measured["fwhm_row_std_mm"][index],
                "predicted_fwhm_mm": float(widths[index]),
                **profile_metrics(profile, distance, spacing, collimator, device),
            })
        conditions[condition] = {
            "fwhm_rmse_mm": float(np.sqrt(np.mean(error**2))),
            "fwhm_max_abs_error_mm": float(np.max(np.abs(error))),
            "fwhm_mean_relative_bias_pct": float(100 * np.mean(error / reference)),
            "mean_profile_total_variation_pct": float(np.mean([r["profile_total_variation_pct"] for r in comparison])),
            "distances": comparison,
        }
    return {
        "device": str(device),
        "source": data["source"],
        "source_archive": data["source_archive"],
        "subject": data["subject"],
        "configuration": data["manufacturer_collimator"],
        "configuration_source": data["manufacturer_parameter_mapping"],
        "measured_detector_spacing_mm": spacing,
        "summed_rows_matlab_inclusive": data["summed_rows_matlab_inclusive"],
        "profile_extraction": data["profile_extraction"],
        "predicted_fwhm_detector_spacing_mm": fine_spacing,
        "fine_grid_max_fwhm_difference_from_formula_mm": float(np.max(np.abs(widths - analytical))),
        "comparison": (
            "All six distances use manufacturer dimensions and intrinsic FWHM without fitting a width. "
            "Only lateral centering uses each measured profile. It is estimated from the central nine bins. "
            "The 31-bin measurement and prediction windows each normalize to unit sum without background subtraction. "
            "Wings include bins whose centers lie at least 10 mm from the measured centroid. "
            "Measured FWHM standard deviations describe variation across rows."
        ),
        "scope": (
            "Air evaluates primary collimator resolution and profile shape. Water and water with activity "
            "show the discrepancy when scattering and activity background are present. Absolute detection "
            "efficiency and photon transport are outside this comparison."
        ),
        "conditions": conditions,
    }


def plot(data, result, target, device):
    import matplotlib.pyplot as plt

    air = result["conditions"]["air"]["distances"]
    figure, (widths, profiles) = plt.subplots(1, 2, figsize=(9.4, 3.8), layout="constrained")
    distance = [row["distance_mm"] for row in air]
    widths.errorbar(distance, [row["measured_fwhm_mm"] for row in air],
                    yerr=[row["measured_fwhm_row_std_mm"] for row in air],
                    fmt="o", color="#343c46", capsize=3, label="Measured")
    widths.plot(distance, [row["predicted_fwhm_mm"] for row in air], color="#126b81", label="TacTomo")
    widths.set(xlabel="Source to collimator (mm)", ylabel="FWHM (mm)", title="Line width across six distances")
    position, observed, predicted, _ = aligned_profiles(
        np.asarray(data["measurements"]["air"]["counts"][0]), distance[0], data["detector_spacing_mm"],
        ParallelHoleCollimator(**data["manufacturer_collimator"]), device,
    )
    profiles.semilogy(position, np.where(observed > 0, 100 * observed, np.nan), "o", markersize=4, color="#343c46")
    profiles.semilogy(position, np.where(predicted > 0, 100 * predicted, np.nan), color="#126b81")
    profiles.axvline(-10, color="#a1a9b2", linestyle="--", linewidth=1)
    profiles.axvline(10, color="#a1a9b2", linestyle="--", linewidth=1)
    profiles.set(
        xlabel="Offset from line centroid (mm)", ylabel="Counts per bin (%)", title=f"Air line profile at {distance[0]} mm",
        xlim=(-30, 30), ylim=(1e-3, 100),
    )
    widths.legend(frameon=False)
    for axis in (widths, profiles):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.18)
    figure.suptitle("Tc-99m line-source measurements from Cecchin et al.")
    figure.savefig(target, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--source-archive", type=Path, help="Verify fixture counts using the authors' zip (requires SciPy).")
    parser.add_argument("--figure", type=Path, help="Save a measured width and profile comparison plot.")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    data = json.loads(DATA.read_text(encoding="utf-8"))
    if args.source_archive is not None:
        reproduced = extract_profiles(args.source_archive, data)
        if reproduced != {name: entry["counts"] for name, entry in data["measurements"].items()}:
            raise ValueError("Summed counts differ from the versioned fixture.")
    with torch.inference_mode():
        device = torch.device(args.device)
        result = validate(data, device)
        if args.figure is not None:
            plot(data, result, args.figure, device)
    result["source_archive_verified"] = args.source_archive is not None
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
