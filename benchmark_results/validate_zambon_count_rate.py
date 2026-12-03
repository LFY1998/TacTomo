"""Hold out CdTe/IBEX and Ge count rates with independent incident references."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
import torch

from tactomo import ExecutionConfig
from tactomo.ct import ParallelBeamGeometry, PhotonCountingDetector, PulsePileup, SpectralCT, XRaySpectrum


DATA_FILE = Path(__file__).with_name("data") / "zambon_ct_count_rate.json"
GE_DATA_FILE = Path(__file__).with_name("data") / "graafsma_ge_count_rate.json"
TRAINING_LIMIT_MCPS = 8.0
GE_TRAINING_LIMIT_CPS = 100_000
EXPOSURE_S = 1e-3
MODELS = ("nonparalyzable", "paralyzable")


def _rate(incident, efficiency, dead_time_us, model):
    absorbed = incident * efficiency
    occupancy = absorbed * dead_time_us
    return absorbed * np.exp(-occupancy) if model == "paralyzable" else absorbed / (1 + occupancy)


def _runtime(incident, efficiency, dead_time_us, energy, threshold, device, model):
    scanner = SpectralCT(
        ParallelBeamGeometry(1, 2, 1),
        spectrum=XRaySpectrum(torch.tensor([energy]), torch.from_numpy((incident * 1e6 * EXPOSURE_S)[:, None])),
        attenuation_mm_inv=torch.zeros((1, 1)),
        detector=PhotonCountingDetector(pileup=PulsePileup(
            dead_time_s=dead_time_us * 1e-6,
            exposure_time_s=EXPOSURE_S,
            integration_time_s=0.0,
            energy_thresholds_kev=(threshold,),
            efficiency=torch.tensor([efficiency]),
            dead_time_model=model,
        )),
        execution=ExecutionConfig(device=device, output="torch"),
    )
    counts = scanner.air_scan().flatten().cpu().numpy().astype(np.float64)
    return counts / (EXPOSURE_S * 1e6)


def _calibrated_rates(incident, observed, calibration, energy, threshold, device, initial_dead_time_us):
    """Fit rates in millions per unit time and replay each model through TacTomo."""
    fit_incident = incident[calibration]
    fit_observed = observed[calibration]
    # Put both acquisitions on a similar optimizer scale without changing weights.
    scale = fit_observed.max()
    for model in MODELS:
        fit = least_squares(
            lambda params: (_rate(fit_incident, *params, model) - fit_observed) / scale,
            (0.95, initial_dead_time_us), bounds=((0, 0), (1, np.inf)),
            gtol=1e-12, ftol=1e-12, xtol=1e-12,
        )
        if not fit.success:
            raise RuntimeError(f"{model} fit at {energy} keV failed: {fit.message}")
        efficiency, dead_time_us = fit.x
        analytic = _rate(incident, efficiency, dead_time_us, model)
        predicted = _runtime(incident, efficiency, dead_time_us, energy, threshold, device, model)
        np.testing.assert_allclose(predicted, analytic, rtol=4e-7, atol=1e-8)
        yield model, efficiency, dead_time_us, predicted, float(np.abs(predicted - analytic).max())


def _ge_validation(data_path, device):
    data = json.loads(Path(data_path).read_text(encoding="utf-8"))
    incident = np.array([obs["incident_photons_s"] for obs in data["measurements"]], dtype=np.float64)
    observed = np.array([obs["recorded_counts_s"] for obs in data["measurements"]], dtype=np.float64)
    calibration = incident <= GE_TRAINING_LIMIT_CPS
    predictions = {}
    for model, efficiency, dead_time_us, predicted_mcps, analytic_error_mcps in _calibrated_rates(
        incident / 1e6, observed / 1e6, calibration, data["incident_energy_kev"], 0.0, device, 2.0,
    ):
        predicted = predicted_mcps * 1e6
        predictions[f"tactomo_{model}"] = {
            "effective_count_efficiency": float(efficiency),
            "effective_dead_time_us": float(dead_time_us),
            "heldout_rmse_counts_s": float(np.sqrt(np.mean((predicted[~calibration] - observed[~calibration]) ** 2))),
            "max_analytic_replay_error_counts_s": analytic_error_mcps * 1e6,
            "recorded_counts_s": predicted.tolist(),
        }
    return {
        "source": data["doi"], "figure": data["figure"],
        "image_source": data["image_source_url"],
        "reported_dead_time_us_full_data": data["reported_dead_time_s"] * 1e6,
        "training_max_incident_photons_s": GE_TRAINING_LIMIT_CPS,
        "n_calibration": int(calibration.sum()),
        "n_heldout": int((~calibration).sum()),
        "incident_photons_s": incident.tolist(),
        "recorded_counts_s": observed.tolist(),
        "predictions": predictions,
        "scope": "One Ge counting channel. Effective efficiency includes detector and discriminator losses.",
    }


def validate(data_path=DATA_FILE, *, device="cpu", ge_data_path=GE_DATA_FILE):
    data = json.loads(Path(data_path).read_text(encoding="utf-8"))
    series = []
    for row in data["series"]:
        measurements = row["measurements"]
        incident = np.array([obs["incident_photons_s_pixel"] for obs in measurements], dtype=np.float64) / 1e6
        observed = np.array([obs["recorded_counts_s_pixel"] for obs in measurements], dtype=np.float64) / 1e6
        first = incident <= TRAINING_LIMIT_MCPS
        reported_peak = row["reported_incident_photons_s_pixel_at_maximum"] / 1e6
        predictions = {}
        for model, efficiency, dead_time_us, predicted, analytic_error in _calibrated_rates(
            incident, observed, first, data["incident_energy_kev"], data["threshold_kev"], device, 0.08,
        ):
            peak = 1 / (efficiency * dead_time_us) if model == "paralyzable" and efficiency * dead_time_us > 0 else None
            predictions[f"tactomo_{model}"] = {
                "effective_count_efficiency": float(efficiency),
                "effective_dead_time_ns": float(dead_time_us * 1000),
                "predicted_incident_mcps_pixel_at_maximum": peak,
                "heldout_rmse_mcps_pixel": float(np.sqrt(np.mean((predicted[~first] - observed[~first]) ** 2))),
                "highest_flux_recorded_mcps_pixel": float(predicted[-1]),
                "max_analytic_replay_error_mcps_pixel": analytic_error,
                "recorded_mcps_pixel": predicted.tolist(),
            }
        series.append({
            "pixel_pitch_um": row["pixel_pitch_um"],
            "reported_incident_mcps_pixel_at_maximum": reported_peak,
            "n_calibration": int(first.sum()),
            "n_heldout": int((~first).sum()),
            "incident_mcps_pixel": incident.tolist(),
            "recorded_mcps_pixel": observed.tolist(),
            "recorded_intervals_mcps_pixel": [
                None if bounds is None else [bound / 1e6 for bound in bounds]
                for bounds in (obs["plotted_recorded_interval_counts_s_pixel"] for obs in measurements)
            ],
            "predictions": predictions,
        })
    return {
        "source": data["doi"], "figure": data["figure"], "device": str(device),
        "training_max_incident_mcps_pixel": TRAINING_LIMIT_MCPS, "series": series,
        "graafsma_ge": _ge_validation(ge_data_path, device),
    }


def plot(report, target):
    import matplotlib.pyplot as plt

    figure, panels = plt.subplots(1, len(report["series"]), figsize=(9.6, 4.0), sharey=True, layout="constrained")
    panels = np.atleast_1d(panels)
    split = report["training_max_incident_mcps_pixel"]
    for axis, row in zip(panels, report["series"]):
        incident = np.array(row["incident_mcps_pixel"])
        observed = np.array(row["recorded_mcps_pixel"])
        bounds = np.array([(np.nan, np.nan) if point is None else point for point in row["recorded_intervals_mcps_pixel"]])
        axis.axvspan(split, incident.max(), color="#eef2f7", linewidth=0, label="Held-out range")
        axis.errorbar(incident, observed, yerr=(observed - bounds[:, 0], bounds[:, 1] - observed),
                      fmt="o", color="#252b34", ecolor="#a2a9b3", markersize=3, label="Measured")
        for model, color, label in (
            ("tactomo_nonparalyzable", "#b05028", "Nonparalyzable"),
            ("tactomo_paralyzable", "#1b6b85", "Paralyzable"),
        ):
            axis.plot(incident, row["predictions"][model]["recorded_mcps_pixel"], color=color, linewidth=1.6, label=label)
        axis.set(xlim=(0, 25), ylim=(0, 8), title=f"{row['pixel_pitch_um']} µm pixels", xlabel="Incident photons/s/pixel (millions)")
        axis.spines[["right", "top"]].set_visible(False)
    panels[0].set_ylabel("Recorded counts/s/pixel (millions)")
    panels[0].legend(loc="upper left", frameon=False, fontsize=8)
    figure.suptitle("CdTe/IBEX throughput at 60 keV and a 30 keV threshold")
    figure.savefig(target, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_FILE, help="CdTe/IBEX measurement fixture.")
    parser.add_argument("--ge-data", type=Path, default=GE_DATA_FILE, help="Single-channel Ge measurement fixture.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--figure", type=Path, help="Save the CdTe/IBEX comparison plot.")
    args = parser.parse_args()
    report = validate(args.data, device=args.device, ge_data_path=args.ge_data)
    result = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.write_text(result, encoding="utf-8")
    if args.figure is not None:
        plot(report, args.figure)
    print(result, end="")


if __name__ == "__main__":
    main()
