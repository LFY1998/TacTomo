"""Replay published wedge calibrations against independent measured PTFE transmissions.

Figure 5 supplies effective spectra and a cubic readout for each energy
window at each of five source settings. Figures 6–9 supply only held-out
PTFE observations. The cubic acts on one window's normalized fluence,
whereas TacTomo's RateDependentResponse uses a shared absorbed trigger rate.
The benchmark evaluates the cubics around the SpectralCT forward and
material-equivalent-path operators in normalized transmission space.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from validate_measured_spectral import attenuation_table, predict_and_invert


FIXTURE = Path(__file__).with_name("data") / "sidky_pcct_rate_transfer.json"


def invert_on_low_fluence_branch(curve, measured):
    derivative = curve.deriv()
    if derivative(0) <= 0:
        raise ValueError("The published curve does not increase near zero fluence")
    turning_points = [point.real for point in derivative.roots() if abs(point.imag) < 1e-10 and 0 < point.real < 1]
    increasing_limit = min(turning_points, default=1.0)
    if np.any((measured < curve(0)) | (measured > curve(increasing_limit))):
        raise ValueError("A PTFE measurement is outside the increasing branch of the published curve")
    lower = np.zeros_like(measured)
    upper = np.full_like(measured, increasing_limit)
    for _ in range(48):
        midpoint = (lower + upper) / 2
        above = curve(midpoint) >= measured
        lower = np.where(above, lower, midpoint)
        upper = np.where(above, midpoint, upper)
    return (lower + upper) / 2, increasing_limit


def run_prediction(energies, attenuation, weights, width, observed, device, cubics=None):
    windows, pixels = observed.shape
    if cubics is None:
        curves = None
        corrected = observed
        upper = np.ones(windows)
    else:
        curves = [np.polynomial.Polynomial(coefficient) for coefficient in cubics]
        inversions = [invert_on_low_fluence_branch(curve, signal) for curve, signal in zip(curves, observed)]
        corrected, upper = (np.stack(values) for values in zip(*inversions))

    predicted, recovered = predict_and_invert(
        energies, attenuation, weights, torch.ones(windows, dtype=torch.float64), width,
        torch.full((pixels,), width, dtype=torch.float64), torch.from_numpy(corrected.T), device,
    )
    transmission = predicted[0].to(torch.float64).numpy()
    if curves is not None:
        transmission = np.array([curve(value) for curve, value in zip(curves, transmission)])
    return transmission, recovered.numpy().T, upper


def summarize(transmission, recovered, branch_limits, measured, width, setting_labels):
    transmission_error = 100 * (transmission[..., None] - measured)
    thickness_error = recovered - width
    return {
        "transmission_rmse_percentage_points": float(np.sqrt(np.mean(transmission_error**2))),
        "thickness_mae_mm": float(np.mean(np.abs(thickness_error))),
        "by_figure_flux_percent": {
            label: {
                "measured_transmission_median_by_window": np.median(actual, axis=-1).tolist(),
                "predicted_transmission_by_window": predicted.tolist(),
                "transmission_rmse_percentage_points": float(np.sqrt(np.mean(residual**2))),
                "thickness_mae_mm": float(np.mean(np.abs(path_error))),
                "recovered_thickness_median_mm_by_window": np.median(paths, axis=-1).tolist(),
                "max_increasing_fluence_fraction_by_window": limit.tolist(),
            }
            for label, predicted, paths, limit, actual, residual, path_error in zip(
                setting_labels, transmission, recovered, branch_limits, measured, transmission_error, thickness_error
            )
        },
    }


@torch.inference_mode()
def validate(fixture, device):
    calibration = fixture["calibration_figure_5_pmma_aluminum_wedges"]
    test = fixture["holdout_figures_6_to_9_ptfe"]
    energies = np.array(calibration["energy_kev"], dtype=np.float64)
    weights = torch.tensor(calibration["normalized_spectral_weights"], dtype=torch.float64)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    measured = np.asarray(test["observed_normalized_transmission_by_setting_window_and_pixel"])
    width = test["nominal_thickness_mm"]
    density = test["assumed_nist_density_g_cm3"]
    attenuation = attenuation_table("PTFE", energies, density)
    cubics = np.array(calibration["measured_fluence_cubic_coefficients_ascending"])
    setting_labels = fixture["source_flux_percent_as_labeled_in_figures"]
    models = {
        "fixed_lowest_setting_spectrum_linear_readout": (weights[0].expand_as(weights), [None] * len(setting_labels)),
        "per_setting_spectrum_linear_readout": (weights, [None] * len(setting_labels)),
        "per_setting_spectrum_cubic_readout": (weights, cubics),
    }
    reports = {}
    for name, (spectra, readouts) in models.items():
        results = [
            run_prediction(energies, attenuation, spectrum, width, observed, device, readout)
            for spectrum, readout, observed in zip(spectra, readouts, measured)
        ]
        transmission, recovered, limits = (np.stack(values) for values in zip(*results))
        reports[name] = summarize(transmission, recovered, limits, measured, width, setting_labels)
    return {
        "source": fixture["source"],
        "device": device,
        "calibration_summary_source": "Figure 5, PMMA/aluminum calibration averaged across detector pixels",
        "independent_observation_source": "Figures 6–9, PTFE detector pixels 1–64 at each source setting",
        "figure_label_note": "The third source setting is 21% in Figures 5–9 and 27% in Methods section 2.5.",
        "nominal_thickness_mm": width,
        "assumed_nist_density_g_cm3": density,
        "holdout_observation_count": measured.size,
        "calibration_max_cubic_trace_fit_rmse_percentage_points": (
            100 * np.max(calibration["cubic_trace_fit_rmse_in_transmission_fraction"])
        ),
        "by_model": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    options = parser.parse_args()
    if options.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    report = validate(json.loads(FIXTURE.read_text()), options.device)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
