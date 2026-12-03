"""Fit a tungsten heel model on inner angles and validate at two unseen angles."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import AnodeHeelEffect, FanBeamGeometry, PhotonCountingDetector, SpectralCT, XRaySpectrum


DATA = Path(__file__).with_name("data")
MEASUREMENTS = DATA / "sievers_ct_heel_spectra.json"
COEFFICIENTS = DATA / "nist_tungsten_air_heel_coefficients.json"
CALIBRATION_ANGLES = (-1.16, 1.16)
HOLDOUT_ANGLES = (-3.49, 3.49)


def log_interp(energies, table, column):
    knots = table["energy_kev"]
    if energies.min() < knots[0] or energies.max() > knots[-1]:
        raise ValueError("The NIST table must cover the spectral energies.")
    return np.exp(np.interp(np.log(energies), np.log(knots), np.log(table[column])))


def fit_depth(observed, calibration_indices, center_index, log_slope):
    # The harmonic fluence weight approximates inverse variance for a log ratio.
    # Normalize its sum independently for each beam quality.
    numerator = denominator = 0.0
    for fluence in observed.values():
        inner = fluence[calibration_indices]
        center = np.broadcast_to(fluence[center_index], inner.shape)
        valid = (inner > 0) & (center > 0)
        inner, center = inner[valid], center[valid]
        weight = inner * center / (inner + center)
        weight /= weight.sum()
        slope = log_slope[calibration_indices][valid]
        numerator += np.sum(weight * slope * np.log(inner / center))
        denominator += np.sum(weight * slope**2)
    return float(max(0.0, numerator / denominator))


def predict_spectrum(energies, center, angle, distance, field, device):
    # One shifted detector pixel matches the measured off-axis angle exactly.
    geometry = FanBeamGeometry(
        image_size=1, n_angles=2, n_detectors=1,
        source_distance=distance / 2, detector_distance=distance / 2,
        detector_offset=distance * math.tan(math.radians(angle)),
    )
    energies = torch.from_numpy(energies)
    scanner = SpectralCT(
        geometry,
        spectrum=XRaySpectrum(energies, torch.from_numpy(center)[None, :], field=field),
        detector=PhotonCountingDetector(response=torch.eye(energies.numel())),
        attenuation_mm_inv=torch.zeros((1, energies.numel())),
        execution=ExecutionConfig(device=device),
    )
    return scanner.air_scan().reshape(-1).to(torch.float64).cpu().numpy()


def metrics(prediction, measured, energies, kerma_weight, central_kerma):
    total = prediction.sum()
    return {
        "fluence_photons_cm2": float(total),
        "air_kerma_ratio": float(prediction @ kerma_weight / central_kerma),
        "mean_energy_kev": float(prediction @ energies / total),
        "absolute_spectrum_relative_l2_pct": float(
            100 * np.linalg.norm(prediction - measured) / np.linalg.norm(measured)
        ),
        "spectral_shape_total_variation_pct": float(
            50 * np.abs(prediction / total - measured / measured.sum()).sum()
        ),
    }


def validate(data, coefficients, device):
    source_spectra = data["absolute_spectra"]
    energies = np.asarray(source_spectra["energy_kev"])
    observed = {
        name: np.asarray(condition["fluence_photons_cm2_kev"]) * source_spectra["bin_width_kev"]
        for name, condition in source_spectra["conditions"].items()
    }
    angles = data["angles_deg"]
    center_index = angles.index(0.0)
    calibration_indices = [angles.index(angle) for angle in CALIBRATION_ANGLES]
    holdout_indices = [angles.index(angle) for angle in HOLDOUT_ANGLES]

    tungsten = coefficients["tungsten"]
    attenuation_mm_inv = log_interp(energies, tungsten, "mass_attenuation_cm2_g") * tungsten["density_g_cm3"] / 10
    kerma_weight = energies * log_interp(energies, coefficients["dry_air"], "mass_energy_absorption_cm2_g")
    takeoff = np.deg2rad(data["anode_angle_deg"])
    off_axis_takeoff = takeoff + np.deg2rad(angles)
    extra_path_per_depth = 1 / np.sin(off_axis_takeoff) - 1 / np.sin(takeoff)
    log_slope = -extra_path_per_depth[:, None] * attenuation_mm_inv
    emission_depth = fit_depth(observed, calibration_indices, center_index, log_slope)
    heel = AnodeHeelEffect(data["anode_angle_deg"], emission_depth, attenuation_mm_inv)

    reports = {}
    for name, spectra in observed.items():
        center = spectra[center_index]
        central_kerma = center @ kerma_weight
        table = data["measurements"][name]
        held_out = []
        for angle, index in zip(HOLDOUT_ANGLES, holdout_indices, strict=True):
            measured = spectra[index]
            observed_ratio = table["air_kerma_rate_mgy_h"][index] / table["air_kerma_rate_mgy_h"][center_index]
            observed_mean = table["mean_energy_kev"][index]
            result = {
                "angle_deg": angle,
                "measured": {
                    "fluence_photons_cm2": float(measured.sum()),
                    "digitized_air_kerma_ratio": float(measured @ kerma_weight / central_kerma),
                    "air_kerma_ratio": observed_ratio,
                    "air_kerma_ratio_reported_uncertainty_pp": table["relative_air_kerma_rate_change_uncertainty_pct"][index],
                    "mean_energy_kev": observed_mean,
                    "mean_energy_reported_uncertainty_kev": table["mean_energy_uncertainty_kev"][index],
                },
            }
            for model, field in (("uniform", None), ("tungsten", heel)):
                prediction = predict_spectrum(energies, center, angle, data["source_to_detector_mm"], field, device)
                reference = center if field is None else center * np.exp(log_slope[index] * emission_depth)
                np.testing.assert_allclose(prediction, reference, rtol=2e-6, atol=1e-6)
                predicted = metrics(prediction, measured, energies, kerma_weight, central_kerma)
                predicted["air_kerma_ratio_error_pp"] = 100 * (predicted["air_kerma_ratio"] - observed_ratio)
                predicted["mean_energy_error_kev"] = predicted["mean_energy_kev"] - observed_mean
                result[model] = predicted
            held_out.append(result)
        reports[name] = {"held_out": held_out}

    return {
        "device": str(device),
        "source_doi": data["doi"],
        "nist_sources": [tungsten["source"], tungsten["density_source"], coefficients["dry_air"]["source"]],
        "center_angle_deg": 0.0,
        "calibration_angles_deg": CALIBRATION_ANGLES,
        "holdout_angles_deg": HOLDOUT_ANGLES,
        "shared_emission_depth_mm": emission_depth,
        "calibration": (
            "Fit log(Phi_beta / Phi_0) to -mu_W(E) * d * (csc(alpha + beta) - csc(alpha)) through the origin, "
            "constraining d >= 0. Use positive bins weighted by Phi_beta * Phi_0 / (Phi_beta + Phi_0), "
            "normalized within each beam quality. Center inputs already include filtration."
        ),
        "comparison": (
            "AnodeHeelEffect and an ideal energy-resolving PhotonCountingDetector predict absolute spectra through "
            "SpectralCT.air_scan. Measurement spectra were corrected by the authors for distance and area. "
            "No extra geometric falloff is applied. Air kerma ratios use E times NIST dry-air mass energy absorption."
        ),
        "uncertainties": (
            "Published uncertainties describe statistical sensitivity of the spectral deconvolution. "
            "Plot extraction, NIST interpolation and fixed-depth model discrepancy contribute separately."
        ),
        "conditions": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    data = json.loads(MEASUREMENTS.read_text(encoding="utf-8"))
    coefficients = json.loads(COEFFICIENTS.read_text(encoding="utf-8"))
    result = validate(data, coefficients, torch.device(args.device))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
