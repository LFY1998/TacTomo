"""Compare spectral CT transmission with two published laboratory slab measurements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    FlatFieldCalibration,
    ParallelBeamGeometry,
    PhotonCountingDetector,
    SpectralCT,
    XRaySpectrum,
    fit_spectral_response,
)


_FIXTURE = Path(__file__).with_name("data") / "measured_spectral_transmission.json"
# NIST mass attenuation coefficients in cm²/g, digitized here from tabular values.
_MASS_COEFFICIENTS = {
    "PMMA": (
        (20, 30, 40, 50, 60, 80, 100),
        (0.5714, 0.3032, 0.2350, 0.2074, 0.1924, 0.1751, 0.1641),
    ),
    "PTFE": (
        (10, 15, 20, 30, 40, 50, 60, 80, 100),
        (6.805, 2.088, 0.9667, 0.4025, 0.2647, 0.2132, 0.1880, 0.1632, 0.1500),
    ),
}


def axis_value(coordinates, anchors):
    (first_pixel, first_value), (second_pixel, second_value) = anchors
    scale = (second_value - first_value) / (second_pixel - first_pixel)
    return first_value + (np.asarray(coordinates) - first_pixel) * scale


def attenuation_table(material, energies, density):
    energy_knots, mass_attenuation = _MASS_COEFFICIENTS[material]
    mass = np.exp(np.interp(np.log(energies), np.log(energy_knots), np.log(mass_attenuation)))
    return torch.from_numpy(mass * (density / 10))


def slab_scanner(energies, attenuation, weights, air_signal, slab_width, device):
    detected_flux = weights * air_signal[:, None]
    photons = detected_flux.sum(dim=0)
    response = detected_flux / torch.where(photons > 0, photons, 1)
    geometry = ParallelBeamGeometry(1, 2, 1, pixel_size=slab_width)
    return SpectralCT(
        geometry,
        spectrum=XRaySpectrum(energy_kev=torch.from_numpy(energies), photons=photons[None, :]),
        attenuation_mm_inv=attenuation[None, :],
        detector=PhotonCountingDetector(response=response),
        execution=ExecutionConfig(device=device),
    )


def predict_and_invert(energies, attenuation, weights, air_signal, width, paths, signals, device):
    scanner = slab_scanner(energies, attenuation, weights, air_signal, width, device)
    scene = (paths / width).reshape(-1, 1, 1, 1).to(device)
    predicted = scanner.simulate(scene)[:, 0, :, 0, 0].cpu()
    # A batch entry is one reported slab or detector-pixel observation.
    # The two bookkeeping views carry the same measured slab signal.
    raw = signals[:, None, :, None, None].expand(-1, -1, -1, 2, -1).to(device)
    calibration = FlatFieldCalibration(flat=air_signal[:, None, None], dark=0)
    recovered = scanner.material_equivalent_paths(
        raw,
        material_index=0,
        max_path_mm=100,
        calibration=calibration,
    )[:, 0, :, 0, 0].cpu()
    reference = torch.exp(-paths[:, None] * attenuation) @ weights.T * air_signal
    torch.testing.assert_close(predicted.to(torch.float64), reference, rtol=3e-6, atol=1e-7)
    return predicted, recovered


def ptfe_report(data, device):
    energies = np.array(data["spectrum_energies_kev"], dtype=np.float64)
    attenuation = attenuation_table("PTFE", energies, data["assumed_nist_density_g_cm3"])
    weights = torch.tensor(data["spectrum_normalized_weights"], dtype=torch.float64)
    weights = weights / weights.sum(dim=1, keepdim=True)
    width = data["nominal_thickness_mm"]
    num_windows = weights.shape[0]
    air_signal = torch.ones(num_windows, dtype=torch.float64)
    reports = {}
    for flux, markers in data["transmission_markers_y_px_by_flux_percent"].items():
        observed = np.stack([
            axis_value(channel, axis) for channel, axis in zip(markers, data["transmission_axis_y_px"])
        ], axis=1)
        median = np.median(observed, axis=0)
        paths = torch.full((len(observed),), width, dtype=torch.float64)
        predicted, recovered = predict_and_invert(
            energies, attenuation, weights, air_signal, width, paths, torch.from_numpy(observed), device
        )
        reports[flux] = {
            "measured_transmission_median": median.tolist(),
            "predicted_transmission": predicted[0].tolist(),
            "transmission_bias_percentage_points": ((predicted[0].numpy() - median) * 100).tolist(),
            "recovered_path_median_mm": np.median(recovered.numpy(), axis=0).tolist(),
        }
    return {
        "nominal_thickness_mm": width,
        "detector_pixels_per_window": len(data["detector_pixel_numbers"]),
        "spectrum_calibrated_at_flux_percent": 9,
        "by_flux_percent": reports,
    }


def pmma_report(data, device):
    markers = np.asarray(data["markers_px"])
    paths = axis_value(markers[:, 0], data["thickness_axis_x_px"])
    # The article supplies the endpoint thicknesses explicitly.
    paths[0], paths[-1] = 0.0, 70.0
    paths = torch.from_numpy(paths)
    measured = axis_value(markers[:, 1], data["count_rate_axis_y_px"]) * data["sample_duration_s"]
    signals = torch.from_numpy(measured[:, None])
    air_signal = signals[0]
    transmission = signals / air_signal

    energies = np.arange(20, 101, dtype=np.float64)
    attenuation = attenuation_table("PMMA", energies, data["assumed_nist_density_g_cm3"])
    nominal_energy = sum(data["energy_window_kev"]) / 2
    nominal = torch.from_numpy((energies == nominal_energy).astype(np.float64))[None, :]
    fitted = {}
    for endpoint in (60, 100):
        active_energies = energies <= endpoint
        active_response = fit_spectral_response(
            paths[::2, None].to(device),
            attenuation[None, active_energies].to(device),
            transmission[::2].to(device),
        ).cpu()
        response = torch.zeros_like(nominal)
        response[:, active_energies] = active_response
        fitted[f"fitted_{endpoint}_kev_cap"] = response

    reports = {}
    for name, response in {"nominal_midpoint": nominal, **fitted}.items():
        predicted, recovered = predict_and_invert(
            energies, attenuation, response, air_signal, 70.0, paths[1::2], signals[1::2], device
        )
        residual = predicted / air_signal - transmission[1::2]
        error = recovered[:, 0] - paths[1::2]
        reports[name] = {
            "mean_effective_energy_kev": float(response @ torch.from_numpy(energies)),
            "holdout_transmission_rmse": float(residual.square().mean().sqrt()),
            "holdout_thickness_mae_mm": float(error.abs().mean()),
            "holdout_max_thickness_error_mm": float(error.abs().max()),
        }
    return {
        "fitted_standard_count": len(paths[::2]),
        "heldout_thickness_mm": paths[1::2].tolist(),
        "measured_air_counts_per_frame": float(air_signal[0]),
        "candidate_lower_bound_kev": float(energies[0]),
        "by_response": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    options = parser.parse_args()
    if options.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    data = json.loads(_FIXTURE.read_text())
    with torch.inference_mode():
        report = {
            "device": options.device,
            "pmma_calibration_holdout": pmma_report(data["pmma"], options.device),
            "ptfe_independent_material": ptfe_report(data["ptfe"], options.device),
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
