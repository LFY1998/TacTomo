"""Test pulse-summing shape on high-flux tungsten and contrast measurements.

Requires SciPy for the small response and pileup fits. The original TASMIP
curve supplies the source. Figure 5 supplies low-rate response calibration
and Figure 6 pure-PMMA pulse-summing calibration. Figure 7 is held out.
SpectralCT projects each known slab and PulsePileup applies the calibrated
energy-conditioned pulse-height response before summing pulses.
"""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
import torch

from tactomo import ExecutionConfig
from tactomo.ct import ParallelBeamGeometry, PhotonCountingDetector, PulsePileup, SpectralCT, XRaySpectrum


FIXTURE = Path(__file__).with_name("data") / "cammin_pcct_pileup.json"
WINDOW_EDGES = np.array((40, 60, 80, 100, 120, 145))


def normalize(values):
    return values / values.sum(axis=-1, keepdims=True)


def material_paths(standards):
    return np.array([sample["paths_mm"] for sample in standards], dtype=np.float64)


def measured_shapes(standards):
    return normalize(np.array([sample["measured_counts_per_kev"] for sample in standards]))


def window_shares(shapes, first_energy):
    edges = WINDOW_EDGES - first_energy
    return np.stack([shapes[..., start:stop].sum(-1) for start, stop in zip(edges[:-1], edges[1:])], axis=-1)


def single_pulse_response(energies, pulse_energies, centroid_shift, sigma_at_60, tail_share):
    """Blend a Gaussian full-energy peak with a broad low-energy continuum."""
    centroid = energies + centroid_shift
    width = sigma_at_60 * np.sqrt(energies / 60)
    peak = normalize(np.exp(-0.5 * ((pulse_energies - centroid[:, None]) / width[:, None]) ** 2))
    continuum = normalize((pulse_energies <= energies[:, None]).astype(np.float64))
    return (1 - tail_share) * peak + tail_share * continuum


def fit_low_rate(energies, pulse_energies, first_energy, standards, source, attenuation):
    incident_shapes = normalize(source * np.exp(-(material_paths(standards) @ attenuation)))
    measured = measured_shapes(standards)
    start = int(first_energy - pulse_energies[0])
    observed = slice(start, start + measured.shape[-1])

    def residual(parameters):
        single_pulse = incident_shapes @ single_pulse_response(energies, pulse_energies, *parameters)
        return (normalize(single_pulse[:, observed]) - measured).ravel()

    fit = least_squares(residual, x0=(0.0, 2.0, 0.2), bounds=((-5, 0.5, 0), (5, 20, 0.7)))
    if not fit.success:
        raise RuntimeError(f"Low-rate response fitting failed: {fit.message}")
    return fit.x, float(np.sqrt(np.mean(fit.fun**2)))


@torch.inference_mode()
def pulse_shapes(
    standards, integration_fraction, *, energies, source, attenuation, pulse_energies, response, thresholds, device,
):
    paths = material_paths(standards)
    transmitted = source * np.exp(-(paths @ attenuation))
    # Use the analytical transmission to choose a source normalization for
    # each specimen. The transmitted load is calibrated in units of one
    # dead time, using the study's reported loss as a conditioning variable.
    losses = np.array([sample["reported_deadtime_loss_fraction"] for sample in standards])
    effective_counts = losses / (1 - losses)
    incident_photons = (effective_counts / transmitted.sum(axis=-1))[:, None] * source
    pixel_size = max(1.0, float(paths.sum(axis=-1).max()))
    scanner = SpectralCT(
        ParallelBeamGeometry(1, 1, 1, pixel_size=pixel_size),
        spectrum=XRaySpectrum(energies, incident_photons),
        attenuation_mm_inv=attenuation,
        detector=PhotonCountingDetector(pileup=PulsePileup(
            dead_time_s=1.0,
            exposure_time_s=1.0,
            energy_thresholds_kev=tuple(thresholds),
            integration_time_s=integration_fraction,
            pulse_height_kev=pulse_energies,
            pulse_height_response=response,
        )),
        execution=ExecutionConfig(device=device),
    )
    scene = torch.as_tensor(paths / pixel_size, dtype=torch.float32, device=device)[:, :, None, None]
    matched = torch.arange(len(standards), device=device)
    # Take each specimen with its corresponding exposure and drop the overflow window.
    counts = scanner.simulate(scene)[matched, matched, :-1, 0, 0].cpu().numpy().astype(np.float64)
    if integration_fraction == 0:
        # Verify the entire attenuation, rate normalization, and pulse-height
        # projection against independent first-photon counts before normalizing.
        interval = slice(int(thresholds[0] - pulse_energies[0]), int(thresholds[-1] - pulse_energies[0]))
        reference = (normalize(transmitted) @ response)[:, interval] * losses[:, None]
        np.testing.assert_allclose(counts, reference, rtol=1e-5, atol=1e-10)
    return normalize(counts)


def assess(standards, predicted, observed, first_energy):
    residual = 100 * (predicted - observed)
    observed_windows = window_shares(observed, first_energy)
    predicted_windows = window_shares(predicted, first_energy)
    window_error = 100 * (predicted_windows - observed_windows)
    return {
        "shape_rmse_percentage_points_per_kev": float(np.sqrt(np.mean(residual**2))),
        "window_share_rmse_percentage_points": float(np.sqrt(np.mean(window_error**2))),
        "by_reported_deadtime_loss_fraction": [
            {
                "reported_deadtime_loss_fraction": sample["reported_deadtime_loss_fraction"],
                "measured_window_share": measured.tolist(),
                "predicted_window_share": model.tolist(),
                "window_share_rmse_percentage_points": float(np.sqrt(np.mean(error**2))),
            }
            for sample, measured, model, error in zip(standards, observed_windows, predicted_windows, window_error)
        ],
    }


def validate(fixture, device):
    energies = np.asarray(fixture["source_energy_kev"], dtype=np.float64)
    source = np.asarray(fixture["source_tasmip_figure_8_before_retuning_weights"], dtype=np.float64)
    attenuation = np.asarray(fixture["attenuation_mm_inv"], dtype=np.float64)
    energy = np.asarray(fixture["measured_energy_kev"], dtype=np.int64)
    thresholds = np.r_[energy, WINDOW_EDGES[-1]]
    pulse_energies = np.arange(8.0, 161.0)
    parameters, low_rmse = fit_low_rate(
        energies, pulse_energies, energy[0], fixture["calibration_low_rate_figure_5"], source, attenuation,
    )
    response = single_pulse_response(energies, pulse_energies, *parameters)
    predict = partial(
        pulse_shapes, energies=energies, source=source, attenuation=attenuation,
        pulse_energies=pulse_energies, response=response, thresholds=thresholds, device=device,
    )
    pmma = fixture["calibration_high_rate_pmma_figure_6"]
    pmma_observed = measured_shapes(pmma)
    pmma_windows = window_shares(pmma_observed, energy[0])

    def objective(fraction):
        predicted = predict(pmma, fraction)
        return np.mean((window_shares(predicted, energy[0]) - pmma_windows) ** 2)

    optimum = minimize_scalar(objective, bounds=(0, 1), method="bounded", options={"xatol": 1e-4})
    if not optimum.success:
        raise RuntimeError(f"PMMA pulse-summing fit failed: {optimum.message}")
    summing_fraction = min((0.0, float(optimum.x), 1.0), key=objective)

    mixed = fixture["holdout_high_rate_mixture_figure_7"]
    mixed_observed = measured_shapes(mixed)
    report = {}
    for name, fraction in (("without_energy_summing", 0), ("with_calibrated_energy_summing", summing_fraction)):
        fitted = predict(pmma, fraction)
        held_out = predict(mixed, fraction)
        report[name] = {
            "pmma_calibration": assess(pmma, fitted, pmma_observed, energy[0]),
            "independent_mixture": assess(mixed, held_out, mixed_observed, energy[0]),
        }
    return {
        "source": fixture["source"],
        "device": device,
        "window_edges_kev": WINDOW_EDGES.tolist(),
        "measured_trace_samples_per_spectrum": energy.size,
        "low_rate_calibration_spectra": len(fixture["calibration_low_rate_figure_5"]),
        "high_rate_calibration_spectra": len(pmma),
        "heldout_mixed_spectra": len(mixed),
        "low_rate_calibrated_response": {
            "peak_centroid_shift_kev": parameters[0], "peak_sigma_at_60_kev": parameters[1],
            "continuum_probability": parameters[2], "shape_rmse_pp_per_kev": 100 * low_rmse,
        },
        "fitted_integration_to_deadtime_fraction_from_pmma": summing_fraction,
        "by_model": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    report = validate(json.loads(FIXTURE.read_text()), args.device)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
