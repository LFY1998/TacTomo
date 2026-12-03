"""Calibrate CT panel spread from a contact edge and predict measured NPS shape.

The MTF and NPS were measured independently on the same CsI detector. Only
the MTF determines spread. One low-frequency NPS point per exposure fixes
amplitude. The remaining radial frequencies test the predicted noise shape.
The Monte Carlo uses representative 40 keV deposits and measured electronic
variance. It does not infer an incident spectrum or fluence from air kerma.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import ConeBeamGeometry, DetectorSpread, EnergyIntegratingDetector, SpectralCT, XRaySpectrum


DATA = Path(__file__).with_name("data") / "huang_detector_spread_nps.json"
YANG = "https://doi.org/10.1118/1.3447720"
READ_VARIANCE_ADU2 = 15.1
DEPOSIT_KEV = 40.0
LOCALIZED_FIT_KVP = (40, 85)
# Optical photons/keV × optical coupling / electron counts per ADU.
GAIN_ADU_PER_KEV = 56 * 0.64 / 1525


def fit_contact_mtf(contact, pitch, aperture_width):
    f = np.asarray(contact["frequency_per_mm"])
    measured = np.asarray(contact["mtf"])
    sigma_grid = np.linspace(0, 2 * pitch, 5001)
    aperture = np.sinc(aperture_width * f)
    trial = np.exp(-2 * (np.pi * sigma_grid[:, None] * f) ** 2) * aperture
    residual = ((trial - measured) ** 2).mean(axis=1)
    fit = residual.argmin()
    return float(sigma_grid[fit]), trial[fit], float(np.sqrt(residual[fit]))


def aperture_cell_weights(sigma, pitch, aperture_width):
    # Integrals of a continuous Gaussian through the specified active width,
    # on pixel centers separated by the physical pitch. Sampling here retains
    # aliasing in the predicted digital transfer function.
    radius = math.ceil((5 * sigma + aperture_width / 2) / pitch)
    positions = pitch * np.arange(-radius, radius + 1)
    scale = math.sqrt(2) * sigma
    weights = np.array([
        math.erf((x + aperture_width / 2) / scale) - math.erf((x - aperture_width / 2) / scale)
        for x in positions
    ])
    return weights / weights.sum()


def radial_weights(profiles, count, pitch):
    frequency = np.fft.fftfreq(count, d=pitch)
    radius = np.hypot(frequency[:, None], frequency[None, :])
    half_width = 0.5 / (count * pitch)
    centers = np.asarray([p["frequency_per_mm"] for p in profiles])
    bins = np.abs(radius - centers[..., None, None]) <= half_width
    return bins / bins.sum(axis=(-2, -1), keepdims=True)


def predict_nps(transfer, measured, bins, pitch):
    shape = (bins * transfer).sum(axis=(-2, -1))
    electronics_nps = pitch**2 * READ_VARIANCE_ADU2
    input_nps = (measured[:, 0] - electronics_nps) / shape[:, 0]
    prediction = input_nps[:, None] * shape + electronics_nps
    counts = input_nps / (pitch * DEPOSIT_KEV * GAIN_ADU_PER_KEV) ** 2
    return prediction, counts


def roi_power_transfer(weights, count):
    # An unwindowed finite ROI observes each covariance lag in fewer pixel
    # pairs near its edges. Mean detrending changes the DC mode only, which
    # is outside the reported frequency anchors and holdouts.
    covariance = np.correlate(weights, weights, mode="full")
    lag = np.arange(1 - weights.size, weights.size)
    spatial = np.zeros(count)
    spatial[lag] = covariance * (1 - np.abs(lag) / count)
    transfer = np.fft.fft(spatial).real
    return np.outer(transfer, transfer)


def fit_localized_fraction(transfer, measured, bins, pitch, calibration_rows):
    # A random whole-event displacement follows the same PSF in mean as
    # deterministic sharing, but its isolated noise remains spatially white.
    fractions = np.linspace(0, 1, 5001)
    spread = (bins[calibration_rows] * transfer).sum(axis=(-2, -1))
    electronics = pitch**2 * READ_VARIANCE_ADU2
    targets = measured[calibration_rows]
    candidate = spread + fractions[:, None, None] * (1 - spread)
    candidate *= (targets[:, 0] - electronics)[None, :, None] / candidate[..., :1]
    errors = (candidate[..., 1:] + electronics - targets[:, 1:]) / targets[:, :1]
    return float(fractions[np.mean(errors**2, axis=(1, 2)).argmin()])


def sample_nps(kernel, counts, count, pitch, samples, device, *, localized_fraction=0.0):
    shape = (count + kernel.shape[0] - 1, count + kernel.shape[1] - 1)
    geometry = ConeBeamGeometry((1, 1, 1), 2, shape, (pitch, pitch), 511, 526, unit="mm")
    spectrum = XRaySpectrum(np.array([DEPOSIT_KEV]), counts[:, None])
    readout = {
        "spread": DetectorSpread(kernel, pitch),
        "gain": GAIN_ADU_PER_KEV,
        "read_noise_std": math.sqrt(READ_VARIANCE_ADU2),
    }
    if localized_fraction:
        readout["localized_fraction"] = localized_fraction
    scanner = SpectralCT(
        geometry,
        layout="BCXYZ",
        spectrum=spectrum,
        attenuation_mm_inv=np.zeros((1, 1)),
        detector=EnergyIntegratingDetector(**readout),
        execution=ExecutionConfig(device=device),
    )
    edge = kernel.shape[0] // 2
    region = slice(edge, edge + count)
    generator = torch.Generator(device=device).manual_seed(3610)
    nps = torch.zeros((counts.size, count, count), device=device, dtype=torch.float64)
    # Draw two independent air projections per batch row, in bounded chunks.
    for first in range(0, samples, 32):
        exposures = min(32, samples - first)
        rows = math.ceil(exposures / 2)
        air = torch.zeros((rows, 1, 1, 1, 1), device=device)
        frames = scanner.sample(air, generator=generator)[:, :, 0, :, region, region]
        frames = frames.transpose(1, 2).reshape(-1, counts.size, count, count)[:exposures]
        frames = frames - frames.mean(dim=(-2, -1), keepdim=True)
        power = torch.fft.fft2(frames).abs().square()
        nps += power.sum(dim=0, dtype=torch.float64)
    return nps.cpu().numpy() * (pitch / count) ** 2 / samples


def relative_shape_rmse(prediction, measured):
    a = prediction / prediction[0]
    b = measured / measured[0]
    return float(np.sqrt(np.mean((a[1:] - b[1:]) ** 2)))


def write_figure(path, data, fit, measured, models, localized=None):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), layout="constrained")
    contact = data["contact_mtf"]
    f = contact["frequency_per_mm"]
    axes[0].errorbar(f, contact["mtf"], yerr=contact["mtf_abs_read_bound"], fmt="o", label="Measured contact edge")
    axes[0].plot(f, fit, label="Gaussian scintillator × aperture")
    axes[0].set(xlabel="Frequency (mm⁻¹)", ylabel="Presampling MTF", ylim=(0, 1.05))
    axes[0].legend()

    ax = axes[1]
    for i, profile in enumerate(data["air_scan_nps"]["profiles"]):
        f = profile["frequency_per_mm"]
        target = measured[i]
        line, = ax.plot(f, target / target[0], "o", markersize=3, label=f"{profile['tube_voltage_kvp']} kVp measured")
        ax.plot(f, models[i] / models[i, 0], ":", color=line.get_color())
        if localized is not None and profile["tube_voltage_kvp"] not in LOCALIZED_FIT_KVP:
            ax.plot(f, localized[i] / localized[i, 0], "-", color=line.get_color())
    ax.axhline(1, color="0.5", linestyle="--", label="Unspread baseline")
    ax.plot([], [], "k:", label="Deterministic spread")
    if localized is not None:
        ax.plot([], [], "k-", label="Localized mix, held-out beam qualities")
    ax.set(xlabel="Radial frequency (mm⁻¹)", ylabel="NPS relative to first frequency", ylim=(0, 1.07))
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--samples", type=int, default=256, help="Monte Carlo air projections per exposure.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--fit-localized-fraction", action="store_true", help="Fit on 40 and 85 kVp only.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    if args.samples < 1 or args.threads < 1:
        parser.error("--samples and --threads must be positive")
    torch.set_num_threads(args.threads)
    with args.data.open(encoding="utf-8") as source:
        data = json.load(source)
    pitch = data["detector_pitch_mm"]
    count, _ = data["roi_shape_pixels"]
    aperture = pitch * data["paper_active_width_over_pitch"]
    sigma, fitted_mtf, mtf_rmse = fit_contact_mtf(data["contact_mtf"], pitch, aperture)
    weights = aperture_cell_weights(sigma, pitch, aperture)
    kernel = np.outer(weights, weights)
    power = roi_power_transfer(weights, count)
    profiles = data["air_scan_nps"]["profiles"]
    measured = np.asarray([p["nps"] for p in profiles])
    bins = radial_weights(profiles, count, pitch)
    predicted, counts = predict_nps(power, measured, bins, pitch)
    baseline, _ = predict_nps(np.ones_like(power), measured, bins, pitch)
    monte_carlo = (bins * sample_nps(kernel, counts, count, pitch, args.samples, args.device)[:, None]).sum(axis=(-2, -1))
    report = {
        "source": data["article"],
        "contact_mtf_sigma_mm": sigma,
        "contact_mtf_rmse": mtf_rmse,
        "active_aperture_width_mm": aperture,
        "detector_psf_shape_pixels": list(kernel.shape),
        "detector_psf_1d_cell_masses": weights.tolist(),
        "read_variance_adu2": READ_VARIANCE_ADU2,
        "read_variance_source": YANG,
        "simulation_energy_kev": DEPOSIT_KEV,
        "simulation_gain_adu_per_kev": GAIN_ADU_PER_KEV,
        "simulation_projections_per_exposure": args.samples,
        "device": args.device,
        "exposures": [
            {
                "tube_voltage_kvp": profile["tube_voltage_kvp"],
                "reported_air_kerma_ugy": profile["reported_air_kerma_ugy"],
                "anchor_frequency_per_mm": profile["frequency_per_mm"][0],
                "simulated_anchor_deposits_per_pixel": float(counts[i]),
                "heldout_radial_frequency_count": len(target) - 1,
                "radial_frequency_per_mm": profile["frequency_per_mm"],
                "normalized_measured_nps": (target / target[0]).tolist(),
                "normalized_predicted_nps": (predicted[i] / predicted[i, 0]).tolist(),
                "normalized_monte_carlo_nps": (monte_carlo[i] / monte_carlo[i, 0]).tolist(),
                "spread_normalized_shape_rmse": relative_shape_rmse(predicted[i], target),
                "no_spread_normalized_shape_rmse": relative_shape_rmse(baseline[i], target),
                "monte_carlo_normalized_shape_rmse": relative_shape_rmse(monte_carlo[i], target),
                "monte_carlo_vs_analytic_shape_rmse": relative_shape_rmse(monte_carlo[i], predicted[i]),
                "last_measured_nps_over_first": float(target[-1] / target[0]),
                "last_predicted_nps_over_first": float(predicted[i, -1] / predicted[i, 0]),
                "last_monte_carlo_nps_over_first": float(monte_carlo[i, -1] / monte_carlo[i, 0]),
            }
            for i, (profile, target) in enumerate(zip(profiles, measured))
        ],
    }
    localized = None
    if args.fit_localized_fraction:
        calibration_rows = np.array([p["tube_voltage_kvp"] in LOCALIZED_FIT_KVP for p in profiles])
        fraction = fit_localized_fraction(power, measured, bins, pitch, calibration_rows)
        transfer = (1 - fraction) * power + fraction
        localized, counts = predict_nps(transfer, measured, bins, pitch)
        sampled = sample_nps(kernel, counts, count, pitch, args.samples, args.device, localized_fraction=fraction)
        localized_mc = (bins * sampled[:, None]).sum(axis=(-2, -1))
        report["localized_fraction_fit"] = {
            "fraction": fraction,
            "calibration_beam_qualities_kvp": list(LOCALIZED_FIT_KVP),
            "heldout_beam_qualities_kvp": [
                p["tube_voltage_kvp"] for p in profiles if p["tube_voltage_kvp"] not in LOCALIZED_FIT_KVP
            ],
        }
        for i, exposure in enumerate(report["exposures"]):
            exposure["localized_fraction_fit_role"] = "calibration" if calibration_rows[i] else "holdout"
            exposure["normalized_localized_mix_nps"] = (localized[i] / localized[i, 0]).tolist()
            exposure["normalized_localized_mix_monte_carlo_nps"] = (localized_mc[i] / localized_mc[i, 0]).tolist()
            exposure["localized_mix_normalized_shape_rmse"] = relative_shape_rmse(localized[i], measured[i])
            exposure["localized_mix_monte_carlo_normalized_shape_rmse"] = relative_shape_rmse(localized_mc[i], measured[i])
            exposure["localized_mix_monte_carlo_vs_analytic_shape_rmse"] = relative_shape_rmse(localized_mc[i], localized[i])
            exposure["last_localized_mix_nps_over_first"] = float(localized[i, -1] / localized[i, 0])
    if args.figure:
        write_figure(args.figure, data, fitted_mtf, measured, predicted, localized)
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
