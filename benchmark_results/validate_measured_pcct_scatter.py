"""Check held-out acrylic thickness on Sabounchi et al.'s beam-stop PCCT data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    AdaptiveScatter,
    ParallelBeamGeometry,
    PhotonCountingDetector,
    PulsePileup,
    RedistributionScatter,
    ScatterTransition,
    SpectralCT,
    XRaySpectrum,
)

if __package__:
    from .validate_sabounchi_pileup import DATA_FILE as FLUX_DATA
    from .validate_sabounchi_pileup import (
        EXPOSURE_TIME_S, PIXEL_AREA_MM2, TRAINING_CURRENTS_MA, calibrate_open_beam, read_conditions,
    )
else:
    from validate_sabounchi_pileup import DATA_FILE as FLUX_DATA
    from validate_sabounchi_pileup import (
        EXPOSURE_TIME_S, PIXEL_AREA_MM2, TRAINING_CURRENTS_MA, calibrate_open_beam, read_conditions,
    )


DATA = Path(__file__).with_name("data") / "sabounchi_pcct_scatter.json"
PMMA = "https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/pmma.html"
ARTICLE = "https://pmc.ncbi.nlm.nih.gov/articles/PMC13460071/"
FIGURES = (
    ("https://cdn.ncbi.nlm.nih.gov/pmc/blobs/135c/13460071/4cbfdcc5826c/nihms-2201676-f0002.jpg",
     "9257841f5a2e9c668fe13eeac65ed17cd828c19da51c409f824103f93eca203e"),
    ("https://cdn.ncbi.nlm.nih.gov/pmc/blobs/135c/13460071/b9d7ead0b652/nihms-2201676-f0003.jpg",
     "eb29210de88b324a3fd49bb75a5182318da18d9ae4ba2f954bb91637ef134fa8"),
)
ENERGIES = np.arange(27.5, 120, 5)
THICKNESSES = np.array([0, 90, 180, 270])
CALIBRATION = np.array([1, 3])
HELDOUT = 2


def trace_y(mask, target_x):
    columns = np.flatnonzero(mask.any(axis=0))
    if len(columns) < 40:
        raise ValueError("Unable to find the plotted curve")
    centers = [np.median(np.flatnonzero(mask[:, col])) for col in columns]
    return np.interp(target_x, columns, centers)


def digitize(fig2, fig3):
    """Convert centers of the plotted traces to quantities, with no image redistribution."""
    from PIL import Image

    rendered = []
    for path, (_, sha256) in zip((fig2, fig3), FIGURES):
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            raise ValueError(f"The pixel anchors require the archived PMC figure {path}")
        with Image.open(path) as image:
            rendered.append(np.asarray(image.convert("RGB"), dtype=np.int16))
    scatter_plot, spectrum_plot = rendered
    y, x = np.indices(scatter_plot.shape[:2])
    r, g, b = scatter_plot.transpose(2, 0, 1)
    colors = [(g > 95) & (g > r + 30) & (g > b + 30),
              (b > 100) & (b > r + 35) & (b > g + 30),
              (r > 100) & (r > g + 45) & (r > b + 45)]
    spr_x = 145 + (ENERGIES - 20) / 100 * (922 - 145)
    reduction_x = 1108 + (ENERGIES - 20) / 100 * (1885 - 1108)
    solid_bounds = [(250, 450), (120, 346), (47, 288)]
    spr, reduction = [], []
    for color, (top, bottom) in zip(colors, solid_bounds):
        # Restrict to each solid trace. The legend overlaps a short portion
        # of the 27 cm trace, which is interpolated between visible pixels.
        trace = color & (196 < x) & (x < 923) & (top <= y) & (y <= bottom) & ((x < 584) | (y > 202))
        spr.append(10 ** ((177.5 - trace_y(trace, spr_x)) / 290))
        trace = color & (1160 < x) & (x < 1880) & (198 < y) & (y < 331)
        reduction.append(75 + (757.5 - trace_y(trace, reduction_x)) * 25 / 719)

    r, g, b = spectrum_plot.transpose(2, 0, 1)
    black = spectrum_plot.max(axis=2) < 95
    red = (r > 100) & (r > g + 55) & (r > b + 55)
    y, x = np.indices(spectrum_plot.shape[:2])
    spectra = []
    for left, right, bottom, top in (
        (108, 938.5, 664.5, 53.5), (1061.5, 1892, 664.5, 53.5),
        (108, 938.5, 1406, 794.5), (1061.5, 1892, 1406, 794.5),
    ):
        active = (left + 54 < x) & (x < right - 20) & (bottom - 575 < y) & (y < bottom - 5)
        active &= (x < right - 265) | (y > top + 98)
        energy_x = left + (ENERGIES - 20) / 100 * (right - left)
        spectra.append([2.5 * (bottom - trace_y(color & active, energy_x)) / (bottom - top) for color in (black, red)])

    return {
        "source": ARTICLE,
        "figures": [dict(url=url, sha256=digest) for url, digest in FIGURES],
        "acquisition": {
            "tube_voltage_kvp": 120, "tube_current_ma": 25, "source_to_detector_mm": 1500,
            "source_to_isocenter_mm": 1000, "slab_to_detector_mm": 450,
            "illuminated_field_at_detector_mm": [400, 300], "active_detector_mm": [360, 6],
            "detector_lateral_offset_mm": 160, "detector_material": "CdTe",
            "detector_thickness_mm": 0.75, "mode": "high sensitivity with charge-sharing correction",
        },
        "energy_bin_centers_kev": ENERGIES.tolist(),
        "slab_thicknesses_mm": THICKNESSES.tolist(),
        "scatter_thicknesses_mm": THICKNESSES[1:].tolist(),
        "spectrum_column_order": ["without_grid", "with_grid"],
        "scatter_to_primary_without_grid": np.round(spr, 6).tolist(),
        "grid_spr_reduction_percentage": np.round(reduction, 6).tolist(),
        "area_normalized_spectra": np.round(spectra, 6).tolist(),
        "digitization": {
            "fig_2a_log_spr_pixels_per_decade": 290,
            "fig_2b_pixels_per_percentage_point": 719 / 25,
            "fig_3_pixels_per_y_axis_count_approx": 244,
            "line_center_uncertainty_pixels_approx": 2,
            "notes": "Approximate graph readings. Dashed-line gaps are interpolated. The frame or statistical acquisition uncertainty is unavailable. Figure 2b gives the with-grid SPR relative to the no-grid SPR, not an independent acquisition.",
        },
    }


def read_curves(data):
    no_grid = np.asarray(data["scatter_to_primary_without_grid"])
    with_grid = no_grid * (1 - np.asarray(data["grid_spr_reduction_percentage"]) / 100)
    scatter_to_primary = np.concatenate((np.zeros((1, 2, len(ENERGIES))), np.stack((no_grid, with_grid), axis=1)))
    spectra = np.asarray(data["area_normalized_spectra"])
    spectra /= spectra.sum(axis=-1, keepdims=True)
    return scatter_to_primary, spectra


def pmma_attenuation():
    energies = (20, 30, 40, 50, 60, 80, 100, 150)
    mass_attenuation = (0.5714, 0.3032, 0.2350, 0.2074, 0.1924, 0.1751, 0.1641, 0.1456)
    return 0.119 * np.exp(np.interp(np.log(ENERGIES), np.log(energies), np.log(mass_attenuation)))


def diagonal_kernel(fractions):
    transitions = tuple(ScatterTransition(index, index, fraction) for index, fraction in enumerate(fractions))
    return RedistributionScatter(transitions, sigma_mm=0)


def fit_scatter(mu, measured_spr):
    primary = np.exp(-THICKNESSES[CALIBRATION, None] * mu)
    losses = 1 - primary
    fractions = measured_spr[CALIBRATION] * primary / losses
    knots = np.unique(losses)
    weights = np.stack([np.interp(knots, losses[:, index], values) for index, values in enumerate(fractions.T)], axis=1)
    kernel = AdaptiveScatter(tuple(knots), tuple(diagonal_kernel(row) for row in weights))
    return diagonal_kernel(fractions[0]), kernel


def fit_log_depth_scatter(mu, measured_spr):
    """Interpolate log scatter fractions in optical depth, using two endpoint exposures."""
    primary = np.exp(-THICKNESSES[CALIBRATION, None] * mu)
    loss = 1 - primary
    fractions = measured_spr[CALIBRATION] * primary / loss
    optical_depth = -np.log(primary)
    # Tabulate in the native primary-loss coordinate. Spacing the auxiliary
    # knots in optical depth also resolves strongly attenuating paths.
    support = np.unique(np.concatenate((optical_depth.flatten(), np.linspace(optical_depth.min(), optical_depth.max(), 40))))
    weights = np.stack([
        np.exp(np.interp(support, depth, np.log(fraction)))
        for depth, fraction in zip(optical_depth.T, fractions.T)
    ], axis=1)
    return AdaptiveScatter(tuple(1 - np.exp(-support)), tuple(diagonal_kernel(row) for row in weights))


def predict(mu, photons, kernel=None, pileup=None, *, device="cpu"):
    """Represent an equivalent central attenuation path as a one-voxel phantom."""
    size = float(max(THICKNESSES))
    spectrum = XRaySpectrum(torch.tensor(ENERGIES), torch.tensor(photons))
    detector = PhotonCountingDetector(response=torch.eye(len(ENERGIES))) if pileup is None else PhotonCountingDetector(pileup=pileup)
    scanner = SpectralCT(
        ParallelBeamGeometry(1, 1, 1, pixel_size=size), spectrum=spectrum,
        attenuation_mm_inv=torch.tensor(mu[None]), detector=detector,
        scatter=kernel, execution=ExecutionConfig(device=device),
    )
    slab = torch.tensor(THICKNESSES / size, device=device).reshape(-1, 1, 1, 1)
    return scanner.simulate(slab)[..., 0, 0].cpu().numpy().astype(np.float64)


def metrics(reference_spr, reference_spectrum, primary, total):
    measured = reference_spectrum[HELDOUT]
    predicted_spectrum = total[HELDOUT] / total[HELDOUT].sum()
    spr = (total[HELDOUT] - primary[HELDOUT]) / primary[HELDOUT]
    return {
        "heldout_spr_rmse": float(np.sqrt(np.mean((spr - reference_spr[HELDOUT]) ** 2))),
        "heldout_spectrum_total_variation": float(np.abs(predicted_spectrum - measured).sum() / 2),
        "heldout_mean_energy_error_kev": float((predicted_spectrum - measured) @ ENERGIES),
        "heldout_total_readout_over_air": float(total[HELDOUT].sum() / total[0].sum()),
    }


def slope(row):
    # The paper already extrapolates a line from separate low-current points.
    return float(row["linear_proxy_hz_mm2"][-1] / row["current_ma"][-1])


def fit_effective_attenuation(spectrum, spr, absolute_slopes):
    """Find one effective attenuation per reported detector bin from endpoint primary counts."""
    selected = CALIBRATION
    path = THICKNESSES[selected]
    panel_primary = spectrum[selected] * absolute_slopes[selected, None] / (1 + spr[selected])
    air = spectrum[0] * absolute_slopes[0]
    primary_fraction = panel_primary / air
    if not ((primary_fraction > 0) & (primary_fraction < 1)).all():
        raise ValueError("The referenced calibration primaries must be below the effective air measurement")
    return -(path @ np.log(primary_fraction)) / (path @ path)


def fit_stationary_both_endpoints(mu, spr):
    """Fit one stationary fraction per reported bin to both calibration SPR curves."""
    primary = np.exp(-THICKNESSES[CALIBRATION, None] * mu)
    response = (1 - primary) / primary
    return diagonal_kernel(np.sum(response * spr[CALIBRATION], axis=0) / np.sum(response**2, axis=0))


def count_rate_metrics(predicted, measured, ideal_proxy):
    return {
        "relative_l2_percent": float(100 * np.linalg.norm(predicted - measured) / np.linalg.norm(measured)),
        "predicted_at_125_ma_hz_mm2": float(predicted[-1]),
        "predicted_minus_measured_at_125_ma_percent": float(100 * (predicted[-1] / measured[-1] - 1)),
        "predicted_count_loss_from_published_proxy_at_125_ma_percent": float(100 * (1 - predicted[-1] / ideal_proxy[-1])),
    }


def validate(data, flux_path=FLUX_DATA, *, device="cpu"):
    spr, spectra = read_curves(data)
    conditions = read_conditions(flux_path)
    detector_fit = calibrate_open_beam(conditions)
    pileup = PulsePileup(
        dead_time_s=detector_fit.dead_time_s, exposure_time_s=EXPOSURE_TIME_S,
        energy_thresholds_kev=(25,), integration_time_s=0, energy_step_kev=2.5,
    )
    report = {
        "source": ARTICLE,
        "attenuation_source": PMMA,
        "experiment": data["acquisition"],
        "scope": [
            "One effective detector ray represents the beam-stop region. Spectral rates refer to detector bins.",
            "Training uses the 90 and 270 mm spectra, SPR and published low-current linear count-rate proxies.",
            "Combined predictions use the open-frame total-trigger dead-time fit and no energy-summing window.",
            "Published plotted numbers do not determine the incident photon spectrum, spatial scatter kernel or detector energy-response matrix.",
        ],
        "calibration_slab_mm": THICKNESSES[CALIBRATION].tolist(),
        "heldout_slab_mm": int(THICKNESSES[HELDOUT]),
        "effective_dead_time_us": detector_fit.dead_time_s * 1e6,
        "pileup_fit_no_grid_air_currents_ma": list(TRAINING_CURRENTS_MA),
        "measured_mean_energy_kev": (spectra @ ENERGIES).round(3).tolist(),
    }
    for index, label in enumerate(data["spectrum_column_order"]):
        reference_spr, measured = spr[:, index], spectra[:, index]
        measured_primary = measured / (1 + reference_spr)
        measured_primary /= measured_primary.sum(axis=-1, keepdims=True)
        air = measured[:1]
        mu = pmma_attenuation()
        models = (None, *fit_scatter(mu, reference_spr))
        primary, fixed, adaptive = [predict(mu, air, model, device=device)[:, 0] for model in models]
        primary_shape = primary / primary.sum(axis=-1, keepdims=True)
        flux_rows = [conditions[(int(thickness), index == 1)] for thickness in THICKNESSES]
        absolute_slopes = np.asarray([slope(row) for row in flux_rows])
        effective_mu = fit_effective_attenuation(measured, reference_spr, absolute_slopes)
        effective_primary = predict(effective_mu, air, device=device)[:, 0]
        effective_fixed, effective_adaptive = fit_scatter(effective_mu, reference_spr)
        depth_model = fit_log_depth_scatter(effective_mu, reference_spr)
        effective_models = {
            "no_scatter": None, "stationary_90_mm": effective_fixed,
            "stationary_both_endpoints": fit_stationary_both_endpoints(effective_mu, reference_spr),
            "path_adaptive_loss_linear": effective_adaptive, "path_adaptive_log_depth": depth_model,
        }
        effective_results = {
            name: metrics(reference_spr, measured, effective_primary, predict(effective_mu, air, model, device=device)[:, 0])
            for name, model in effective_models.items()
        }
        for result in effective_results.values():
            result["heldout_ratio_to_published_linear_proxy"] = (
                result["heldout_total_readout_over_air"] * absolute_slopes[0] / absolute_slopes[HELDOUT]
            )

        flux_results = []
        for position, row in enumerate(flux_rows[1:], start=1):
            # The area-to-pixel and exposure normalization are shared with the
            # single-threshold air fit. The linear proxy sets equivalent diode
            # output units before pileup, rather than photons at the X-ray tube.
            normalization = PIXEL_AREA_MM2 * EXPOSURE_TIME_S
            photons = (absolute_slopes[0] * normalization * row["current_ma"][:, None]) * air
            ideal = predict(effective_mu, photons, depth_model, device=device)[position].sum(axis=-1) / normalization
            coupled = predict(effective_mu, photons, depth_model, pileup, device=device)[position, :, 0] / normalization
            analytic = detector_fit.predict_mean(ideal * PIXEL_AREA_MM2, EXPOSURE_TIME_S).numpy() / normalization
            np.testing.assert_allclose(coupled, analytic, rtol=6e-6)
            measured_rate, linear_proxy = row["observed_hz_mm2"], row["linear_proxy_hz_mm2"]
            flux_results.append({
                "slab_mm": int(THICKNESSES[position]),
                "heldout_current_ma": row["current_ma"].tolist(),
                "measured_at_125_ma_hz_mm2": float(measured_rate[-1]),
                "measured_count_loss_from_published_proxy_at_125_ma_percent": float(100 * (1 - measured_rate[-1] / linear_proxy[-1])),
                "linear_detector": count_rate_metrics(ideal, measured_rate, linear_proxy),
                "coupled_scatter_pileup": count_rate_metrics(coupled, measured_rate, linear_proxy),
                "coupled_detector_loss_from_own_ideal_at_125_ma_percent": float(100 * (1 - coupled[-1] / ideal[-1])),
            })
        report[label] = {
            "measured_aggregate_spr": (1 / (measured / (1 + reference_spr)).sum(axis=-1) - 1).tolist(),
            "nist_pmma_primary_mean_energy_error_kev": ((primary_shape - measured_primary) @ ENERGIES).tolist(),
            "no_scatter": metrics(reference_spr, measured, primary, primary),
            "stationary_90_mm": metrics(reference_spr, measured, primary, fixed),
            "path_adaptive": metrics(reference_spr, measured, primary, adaptive),
            "effective_attenuation_mm_inv": effective_mu.tolist(),
            "effective_attenuation_models": effective_results,
            "count_rate_validation": flux_results,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--flux-data", type=Path, default=FLUX_DATA)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--figures", type=Path, nargs=2, metavar=("FIG2_JPG", "FIG3_JPG"),
                        help="Re-digitize the archived figures instead of using the supplied measurements")
    parser.add_argument("--write-dataset", type=Path, help="Save the digitized measurement fixture as JSON")
    parser.add_argument("--output", type=Path, help="Also save the diagnostic report as JSON")
    args = parser.parse_args()
    if args.write_dataset is not None and args.figures is None:
        parser.error("--write-dataset requires --figures")
    data = digitize(*args.figures) if args.figures is not None else json.loads(args.data.read_text(encoding="utf-8"))
    if args.write_dataset is not None:
        args.write_dataset.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    with torch.no_grad():
        text = json.dumps(validate(data, flux_path=args.flux_data, device=args.device), indent=2, allow_nan=False)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
