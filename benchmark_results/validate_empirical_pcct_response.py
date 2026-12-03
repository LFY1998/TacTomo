"""Validate empirical rate tables on Jenkins and Sabounchi open-beam measurements.

Jenkins provides four-window spectral shares and an independently plotted
total count rate for a fixed open-beam spectrum. Sabounchi uses another
detector with only a total count measurement in this experiment. The same
throughput functional form is fitted independently on the two instruments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import ParallelBeamGeometry, PhotonCountingDetector, RateDependentResponse, SpectralCT, XRaySpectrum

if __package__:
    from . import validate_jenkins_pileup as jenkins
    from . import validate_sabounchi_pileup as sabounchi
else:
    import validate_jenkins_pileup as jenkins
    import validate_sabounchi_pileup as sabounchi


def _fit_loss_odds(incident, measured):
    """Fit a one-coefficient reciprocal efficiency with zero loss at zero rate."""
    scale = float(incident.max())
    squared_rate = (incident / scale) ** 2
    loss_odds = incident / measured - 1
    coefficient = max(0.0, float((squared_rate @ loss_odds) / (squared_rate @ squared_rate)))
    return scale, coefficient


def _project_probability_simplex(values):
    """Preserve nonnegative, normalized shares across the forecast rate interval."""
    ordered = np.sort(values, axis=1)[:, ::-1]
    offsets = (ordered.cumsum(axis=1) - 1) / np.arange(1, values.shape[1] + 1)
    last_active = (ordered > offsets).sum(axis=1) - 1
    shift = offsets[np.arange(len(values)), last_active, None]
    return np.maximum(0, values - shift)


def _runtime_rates(incident, exposures, knots, probability, *, device):
    # A single effective incident column represents this fixed open-beam
    # spectrum. The energy label is bookkeeping for the projection engine.
    scanner = SpectralCT(
        ParallelBeamGeometry(1, 2, 1),
        spectrum=XRaySpectrum(torch.tensor([50.0]), torch.from_numpy((incident * exposures)[:, None])),
        attenuation_mm_inv=torch.tensor([[0.0]]),
        detector=PhotonCountingDetector(rate_response=RateDependentResponse(
            rate_knots_hz=torch.from_numpy(knots),
            response=torch.from_numpy(probability[:, :, None]),
            exposure_time_s=tuple(exposures),
            dead_time_s=0.0,
        )),
        execution=ExecutionConfig(device=device),
    )
    rates = scanner.air_scan().reshape(len(incident), probability.shape[1]).cpu().numpy().astype(np.float64)
    rates /= exposures[:, None]
    reference_probability = np.stack([np.interp(incident, knots, p) for p in probability.T], axis=1)
    np.testing.assert_allclose(rates / incident[:, None], reference_probability, rtol=1e-6, atol=1e-7)
    return rates


def _fractional_loss_rmse(incident, observed, predicted):
    return float(100 * np.sqrt(np.mean(((observed - predicted) / incident) ** 2)))


def _fit_jenkins(data_path, device):
    data = json.loads(Path(data_path).read_text(encoding="utf-8"))
    incident = jenkins._axis_value(data["incident_rate_axis_x"], data["total_marker_x_px"])
    total = jenkins._axis_value(data["total_rate_axis_y"], data["total_marker_y_px"])
    observed = jenkins._shares(jenkins._axis_value(data["energy_bin_rate_axis_y"], data["channel_marker_y_px"]))
    current = np.asarray(data["tube_current_ma"], dtype=np.float64)
    exposures = data["tube_current_time_product_mas"] / current
    training, heldout = slice(0, 3), slice(3, None)

    scale, coefficient = _fit_loss_odds(incident[training], total[training])
    normalized_knots = np.linspace(0, 2, 65)
    knots = normalized_knots * scale
    share_design = np.column_stack((np.ones(len(incident[training])), incident[training] / scale))
    intercept_and_slope = np.linalg.lstsq(share_design, observed[training], rcond=None)[0]
    fitted_shares = _project_probability_simplex(np.column_stack((np.ones_like(knots), normalized_knots)) @ intercept_and_slope)
    efficiency = 1 / (1 + coefficient * normalized_knots**2)
    forecast = _runtime_rates(incident, exposures, knots, fitted_shares * efficiency[:, None], device=device)

    measured_efficiency = np.clip(total[training] / incident[training], 0, 1)
    measured_table = observed[training] * measured_efficiency[:, None]
    clamp = _runtime_rates(incident, exposures, incident[training], measured_table, device=device)

    def metrics(prediction):
        shares = jenkins._shares(prediction[heldout])
        predicted_total = prediction[heldout].sum(axis=1)
        return {
            "heldout_bin_share_rmse_percentage_points": float(100 * np.sqrt(np.mean((shares - observed[heldout]) ** 2))),
            "heldout_total_loss_rmse_percentage_points": _fractional_loss_rmse(incident[heldout], total[heldout], predicted_total),
            "heldout_bin_share_percent": (100 * shares).tolist(),
            "heldout_total_loss_percent": (100 * (1 - predicted_total / incident[heldout])).tolist(),
        }

    physical = jenkins.validate(data_path, device=device)
    return {
        "source": data["doi"],
        "training_current_ma": current[training].tolist(),
        "heldout_current_ma": current[heldout].tolist(),
        "training_rates_hz_pixel": incident[training].tolist(),
        "heldout_rates_hz_pixel": incident[heldout].tolist(),
        "heldout_measured_bin_share_percent": (100 * observed[heldout]).tolist(),
        "heldout_measured_total_loss_percent": (100 * (1 - total[heldout] / incident[heldout])).tolist(),
        "forecast_rate_table_range_hz_pixel": knots[[0, -1]].tolist(),
        "heldout_above_forecast_table_range": (incident[heldout] > knots[-1]).tolist(),
        "quadratic_loss_odds_at_largest_training_rate": coefficient,
        "share_intercept_and_normalized_rate_slope": intercept_and_slope.tolist(),
        "physical_nonparalyzable": physical["tactomo_nonparalyzable"],
        "measured_range_endpoint_clamp": metrics(clamp),
        "constrained_forecast_table": metrics(forecast),
        "scope": (
            "Exploratory comparison of functional forms for a fixed incident spectrum, with coefficients fitted only "
            "on the three lowest currents. The table reflects a modeled extension to twice the highest training rate. "
            "The data identify four aggregate shares and total efficiency for that spectrum. Energy-resolved "
            "response columns for a changing spectrum and high-rate count covariance require separate measurements. "
            "The original plot panels report different absolute counts, so total loss and spectral shares are scored separately. "
            "The measured-range table caps the first observed total-to-incident ratio at one."
        ),
    }


def _fit_sabounchi(device):
    conditions = sabounchi.read_conditions()
    air = conditions[(0, False)]
    train = np.isin(air["current_ma"], sabounchi.TRAINING_CURRENTS_MA)
    pixel_area = sabounchi.PIXEL_AREA_MM2
    scale, coefficient = _fit_loss_odds(air["linear_proxy_hz_mm2"][train] * pixel_area, air["observed_hz_mm2"][train] * pixel_area)
    normalized_knots = np.linspace(0, 2, 65)
    knots = normalized_knots * scale
    efficiency = 1 / (1 + coefficient * normalized_knots**2)
    fixed = sabounchi.calibrate_open_beam(conditions)
    paralyzable = sabounchi._paralyzable_reference(conditions)
    results = []
    for (thickness, grid), case in conditions.items():
        heldout = case["current_ma"] >= 9
        if thickness == 0 and not grid:
            heldout &= ~train
        current = case["current_ma"][heldout]
        reference = case["linear_proxy_hz_mm2"][heldout] * pixel_area
        observed = case["observed_hz_mm2"][heldout] * pixel_area
        exposures = np.full_like(reference, sabounchi.EXPOSURE_TIME_S)
        predicted = {
            "empirical": _runtime_rates(reference, exposures, knots, efficiency[:, None], device=device)[:, 0],
            "fixed_nonparalyzable": reference / (1 + fixed.dead_time_s * reference),
            "paralyzable_mean": reference * np.exp(-paralyzable * reference),
        }
        result = {
            "acrylic_thickness_mm": thickness,
            "grid": grid,
            "heldout_current_ma": current.tolist(),
            "count_rate_model_relative_l2_percent": {
                name: float(100 * np.linalg.norm(rate - observed) / np.linalg.norm(observed))
                for name, rate in predicted.items()
            },
        }
        if case["observed_loss_fraction"] is not None:
            result["loss_rmse_percentage_points"] = {
                name: _fractional_loss_rmse(reference, observed, rate) for name, rate in predicted.items()
            }
        results.append(result)
    return {
        "source": "https://doi.org/10.1002/mp.70389",
        "calibration_open_beam_currents_ma": list(sabounchi.TRAINING_CURRENTS_MA),
        "quadratic_loss_odds_at_largest_training_rate": coefficient,
        "training_rate_range_hz_pixel": (air["linear_proxy_hz_mm2"][train][[0, -1]] * pixel_area).tolist(),
        "forecast_rate_table_range_hz_pixel": knots[[0, -1]].tolist(),
        "heldout_cases": results,
        "scope": (
            "Same functional form fitted independently on this detector. Incident rates are published linear "
            "proxies normalized by nominal pixel area. Only total counts above the reported threshold are tested. "
            "Count loss for the thickest slabs is comparable with the precision of plot digitization."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jenkins-data", type=Path, default=jenkins.DATA_FILE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {
        "device": args.device,
        "jenkins_open_beam": _fit_jenkins(args.jenkins_data, args.device),
        "sabounchi_independent_detector_total_counts": _fit_sabounchi(args.device),
    }
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
