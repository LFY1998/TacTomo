"""Validate count-rate loss against the raw-readout curves in Sabounchi et al., Fig. 7."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    ParallelBeamGeometry,
    PhotonCountingDetector,
    PulsePileup,
    SpectralCT,
    XRaySpectrum,
    fit_photon_counting_rate,
)


DATA_FILE = Path(__file__).with_name("data") / "sabounchi_pcct_flux.json"
TRAINING_CURRENTS_MA = (20, 32, 63, 100)
PIXEL_AREA_MM2 = 0.1**2
EXPOSURE_TIME_S = 0.005


def _axis_value(mapping, position):
    (first_y, first_value), (second_y, second_value) = mapping
    return first_value + (np.asarray(position) - first_y) * (second_value - first_value) / (second_y - first_y)


def read_conditions(data_path=DATA_FILE):
    """Convert plotted coordinates to a count-density sweep for each slab and grid."""
    data = json.loads(Path(data_path).read_text(encoding="utf-8"))
    conditions = {}
    for scan in data["conditions"]:
        current = np.array(scan["current_ma"], dtype=np.float64)
        count_axis = data["absolute_axis_calibration"][scan["counts_panel"]]
        reference = _axis_value(count_axis, scan["ideal_y_at_125_ma_px"]) * current / 125
        loss = None
        if "observed_loss_y_px" in scan:
            loss_axis = data["loss_axis_calibration"][scan["loss_panel"]]
            loss = _axis_value(loss_axis, scan["observed_loss_y_px"])
        if "observed_rate_y_px" in scan:
            observed = _axis_value(count_axis, scan["observed_rate_y_px"])
        else:
            observed = reference * (1 - loss)
        conditions[(scan["thickness_mm"], scan["grid"])] = {
            "current_ma": current,
            "observed_hz_mm2": observed,
            "linear_proxy_hz_mm2": reference,
            "observed_loss_fraction": loss,
        }
    return conditions


def calibrate_open_beam(conditions):
    """Fit unit-gain effective dead time on air without the grid at four currents."""
    air = conditions[(0, False)]
    train = np.isin(air["current_ma"], TRAINING_CURRENTS_MA)
    proxy = air["linear_proxy_hz_mm2"] * PIXEL_AREA_MM2
    return fit_photon_counting_rate(
        proxy[train],
        air["observed_hz_mm2"][train] * PIXEL_AREA_MM2 * EXPOSURE_TIME_S,
        EXPOSURE_TIME_S,
        gain=1.0,
        # Equal weight per fractional-loss residual, with the published proxy as scale.
        sample_weights=(proxy[train] / proxy[train].max()) ** -2,
    )


def _paralyzable_reference(conditions):
    """Fit a rate-only comparator using the same air currents and loss objective."""
    air = conditions[(0, False)]
    train = np.isin(air["current_ma"], TRAINING_CURRENTS_MA)
    proxy = air["linear_proxy_hz_mm2"][train] * PIXEL_AREA_MM2
    live = air["observed_hz_mm2"][train] / air["linear_proxy_hz_mm2"][train]
    individual = -np.log(live) / proxy
    candidates = np.linspace(min(individual), max(individual), 8193)
    return float(candidates[np.argmin(np.mean((np.exp(-np.outer(candidates, proxy)) - live) ** 2, axis=1))])


def runtime_count_density(rate_proxy_hz_mm2, calibration, *, device="cpu"):
    """Evaluate fixed-dead-time readout with one threshold and no energy summation."""
    input_rate = torch.as_tensor(rate_proxy_hz_mm2 * PIXEL_AREA_MM2, dtype=torch.float64)
    equivalent_counts = input_rate * EXPOSURE_TIME_S
    scanner = SpectralCT(
        ParallelBeamGeometry(1, 2, 1),
        spectrum=XRaySpectrum(torch.tensor([50.0]), equivalent_counts[:, None]),
        attenuation_mm_inv=torch.tensor([[0.0]]),
        detector=PhotonCountingDetector(
            pileup=PulsePileup(
                dead_time_s=calibration.dead_time_s,
                exposure_time_s=EXPOSURE_TIME_S,
                energy_thresholds_kev=(25.0,),
                integration_time_s=0.0,
            ),
            gain=calibration.gain,
        ),
        execution=ExecutionConfig(device=device),
    )
    predicted = scanner.air_scan().flatten().cpu().to(torch.float64)
    torch.testing.assert_close(predicted, calibration.predict_mean(input_rate, EXPOSURE_TIME_S), rtol=3e-7, atol=1e-6)
    return predicted.numpy() / (EXPOSURE_TIME_S * PIXEL_AREA_MM2)


def _metrics(reference, observed, predicted, observed_loss):
    result = {
        "rmse_count_density_hz_mm2": float(np.sqrt(np.mean((predicted - observed) ** 2))),
        "relative_l2_count_density_percent": float(100 * np.linalg.norm(predicted - observed) / np.linalg.norm(observed)),
        "count_density_125_ma_hz_mm2": float(predicted[-1]),
    }
    if observed_loss is not None:
        loss = 1 - predicted / reference
        result.update(
            rmse_loss_percentage_points=float(100 * np.sqrt(np.mean((loss - observed_loss) ** 2))),
            loss_125_ma_percent=float(100 * loss[-1]),
        )
    return result


def validate(data_path=DATA_FILE, *, device="cpu"):
    conditions = read_conditions(data_path)
    fitted = calibrate_open_beam(conditions)
    reference_tau = _paralyzable_reference(conditions)
    report = {
        "source": "https://doi.org/10.1002/mp.70389",
        "device": str(device),
        "air_without_grid_training_currents_ma": list(TRAINING_CURRENTS_MA),
        "effective_nonparalyzable_dead_time_us": fitted.dead_time_s * 1e6,
        "effective_paralyzable_reference_dead_time_us": reference_tau * 1e6,
        "normalization_interval_s": EXPOSURE_TIME_S,
        "nominal_pixel_area_mm2": PIXEL_AREA_MM2,
        "results": [],
    }
    for (thickness, grid), row in conditions.items():
        current = row["current_ma"]
        heldout = current >= 9
        if thickness == 0 and not grid:
            heldout &= ~np.isin(current, TRAINING_CURRENTS_MA)
        expected = row["linear_proxy_hz_mm2"][heldout]
        measured = row["observed_hz_mm2"][heldout]
        measured_loss = None if row["observed_loss_fraction"] is None else row["observed_loss_fraction"][heldout]
        predicted = {
            "linear_reference": expected,
            "tactomo_nonparalyzable": runtime_count_density(expected, fitted, device=device),
            "paralyzable_reference": expected * np.exp(-(expected * PIXEL_AREA_MM2) * reference_tau),
        }
        report["results"].append({
            "acrylic_thickness_mm": thickness,
            "grid": grid,
            "heldout_current_ma": current[heldout].tolist(),
            "measured_count_density_125_ma_hz_mm2": float(measured[-1]),
            "measured_loss_125_ma_percent": None if measured_loss is None else float(100 * measured_loss[-1]),
            "models": {key: _metrics(expected, measured, value, measured_loss) for key, value in predicted.items()},
        })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_FILE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    serialized = json.dumps(validate(options.data, device=options.device), indent=2, allow_nan=False)
    if options.output is not None:
        options.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
