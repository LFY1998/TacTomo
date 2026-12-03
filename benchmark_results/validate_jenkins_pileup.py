"""Check spectral bin migration on five measured DxRay open-beam count rates."""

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


DATA_FILE = Path(__file__).with_name("data") / "jenkins_pcct_flux.json"


def _axis_value(mapping, position):
    (first_px, first_value), (second_px, second_value) = mapping
    return first_value + (np.asarray(position) - first_px) * (second_value - first_value) / (second_px - first_px)


def _channel_spectrum(input_rate, exposures, spectrum, energy, thresholds, dead_time, integration_time, device):
    scanner = SpectralCT(
        ParallelBeamGeometry(1, 2, 1),
        spectrum=XRaySpectrum(torch.from_numpy(energy), torch.from_numpy(input_rate[:, None] * exposures[:, None] * spectrum)),
        attenuation_mm_inv=torch.zeros(1, len(energy)),
        detector=PhotonCountingDetector(pileup=PulsePileup(
            dead_time_s=dead_time,
            exposure_time_s=tuple(exposures),
            energy_thresholds_kev=thresholds,
            integration_time_s=integration_time,
        )),
        execution=ExecutionConfig(device=device),
    )
    counts = scanner.air_scan().reshape(len(input_rate), len(thresholds)).cpu().numpy().astype(np.float64)
    return counts / exposures[:, None]


def _shares(channel_rates):
    return channel_rates / channel_rates.sum(axis=1, keepdims=True)


def validate(data_path=DATA_FILE, *, device="cpu"):
    data = json.loads(Path(data_path).read_text(encoding="utf-8"))
    incident = _axis_value(data["incident_rate_axis_x"], data["total_marker_x_px"])
    total = _axis_value(data["total_rate_axis_y"], data["total_marker_y_px"])
    channels = _axis_value(data["energy_bin_rate_axis_y"], data["channel_marker_y_px"])
    current = np.array(data["tube_current_ma"], dtype=np.float64)
    exposures = data["tube_current_time_product_mas"] / current
    nominal_edges = tuple(data["nominal_energy_bin_edges_kev"])
    widths = np.diff(nominal_edges)
    energy = np.arange(nominal_edges[0], nominal_edges[-1])
    # Two lowest-current acquisitions set the effective low-rate mark distribution.
    # Only the band masses are observed, so use a uniform mark density inside each band.
    marks = np.mean(_shares(channels[:2]), axis=0)
    energy_weights = np.repeat(marks / widths, widths)
    training = slice(None, 3)
    heldout = slice(3, None)
    calibration = fit_photon_counting_rate(
        incident[training], total[training] * exposures[training], exposures[training],
        gain=1, sample_weights=(incident[training] * exposures[training]) ** -2,
    )
    tau = calibration.dead_time_s

    def predict(integration_time, use_dead_time=True):
        return _channel_spectrum(
            incident, exposures, energy_weights, energy, nominal_edges[:-1],
            tau if use_dead_time else 0.0, integration_time, device,
        )

    observed_shares = _shares(channels)
    candidates = np.linspace(0, tau, 41)
    selected = float(min(candidates, key=lambda time: np.mean(
        (_shares(predict(float(time))[training]) - observed_shares[training]) ** 2,
    )))
    predicted = predict(selected)
    baseline = predict(0.0, use_dead_time=False)
    torch.testing.assert_close(
        torch.from_numpy(predicted.sum(axis=1) * exposures),
        calibration.predict_mean(incident, exposures), rtol=1e-6, atol=1e-3,
    )

    def metrics(rate):
        # The two plotted panels disagree in absolute counts. Compare the
        # normalized spectra and the independently plotted total separately.
        share_rmse = np.sqrt(np.mean((_shares(rate)[heldout] - observed_shares[heldout]) ** 2))
        total_rmse = np.sqrt(np.mean(((rate.sum(axis=1) - total) / incident)[heldout] ** 2))
        return {
            "heldout_bin_share_rmse_percentage_points": float(100 * share_rmse),
            "heldout_total_loss_rmse_percentage_points": float(100 * total_rmse),
            "heldout_bin_share_percent": (100 * _shares(rate)[heldout]).tolist(),
            "heldout_total_loss_percent": (100 * (1 - rate.sum(axis=1) / incident)[heldout]).tolist(),
        }

    return {
        "source": data["doi"],
        "device": str(device),
        "training_current_ma": current[training].tolist(),
        "heldout_current_ma": current[heldout].tolist(),
        "input_incident_rate_hz_pixel": incident.tolist(),
        "nominal_bin_edges_kev": list(nominal_edges),
        "effective_dead_time_us": tau * 1e6,
        "preferred_summing_window_us_on_41_point_grid": selected * 1e6,
        "low_current_effective_bin_shares_percent": (100 * marks).tolist(),
        "observed_heldout_bin_share_percent": (100 * observed_shares[heldout]).tolist(),
        "observed_heldout_total_loss_percent": (100 * (1 - total[heldout] / incident[heldout])).tolist(),
        "channel_sum_vs_total_count_disagreement_percent": (100 * (channels.sum(axis=1) / total - 1)).tolist(),
        "no_pileup_reference": metrics(baseline),
        "tactomo_nonparalyzable": metrics(predicted),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_FILE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = json.dumps(validate(args.data, device=args.device), indent=2, allow_nan=False)
    if args.output is not None:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
