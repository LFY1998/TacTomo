"""Check a scaled Poisson variance model on held-out DTU detector flat frames."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def flat_noise_statistics(flat: np.ndarray, channels: np.ndarray) -> dict:
    """Calibrate the proportionality of variance to mean on half the exposures."""
    if (
        channels.ndim != 1 or not channels.size or channels.dtype.kind not in "iu"
        or np.unique(channels).size != channels.size or np.any((channels < 1) | (channels > 128))
    ):
        raise ValueError("channels must contain distinct one-based DTU bin IDs from 1 to 128")
    if flat.ndim != 3 or flat.shape != (channels.size, 100, 640):
        raise ValueError("flat must have shape (E, 100, 640) and match channels")
    if flat.dtype.kind not in "fiu" or not np.isfinite(flat).all() or np.any(flat < 0):
        raise ValueError("flat must contain finite nonnegative readouts")
    calibration, evaluation = np.split(flat.astype(np.float64, copy=False), 2, axis=1)
    calibration_mean = calibration.mean(axis=1)
    evaluation_mean = evaluation.mean(axis=1)
    evaluation_variance = evaluation.var(axis=1, ddof=1)
    if np.min(calibration_mean) <= 0 or np.min(evaluation_variance) <= 0:
        raise ValueError("Every pixel must have a positive flat mean and evaluation variance")
    scale = calibration.var(axis=1, ddof=1).sum() / calibration_mean.sum()
    standardized = (evaluation - evaluation_mean[:, None, :]) / np.sqrt(evaluation_variance[:, None, :])
    correlations = standardized.reshape(channels.size, -1)
    correlations = correlations @ correlations.T / (640 * (evaluation.shape[1] - 1))
    by_channel = {}
    for index, channel in enumerate(channels):
        measured = evaluation_variance[index]
        expected = evaluation_mean[index] * scale
        relative_error = (expected - measured) / measured
        by_channel[str(channel)] = {
            "median_mean_readout": float(np.median(evaluation_mean[index])),
            "observed_variance_over_mean_pooled": float(measured.sum() / evaluation_mean[index].sum()),
            "predicted_over_observed_variance_pooled": float(expected.sum() / measured.sum()),
            "median_absolute_relative_variance_error": float(np.median(np.abs(relative_error))),
        }
    return {
        "dataset_doi": "https://doi.org/10.5281/zenodo.4482071",
        "channel_ids": channels.tolist(),
        "calibration_frames": [1, 50],
        "evaluation_frames": [51, 100],
        "effective_readout_scale": float(scale),
        "evaluation_interchannel_correlation": correlations.tolist(),
        "channels": by_channel,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ from extract_dtu_pcct.py")
    parser.add_argument("--output", type=Path, help="Also write the JSON report here")
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as arrays:
        report = flat_noise_statistics(arrays["flat"], arrays["channels"])
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
