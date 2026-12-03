"""Test simulated channel RF against the original PICMUS Field II wire data.

    python benchmark_results/validate_ultrasound_field_ii.py --archive archive_to_download.zip

Only the zero-angle, central-receiver echo at (0, 30) mm supplies the pulse.
Every other isolated echo is withheld. The comparison uses normalized RF
shape and timing because the two simulators have different gain models.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ultrasound import PlaneWaveGeometry, PlaneWaveUltrasound
from validate_ultrasound_picmus import ARCHIVE_URL, GROUP


FOLDER = "database/simulation/resolution_distorsion"
RF = f"{FOLDER}/resolution_distorsion_simu_dataset_rf.hdf5"
PHANTOM = f"{FOLDER}/resolution_distorsion_simu_phantom.hdf5"
TRANSMITS = (0, 18, 37, 56, 74)
RECEIVERS = (14, 34, 63, 93, 113)
MIN_ISOLATION_SAMPLES = 29


def arrival_samples(targets, angles, receivers, fs, c, initial_time):
    unit_vectors = np.column_stack((np.sin(angles), np.cos(angles)))
    transmit = unit_vectors @ targets.T
    receive = np.linalg.norm(receivers[:, None, :] - targets, axis=-1)
    return ((transmit[:, None] + receive[None]) / c - initial_time) * fs


def waveform_metrics(predicted, observed, start):
    shifts = np.arange(-3, 4)
    windows = observed[start + shifts[:, None] + np.arange(predicted.size)]
    correlations = (windows @ predicted) / (np.linalg.norm(windows, axis=-1) * np.linalg.norm(predicted))
    maximum = int(np.argmax(correlations))
    shift = float(shifts[maximum])
    if 0 < maximum < len(shifts) - 1:
        left, center, right = correlations[maximum - 1:maximum + 2]
        if center > (left + right) / 2:
            shift += (left - right) / (2 * (left - 2 * center + right))
    return float(correlations[3]), shift


def summary(results):
    samples = np.array([row["residual_ns"] for row in results])
    correlations = np.array([row["signed_rf_correlation"] for row in results])
    return {
        "n_echoes": len(results),
        "arrival_rmse_ns": float(np.sqrt(np.mean(samples**2))),
        "arrival_median_absolute_error_ns": float(np.median(np.abs(samples))),
        "signed_rf_median_correlation": float(np.median(correlations)),
        "signed_rf_min_correlation": float(np.min(correlations)),
    }


@torch.inference_mode()
def evaluate(root, device):
    import h5py

    with h5py.File(root / PHANTOM) as source:
        targets = source[GROUP]["scatterers_positions"][[0, 2], :].T.astype(np.float64)
    with h5py.File(root / RF) as source:
        group = source[GROUP]
        fs = float(group["sampling_frequency"][0])
        c = float(group["sound_speed"][0])
        initial_time = float(group["initial_time"][0])
        angles = group["angles"][list(TRANSMITS)].astype(np.float64)
        receivers = group["probe_geometry"][[0, 2], :].T[list(RECEIVERS)].astype(np.float64)
        data = np.stack([group["data/real"][tx, list(RECEIVERS)] for tx in TRANSMITS]).astype(np.float64)
    n_tx, n_rx, n_samples = data.shape
    arrivals = arrival_samples(targets, angles, receivers, fs, c, initial_time)

    calibration_target, = np.flatnonzero(np.isclose(targets[:, 0], 0) & np.isclose(targets[:, 1], 0.030))
    calibration_tx, calibration_rx = TRANSMITS.index(37), RECEIVERS.index(63)
    calibration_sample = arrivals[calibration_tx, calibration_rx, calibration_target]
    first_sample = int(np.floor(calibration_sample)) - 8
    pulse = data[calibration_tx, calibration_rx, first_sample:first_sample + 27].copy()
    pulse /= np.linalg.norm(pulse)
    pulse_start = (first_sample - calibration_sample) / fs

    execution = ExecutionConfig(device=device)
    reflectivity = torch.ones((1, 1), device=device)
    results = []
    overlap = 0
    for j, (x, z) in enumerate(targets):
        geometry = PlaneWaveGeometry(
            image_shape=(1, 1), pixel_spacing=(1e-3, 1e-3), image_origin=(x, z),
            transmit_angles=angles, receive_positions=receivers, sample_rate=fs,
            n_samples=n_samples, sound_speed=c, time_origin=initial_time,
        )
        system = PlaneWaveUltrasound(geometry, pulse, pulse_start=pulse_start, layout="HW", execution=execution)
        predicted = system.simulate(reflectivity).double().cpu().numpy()
        nearby = np.delete(arrivals, j, axis=-1)
        for t in range(n_tx):
            for r in range(n_rx):
                if (t, r, j) == (calibration_tx, calibration_rx, calibration_target):
                    continue
                arrival = arrivals[t, r, j]
                if np.min(np.abs(nearby[t, r] - arrival)) < MIN_ISOLATION_SAMPLES:
                    overlap += 1
                    continue
                start = int(np.floor(arrival)) - 5
                zero, lag = waveform_metrics(predicted[t, r, start:start + 22], data[t, r], start)
                rx_x, rx_z = receivers[r]
                results.append({
                    "wire_xz_mm": [1e3 * x, 1e3 * z],
                    "transmit_index": TRANSMITS[t],
                    "receive_index": RECEIVERS[r],
                    "receive_angle_deg": float(np.rad2deg(np.arctan2(x - rx_x, z - rx_z))),
                    "signed_rf_correlation": zero,
                    "residual_ns": lag * 1e9 / fs,
                })
    return {
        "source_archive": ARCHIVE_URL,
        "device": device,
        "source": "PICMUS resolution distortion, Field II numerical RF",
        "sampling_frequency_hz": fs,
        "calibration": {"wire_xz_mm": [0, 30], "transmit_index": 37, "receive_index": 63,
                        "pulse_start_s": pulse_start, "pulse_samples": len(pulse)},
        "isolation_samples": MIN_ISOLATION_SAMPLES,
        "overlapping_echoes_excluded": overlap,
        "held_out": summary(results),
        "held_out_within_25_deg": summary([row for row in results if abs(row["receive_angle_deg"]) <= 25]),
        "echoes": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--data-root", type=Path, help="Extracted archive_to_download directory.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.archive:
        with TemporaryDirectory(prefix="tactomo-field-ii-") as share, ZipFile(args.archive) as archive:
            for name in (RF, PHANTOM):
                archive.extract(f"archive_to_download/{name}", share)
            report = evaluate(Path(share) / "archive_to_download", args.device)
    else:
        report = evaluate(args.data_root, args.device)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
