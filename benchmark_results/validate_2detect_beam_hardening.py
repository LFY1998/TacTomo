#!/usr/bin/env python3
"""Validate paired filtered/unfiltered transfer on measured 2DeteCT slice 4531.

The same pinned archive used by validate_2detect_raw.py contains both acquisitions.
Install SciPy for the fit and Matplotlib for optional --figure output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    CTSimulator, EnergyIntegratingDetector, FBPConfig, FlatFieldCalibration, SpectralCT, XRaySpectrum,
)
from validate_2detect_raw import (
    ARCHIVE_SHA256, ARCHIVE_URL, DATASET, DETECTORS, FOV_MM, PAPER, PROJECTIONS, REFERENCE_SIZE, SLICE,
    align_reference, calibrate, geometry, heldout_metrics, image_metrics, read_tiff,
)


WATER_TABLE = "https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/water.html"
WATER_ENERGY_KEV = np.array([20.0, 50.0])
WATER_ATTENUATION_MM_INV = np.array([0.08096, 0.02269])  # NIST cm²/g at 1 g/cm³, converted to mm⁻¹.
MIN_HARD_LOG = 0.03
THIN_QUANTILE = 0.15
THICK_QUANTILE = 0.85
MAX_EQUIVALENT_MM = 300.0
TABLE_SIZE = 4097
ACQUISITIONS = {
    2: {"tube_voltage_kv": 90, "tube_power_w": 90, "added_filter_mm": {"Sn": 0.1, "Cu": 0.2, "Al": 0.5}},
    3: {"tube_voltage_kv": 60, "tube_power_w": 60, "added_filter_mm": {}},
}


def read_modes(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("The ZIP checksum differs from the pinned 2DeteCT slice 4531 mirror")
    modes = []
    with ZipFile(path) as archive:
        for mode in (2, 3):
            prefix = f"2DeteCT_slices4001-5000/{SLICE}/mode{mode}"
            raw_fields = {}
            sensor_range = {}
            for name in ("sinogram", "dark", "flat1", "flat2"):
                rows = PROJECTIONS + 1 if name == "sinogram" else 1
                native = read_tiff(archive, f"{prefix}/{name}.tif", shape=(rows, 2 * DETECTORS), dtype=np.uint16)
                if name == "sinogram":
                    exposed = native[:PROJECTIONS]
                    sensor_range = {
                        "max_native_uint16_value": int(np.max(exposed)),
                        "native_samples_at_uint16_upper_rail": int(np.count_nonzero(exposed == 65535)),
                    }
                raw_fields[name] = native.reshape(rows, DETECTORS, 2).sum(-1, dtype=np.float32)[:PROJECTIONS, ::-1].copy()
            calibrated = calibrate(raw_fields)
            calibrated["raw_statistics"].update(sensor_range)
            outer = np.r_[0:32, DETECTORS - 32:DETECTORS]
            transmission = np.exp(-calibrated["line"][:, outer])
            calibrated["raw_statistics"]["outer_detector_adjacent_view_transmission_rms_pp"] = float(
                100 * np.sqrt(np.mean(np.diff(transmission.astype(np.float64), axis=0)**2)),
            )
            modes.append(calibrated)
        reference = read_tiff(
            archive, f"2DeteCT_slices4001-5000_RecSeg/{SLICE}/mode2/reconstruction.tif",
            shape=(REFERENCE_SIZE, REFERENCE_SIZE), dtype=np.float32,
        )
    return modes[0], modes[1], reference


def view_partitions(count):
    spacing, remainder = divmod(PROJECTIONS, count)
    if remainder or spacing < 3:
        raise ValueError("Views per partition must divide 3600 and leave three distinct angular phases")
    return tuple(slice(index, PROJECTIONS, spacing) for index in (0, spacing // 3, 3 * spacing // 4))


def registration_check(hard, soft, calibration):
    first = np.arange(calibration.start, calibration.stop, calibration.step)
    first_profile, second_profile = (
        np.gradient(gaussian_filter1d(acquisition["line"], sigma=1, axis=-1), axis=-1)
        for acquisition in (hard, soft)
    )
    anchor = first_profile[first, 40:-40].ravel()

    def agreement(view_shift, detector_shift):
        views = (first + view_shift) % PROJECTIONS
        window = slice(40 + detector_shift, DETECTORS - 40 + detector_shift)
        return float(np.corrcoef(anchor, second_profile[views, window].ravel())[0, 1])

    candidates = [(agreement(view, detector), view, detector) for view in range(-5, 6) for detector in range(-5, 6)]
    score, view, detector = max(candidates)
    return {
        "zero_shift_detector_derivative_correlation": agreement(0, 0),
        "best_integer_shift_add_to_mode3_views_and_detector_bins": [view, detector],
        "best_calibration_correlation": score,
        "applied_shift": [0, 0],
    }


def water_transfer(hard_line, low_energy_weight, scale):
    path = np.maximum(hard_line, 0) * scale
    low, high = WATER_ATTENUATION_MM_INV
    return low_energy_weight * np.exp(-low * path) + (1 - low_energy_weight) * np.exp(-high * path)


def fit_transfer(hard, soft, calibration):
    modelled = hard["line"][calibration]
    use = (modelled > MIN_HARD_LOG) & hard["valid"][calibration] & soft["valid"][calibration]
    hard_p = modelled[use].astype(np.float64)
    observed = np.exp(-soft["line"][calibration][use].astype(np.float64))
    mono = least_squares(lambda factor: np.exp(-factor * hard_p) - observed, (2.5,), bounds=(0.01, 20))
    poly = least_squares(
        lambda parameters: water_transfer(hard_p, *parameters) - observed,
        (0.5, 75), bounds=((0.0, 1.0), (1.0, 300.0)), x_scale=(1.0, 75.0),
    )
    if not mono.success or not poly.success:
        raise RuntimeError("The effective transmission fit did not converge")
    thin, thick = np.quantile(hard_p, (THIN_QUANTILE, THICK_QUANTILE))
    return float(mono.x[0]), tuple(map(float, poly.x)), (float(thin), float(thick))


def paired_metrics(hard, soft, views, predictions, thin, thick):
    hard_log, soft_log = hard["line"][views], soft["line"][views]
    valid = (hard_log > MIN_HARD_LOG) & hard["valid"][views] & soft["valid"][views]
    thick_rays = valid & (hard_log >= thick)
    thin_rays = valid & (hard_log <= thin)
    observed = np.exp(-soft_log.astype(np.float64))
    air = soft["flat"] - soft["dark"]

    def errors(predicted, selection):
        difference = predicted - observed
        return {
            "rays": int(selection.sum()),
            "transmission_rmse_pp": float(100 * np.sqrt(np.mean(difference[selection]**2))),
            "raw_rmse_binned_readout_units": float(np.sqrt(np.mean((difference * air)[selection]**2))),
        }

    return {
        "apparent_soft_to_hard_log_ratio_median_thin_thick": [
            float(np.median(soft_log[selection] / hard_log[selection])) for selection in (thin_rays, thick_rays)
        ],
        "models": {
            name: {"whole_object": errors(predicted, valid), "thick_subset": errors(predicted, thick_rays)}
            for name, predicted in predictions.items()
        },
    }


def equivalent_soft_lines(soft, train, scan_geometry, response, device):
    weight, scale = response
    readout_weights = np.array((weight, 1 - weight))
    detector = SpectralCT(
        scan_geometry,
        spectrum=XRaySpectrum(energy_kev=WATER_ENERGY_KEV, photons=(readout_weights / WATER_ENERGY_KEV)[None]),
        attenuation_mm_inv=WATER_ATTENUATION_MM_INV[None], detector=EnergyIntegratingDetector(),
        execution=ExecutionConfig(device=device),
    )

    def tensor(array):
        return torch.as_tensor(array, device=device)[None, None, None]

    measured = tensor(soft["raw"][train])
    flat = FlatFieldCalibration(flat=tensor(soft["flat"]), dark=tensor(soft["dark"]))
    path = detector.material_equivalent_paths(
        measured, material_index=0, max_path_mm=MAX_EQUIVALENT_MM, table_size=TABLE_SIZE, calibration=flat,
    )[0, 0, 0].cpu().numpy()
    lengths = np.linspace(0, MAX_EQUIVALENT_MM, TABLE_SIZE)
    table = np.exp(-lengths[:, None] * WATER_ATTENUATION_MM_INV) @ readout_weights
    transmission = (soft["raw"][train] - soft["dark"]) / (soft["flat"] - soft["dark"])
    independent = np.interp(-transmission, -table, lengths)
    np.testing.assert_allclose(path, independent, atol=1e-3, rtol=2e-6)
    return path / scale, {
        "smallest_transmission_at_300_mm": float(table[-1]),
        "train_rays_clamped_above_air_to_zero_path": int(np.count_nonzero(transmission > 1)),
        "train_rays_clamped_at_maximum_path": int(np.count_nonzero(transmission < table[-1])),
        "max_absolute_vs_independent_numpy_lookup_mm": float(np.abs(path - independent).max()),
    }


@torch.inference_mode()
def validate(path, *, views, image_size, device):
    hard, soft, reference = read_modes(path)
    calibration, train, test = view_partitions(views)
    alignment = registration_check(hard, soft, calibration)
    factor, response, (thin, thick) = fit_transfer(hard, soft, calibration)

    def mono_transfer(hard_line):
        return np.exp(-np.maximum(hard_line, 0) * factor)

    def poly_transfer(hard_line):
        return water_transfer(hard_line, *response)

    predictions = {}
    paired = {}
    for label, partition in (("calibration", calibration), ("heldout", test)):
        calibrated_log = hard["line"][partition].astype(np.float64)
        predictions[label] = {"mono": mono_transfer(calibrated_log), "poly": poly_transfer(calibrated_log)}
        paired[label] = paired_metrics(hard, soft, partition, predictions[label], thin, thick)

    fit_geometry = geometry(image_size, views, train.start)
    linearized, lookup = equivalent_soft_lines(soft, train, fit_geometry, response, device)
    execution = ExecutionConfig(device=device)
    recon = CTSimulator(fit_geometry, layout="HW", execution=execution, reconstruction=FBPConfig(filter_type="hann"))
    test_operator = CTSimulator(geometry(image_size, views, test.start), layout="HW", execution=execution)
    reference, roi = align_reference(reference, image_size)
    reconstructions = {
        "mode3_mono": (np.maximum(soft["line"][train], 0) / factor, mono_transfer),
        "mode3_poly": (linearized, poly_transfer),
        "mode2_matched_views": (np.maximum(hard["line"][train], 0), poly_transfer),
    }
    images = {}
    image_report = {}
    for label, (views_to_reconstruct, soft_forward) in reconstructions.items():
        image = recon.reconstruct(torch.as_tensor(views_to_reconstruct, dtype=torch.float32, device=device))
        images[label] = image.cpu().numpy()
        estimate = test_operator.project(image).cpu().numpy().astype(np.float64)
        image_report[label] = {
            "mode2_published_image": image_metrics(images[label], reference, roi),
            "heldout_mode2": heldout_metrics(estimate, hard, test),
            "heldout_mode3": heldout_metrics(-np.log(soft_forward(estimate)), soft, test),
        }

    report = {
        "dataset": DATASET, "paper": PAPER, "nist_water_coefficients": WATER_TABLE,
        "archive": ARCHIVE_URL, "archive_sha256": ARCHIVE_SHA256, "slice": SLICE,
        "device": str(torch.device(device)), "torch": torch.__version__,
        "image_shape_yx": [image_size, image_size], "views_per_partition": views,
        "acquisitions": ACQUISITIONS, "exposure_time_per_view_ms": 50,
        "calibration": {"mode2": hard["raw_statistics"], "mode3": soft["raw_statistics"]},
        "alignment": alignment,
        "zero_based_acquisition_indices": {
            label: list(range(partition.start, partition.stop, partition.step))
            for label, partition in (("calibration", calibration), ("reconstruction", train), ("heldout", test))
        },
        "transfer_fit": {
            "mono_hard_to_soft_log_factor": factor,
            "water_nodes_kev": WATER_ENERGY_KEV.tolist(),
            "water_weights_by_detected_energy_signal": [response[0], 1 - response[0]],
            "fitted_equivalent_water_mm_per_hard_log": response[1],
            "thin_thick_hard_log_thresholds_from_calibration": [thin, thick],
            "minimum_mode2_log_for_paired_object_rays": MIN_HARD_LOG,
        },
        "paired_mode3_from_matched_mode2_readout": paired,
        "equivalent_path_lookup": lookup,
        "reconstruction": image_report,
        "scope": (
            "Effective transfer conditioned on the filtered image or measured filtered rays. "
            "The two attenuation nodes represent an empirical detected response. "
            "Apparent attenuation is relative to mode 2; composition, scatter, absorbed flux and analog "
            "detector saturation are uncalibrated. Outer-detector neighboring-view changes are fluctuations."
        ),
    }
    arrays = {
        **images, "mode2_published_reference": reference, "heldout_index": np.arange(test.start, test.stop, test.step),
        "matched_mode2_log": hard["line"][test], "measured_mode3_transmission": np.exp(-soft["line"][test]),
        "mono_mode3_transmission": predictions["heldout"]["mono"], "poly_mode3_transmission": predictions["heldout"]["poly"],
    }
    return report, arrays


def figure(path, arrays):
    from matplotlib.figure import Figure

    result = Figure(figsize=(11, 7.2), layout="constrained")
    axes = result.subplots(2, 3)
    view = int(arrays["heldout_index"][0])
    measured = arrays["measured_mode3_transmission"]
    axes[0, 0].scatter(arrays["matched_mode2_log"][::3, ::5], measured[::3, ::5], s=2, alpha=0.22, color="#31383F")
    axes[0, 0].set(title="Matched held-out measured rays", xlabel="Mode 2 line integral", ylabel="Mode 3 transmission")
    axes[0, 1].plot(measured[0], label="Measured", color="#24292F", linewidth=1.5)
    for model, label, color in (("mono", "Fitted mono", "#2C6E99"), ("poly", "Fitted poly", "#B75832")):
        predicted = arrays[f"{model}_mode3_transmission"][0]
        axes[0, 1].plot(predicted, label=label, color=color, linewidth=1)
        axes[0, 2].plot(100 * (predicted - measured[0]), color=color, linewidth=1)
    axes[0, 1].set(title=f"Mode 3 holdout view {view}", xlabel="Detector bin", ylabel="Transmission")
    axes[0, 1].legend(frameon=False, fontsize=8, loc="upper center")
    axes[0, 2].axhline(0, color="#24292F", alpha=0.25, linewidth=0.8)
    axes[0, 2].set(title="Residual at the same view", xlabel="Detector bin", ylabel="Predicted − measured (pp)")
    for axis in axes[0]:
        axis.grid(alpha=0.18)
        axis.spines[["top", "right"]].set_visible(False)

    vmax = np.percentile(arrays["mode2_published_reference"], 98)
    extent = (-FOV_MM / 2, FOV_MM / 2, -FOV_MM / 2, FOV_MM / 2)
    for axis, (key, label) in zip(axes[1], (
        ("mode3_mono", "Mode 3 · mono correction"),
        ("mode3_poly", "Mode 3 · poly correction"),
        ("mode2_published_reference", "Published mode 2 reference"),
    )):
        image = axis.imshow(arrays[key], cmap="gray", vmin=0, vmax=vmax, origin="lower", extent=extent)
        axis.set(title=label, xlabel="X (mm)", ylabel="Y (mm)")
    result.colorbar(image, ax=list(axes[1]), label="Mode 2-equivalent attenuation (mm⁻¹)", shrink=0.82)
    result.suptitle("2DeteCT · measured beam-hardening transfer", fontsize=14)
    result.savefig(path, dpi=175, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--views", type=int, default=60, help="Number of views in each of three angular partitions")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--torch-threads", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--save-arrays", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    if min(args.views, args.image_size) < 1:
        parser.error("View count and image size must be positive")
    try:
        view_partitions(args.views)
    except ValueError as error:
        parser.error(str(error))
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    report, arrays = validate(args.archive, views=args.views, image_size=args.image_size, device=args.device)
    payload = json.dumps(report, indent=2, allow_nan=False)
    print(payload)
    if args.output is not None:
        args.output.write_text(payload + "\n", encoding="utf-8")
    if args.save_arrays is not None:
        np.savez_compressed(args.save_arrays, **arrays)
    if args.figure is not None:
        figure(args.figure, arrays)


if __name__ == "__main__":
    main()
