"""Validate measured raw fan-beam CT preprocessing and reconstruction on 2DeteCT.

    python benchmark_results/validate_2detect_raw.py /path/to/2detect-04531.zip --device cuda
    python benchmark_results/validate_2detect_raw.py /path/to/2detect-04531.zip --device cpu --torch-threads 6

Use the pinned DeepInverse mirror of raw slice 4531 and its published reference
images. This benchmark requires Pillow and optionally Matplotlib for --figure.
The output compares calibrated raw measurements, disjoint acquired views and
the published high-dose image in physical attenuation units.
"""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn.functional import grid_sample

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FanBeamGeometry, FBPConfig, OSSARTConfig, intensity_to_line_integrals


PAPER = "https://doi.org/10.1038/s41597-023-02484-6"
DATASET = "https://doi.org/10.5281/zenodo.8014874"
PUBLISHER_CODE = "https://github.com/mbkiss/2DeteCTcodes/tree/2f4699d7dba4ef7403fb0f9df6b03db895167e92"
ARCHIVE_URL = (
    "https://huggingface.co/datasets/deepinv/images/resolve/64648680cd59d28f35d14aa0fe7b1addeaf3f718/"
    "2DeteCT_slices_4001-5000_slice04531.zip"
)
ARCHIVE_SHA256 = "89af6b9105995b0cb5391afca995ce2c446b3aebc25787b9af57836681cbda40"
SLICE = "slice04531"
MODES = {1: "low_dose", 2: "high_dose"}
PROJECTIONS = 3600
DETECTORS = 956
SOURCE_TO_AXIS_MM = 431.019989
SOURCE_TO_DETECTOR_MM = 529.000488
BINNED_DETECTOR_PITCH_MM = 2 * 0.0748
FOV_MM = DETECTORS * BINNED_DETECTOR_PITCH_MM * SOURCE_TO_AXIS_MM / SOURCE_TO_DETECTOR_MM
REFERENCE_SIZE = 1024
REFERENCE_PIXEL_MM = FOV_MM / REFERENCE_SIZE


def read_tiff(archive, path, *, shape, dtype):
    from PIL import Image

    with Image.open(BytesIO(archive.read(path))) as file:
        array = np.array(file)
    if array.shape != shape or array.dtype != dtype:
        raise ValueError(f"Unexpected shape or type for {path}.")
    return array


def read_case(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("The ZIP checksum differs from the pinned 2DeteCT slice 4531 mirror.")
    files = {}
    with ZipFile(path) as source:
        for mode, name in MODES.items():
            prefix = f"2DeteCT_slices4001-5000/{SLICE}/mode{mode}"
            files[name] = {}
            for label in ("sinogram", "dark", "flat1", "flat2"):
                rows = PROJECTIONS + 1 if label == "sinogram" else 1
                sampled = read_tiff(source, f"{prefix}/{label}.tif", shape=(rows, 2 * DETECTORS), dtype=np.uint16)
                # The publisher sums adjacent channels before calibration. The
                # ASTRA panel runs opposite to TacTomo U at the same source pose.
                binned = sampled.reshape(rows, DETECTORS, 2).sum(axis=-1, dtype=np.float32)
                files[name][label] = binned[:PROJECTIONS, ::-1].copy()
        reference = read_tiff(
            source, f"2DeteCT_slices4001-5000_RecSeg/{SLICE}/mode2/reconstruction.tif",
            shape=(REFERENCE_SIZE, REFERENCE_SIZE), dtype=np.float32,
        )
    return files, reference


def calibrate(mode):
    raw, dark, before, after = (mode[key] for key in ("sinogram", "dark", "flat1", "flat2"))
    flat = (before + after) / 2
    net_flat = flat - dark
    direct = (raw - dark) / net_flat
    valid = (raw > dark) & np.isfinite(direct)
    line = intensity_to_line_integrals(raw, flat=flat, dark=dark)
    oracle = -np.log(np.maximum(direct, 1e-6))
    np.testing.assert_allclose(line, oracle, atol=3e-7, rtol=3e-6)
    return {
        "raw": raw, "dark": dark, "flat": flat, "line": line, "valid": valid,
        "raw_statistics": {
            "dark_median_readout_units_binned": float(np.median(dark)),
            "open_minus_dark_median_readout_units_binned": float(np.median(net_flat)),
            "flat_pre_post_net_change_percentiles_pct": (
                100 * np.percentile((after - before) / net_flat, [5, 50, 95])
            ).tolist(),
            "measured_at_or_below_dark_ray_count": int((~valid).sum()),
            "valid_transmission_above_one_ray_count": int((direct > 1).sum()),
            "flat_dark_log_max_absolute_difference_from_numpy_formula": float(abs(line - oracle).max()),
        },
    }


def geometry(image_size, views, first_view):
    # ASTRA source at theta is (S sin(theta), -S cos(theta)). Its x/y axes
    # match TacTomo after a pi/2 angle shift and reversal of panel channels.
    start = math.pi / 2 + math.tau * first_view / PROJECTIONS
    return FanBeamGeometry(
        image_size, views, DETECTORS, SOURCE_TO_AXIS_MM, SOURCE_TO_DETECTOR_MM - SOURCE_TO_AXIS_MM,
        detector_spacing=BINNED_DETECTOR_PITCH_MM,
        angle_range=(start, start + math.tau), angle_endpoint=False,
        pixel_size=FOV_MM / image_size,
    )


def align_reference(image, image_size):
    axis = (torch.arange(image_size, dtype=torch.float64) - (image_size - 1) / 2) * (REFERENCE_SIZE / image_size)
    # ASTRA rows decrease in physical Y. The publisher stored [511:1535]
    # from a centered 2048 grid. After flipping Y, its published zero lies
    # at index 512.5 in X and 510.5 in Y. There is no image registration.
    yy, xx = torch.meshgrid(axis + 510.5, axis + 512.5, indexing="ij")
    sample = torch.stack((xx, yy), dim=-1) * (2 / (REFERENCE_SIZE - 1)) - 1
    original = torch.as_tensor(image[::-1].copy())[None, None]
    # The publisher used a scaled ASTRA voxel with width equal to one, so
    # the stored coefficient is per reference pixel, not per millimeter.
    reference_mm_inv = grid_sample(original, sample[None].float(), align_corners=True)[0, 0].numpy() / REFERENCE_PIXEL_MM
    circle = np.hypot(axis.numpy()[:, None], axis.numpy()[None, :]) < (0.48 * REFERENCE_SIZE)
    return reference_mm_inv, circle


def image_metrics(image, reference, mask):
    target, estimate = reference[mask].astype(np.float64), image[mask].astype(np.float64)
    difference = estimate - target
    return {
        "roi_pixels": int(target.size),
        "nrmse_pct": float(100 * np.linalg.norm(difference) / np.linalg.norm(target)),
        "rmse_mm_inv": float(np.mean(difference**2)**0.5),
        "mean_bias_mm_inv": float(difference.mean()),
        "pearson_r": float(np.corrcoef(target, estimate)[0, 1]),
    }


def heldout_metrics(prediction, calibration, test):
    valid = calibration["valid"][test]
    measured = calibration["line"][test][valid].astype(np.float64)
    estimate = prediction[valid].astype(np.float64)
    measured_raw = calibration["raw"][test][valid].astype(np.float64)
    dark = np.broadcast_to(calibration["dark"], prediction.shape)[valid].astype(np.float64)
    air = np.broadcast_to(calibration["flat"] - calibration["dark"], prediction.shape)[valid].astype(np.float64)
    # Restore the held-out acquisition's own measured raw gain and dark.
    predicted_transmission = np.exp(-estimate)
    measured_transmission = (measured_raw - dark) / air
    raw_residual = dark + air * predicted_transmission - measured_raw
    residual = estimate - measured
    return {
        "evaluated_rays": int(measured.size),
        "log_rmse": float(np.mean(residual**2)**0.5),
        "log_bias": float(residual.mean()),
        "log_nrmse_pct": float(100 * np.linalg.norm(residual) / np.linalg.norm(measured)),
        "transmission_rmse_percentage_points": float(100 * np.mean((predicted_transmission - measured_transmission)**2)**0.5),
        "raw_rmse_binned_readout_units": float(np.mean(raw_residual**2)**0.5),
        "normalized_raw_rmse_pct": float(100 * np.linalg.norm(raw_residual) / np.linalg.norm(measured_raw - dark)),
    }


def measured_protocol_comparison(low, high, test):
    low_raw, high_raw = low["raw"][test], high["raw"][test]
    valid = low["valid"][test] & high["valid"][test]
    high_log = high["line"][test]
    low_without_dark = intensity_to_line_integrals(low_raw, flat=low["flat"])
    high_without_dark = intensity_to_line_integrals(high_raw, flat=high["flat"])
    corrected_residual = (low["line"][test] - high_log)[valid]
    uncorrected_residual = (low_without_dark - high_without_dark)[valid]
    return {
        "matched_measured_low_high_heldout_rays": int(valid.sum()),
        "low_high_log_rmse_with_measured_dark": float(np.mean(corrected_residual**2)**0.5),
        "low_high_log_rmse_with_dark_set_to_zero_in_both": float(np.mean(uncorrected_residual**2)**0.5),
        "median_open_minus_dark_ratio_high_over_low": float(np.median(
            (high["flat"] - high["dark"]) / (low["flat"] - low["dark"]),
        )),
    }


def save_figure(path, reference, images, methods):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(methods) + 1, figsize=(3.3 * (len(methods) + 1), 6.5), layout="constrained")
    vmax = float(np.percentile(reference, 98))
    extent = (-FOV_MM / 2, FOV_MM / 2, -FOV_MM / 2, FOV_MM / 2)
    for axis, (mode, title) in zip(axes, (("low_dose", "Low dose"), ("high_dose", "High dose"))):
        axis[0].imshow(reference, cmap="gray", vmin=0, vmax=vmax, origin="lower", extent=extent)
        axis[0].set_title("Published high-dose image")
        axis[0].set_ylabel(f"{title} reconstruction\nY (mm)")
        for j, method in enumerate(methods, start=1):
            gray = axis[j].imshow(images[mode][method], cmap="gray", vmin=0, vmax=vmax, origin="lower", extent=extent)
            axis[j].set_title("Hann FBP" if method == "fbp" else "OS-SART")
        for column in axis:
            column.set_xlabel("X (mm)")
    fig.colorbar(gray, ax=axes, label="Attenuation (mm⁻¹)", shrink=0.75)
    fig.savefig(path, dpi=155)
    plt.close(fig)


@torch.inference_mode()
def evaluate(path, args):
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    raw, reference = read_case(path)
    calibrated = {name: calibrate(mode) for name, mode in raw.items()}
    spacing = PROJECTIONS // args.views
    train = slice(0, PROJECTIONS, spacing)
    test = slice(spacing // 2, PROJECTIONS, spacing)
    training_geometry, test_geometry = (geometry(args.image_size, args.views, rays.start) for rays in (train, test))
    device = torch.device(args.device)
    execution = ExecutionConfig(device=device)
    heldout = CTSimulator(test_geometry, layout="HW", execution=execution)
    reference, mask = align_reference(reference, args.image_size)
    reference_prediction = heldout.project(torch.as_tensor(reference, device=device)).cpu().numpy()
    configs = {
        "fbp": FBPConfig(filter_type="hann"),
        "ossart": OSSARTConfig(max_iterations=args.iterations, n_subsets=args.subsets, tolerance=0, nonnegative=True),
    }
    results = {}
    images = {}
    for mode, calibration in calibrated.items():
        line = torch.as_tensor(calibration["line"][train], dtype=torch.float32, device=device)
        if not calibration["valid"][train].all():
            raise ValueError("The training split contains nonpositive net readings.")
        mode_results = {}
        images[mode] = {}
        for method in args.methods:
            scanner = CTSimulator(training_geometry, layout="HW", execution=execution, reconstruction=configs[method])
            image = scanner.reconstruct(line)
            prediction = heldout.project(image).cpu().numpy()
            native = image.cpu().numpy()
            images[mode][method] = native
            mode_results[method] = {
                "high_dose_image_reference": image_metrics(native, reference, mask),
                "heldout_within_acquisition": heldout_metrics(prediction, calibration, test),
                "heldout_measured_high_dose": heldout_metrics(prediction, calibrated["high_dose"], test),
            }
        results[mode] = mode_results
    if args.figure:
        save_figure(args.figure, reference, images, args.methods)
    return {
        "primary_paper": PAPER,
        "dataset_doi": DATASET,
        "publisher_code": PUBLISHER_CODE,
        "raw_data_mirror": ARCHIVE_URL,
        "raw_data_archive_sha256": ARCHIVE_SHA256,
        "device": str(device),
        "projection_shape": [PROJECTIONS, DETECTORS],
        "geometry": {
            "source_to_axis_mm": SOURCE_TO_AXIS_MM,
            "source_to_detector_mm": SOURCE_TO_DETECTOR_MM,
            "detector_pitch_mm": BINNED_DETECTOR_PITCH_MM,
            "angle_shift_rad": math.pi / 2,
            "detector_reversed": True,
            "detector_offset_mm": 0.0,
            "fov_mm": FOV_MM,
            "image_shape_yx": [args.image_size, args.image_size],
        },
        "comparison": {
            "published_image_source": "Mode 2 full 3600-view ASTRA NNLS, using the documented physical grid and pixel units",
            "reference_pixel_size_mm": REFERENCE_PIXEL_MM,
            "image_metric_roi_radius_mm": 0.48 * FOV_MM,
            "registration_or_intensity_fit": "none",
            "train_acquisition_indices": list(range(train.start, train.stop, train.step)),
            "heldout_acquisition_indices": list(range(test.start, test.stop, test.step)),
            "ossart_iterations": args.iterations,
            "ossart_subsets": args.subsets,
        },
        "acquisition_limits": {
            "reference_frames_per_published_mean": {"dark": 100, "before_flat": 100, "after_flat": 100},
            "noise_measurement": "The published references are acquisition averages. Before/after differences include drift.",
            "scatter_measurement": "Scatter and primary are combined in the measured detector intensity.",
            "mode_selection": "Modes 1 and 2 share the nominal filtered spectrum.",
        },
        "calibration": {name: item["raw_statistics"] for name, item in calibrated.items()},
        "protocol_comparison": measured_protocol_comparison(calibrated["low_dose"], calibrated["high_dose"], test),
        "published_high_dose_image_reprojection": heldout_metrics(reference_prediction, calibrated["high_dose"], test),
        "reconstruction": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archive", type=Path, help=f"Pinned 2DeteCT slice 4531 archive from {ARCHIVE_URL}")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--views", type=int, default=360, help="Number of evenly spaced training and held-out views each.")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--methods", nargs="+", choices=("fbp", "ossart"), default=("fbp", "ossart"))
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--subsets", type=int, default=6)
    parser.add_argument("--torch-threads", type=int)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.views < 2 or PROJECTIONS % (2 * args.views):
        parser.error("--views must permit two evenly interleaved, disjoint schedules across 3600 views.")
    if args.image_size < 2 or args.iterations < 1 or not 1 <= args.subsets <= args.views:
        parser.error("Choose valid positive image dimensions, iterations and subset count.")
    if args.torch_threads is not None and args.torch_threads < 1:
        parser.error("--torch-threads must be positive.")
    result = json.dumps(evaluate(args.archive, args), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
