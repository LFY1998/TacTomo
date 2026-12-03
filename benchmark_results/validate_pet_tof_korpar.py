"""Compare PET timing to physically translated sodium-22 point measurements.

    python benchmark_results/validate_pet_tof_korpar.py --device cpu

With Pillow installed, pass the original Figure 5 JPEG with --source-image to
check the recorded image checksum and count-axis trace. See the fixture for
its publisher URL. Acquisition totals differ, so profiles are conditional on
counts in the displayed window.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.pet import PETTimeOfFlight, RingGeometry, RingPET


DATA = Path(__file__).with_name("data") / "korpar_pet_tof.json"
MM_PER_PS = 0.299792458
FWHM_PER_SIGMA = math.sqrt(8 * math.log(2))


def timing_bins(data):
    step = data["bin_width_ps"]
    centers = np.arange(data["first_bin_center_ps"], data["last_bin_center_ps"] + step, step)
    return centers, np.r_[centers - step / 2, centers[-1] + step / 2]


def digitization_errors(measurement, centers):
    errors = measurement["digitization_error_overrides_by_bin_center_ps"]
    default = measurement["default_digitization_error_counts"]
    return np.array([errors.get(str(center), default) for center in centers])


def audit_digitization(image_path, data):
    from PIL import Image

    if hashlib.sha256(image_path.read_bytes()).hexdigest() != data["source_image_sha256"]:
        raise ValueError("The source image SHA-256 differs from the version used for the fixture.")
    with Image.open(image_path) as source:
        if list(source.size) != data["source_image_size_px"]:
            raise ValueError("Unexpected dimensions for the source image.")
        image = np.asarray(source.convert("L"))

    centers, _ = timing_bins(data)
    x_coordinates = np.rint(np.linspace(*data["source_x_axis_px_for_first_and_last_center"], len(centers)))
    for measurement in data["measurements"]:
        axis = measurement["source_y_axis_px"]
        pixels_per_count = (axis["zero"] - axis["reference"]) / axis["reference_counts"]
        error = digitization_errors(measurement, centers)
        for x, count, count_error, time in zip(x_coordinates, measurement["digitized_counts"], error, centers):
            row = axis["zero"] - count * pixels_per_count
            # The thin step has a finite stroke width. Verify that the error
            # interval intersects a horizontal dark trace across the bin.
            margin = 1.5 + count_error * pixels_per_count
            strip = image[math.ceil(row - margin):math.floor(row + margin) + 1, int(x) - 12:int(x) + 13]
            if not np.any(np.sum(strip < 100, axis=1) >= 20):
                position = measurement["source_position_mm"]
                raise ValueError(f"No matching histogram trace at {position} mm and {time} ps.")


def component_prediction(geometry, activity, edges, calibration):
    timing = PETTimeOfFlight(
        tuple(edges), calibration["sigma_ps"] * FWHM_PER_SIGMA,
        timing_offset_ps=calibration["mean_ps"],
    )
    projector = RingPET(geometry, layout="BCHW", tof=timing, execution=ExecutionConfig(device=activity.device))
    return projector.simulate(activity)[:, 0, 0].cpu().numpy().astype(np.float64)


def normalize(values):
    return values / values.sum(axis=-1, keepdims=True)


def compare(data, device):
    measurements = data["measurements"]
    centers, edges = timing_bins(data)
    positions = np.array([row["source_position_mm"] for row in measurements])
    center, = (row for row in measurements if row["offset_calibration"])
    narrow, broad = center["peak_fit"], center["broad_fit"]

    spacing = 0.25
    radius_in_pixels = round(abs(positions).max() / spacing)
    image_width = 2 * radius_in_pixels + 1
    # A diameter gives the calibrated LOR between the two opposed modules.
    # The paper's positive translation increases t0 − t1, so index 0 is at −X.
    geometry = RingGeometry(
        (1, image_width), 2, data["detector_separation_mm"] / 2,
        angle_offset=math.pi, pixel_spacing=(spacing, spacing),
    )
    columns = torch.as_tensor(np.rint(positions / spacing), dtype=torch.long, device=device) + radius_in_pixels
    activity = torch.zeros((len(positions), 1, 1, image_width), dtype=torch.float32, device=device)
    activity[torch.arange(len(positions), device=device), 0, 0, columns] = 1 / spacing

    narrow_prediction = component_prediction(geometry, activity, edges, narrow)
    broad_prediction = component_prediction(geometry, activity, edges, broad)
    # The reported Gaussian amplitudes are heights. Height × sigma is
    # proportional to integrated area, before truncating to the display window.
    narrow_area = narrow["amplitude_counts"] * narrow["sigma_ps"]
    broad_area = broad["amplitude_counts"] * broad["sigma_ps"]
    gaussian = normalize(narrow_prediction)
    mixture = normalize(narrow_area * narrow_prediction + broad_area * broad_prediction)
    flat = np.full_like(gaussian, 1 / len(centers))
    rows = []
    for i, measurement in enumerate(measurements):
        count = np.array(measurement["digitized_counts"], dtype=np.float64)
        errors = digitization_errors(measurement, centers)
        observed = normalize(count)
        peak_fit, broad_fit = measurement["peak_fit"], measurement["broad_fit"]
        published_mean = peak_fit["mean_ps"]
        gaussian_mean = float(gaussian[i] @ centers)
        mean_error = published_mean - gaussian_mean
        # Relative to the center-calibrated prediction for every source.
        tails = np.abs(centers - gaussian_mean) >= 100
        rows.append({
            "source_position_mm": measurement["source_position_mm"],
            "offset_calibration": measurement["offset_calibration"],
            "digitized_window_counts": int(count.sum()),
            "published_entries": measurement["published_entries"],
            "published_narrow_mean_ps": published_mean,
            "published_narrow_mean_fit_error_ps": peak_fit["mean_error_ps"],
            "predicted_narrow_mean_ps": gaussian_mean,
            "observed_minus_predicted_mean_ps": mean_error,
            "equivalent_position_residual_mm": mean_error * MM_PER_PS / 2,
            "published_narrow_fwhm_ps": peak_fit["sigma_ps"] * FWHM_PER_SIGMA,
            "published_narrow_fwhm_fit_error_ps": peak_fit["sigma_error_ps"] * FWHM_PER_SIGMA,
            "published_broad_fwhm_ps": broad_fit["sigma_ps"] * FWHM_PER_SIGMA,
            "published_broad_fwhm_fit_error_ps": broad_fit["sigma_error_ps"] * FWHM_PER_SIGMA,
            "profile_total_variation_pct": {
                "timing_flat": float(50 * abs(observed - flat[i]).sum()),
                "single_gaussian": float(50 * abs(observed - gaussian[i]).sum()),
                "two_gaussian": float(50 * abs(observed - mixture[i]).sum()),
            },
            "digitization_tv_bound_pct": float(100 * errors.sum() / count.sum()),
            "tail_fraction_beyond_100_ps_pct": {
                "measured": float(100 * observed[tails].sum()),
                "single_gaussian": float(100 * gaussian[i, tails].sum()),
                "two_gaussian": float(100 * mixture[i, tails].sum()),
            },
        })
    return {
        "source": data["source"],
        "paper_url": data["paper_url"],
        "source_image_url": data["source_image_url"],
        "bin_width_ps": data["bin_width_ps"],
        "nominal_timing_slope_ps_per_mm": 2 / MM_PER_PS,
        "center_calibration": {
            "narrow_offset_ps": narrow["mean_ps"],
            "narrow_coincidence_fwhm_ps": narrow["sigma_ps"] * FWHM_PER_SIGMA,
            "broad_offset_ps": broad["mean_ps"],
            "broad_coincidence_fwhm_ps": broad["sigma_ps"] * FWHM_PER_SIGMA,
            "broad_area_fraction_pct": 100 * broad_area / (narrow_area + broad_area),
        },
        "measurements": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--source-image", type=Path, help="Optional publisher JPEG to audit the digitized counts.")
    parser.add_argument("--output", type=Path, help="Write the JSON report to this path.")
    args = parser.parse_args()
    data = json.loads(DATA.read_text(encoding="utf-8"))
    if args.source_image:
        audit_digitization(args.source_image, data)
    with torch.no_grad():
        report = compare(data, args.device)
    report["source_image_audited"] = args.source_image is not None
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
