"""Compare RingPET TOF responses with Kwon et al.'s measured point sources.

    python benchmark_results/validate_pet_tof_point_source.py --device cpu

To verify the raster-derived figure samples, extract the embedded JPEG from
the linked accepted manuscript with `pdfimages -f 17 -l 17 -j INPUT.pdf fig`
and pass its path using --source-figure (requires Pillow).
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


LIGHT_SPEED_MM_PS = 0.299792458
DATA = Path(__file__).with_name("data") / "kwon_pet_tof_point_source.json"


def extract_profiles(figure, data):
    from PIL import Image

    if hashlib.sha256(figure.read_bytes()).hexdigest() != data["source_figure_sha256"]:
        raise ValueError("Figure JPEG differs from the version used to extract the samples.")
    with Image.open(figure) as image:
        pixels = np.asarray(image, dtype=np.float64)[363:567, 447:1024]
    x = np.arange(447, 1024)
    y = np.arange(363, 567)
    # Pixel positions of the horizontal −500/+500 ps ticks and vertical 0/1 ticks.
    zero_x = (447 + 1022) / 2
    px_per_ps = (1022 - 447) / 1000
    time = (x - zero_x) / px_per_ps
    low = pixels.min(axis=-1, keepdims=True)
    chroma = pixels.max(axis=-1, keepdims=True) - low
    hue = (pixels - low) / np.maximum(chroma, 1)
    colors = ((1, 0, 0), (1, 0.40, 0), (0, 1, 0.33), (0, 0.52, 1), (1, 0, 0.58))
    results = []
    for point, color in zip(data["points"], colors, strict=True):
        expected_time = 2 * point["nominal_position_mm"] / LIGHT_SPEED_MM_PS
        approximate_peak_x = zero_x + 2 * point["published_tof_position_mm"] / LIGHT_SPEED_MM_PS * px_per_ps
        match = (chroma[..., 0] >= 60) & (np.linalg.norm(hue - color, axis=-1) < 0.26)
        match &= np.abs(x - approximate_peak_x) < 63
        # Suppress the nearby matching-colored width label and the graph legend.
        match &= ~((y[:, None] >= 448) & (y[:, None] <= 486) & (x < approximate_peak_x - 13))
        match &= ~((y[:, None] <= 423) & (x >= 947))
        valid = np.flatnonzero(match.any(axis=0))
        # Medians through the marker pixels suppress JPEG edge and connecting-line noise.
        height = np.array([562 - np.median(y[match[:, column]]) for column in valid]) / 190
        grid = np.arange(-500, 501, 5)
        grid = grid[np.abs(grid - expected_time) <= 85]
        if time[valid[0]] > grid[0] or time[valid[-1]] < grid[-1]:
            raise ValueError("The digitized samples do not span the timing window.")
        profile = np.interp(grid, time[valid], height).clip(0)
        results.append({"start_ps": int(grid[0]), "relative_height": profile.round(4).tolist()})
    return results


def predict(data, device):
    # A centered 0.2-mm pixel approximates each translated point source.
    spacing = 0.2
    geometry = RingGeometry(
        (1, 551), 2, data["detector_separation_mm"] / 2, angle_offset=math.pi,
        pixel_spacing=(spacing, spacing), detector_pairs=((0, 1),),
    )
    # Five adjacent bins can be summed to match the 5-ps figure sample grid.
    edges = np.arange(-502.5, 503.0, 1)
    scanner = RingPET(
        geometry, tof=PETTimeOfFlight(
            bin_edges_ps=edges, coincidence_fwhm_ps=data["central_fwhm_ps"], timing_offset_ps=0.0,
        ), execution=ExecutionConfig(device=device),
    )
    activity = torch.zeros((len(data["points"]), 1, *geometry.image_shape), dtype=torch.float32, device=device)
    for i, point in enumerate(data["points"]):
        column = geometry.image_shape[1] // 2 + round(point["nominal_position_mm"] / spacing)
        activity[i, 0, 0, column] = 1
    prediction = scanner.simulate(activity).detach().cpu().numpy().astype(np.float64)
    return (edges[1:] + edges[:-1]) / 2, prediction.reshape(len(data["points"]), -1)


def profile_width(times, values, fraction):
    peak = int(values.argmax())
    height = fraction * values[peak]
    left = int(np.flatnonzero(values[:peak] < height)[-1])
    right = peak + int(np.flatnonzero(values[peak:] < height)[0])
    lo = np.interp(height, values[left:left + 2], times[left:left + 2])
    hi = np.interp(height, values[right - 1:right + 1][::-1], times[right - 1:right + 1][::-1])
    return float(hi - lo)


def validate(data, device):
    times, prediction = predict(data, device)
    coarse_times = times.reshape(-1, 5).mean(axis=1)
    coarse_prediction = prediction.reshape(len(prediction), -1, 5).sum(axis=-1)
    cases = []
    for point, counts, coarse_counts in zip(data["points"], prediction, coarse_prediction, strict=True):
        location = float(np.average(times, weights=counts) * LIGHT_SPEED_MM_PS / 2)
        published_location = point["published_tof_position_mm"]
        raster = point["digitized_profile"]
        measured = np.array(raster["relative_height"])
        raster_times = raster["start_ps"] + 5 * np.arange(len(measured))
        predicted = coarse_counts[np.searchsorted(coarse_times, raster_times)]
        measured /= measured.sum()
        predicted /= predicted.sum()
        nominal_time = 2 * point["nominal_position_mm"] / LIGHT_SPEED_MM_PS
        wings = np.abs(raster_times - nominal_time) >= 50
        cases.append({
            "nominal_position_mm": point["nominal_position_mm"],
            "role": "timing_width_input" if point["nominal_position_mm"] == 0 else "held_out",
            "published_tof_position_mm": published_location,
            "predicted_tof_position_mm": location,
            "absolute_position_error_mm": abs(location - published_location),
            "published_fwhm_ps": point["published_fwhm_ps"],
            "predicted_fwhm_ps": profile_width(times, counts, 0.5),
            "digitized_profile_fwhm_ps": profile_width(raster_times, measured, 0.5),
            "digitized_profile_total_variation_pct": float(50 * np.abs(predicted - measured).sum()),
            "digitized_window_wings_pct": float(100 * measured[wings].sum()),
            "predicted_window_wings_pct": float(100 * predicted[wings].sum()),
        })
    holdout = [case for case in cases if case["role"] == "held_out"]
    central = next(i for i, point in enumerate(data["points"]) if point["nominal_position_mm"] == 0)
    return {
        "device": str(device),
        "source": data["source"],
        "source_pdf": data["source_pdf"],
        "source_figure": data["source_figure"],
        "detector_separation_mm": data["detector_separation_mm"],
        "timing_input": {"coincidence_fwhm_ps": data["central_fwhm_ps"], "timing_offset_ps": 0.0},
        "heldout_mean_absolute_position_error_mm": float(np.mean([c["absolute_position_error_mm"] for c in holdout])),
        "heldout_max_absolute_position_error_mm": max(c["absolute_position_error_mm"] for c in holdout),
        "heldout_fwhm_rmse_ps": float(np.sqrt(np.mean([
            (c["predicted_fwhm_ps"] - c["published_fwhm_ps"])**2 for c in holdout
        ]))),
        "heldout_mean_digitized_profile_total_variation_pct": float(np.mean([
            c["digitized_profile_total_variation_pct"] for c in holdout
        ])),
        "central_published_fwtm_ps": data["central_fwtm_ps"],
        "central_predicted_fwtm_ps": profile_width(times, prediction[central], 0.1),
        "comparison": (
            "Published source positions and timing widths are the figure annotations. The central width sets "
            "the Gaussian coincidence timing resolution and the published centered time origin sets zero offset. "
            "Detector A is at negative X, so positive t_A minus t_B points toward B. Four other positions are held out. "
            "Curve samples are extracted from the image every 5 ps and normalized within ±85 ps of nominal timing. "
            "The digitized profile errors measure timing shape in that window. Published FWHM and FWTM are preferred "
            "over raster-derived widths. Timing curves were processed by the authors' CNN."
        ),
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--source-figure", type=Path, help="Verify digitized profiles using a local figure JPEG.")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    data = json.loads(DATA.read_text(encoding="utf-8"))
    if args.source_figure is not None:
        samples = extract_profiles(args.source_figure, data)
        if samples != [point["digitized_profile"] for point in data["points"]]:
            raise ValueError("Extracted profiles differ from the versioned samples.")
    with torch.inference_mode():
        result = validate(data, torch.device(args.device))
    result["source_figure_verified"] = args.source_figure is not None
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
