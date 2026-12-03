"""Extract low-rate CdTe pulse-height histograms from three source figures."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


DOI = "https://doi.org/10.1016/j.nima.2018.03.006"
FIGURE_URL = "https://ars.els-cdn.com/content/image/1-s2.0-S0168900218303231-gr{figure}_lrg.jpg"
FIGURE_SHA256 = (
    "d205f8b308968382b10c1fc0553f7219c8a639f2ab9859690b572f95c2015ef1",
    "79d1ced43d279a77b3d5a63a3237a051b239586c6157ee477954bdd59e63fe78",
    "79d207ab3176fbd7afd93e011ac7a60909a32df4667040daf4d16380d8558625",
)
# Each axis is calibrated from two labeled ticks in the archived JPEG.
FIGURE_AXES = (
    ((290, 5), (1633, 25), (1162, 0), (18, 4)),
    ((374, 10), (1633, 50), (1163, 0), (18, 4)),
    ((308, 10), (1633, 70), (1163, 0), (18, 3.5)),
)
INCIDENT_KEV = (20.0, 40.0, 60.0)
VISIBLE_THRESHOLD_KEV = 7.0
BIN_WIDTH_KEV = 0.25
PULSE_HEIGHT_KEV = np.arange(VISIBLE_THRESHOLD_KEV + BIN_WIDTH_KEV / 2, 70.0, BIN_WIDTH_KEV)


def _blue_rows(image, columns, plot_top, plot_bottom):
    red, green, blue = image.transpose(2, 0, 1)
    mask = (red <= 165) & (green - red > 25) & (blue - green > 25)
    # Exclude the color sample in the legend of each figure.
    mask[:217, 1374:] = False
    present_columns, rows = [], []
    for column in columns:
        pixels = np.flatnonzero(mask[plot_top:plot_bottom, column]) + plot_top
        groups = np.split(pixels, np.flatnonzero(np.diff(pixels) > 2) + 1)
        centers = [group.mean() for group in groups if group.size >= 2]
        if centers:
            present_columns.append(column)
            rows.append(np.array(centers))
    return np.array(present_columns), rows


def _continuous_trace(columns, rows):
    """Follow the connected stroke through gaps between the dashed model segments."""
    costs = np.zeros(rows[0].size)
    backtrack = []
    for previous, current, distance in zip(rows, rows[1:], np.diff(columns)):
        movement = (previous[:, None] - current[None, :]) ** 2 / distance
        candidates = costs[:, None] + movement
        backtrack.append(candidates.argmin(axis=0))
        costs = candidates.min(axis=0)
    chosen = int(costs.argmin())
    selected = [rows[-1][chosen]]
    for previous, branch in zip(reversed(rows[:-1]), reversed(backtrack), strict=True):
        chosen = branch[chosen]
        selected.append(previous[chosen])
    return np.array(selected[::-1])


def _extract(path, figure, incident):
    from PIL import Image

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != FIGURE_SHA256[figure - 1]:
        raise ValueError(f"{path} does not match the cited Figure {figure} JPEG.")
    with Image.open(path) as source:
        image = np.asarray(source.convert("RGB"), dtype=np.int16)
    axes = FIGURE_AXES[figure - 1]
    (x_left, left), (x_right, right), (y_bottom, _), (y_top, top) = axes
    energy_per_pixel = (right - left) / (x_right - x_left)
    energy = left + (np.arange(image.shape[1]) - x_left) * energy_per_pixel
    # The measured blue traces have returned to the axis by E_incident + 5 keV.
    region = np.flatnonzero((energy >= VISIBLE_THRESHOLD_KEV) & (energy <= incident + 5))
    columns, rows = _blue_rows(image, region, y_top, y_bottom)
    centers = _continuous_trace(columns, rows)
    ordinate = (y_bottom - centers) * top / (y_bottom - y_top)
    ordinate[centers >= y_bottom - 4] = 0.0  # The thick stroke straddles the zero-density axis.
    if energy[columns[0]] > PULSE_HEIGHT_KEV[0] or ordinate[-1] != 0:
        raise ValueError("The extracted trace does not cover the visible pulse range.")
    histogram = np.interp(PULSE_HEIGHT_KEV, energy[columns], ordinate, right=0.0)
    histogram /= histogram.sum()
    metadata = {
        "figure": figure,
        "incident_energy_kev": incident,
        "image_url": FIGURE_URL.format(figure=figure),
        "image_sha256": digest,
        "image_size_px": [image.shape[1], image.shape[0]],
        "x_axis_anchors_px_kev": axes[:2],
        "y_axis_anchors_px_au": axes[2:],
        "energy_per_pixel_kev": energy_per_pixel,
        "ordinate_per_pixel_au": top / (y_bottom - y_top),
        "resolved_stroke_read_bound_px": 3,
        "largest_gap_in_traced_columns_kev": float(np.diff(columns).max() * energy_per_pixel),
    }
    return histogram, metadata


def extract(paths):
    histograms, figures = zip(*(
        _extract(path, figure, incident)
        for figure, (path, incident) in enumerate(zip(paths, INCIDENT_KEV, strict=True), start=1)
    ), strict=True)
    return {
        "citation": "P. Zambon et al., Nuclear Instruments and Methods in Physics Research A 892 (2018), 106–113",
        "doi": DOI,
        "detector": "150 µm pixel pitch CdTe/IBEX, high-gain setting",
        "facility": "BAMLine, BESSY-II synchrotron",
        "incident_rate_limit_counts_s_pixel": 20000,
        "measurement_notes": (
            "Solid blue traces are differential pulse-height spectra from monochromatic threshold sweeps. "
            "The authors used a Savitzky–Golay derivative, pixel energy calibration and QE scaling. "
            "The extracted histograms condition on visible pulses above a common threshold of 7 keV. "
            "These probabilities do not specify absolute detection efficiency, events below that threshold, "
            "or coincident events in different pixels."
        ),
        "digitization_notes": (
            "Select color runs in each image column and trace the continuous measured line through gaps "
            "in the dashed model lines by minimizing squared vertical movement per column. "
            "The legend is masked. Linear interpolation bridges occluded columns and samples the curve at "
            "regular bin centers. The blue stroke adjacent to the horizontal axis is treated as zero. "
            "The approximate 3-pixel reading bound applies to resolved line centers. It does not cover "
            "unresolved overlap, reconstructed gaps, or uncertainty in the underlying measurement."
        ),
        "visible_threshold_kev": VISIBLE_THRESHOLD_KEV,
        "pulse_height_bin_width_kev": BIN_WIDTH_KEV,
        "calibrated_energy_kev": INCIDENT_KEV,
        "pulse_height_kev": PULSE_HEIGHT_KEV.tolist(),
        "measured_histograms": [row.tolist() for row in histograms],
        "figures": figures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs=3, help="High-resolution JPEGs for Figures 1, 2 and 3 in order.")
    args = parser.parse_args()
    print(json.dumps(extract(args.images), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
