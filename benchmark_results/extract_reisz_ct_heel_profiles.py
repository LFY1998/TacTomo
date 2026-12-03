"""Digitize the measured ImagingRing heel profiles in the Reisz thesis.

Pass a local copy of https://repositum.tuwien.at/retrieve/6869. This script
requires Poppler's pdftoppm, Pillow and NumPy.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image


SOURCE_SHA256 = "4770d88bcb66a47135011bca3b73ad4ddc5c65aa831a1b60b74c694f80d0862f"
PDF_PAGE = 81
DPI = 200
VOLTAGE_CHANNELS = {60: None, 80: 1, 100: 0, 120: 2}
# Tick and legend positions in the rendered page, indexed from its top left.
PANELS = {
    "common_scale": {"x_ticks": (351.0, 753.5), "y_ticks": (666.5, 300.5), "legend_corner": (645, 359)},
    "normalized": {"x_ticks": (907.5, 1309.5), "y_ticks": (664.5, 299.5), "legend_corner": (1200, 357)},
}


def digitize(page, panel, channel):
    x0, x300 = panel["x_ticks"]
    y0, y1 = panel["y_ticks"]
    legend_left, legend_bottom = panel["legend_corner"]
    columns = np.arange(round(x0), round(x300) + 1)
    rows = np.arange(round(y1) - 6, round(y0) + 8)
    rgb = page[rows[:, None], columns]
    if channel is None:
        gray = rgb.mean(axis=-1)
        black = (gray < 125) & (np.ptp(rgb, axis=-1) < 30)
        stroke = np.where(black, 255 - gray, 0)
    else:
        contrast = rgb[..., channel] - np.delete(rgb, channel, axis=-1).max(axis=-1)
        stroke = np.where(contrast > 45, contrast, 0)
    stroke = np.where((columns < legend_left) | (rows[:, None] >= legend_bottom), stroke, 0)
    weights = stroke.sum(axis=0)
    visible = weights > 0
    centers = (rows[:, None] * stroke).sum(axis=0)[visible] / weights[visible]
    return (columns[visible] - x0) * 300.0 / (x300 - x0), (y0 - centers) / (y0 - y1)


def extract(pdf):
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("The input PDF does not match reposiTUm's Reisz thesis source revision.")
    with tempfile.TemporaryDirectory() as directory:
        prefix = Path(directory) / "page"
        subprocess.run(
            ["pdftoppm", "-f", str(PDF_PAGE), "-l", str(PDF_PAGE), "-r", str(DPI),
             "-png", "-singlefile", str(pdf), str(prefix)],
            check=True,
        )
        with Image.open(prefix.with_suffix(".png")) as rendered:
            page = np.asarray(rendered.convert("RGB"), dtype=np.int16)

    grid = np.arange(0, 301, 5)
    profiles = []
    for voltage, channel in VOLTAGE_CHANNELS.items():
        x, intensity = digitize(page, PANELS["common_scale"], channel)
        peak = float(intensity.max())
        normalized = intensity / peak
        check_x, check_y = digitize(page, PANELS["normalized"], channel)
        error = np.abs(np.interp(check_x, x, normalized) - check_y)
        profiles.append({
            "tube_voltage_kv": voltage,
            "peak_common_scale_au": round(peak, 5),
            "relative_intensity": np.interp(grid, x, normalized).round(4).tolist(),
            "maximum_trace_gap_mm": round(float(np.diff(x).max()), 3),
            "normalized_panel_mean_abs_error": round(float(error.mean()), 5),
            "normalized_panel_95th_percentile_abs_error": round(float(np.quantile(error, 0.95)), 5),
        })
    return {
        "source": "https://repositum.tuwien.at/retrieve/6869#page=81",
        "source_sha256": SOURCE_SHA256,
        "doi": "10.34726/hss.2018.47703",
        "repository_handle": "20.500.12708/3441",
        "citation": "Niklas Reisz. Head-scatter modeling of the ImagingRing system. TU Wien, 2018.",
        "source_rights": "In Copyright (https://rightsstatements.org/vocab/InC/1.0/)",
        "figure": "6.2",
        "pdf_page": PDF_PAGE,
        "printed_page": 65,
        "method": (
            "Raster digitization of the experimental strokes on the left panel's shared intensity scale. "
            "The weighted center of each visible stroke column was mapped from axis ticks, divided by the "
            "trace peak and linearly resampled at 5 mm. Agreement with visible strokes in the published "
            "normalized panel measures digitization consistency."
        ),
        "render_dpi": DPI,
        "axis_calibration_pixels": PANELS,
        "native_raster_lateral_sample_mm_approx": 1.0,
        "position_convention": (
            "Lynx detector lateral coordinate converted from the figure's centimeters to millimeters. "
            "Zero is the plot origin. Increasing position goes from the anode side toward the cathode side."
        ),
        "measurement": {
            "scanner": "ImagingRing",
            "detector": "IBA Lynx camera",
            "active_detector_width_mm": 300,
            "tube_target": "tungsten",
            "nominal_anode_angle_deg": 10,
            "removed_elements": ["primary collimator", "flattening filter", "collimator jaws"],
            "exit_window_to_detector_plane_mm_reported": 222,
            "tube_currents_ma_reported": [20, 40],
            "pulse_duration_ms": 10,
            "detector_alignments_reported": ["parallel to exit window", "perpendicular to central beam"],
            "aggregation": "Multiple pulses and detector line profiles were averaged.",
            "figure_scope": (
                "The legend uses keV for tube settings described as voltages in section 6.1. The figure "
                "identifies the four voltages and the measurement section lists alignment and current options. "
                "Section 3.1 gives the nominal anode angle from the tube documentation."
            ),
        },
        "limitations": [
            "The fixture contains figure-derived arbitrary-unit measurements. Raw camera frames, per-profile "
            "uncertainties and a calibrated photon spectrum were unavailable from the cited source.",
            "The camera coordinate is preserved as plotted. The central ray position and the focal "
            "spot-to-camera distance for Figure 6.2 are unspecified.",
            "The low-position rise and high-position fall include field edges. Estimating the in-field "
            "heel profile requires an explicit fit window or a model of the field edges.",
        ],
        "related_publication": {
            "source": "https://pmc.ncbi.nlm.nih.gov/articles/PMC10311273/#fig0002",
            "doi": "10.1016/j.zemedi.2022.04.006",
            "source_rights": "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)",
            "note": (
                "Fuchs et al. Figure 2b reports one 10 ms pulse at 120 kV with a perpendicular Lynx "
                "detector and beam-shaping elements removed. Its experimental trace closely matches the "
                "thesis Figure 6.5 and acquisition independence is unconfirmed."
            ),
        },
        "lateral_position_mm": grid.tolist(),
        "profiles": profiles,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="Local source PDF from reposiTUm.")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("data") / "reisz_ct_heel_profiles.json",
    )
    args = parser.parse_args()
    document = extract(args.pdf)
    args.output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
