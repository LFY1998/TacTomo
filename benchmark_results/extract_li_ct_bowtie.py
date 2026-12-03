"""Reproduce the digitized Li et al. bow-tie curves from the archived figure."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


FIGURE_URL = "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/c10a/4600088/c38ec164ca14/MPHYA6-000042-006274_1-g010.jpg"
FIGURE_SHA256 = "207570508b3e9feba7131b124280f5756184598dd5f4eb8ead532a78b3416b83"
AL_FIGURE_URL = "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/c10a/4600088/32ebe5e1b966/MPHYA6-000042-006274_1-g002.jpg"
AL_FIGURE_SHA256 = "d07e34466fbfaa0511aba8aebfb341ed2e161b033a3eecfb4368c51337656b7a"

# The curves are thin colored strokes in a small raster figure. Read their
# row centers at the nearest integer column for each nominal fan angle.
CURVE_ROWS = {
    80: [52, 52, 51, 52, 53, 54, 58, 63, 69, 78, 88, 99, 109, 116, 125, 132, 138, 143, 146, 150, 152, 154,
         155, 156, 156, 156, 156],
    100: [43, 43, 43, 43, 44, 45, 49, 55, 60, 69, 80, 91, 102, 110, 119, 126, 133, 138, 142, 146, 149, 151,
          152, 153, 153, 153, 154],
    120: [37, 37, 37, 37, 38, 40, 44, 49, 55, 64, 74, 85, 96, 105, 115, 123, 129, 135, 139, 143, 147, 149,
          150, 151, 151, 151, 152],
    140: [32, 32, 32, 32, 33, 34, 38, 43, 49, 59, 69, 80, 91, 100, 109, 118, 125, 131, 136, 140, 144, 146,
          148, 148, 149, 149, 149],
}

# Midpoints of the dark square measurement markers in Figure 2.
AL_MARKER_ROWS = {
    80: [260.5, 332.0, 399.5, 454.0, 505.5, 550.5],
    100: [197.5, 262.5, 327.0, 380.0, 430.0, 475.0],
    120: [154.0, 215.5, 276.0, 327.5, 376.0, 420.0],
    140: [122.0, 181.0, 237.0, 286.0, 334.0, 377.5],
}


def extract_figure10(figure):
    if hashlib.sha256(figure.read_bytes()).hexdigest() != FIGURE_SHA256:
        raise ValueError(f"Expected the cited JPEG {FIGURE_URL}.")
    x_zero, x_thirty = 20, 194
    y_zero, y_one = 167, 2
    angles = list(range(27))
    columns = [round(x_zero + angle / 30 * (x_thirty - x_zero)) for angle in angles]
    columns[0] = x_zero + 1
    return {
        "citation": "X. Li et al., Medical Physics 42 (2015) 6274–6282, Figure 10(a)",
        "doi": "https://doi.org/10.1118/1.4932364",
        "figure_url": FIGURE_URL,
        "figure_sha256": FIGURE_SHA256,
        "figure_size_px": [409, 188],
        "scanner": "GE LightSpeed Pro 16",
        "filter": "Body bow-tie",
        "source_to_isocenter_mm": 541.0,
        "detector": "Detection Technology X-Scan 0.8c4-307, Gd2O2S scintillator and silicon photodiodes",
        "detector_pitch_mm": 0.8,
        "measurement_notes": (
            "The tube was parked at 12 o'clock and the linear array was located at isocenter height. "
            "The plotted transmission is the response with the body bow-tie divided by the response with "
            "the bow-tie removed at the same angle, following offset and nonlinear-gain corrections. "
            "These are GOS detector response ratios. The published 10(b) equivalent aluminum profiles "
            "were inferred from the same data and are excluded."
        ),
        "digitization_notes": (
            "Curve row centers were read at the nearest raster column to each target angle in Figure 10(a). "
            "At 0 degrees the first visible column one pixel inside the plotting frame was used. "
            "Read bounds allow for pixel rounding, line width and axis placement. "
            "They describe the figure extraction only. The underlying measurement uncertainty is separate."
        ),
        "axis_calibration_px": {
            "x_at_0_deg": x_zero,
            "x_at_30_deg": x_thirty,
            "y_at_0": y_zero,
            "y_at_1": y_one,
        },
        "fan_angle_abs_read_bound_deg": round(30 / (x_thirty - x_zero), 4),
        "transmission_abs_read_bound": round(2 / (y_zero - y_one), 4),
        "fan_angles_deg": angles,
        "sample_x_px": columns,
        "profiles": {
            str(voltage): {
                "sample_y_px": heights,
                "transmission": [round((y_zero - y) / (y_zero - y_one), 6) for y in heights],
            }
            for voltage, heights in CURVE_ROWS.items()
        },
    }


def extract_figure2(figure):
    if hashlib.sha256(figure.read_bytes()).hexdigest() != AL_FIGURE_SHA256:
        raise ValueError(f"Expected the cited JPEG {AL_FIGURE_URL}.")
    y_twenty, y_eighty = 699, 10
    return {
        "citation": "X. Li et al., Medical Physics 42 (2015) 6274–6282, Figure 2",
        "doi": "https://doi.org/10.1118/1.4932364",
        "figure_url": AL_FIGURE_URL,
        "figure_sha256": AL_FIGURE_SHA256,
        "figure_size_px": [813, 783],
        "scanner": "GE LightSpeed Pro 16",
        "measurement_notes": (
            "Radiation exposure was measured at isocenter with the tube parked at 6 o'clock and the "
            "body bow-tie installed while adding 4–9 mm of type-1100 alloy aluminum. "
            "Transmission is relative to the control without added aluminum. "
            "The square measurement markers are extracted separately from the calculated curves."
        ),
        "digitization_notes": (
            "At each marker column the row center is the midpoint of the dark vertical run through the square. "
            "The labeled intensity values 20 and 80 are interpreted as percent of the control. "
            "The read bound of one pixel applies to graph extraction only."
        ),
        "axis_calibration_px": {"y_at_20_pct": y_twenty, "y_at_80_pct": y_eighty},
        "transmission_abs_read_bound": round(0.60 / (y_twenty - y_eighty), 6),
        "added_al_mm": list(range(4, 10)),
        "sample_x_px": [176, 266, 356, 447, 538, 628],
        "profiles": {
            str(voltage): {
                "sample_y_px": heights,
                "transmission": [round(0.20 + 0.60 * (y_twenty - y) / (y_twenty - y_eighty), 6) for y in heights],
            }
            for voltage, heights in AL_MARKER_ROWS.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="The archived figure JPEG")
    parser.add_argument("--figure", type=int, choices=(2, 10), default=10)
    args = parser.parse_args()
    extract = extract_figure2 if args.figure == 2 else extract_figure10
    print(json.dumps(extract(args.image), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
