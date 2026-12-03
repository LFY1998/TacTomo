"""Reproduce the digitized contact MTF and measured NPS in Huang et al. (2012)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


SOURCE = "https://pmc.ncbi.nlm.nih.gov/articles/PMC3326070/"
FIG6 = (
    "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/b0a2/3326070/cd3730a2e68c/MPHYA6-000039-002108_1-g006.jpg",
    "d7ea980b1a26c91d7e1436c8c16f79a7c4940741059e4e71282aa99b1f38a835",
)
FIG10 = (
    "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/b0a2/3326070/764d8096bcff/MPHYA6-000039-002108_1-g010.jpg",
    "2a70557a5a4a488bac6457910fe1c88d35b7d904382fff4178e8696fd5d1acaa",
)


def read_figure(path, source):
    url, digest = source
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Expected the cited JPEG {url}.")
    with Image.open(path) as image:
        return np.asarray(image.convert("L"))


def mtf_figure(path):
    image = read_figure(path, FIG6)
    x_zero, x_end, y_zero, y_one = 55, 439, 295, 5
    requested = np.linspace(0.1, 1.2, 12)
    x = np.rint(x_zero + requested / 2.5 * (x_end - x_zero)).astype(int)
    # Centers of the black averaged presampling trace. This deliberately
    # excludes the light gray aliased curve and the location-specific points.
    rows = (15, 28, 46, 63, 89, 111, 134, 159, 179, 200, 217, 233)
    y = np.asarray(rows)
    if any(image[row - 2:row + 3, col].min() > 100 for row, col in zip(y, x)):
        raise ValueError("The selected MTF band does not contain a dark trace.")
    return {
        "figure": "6(a)",
        "url": FIG6[0],
        "sha256": FIG6[1],
        "axis_calibration_px": {"x_at_0": x_zero, "x_at_2_5": x_end, "y_at_0": y_zero, "y_at_1": y_one},
        "frequency_per_mm": (2.5 * (x - x_zero) / (x_end - x_zero)).round(6).tolist(),
        "mtf": ((y_zero - y) / (y_zero - y_one)).round(6).tolist(),
        "sample_x_px": x.tolist(),
        "sample_y_px": y.tolist(),
        "frequency_abs_read_bound_per_mm": round(2.5 / (x_end - x_zero), 6),
        "mtf_abs_read_bound": round(3 / (y_zero - y_one), 6),
    }


def error_bar(image, column, top, bottom):
    dark = np.flatnonzero(image[top + 50:bottom - 2, column] < 150) + top + 50
    runs = np.split(dark, np.flatnonzero(np.diff(dark) != 1) + 1)
    bar = max(runs, key=len)
    if len(bar) < 3:
        raise ValueError(f"No measurable NPS error bar at column {column}.")
    return int(bar[0]), int(bar[-1])


def nps_figure(path):
    image = read_figure(path, FIG10)
    panels = (
        ("a", 40, "Sn", 0.1, 36.45, 29, 226, 3, 169, 33),
        ("b", 65, "Cu", 0.2, 9.64, 276, 473, 3, 169, 280),
        ("c", 85, "Al", 1.5, 9.56, 28, 225, 215, 382, 32),
        ("d", 95, "Ag", 0.05, 17.60, 276, 473, 215, 382, 280),
    )
    profiles = []
    for panel, voltage, metal, thickness, kerma, x_zero, x_end, y_top, y_zero, first_bar in panels:
        x = np.arange(first_bar + 16, first_bar + 177, 16)
        cap_top, cap_bottom = np.asarray([error_bar(image, c, y_top, y_zero) for c in x]).T
        units_per_pixel = 800 / (y_zero - y_top)
        interpolate = lambda row: (y_zero - row) * units_per_pixel
        profiles.append({
            "panel": panel,
            "tube_voltage_kvp": voltage,
            "additional_filter_material": metal,
            "additional_filter_thickness_mm": thickness,
            "reported_air_kerma_ugy": kerma,
            "axis_calibration_px": {
                "x_at_0": x_zero, "x_at_1_4": x_end, "y_at_0": y_zero, "y_at_800": y_top,
            },
            "frequency_per_mm": (1.4 * (x - x_zero) / (x_end - x_zero)).round(6).tolist(),
            "nps": interpolate((cap_top + cap_bottom) / 2).round(6).tolist(),
            "nps_lower_one_sigma": interpolate(cap_bottom).round(6).tolist(),
            "nps_upper_one_sigma": interpolate(cap_top).round(6).tolist(),
            "sample_x_px": x.tolist(),
            "sample_error_bars_y_px": np.column_stack((cap_top, cap_bottom)).tolist(),
            "frequency_abs_read_bound_per_mm": round(1.4 / (x_end - x_zero), 6),
            "nps_abs_read_bound": round(2 * units_per_pixel, 6),
        })
    return {"figure": "10(a–d)", "url": FIG10[0], "sha256": FIG10[1], "profiles": profiles}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure6", type=Path)
    parser.add_argument("figure10", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    dataset = {
        "citation": "Huang, Yang, Abbey and Boone, Medical Physics 39 (2012) 2108–2118",
        "doi": "https://doi.org/10.1118/1.3691180",
        "article": SOURCE,
        "detector": "Varian PaxScan 4030CB, 600 µm columnar CsI:Tl, 2×2 binning at fixed low gain",
        "detector_pitch_mm": 0.388,
        "paper_active_width_over_pitch": 0.7,
        "source_to_isocenter_mm": 511,
        "source_to_detector_mm": 1037,
        "roi_shape_pixels": [128, 128],
        "nps_unit": "ADU² mm², inferred from the paper's DFT normalization equation",
        "mtf_measurement": (
            "Stationary contact edge, measured at three positions with 300 frames averaged. "
            "The published black average combines the horizontal and vertical presampling MTFs."
        ),
        "nps_measurement": (
            "Radially averaged air-projection NPS. The measured solid trace is extracted via midpoints of its "
            "symmetric ±1σ error bars. The associated modeled dotted trace is excluded. The paper uses dark "
            "and dead-pixel correction, 128×128 ROIs and mean detrending with no windowing. The raster read "
            "bounds account for axis, line and pixel placement separately from the published ±1σ bars. "
            "These are digitized curves rather than original raw acquisition arrays."
        ),
        "contact_mtf": mtf_figure(args.figure6),
        "air_scan_nps": nps_figure(args.figure10),
    }
    args.output.write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
