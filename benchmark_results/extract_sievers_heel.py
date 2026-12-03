"""Reproduce the Sievers heel fixture from the source PDF with Poppler."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from xml.etree import ElementTree


FIXTURE = Path(__file__).with_name("data") / "sievers_ct_heel_spectra.json"
ENERGY_KEV = [7.0 + 0.5 * index for index in range(76)]
POINT = re.compile(r"([ML]) ([-.\d]+) ([-.\d]+)")
COLOR = re.compile(r"stroke:rgb\(([^)]+)\)")
ANGLE_COLORS = ("0%,0%,100%", "100%,0%,0%", "0%,100%,0%")

# Poppler SVG chart origin y, and local coordinates of the 5/45 keV
# ticks and two fluence ticks. The vector paths are rendered in plot-local units.
PANELS = (
    ("N-40", 7, 57, 233.03, (1243.951149, 5387.550837, 640.050570, 3759.453807, 160e6), 3.49),
    ("N-40", 8, 57, 466.16, (1243.951149, 5387.550837, 640.040085, 3759.443322, 160e6), 1.16),
    ("X-40", 10, 58, 461.90, (1184.006541, 5327.492048, 640.047531, 3954.470561, 80e6), 3.49),
    ("X-40", 11, 59, 233.03, (1184.006541, 5327.492048, 640.050570, 3954.473599, 80e6), 1.16),
)
TABLE_COLUMNS = (
    "mean_energy_kev",
    "mean_energy_uncertainty_kev",
    "relative_mean_energy_change_pct",
    "relative_mean_energy_change_uncertainty_pct",
    "air_kerma_rate_mgy_h",
    "air_kerma_rate_uncertainty_mgy_h",
    "relative_air_kerma_rate_change_pct",
    "relative_air_kerma_rate_change_uncertainty_pct",
)


def verify_tables(pdf, fixture):
    for name, measurement in fixture["measurements"].items():
        page = str(measurement["pdf_page"])
        text = subprocess.check_output(
            ["pdftotext", "-f", page, "-l", page, "-layout", str(pdf), "-"], encoding="utf-8",
        ).replace("−", "-")
        rows = {}
        for line in text.splitlines():
            row = re.fullmatch(r"\s*(-?\d+\.\d+)◦\s+(.+mGy/h.*)", line)
            if row is None:
                continue
            angle = float(row[1])
            cells = [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", row[2])]
            if angle == 0:
                cells = [*cells[:2], None, None, *cells[2:], None, None]
            rows[angle] = dict(zip(TABLE_COLUMNS, cells, strict=True))
        if sorted(rows) != fixture["angles_deg"] or any(
            [rows[angle][column] for angle in fixture["angles_deg"]] != measurement[column]
            for column in TABLE_COLUMNS
        ):
            raise ValueError(f"Fixture measurements differ from the published {name} table.")


def chart_fluence(svg, chart_y, axes):
    x5, x45, y_zero, y_reference, reference_fluence = axes
    sample_x = [x5 + (energy - 5) / 40 * (x45 - x5) for energy in ENERGY_KEV]
    segments = {color: [] for color in ANGLE_COLORS}
    for element in svg.iter():
        path = element.get("d", "")
        if path.count("L") < 20 or path.count("M") > 2:
            continue
        color = COLOR.search(element.get("style", ""))
        if color is None or color[1] not in segments:
            continue
        transform = element.get("transform", "")
        matrix = re.fullmatch(r"matrix\(([^)]+)\)", transform)
        if matrix is None:
            continue
        _, _, _, _, plot_left, plot_origin_y = map(float, matrix[1].split(","))
        if abs(plot_left - 59.87) > 0.05 or abs(plot_origin_y - chart_y) > 0.05:
            continue
        # The first of two subpaths is a color sample in the legend.
        points = [(float(x), float(y)) for _, x, y in POINT.findall("M" + path.rsplit("M", 1)[1])]
        for (left, height), (right, next_height) in zip(points, points[1:]):
            if height == next_height and left < right:
                segments[color[1]].append((left, right, height))

    curves = []
    for color in ANGLE_COLORS:
        curve = []
        for x in sample_x:
            heights = [height for left, right, height in segments[color] if left <= x < right]
            if len(heights) != 1:
                raise ValueError(f"Expected one plotted histogram step at coordinate {x:.2f} for {color}.")
            fluence = (heights[0] - y_zero) / (y_reference - y_zero) * reference_fluence
            curve.append(round(max(0.0, fluence)))
        curves.append(curve)
    return curves


def extract_spectra(pdf, angles):
    charts = {"N-40": {}, "X-40": {}}
    figures = {"N-40": [], "X-40": []}
    with tempfile.TemporaryDirectory() as temporary:
        for page in sorted({panel[2] for panel in PANELS}):
            svg_path = Path(temporary) / f"{page}.svg"
            subprocess.run(
                ["pdftocairo", "-svg", "-f", str(page), "-l", str(page), str(pdf), str(svg_path)],
                check=True,
            )
        for name, figure, page, y, axes, angle in PANELS:
            svg = ElementTree.parse(Path(temporary) / f"{page}.svg")
            blue, red, green = chart_fluence(svg, y, axes)
            figures[name].append({"figure": f"{figure}a", "pdf_page": page})
            charts[name].update({-angle: blue, angle: green})
            # Both panels plot the same center measurement. Retain the first.
            charts[name].setdefault(0.0, red)
    return {
        "method": (
            "Absolute fluence histogram heights extracted from published vector paths at 0.5 keV bin centers. "
            "The panels share the same central measurement. The first center trace is used once per quality. "
            "These spectra come from Bayesian deconvolution of calibrated Timepix measurements."
        ),
        "bin_width_kev": 0.5,
        "energy_kev": ENERGY_KEV,
        "conditions": {
            name: {
                "source_panels": figures[name],
                "fluence_photons_cm2_kev": [charts[name][angle] for angle in angles],
            }
            for name in charts
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="Source dissertation PDF from the fixture's source URL")
    args = parser.parse_args()
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    if hashlib.sha256(args.pdf.read_bytes()).hexdigest() != fixture["source_sha256"]:
        parser.error("PDF does not match the cited source archive.")
    verify_tables(args.pdf, fixture)
    fixture["absolute_spectra"] = extract_spectra(args.pdf, fixture["angles_deg"])
    print(json.dumps(fixture, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
