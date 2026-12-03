"""Extract the vector calibration curves and independent PTFE measurements.

Use the University of Chicago deposit's PDF, identified by SHA-256 below.
Requires NumPy and Poppler's pdftocairo. No raster figures or raw counts are
needed. Run this script with the PDF path to regenerate the JSON fixture.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np


FIXTURE = Path(__file__).with_name("data") / "sidky_pcct_rate_transfer.json"
PDF_SHA256 = "8006b7ec2dcfad253711972d3aa48ea1b7b5714c67ce850a3b7e580b75fa7124"
WINDOW_COLORS = (
    "13.729858%,12.159729%,12.548828%",
    "23.226929%,29.586792%,65.628052%",
    "14.953613%,50.415039%,22.564697%",
    "92.980957%,11.483765%,14.035034%",
)
FLUX_LABELS = (9, 14, 21, 40, 54)
SPECTRAL_ZERO_Y = (165.703125, 274.845703, 383.988281, 493.132812, 602.277344)
SPECTRAL_X = (67.966797, 237.416016)  # 10 and 90 keV
FLUENCE_X = (297.630859, 388.404297)  # 0 and 1 transmitted fraction
FLUENCE_TICK_GAP = 45.386719  # 0.5 normalized measured fluence
FLUENCE_ZERO_OFFSET = 0.962891  # extrapolated from the labeled 0.5 and 1 ticks
# PDF page, panel Y bounds, first/last X center of the first panel, adjacent
# panel pitch, and two horizontal gridline centers (Y point, transmission).
TRANSMISSION_AXES = (
    (12, (55, 145), (79.572266, 166.816406), 91.814, ((85.789062, 0.12), (115.376953, 0.11))),
    (12, (355, 443), (79.572266, 166.818359), 91.814, ((384.703125, 0.25), (414.289062, 0.20))),
    (13, (55, 145), (75.685547, 163.669922), 92.59375, ((68.347656, 0.50), (119.500000, 0.30))),
    (13, (309, 398), (79.572266, 166.816406), 91.814, ((338.617188, 0.35), (368.203125, 0.30))),
)
PATH_TOKENS = re.compile(r"[MLCZ]|[-+]?(?:\d*\.)?\d+")


def point_bounds(tokens):
    points = np.asarray([float(token) for token in tokens if token not in "MLCZ"]).reshape(-1, 2)
    return points.min(0), points.max(0)


def page_paths(pdf, page, temporary):
    svg = Path(temporary) / f"page-{page}.svg"
    subprocess.run(["pdftocairo", "-svg", "-f", str(page), "-l", str(page), str(pdf), str(svg)], check=True)
    root = ElementTree.parse(svg).getroot()
    surface = next(element for element in root if element.get("id", "").startswith("surface"))
    paths = []
    for element in surface.iter("{http://www.w3.org/2000/svg}path"):
        style = element.get("style", "")
        fill = re.search(r"fill:rgb\(([^)]+)\)", style)
        if fill and fill[1] in WINDOW_COLORS and element.get("d") and not element.get("transform"):
            tokens = PATH_TOKENS.findall(element.get("d"))
            paths.append((fill[1], tokens, *point_bounds(tokens)))
    return paths


def polygon_edges(tokens):
    edges = []
    parameter = np.linspace(0, 1, 9)[1:, None]
    complement = 1 - parameter
    parts = iter(tokens)
    for command in parts:
        if command == "M":
            start = previous = np.asarray([float(next(parts)), float(next(parts))])
            continue
        if command == "L":
            vertices = np.asarray([[float(next(parts)), float(next(parts))]])
        elif command == "C":
            first, second, last = np.asarray([float(next(parts)) for _ in range(6)]).reshape(3, 2)
            vertices = (
                complement**3 * previous + 3 * parameter * complement**2 * first
                + 3 * parameter**2 * complement * second + parameter**3 * last
            )
        elif command == "Z":
            vertices = start[None]
        else:
            raise ValueError(f"Unexpected SVG path command {command!r}")
        chain = np.concatenate((previous[None], vertices))
        edges.extend(zip(chain[:-1], chain[1:]))
        previous = vertices[-1]
    return np.asarray(edges)


def curve_path(paths, color, x_bounds, y_zero):
    first_x, last_x = x_bounds
    matches = [
        tokens for fill, tokens, low, high in paths
        if fill == color and abs(low[0] - first_x) < 1.5 and abs(last_x - high[0]) < 5
        and y_zero - 108 < low[1] and abs(high[1] - y_zero) < 2
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one vector curve near {x_bounds}, y={y_zero}, got {len(matches)}")
    return matches[0]


def curve_centerline(tokens, positions):
    first, second = polygon_edges(tokens).transpose(1, 0, 2)
    centers = np.full_like(positions, np.nan)
    for index, x in enumerate(positions):
        active = (np.minimum(first[:, 0], second[:, 0]) <= x) & (x < np.maximum(first[:, 0], second[:, 0]))
        starts, ends = first[active], second[active]
        if len(starts):
            factor = (x - starts[:, 0]) / (ends[:, 0] - starts[:, 0])
            y = starts[:, 1] + factor * (ends[:, 1] - starts[:, 1])
            centers[index] = 0.5 * (y.min() + y.max())
    return centers


def fluence_trace(tokens, positions):
    starts = [index for index, token in enumerate(tokens) if token == "M"]
    if len(starts) > 4:
        # Dashes and dots are filled outlines. Cap intersections shift away
        # from the stroke centerline, so use each detached stroke's center.
        centers = []
        for start, end in zip(starts, [*starts[1:], len(tokens)]):
            low, high = point_bounds(tokens[start:end])
            if np.all(high - low > 0.25):
                centers.append(0.5 * (low + high))
        x, y = np.asarray(centers).T
        return x, y
    return positions, curve_centerline(tokens, positions)


def calibration_curves(paths):
    energies = np.arange(10, 91)
    # Sample the filled stroke, interpolate over dash gaps, then integrate
    # the normalized spectral sensitivities into 1 keV energy buckets.
    energy_samples = np.linspace(10, 90, 3201)
    energy_x = np.interp(energy_samples, energies[[0, -1]], SPECTRAL_X)
    fluence_samples = np.linspace(0.02, 0.98, 481)
    fluence_x = np.interp(fluence_samples, (0, 1), FLUENCE_X)
    spectra, cubics, cubic_fit_rmse = [], [], []
    for zero_y in SPECTRAL_ZERO_Y:
        spectral_weights, coefficients, fit_rmse = [], [], []
        for color in WINDOW_COLORS:
            sensitivity_y = curve_centerline(curve_path(paths, color, SPECTRAL_X, zero_y), energy_x)
            visible = np.isfinite(sensitivity_y)
            height = np.interp(energy_x, energy_x[visible], zero_y - sensitivity_y[visible], left=0, right=0)
            weights = np.histogram(energy_samples, bins=np.arange(9.5, 91.5), weights=height.clip(0))[0]
            spectral_weights.append((weights / weights.sum()).round(9).tolist())
            measured_x, measured_y = fluence_trace(curve_path(paths, color, FLUENCE_X, zero_y), fluence_x)
            fraction = (measured_x - FLUENCE_X[0]) / (FLUENCE_X[1] - FLUENCE_X[0])
            visible = np.isfinite(measured_y) & (fraction >= 0.02 - 1e-6) & (fraction <= 0.98 + 1e-6)
            measured = (zero_y + FLUENCE_ZERO_OFFSET - measured_y[visible]) / (2 * FLUENCE_TICK_GAP)
            fraction = fraction[visible]
            polynomial = np.polynomial.Polynomial.fit(fraction, measured, 3).convert()
            coefficients.append(polynomial.coef.round(9).tolist())
            fit_rmse.append(round(np.sqrt(np.mean((polynomial(fraction) - measured) ** 2)), 7))
        spectra.append(spectral_weights)
        cubics.append(coefficients)
        cubic_fit_rmse.append(fit_rmse)
    return {
        "energy_kev": energies.tolist(),
        "normalized_spectral_weights": spectra,
        "measured_fluence_cubic_coefficients_ascending": cubics,
        "cubic_trace_fit_rmse_in_transmission_fraction": cubic_fit_rmse,
    }


def transmission_markers(paths, axis):
    _, (y_min, y_max), x_bounds, pitch, ((y0, transmission0), (y1, transmission1)) = axis
    x_centers = np.arange(len(FLUX_LABELS))[:, None] * pitch + np.linspace(x_bounds[0], x_bounds[1], 64)
    centers_y = np.full(x_centers.shape, np.nan)
    for color, tokens, low, high in paths:
        if color != WINDOW_COLORS[0] or tokens.count("M") != 2 or tokens.count("L") != 2:
            continue
        size = high - low
        if not (y_min < low[1] < high[1] < y_max and np.all((2.3 < size) & (size < 2.5))):
            continue
        x, y = 0.5 * (low + high)
        distance = np.abs(x_centers - x)
        index = np.unravel_index(distance.argmin(), distance.shape)
        if distance[index] < 0.02:  # exclude the two crosses in the legend
            if np.isfinite(centers_y[index]):
                raise ValueError(f"Duplicate PTFE observation at {index}")
            centers_y[index] = y
    if not np.isfinite(centers_y).all():
        raise ValueError("Did not find all 320 measured PTFE markers for this energy window")
    return transmission0 + (centers_y - y0) * ((transmission1 - transmission0) / (y1 - y0))


def extract(pdf):
    if sha256(pdf.read_bytes()).hexdigest() != PDF_SHA256:
        raise ValueError("PDF does not match the archived University of Chicago version")
    with TemporaryDirectory() as temporary:
        paths = {page: page_paths(pdf, page, temporary) for page in (11, 12, 13)}
    transmissions = np.stack([transmission_markers(paths[axis[0]], axis) for axis in TRANSMISSION_AXES], axis=1)
    return {
        "source": "https://doi.org/10.1002/mp.15942",
        "source_citation": "Sidky EY, Paul ER, Gilat-Schmidt T, and Pan X. Spectral calibration of photon-counting detectors at high photon flux. Medical Physics (2022).",
        "archive_record": "https://doi.org/10.6082/ry18e-k7v42",
        "archive_rights": "Creative Commons Attribution License, as specified in the archive record",
        "pdf": "https://knowledge.uchicago.edu/records/ry18e-k7v42/files/Spectral-calibration-of-photon-counting-detectors-at-high-photon-flux.pdf?download=1",
        "pdf_sha256": PDF_SHA256,
        "source_flux_percent_as_labeled_in_figures": list(FLUX_LABELS),
        "nominal_energy_window_boundaries_kev": [22, 45, 55, 65, 90],
        "calibration_figure_5_pmma_aluminum_wedges": calibration_curves(paths[11]),
        "holdout_figures_6_to_9_ptfe": {
            "nominal_thickness_mm": 38.1,
            "assumed_nist_density_g_cm3": 2.25,
            "observed_normalized_transmission_by_setting_window_and_pixel": transmissions.round(8).tolist(),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--output", type=Path, default=FIXTURE)
    options = parser.parse_args()
    data = json.dumps(extract(options.pdf), indent=2, allow_nan=False)
    # Keep numeric rows compact while preserving the structure of the fixture.
    data = re.sub(r"\[\n([\d.,+eE\s-]+)\n *\]", lambda row: "[" + " ".join(row[1].split()) + "]", data)
    options.output.write_text(data + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
