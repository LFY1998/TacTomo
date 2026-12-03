"""Regenerate the Cammin PCCT fixture from the archived vector publication PDF.

This uses NumPy, Poppler's pdftocairo, and xraylib 4.2.1. The source
and measured curves are picked by stroke identity and traced from vector
coordinates. The reported model curves are excluded.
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


FIXTURE = Path(__file__).with_name("data") / "cammin_pcct_pileup.json"
PDF_SHA256 = "cc368f3f867d6798ffb5ef13d7f247201f092c79869b8d07e56ea628dd4fb6f3"
PDF_URL = "https://pdfs.semanticscholar.org/a39e/52e12cec0ce8699e4de9887186df338cd65a.pdf"
LABEL_URL = "https://www.accessdata.fda.gov/drugsatfda_docs/label/2014/019596s057%2C021037s030lbl.pdf"
MEASURED = "6.278992%,5.741882%,5.058289%"
TASMIP = "23.199463%,29.597473%,65.634155%"
SVG_NAMESPACE = "{http://www.w3.org/2000/svg}"
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
MATERIALS = ("pmma", "aluminum", "tungsten", "tin", "magnevist_20_percent_vv")
# Left and right frame locations correspond to 20 and 160 keV. Y is a
# labeled count-density tick and the zero ordinate in PDF points.
LOW_AXES = (
    (144.020, 298.207, 77.039, 184.266, 80),
    (341.703, 492.320, 80.551, 182.422, 120),
    (144.707, 295.672, 240.320, 335.887, 300),
    (340.672, 494.859, 221.984, 337.734, 80),
    (145.055, 295.672, 388.816, 490.684, 100),
)
PMMA_AXES = (
    (146.965, 297.402, 81.023, 189.418, 400),
    (343.387, 493.828, 90.117, 189.418, 600),
    (146.965, 297.402, 243.754, 342.707, 800),
    (347.234, 493.828, 231.867, 342.707, 1000),
)
MIXTURE_AXES = (
    (144.387, 296.758, 83.883, 191.797, 400),
    (343.441, 496.523, 88.145, 191.797, 600),
    (144.387, 296.758, 237.727, 347.418, 800),
    (343.793, 496.172, 250.152, 347.418, 800),
)


def vector_paths(pdf, page, directory, color):
    svg = Path(directory) / f"page-{page}.svg"
    subprocess.run(["pdftocairo", "-svg", "-f", str(page), "-l", str(page), str(pdf), str(svg)], check=True)
    for element in ElementTree.parse(svg).iter(f"{SVG_NAMESPACE}path"):
        style, line = element.get("style", ""), element.get("d", "")
        line = line.split(" M ", 1)[0]
        if f"stroke:rgb({color})" not in style or line.count(" L ") < 27 or " C " in line:
            continue
        points = np.array(NUMBER.findall(line), dtype=np.float64).reshape(-1, 2)
        if transform := element.get("transform"):
            a, b, c, d, e, f = map(float, NUMBER.findall(transform))
            points = points @ np.array(((a, b), (c, d))) + (e, f)
        yield points


def plotted_spectrum(paths, axis, energy):
    left, right, tick, zero, level = axis
    matches = []
    for points in paths:
        low, high = points.min(0), points.max(0)
        if left - 0.1 <= low[0] <= left + 5 and right - 20 <= high[0] <= right + 0.1 and tick - 35 <= low[1] < zero <= high[1] + 8:
            matches.append(points)
    if len(matches) != 1:
        raise ValueError(f"Expected one spectral trace near {axis}, found {len(matches)}")
    x, y = matches[0].T
    order = x.argsort()
    x_norm = 20 + 140 * ((x[order] - left) / (right - left))
    if energy[0] < x_norm[0] or energy[-1] > x_norm[-1]:
        raise ValueError("Sampled energies fall outside the measured trace")
    density = (zero - y[order]) * (level / (zero - tick))
    return np.interp(energy, x_norm, density).clip(0).round(5).tolist()


def observations(paths, axes, energy, path_lengths, losses):
    return [
        {
            "paths_mm": paths_mm,
            "reported_deadtime_loss_fraction": loss,
            "measured_counts_per_kev": plotted_spectrum(paths, axis, energy),
        }
        for axis, paths_mm, loss in zip(axes, path_lengths, losses, strict=True)
    ]


def attenuation(energy):
    import xraylib

    energy = list(map(float, energy))
    # Treat 20% Magnevist as a volumetric dilution in water. The stock
    # solution contains 0.46901 g/mL of the labeled gadopentetate salt.
    def magnevist(energy_kev):
        salt = xraylib.CS_Total_CP("C28H54GdN5O20", energy_kev)
        water = xraylib.CS_Total_CP("H2O", energy_kev)
        return 0.2 * 0.46901 * salt + (0.8 + 0.2 * (1.195 - 0.46901)) * water

    tables_cm = (
        [1.19 * xraylib.CS_Total_CP("C5H8O2", value) for value in energy],
        [2.699 * xraylib.CS_Total(13, value) for value in energy],
        [19.3 * xraylib.CS_Total(74, value) for value in energy],
        [7.31 * xraylib.CS_Total(50, value) for value in energy],
        [magnevist(value) for value in energy],
    )
    return (np.array(tables_cm) / 10).round(8).tolist()


def extract(pdf):
    if sha256(pdf.read_bytes()).hexdigest() != PDF_SHA256:
        raise ValueError("PDF does not match the archived version of record")
    with TemporaryDirectory() as directory:
        low, pure, mixed = (list(vector_paths(pdf, page, directory, MEASURED)) for page in (10, 11, 12))
        source_curves = list(vector_paths(pdf, 14, directory, TASMIP))
    source_curve, = [curve for curve in source_curves if curve[:, 0].min() < 115 and curve[:, 0].max() < 270]
    x, y = source_curve.T
    order = x.argsort()
    source_energy = np.arange(8, 121)
    energy = np.arange(40, 145)
    source = np.interp(source_energy, (x[order] - 112.164) * (120 / (260.770 - 112.164)), 171.691 - y[order]).clip(0)
    return {
        "citation": "Cammin et al., A cascaded model of spectral distortions due to spectral response effects and pulse pileup effects in a photon-counting x-ray detector for CT, Medical Physics (2014)",
        "source": "https://doi.org/10.1118/1.4866890",
        "pdf_mirror": PDF_URL,
        "pdf_sha256": PDF_SHA256,
        "magnevist_stock_label": LABEL_URL,
        "material_order": MATERIALS,
        "source_energy_kev": source_energy.tolist(),
        "source_tasmip_figure_8_before_retuning_weights": (source / source.sum()).round(9).tolist(),
        "attenuation_mm_inv": attenuation(source_energy),
        "measured_energy_kev": energy.tolist(),
        "calibration_low_rate_figure_5": observations(
            low, LOW_AXES, energy,
            ((234, 0, 0, 0, 0), (0, 26, 0, 0, 0), (0, 0, 0.11, 0, 0), (0, 0, 0, 0.85, 0), (0, 0, 0, 0, 48)),
            (0.021, 0.034, 0.072, 0.017, 0.033),
        ),
        "calibration_high_rate_pmma_figure_6": observations(
            pure, PMMA_AXES, energy, ((141, 0, 0, 0, 0),) * 4, (0.129, 0.218, 0.371, 0.547),
        ),
        "holdout_high_rate_mixture_figure_7": observations(
            mixed, MIXTURE_AXES, energy, ((0, 0, 0.11, 0, 48),) * 4, (0.122, 0.205, 0.312, 0.441),
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--output", type=Path, default=FIXTURE)
    args = parser.parse_args()
    data = json.dumps(extract(args.pdf), indent=2, allow_nan=False)
    data = re.sub(r"\[\n([\d.,+eE\s-]+)\n *\]", lambda row: "[" + " ".join(row[1].split()) + "]", data)
    args.output.write_text(data + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
