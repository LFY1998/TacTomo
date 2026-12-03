"""Read Graafsma et al.'s Ge count-rate markers from Heunen's Figure 4-3.

Download the thesis chapter and extract its original page 7 JPEG using
`pdfimages -f 7 -l 7 -j chapter.pdf page`. Pass `page-000.jpg` to this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


DOI = "https://doi.org/10.1107/S0909049596005109"
THESIS_URL = "https://pure.uva.nl/ws/files/3281096/13631_UBA002000169_08.pdf"
IMAGE_SHA256 = "c2868106b5b0a5add98e1ad83213e1395b6b9a4fcf3da29e058cd5c52bc11623"
FIGURE_CORNERS = {
    "top_left": (592, 342),
    "top_right": (1481, 342),
    "bottom_left": (585, 1265),
    "bottom_right": (1475, 1264.5),
}
# Resolved asterisk centers in the original 1934 × 2858 JPEG. Exclude overlapping
# markers near the origin and the indistinguishable pair near 35,000 photons/s.
MARKERS = (
    (609.5, 1233.5), (618.2, 1220.3), (629.3, 1205.7), (641.7, 1194.5),
    (655.2, 1179.5), (660.2, 1170.5), (669.3, 1158.8), (678.5, 1150),
    (690.7, 1135.8), (728.5, 1095.8), (833, 979.5), (950, 865.5),
    (1052, 774.5), (1170.5, 693), (1270.5, 624), (1328.5, 564), (1411.5, 516.5),
)


def interpolate(x, left, right):
    return (1 - x) * left + x * right


def read_marker(x, y):
    top_left, top_right, bottom_left, bottom_right = FIGURE_CORNERS.values()
    # The scanned frame has a small shear. Read relative to the two local
    # axis boundaries, interpolated at the corresponding point on the image.
    vertical = (y - top_left[1]) / (bottom_left[1] - top_left[1])
    left = interpolate(vertical, top_left[0], bottom_left[0])
    right = interpolate(vertical, top_right[0], bottom_right[0])
    horizontal = (x - left) / (right - left)
    top = interpolate(horizontal, top_left[1], top_right[1])
    bottom = interpolate(horizontal, bottom_left[1], bottom_right[1])
    return {
        "incident_photons_s": round(horizontal * 250_000),
        "recorded_counts_s": round((bottom - y) / (bottom - top) * 200_000),
    }


def extract(image):
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    if digest != IMAGE_SHA256:
        raise ValueError("Image does not match the embedded JPEG on page 7 of the thesis chapter.")
    return {
        "citation": "H. Graafsma et al., Journal of Synchrotron Radiation 3 (1996), 156–159",
        "doi": DOI,
        "figure": 2,
        "image_source_citation": "G. W. J. C. Heunen, New Experimental Methods for Perturbation Crystallography (2000)",
        "image_source_url": THESIS_URL,
        "image_source_pdf_page": 7,
        "image_source_figure": "4-3",
        "image_sha256": digest,
        "image_size_px": [1934, 2858],
        "figure_corners_px": FIGURE_CORNERS,
        "resolved_marker_approximate_read_bound_px": 2,
        "incident_energy_kev": 17.45,
        "detector": "403HS high-purity germanium, one counting channel",
        "counting_mode": "nonparalyzable",
        "reported_dead_time_s": 1.9e-6,
        "measurement_notes": (
            "Count rates were measured at a Mo rotating-anode source, with the source current varied. "
            "A separate NaI scintillator with pre-calibrated dead time supplied the incident photon "
            "rate. The ORTEC 550A discriminator supplied the recorded Ge counts after ORTEC 575A "
            "amplification. The reported 1.9 µs characterizes the model shown in the study."
        ),
        "digitization_notes": (
            "Read resolved asterisk centers, omitting the solid fitted curve and overlaps. "
            "The approximate graphical read bound is 560 incident photons/s and 440 recorded counts/s. "
            "The plot supplies no acquisition error bars."
        ),
        "measurements": [read_marker(x, y) for x, y in MARKERS],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Page 7 JPEG extracted directly from the chapter PDF.")
    args = parser.parse_args()
    print(json.dumps(extract(args.image), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
