"""Digitize measured CdTe/IBEX count rates from Zambon et al., Figure 7."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


DOI = "https://doi.org/10.1016/j.nima.2018.03.006"
IMAGE_URL = "https://ars.els-cdn.com/content/image/1-s2.0-S0168900218303231-gr7_lrg.jpg"
IMAGE_SHA256 = "f45f878a0cb8f77a8acc1aefc343d5e3d5ddbd20134af6f5a4f4971ad83b0512"

# Figure 7 ring centers in the cited JPEG, with the original gray error-bar
# caps (top and bottom rows) where both can be read. Origin is upper left.
BLUE_MARKERS = (
    (253, 800), (271, 766), (281, 754, 730, 780), (292, 740), (303, 721),
    (315, 697), (328, 674), (340, 640, 614, 667.5), (355, 617), (371, 602),
    (386, 570, 545, 596), (404, 554, 532, 574.5), (422, 533, 505.5, 560.5),
    (442, 503, 485.5, 518.5), (463, 482, 454.5, 509.5), (485, 458, 426.5, 490),
    (509, 411, 369.5, 452), (534, 389, 348.5, 429.5), (561, 380, 349.5, 411),
    (589, 359, 325.5, 391.5), (620, 342, 311.5, 373.5), (652, 305, 269.5, 340.5),
    (687, 252, 211, 292), (723, 223, 187.5, 258.5), (763, 218, 192.5, 243),
    (804, 196), (848, 190, 170, 210), (896, 185, 167.5, 203.5), (946, 160),
    (999, 229, 216, 240.5), (1056, 224), (1117, 247), (1182, 272, 228.5, 315.5),
    (1251, 326, 253.5, 398), (1324, 344, 284.5, 403), (1402, 362, 304.5, 418.5),
    (1485, 415, 349.5, 479.5), (1573, 452, 384.5, 519.5),
)
ORANGE_MARKERS = (
    (200, 959), (225, 891), (231, 878), (236, 869), (241, 856), (246, 840),
    (251, 829), (264, 820), (271, 807), (278, 799), (285, 790), (326, 711),
    (336, 694), (346, 681), (356, 672, 650.5, 693.5),
    (367, 636, 617.5, 655), (379, 630, 611.5, 648.5), (390, 620), (403, 612),
    (416, 605), (430, 596), (444, 587), (585, 478, 462, 492.5),
    (607, 453, 427.5, 478.5), (629, 447, 413.5, 480.5), (652, 416, 384.5, 448),
    (677, 407, 386.5, 426), (703, 402, 390.5, 413.5), (730, 404, 390, 418.5),
    (757, 394, 383, 405.5), (787, 391, 386, 398), (818, 396, 385.5, 405.5),
    (850, 393, 388, 399), (1035, 357, 346.5, 367.5), (1077, 361, 342.5, 380.5),
    (1121, 367, 356.5, 378.5), (1167, 372, 354.5, 389.5), (1216, 387, 366.5, 408.5),
    (1266, 410, 390, 429.5), (1318, 416, 403, 430.5), (1374, 411, 382.5, 439),
    (1432, 427, 405, 448), (1493, 444, 429.5, 458.5), (1555, 470),
)
X_ANCHORS = ((120, 0), (1606.5, 25_000_000))
Y_ANCHORS = ((1177.5, 0), (26.5, 6_000_000))


def read_axis(pixel, anchors):
    (start, value_start), (stop, value_stop) = anchors
    return round(value_start + (pixel - start) * (value_stop - value_start) / (stop - start))


def digitize(markers):
    points = []
    for x, y, *caps in markers:
        lower_upper = [read_axis(cap, Y_ANCHORS) for cap in reversed(caps)] if caps else None
        points.append({
            "incident_photons_s_pixel": read_axis(x, X_ANCHORS),
            "recorded_counts_s_pixel": read_axis(y, Y_ANCHORS),
            "plotted_recorded_interval_counts_s_pixel": lower_upper,
        })
    return points


def extract(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != IMAGE_SHA256:
        raise ValueError("Image does not match the published Figure 7 high-resolution JPEG.")
    return {
        "citation": "P. Zambon et al., Nuclear Instruments and Methods in Physics Research A 892 (2018), 106–113",
        "doi": DOI,
        "figure": 7,
        "table": 2,
        "image_url": IMAGE_URL,
        "image_sha256": digest,
        "image_size_px": [1639, 1303],
        "x_axis_anchors_px_photons_s_pixel": X_ANCHORS,
        "y_axis_anchors_px_counts_s_pixel": Y_ANCHORS,
        "resolved_marker_approximate_read_bound_px": 2,
        "incident_energy_kev": 60,
        "threshold_kev": 30,
        "detector": "CdTe/IBEX",
        "sensor_thickness_mm": 1.0,
        "counting_mode": "paralyzable",
        "gain_setting": "low",
        "measurement_notes": (
            "BAMLine at BESSY-II; calibrated Si-PIN reference for the incident photon flux. "
            "The high-flux study used only the double-multilayer monochromator, with energy dispersion "
            "on the keV scale, and irradiated each setting for seconds to reduce polarization. "
            "Input is incident photons, before detector losses or the 30 keV threshold. Figures 1–3 "
            "of the same paper used high gain and are separate low-rate spectral measurements."
        ),
        "digitization_notes": (
            "Only resolved circles from the original measurements are transcribed. The continuous lines "
            "are the authors' smoothing and the gray dashed line is ideal throughput. Very low flux "
            "markers overlap. Gray bar endpoints are supplied when both are visible; null means omitted. "
            "The approximate reading bound is 34,000 incident photons/s/pixel and 11,000 recorded "
            "counts/s/pixel. It is a graphical resolution estimate independent of the plotted error bars."
        ),
        "series": [
            {
                "pixel_pitch_um": pitch,
                "reported_incident_photons_s_pixel_at_maximum": peak,
                "reported_incident_photons_s_pixel_at_50_percent_loss": half,
                "measurements": digitize(markers),
            }
            for pitch, peak, half, markers in (
                (150, 12_800_000, 9_800_000, BLUE_MARKERS),
                (300, 14_500_000, 6_650_000, ORANGE_MARKERS),
            )
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Published high-resolution Figure 7 JPEG.")
    args = parser.parse_args()
    print(json.dumps(extract(args.image), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
