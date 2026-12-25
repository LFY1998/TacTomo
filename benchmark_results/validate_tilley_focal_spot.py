"""Validate local and whole-panel finite focus against held-out CBCT edge curves."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    DetectorSpread, EnergyIntegratingDetector, FanBeamGeometry, FocalSpot, PhotonCountingDetector, SpectralCT, XRaySpectrum,
)
from tactomo.ct.focal_calibration import fit_rectangular_focal_spot_mtf, fit_tilted_focal_spot


SOURCE_PDF = "https://arxiv.org/pdf/1610.05288v1"
SOURCE_SHA256 = "9bc4d0f519401c8b11db1c86c91e9f8b0294cb80a52a4773a231028463c5f054"
DATA_FILE = Path(__file__).with_name("data") / "tilley_cbct_focal_mtf.json"
AXES_PDF_PT = (74.671401, 264.164072, 183.468209, 66.105151)
MEASURED_COLORS = {
    "100%,64.704895%,0%": None,
    "0%,0%,100%": -60.6,
    "0%,50%,0%": -40.83,
    "100%,0%,0%": -21.0,
    "0%,75%,75%": -1.17,
    "75%,0%,75%": 18.67,
    "75%,75%,0%": 38.54,
    "0%,0%,0%": 58.42,
}
PIXEL_SIZE_MM = 0.01
DETECTOR_PITCH_MM = 0.0125
DETECTOR_SAMPLES = 1921
REPLAY_SAMPLES = 65


def _markers_to_mtf(markers):
    x0, x18, y0, y1 = AXES_PDF_PT
    if len(markers) < 35:
        raise ValueError("Expected vector markers from Poppler 22.02 SVG output.")
    xy = np.array(sorted(markers))
    differences = np.diff(xy[:, 0])
    initial_spacing = Counter(differences[differences > 1.5].round(2)).most_common(1)[0][0]
    relative = xy[:, 0] - x0
    index = np.rint(relative / initial_spacing)
    near_grid = (index > 0) & (abs(relative / initial_spacing - index) < 0.15)
    spacing = np.median(relative[near_grid] / index[near_grid])
    index = relative / spacing
    # Each measured trace has its own regular frequency grid. The colored
    # markers in the legend are off-grid, and fitted curves have no markers.
    keep = abs(index - index.round()) < 0.004
    x, y = xy[keep].T
    if x.size < 35 or np.any(np.diff(x) <= 0):
        raise ValueError("Marker extraction did not produce the expected measured curve.")
    frequency = (x - x0) / (x18 - x0) * 1.8
    modulation = (y0 - y) / (y0 - y1)
    return np.stack((frequency, modulation.clip(0)), axis=1).round(6).tolist()


def extract_fig5(pdf_path):
    """Extract measured vector markers from page 4 of the arXiv PDF."""
    if hashlib.sha256(pdf_path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"Expected the cited arXiv PDF version {SOURCE_PDF}.")
    with tempfile.TemporaryDirectory() as temporary:
        svg = Path(temporary) / "page.svg"
        subprocess.run(["pdftocairo", "-svg", "-f", "4", "-l", "4", str(pdf_path), str(svg)], check=True)
        document = ET.parse(svg)
    x0, x18, y0, y1 = AXES_PDF_PT
    by_color = {color: [] for color in MEASURED_COLORS}
    for item in document.iter():
        if not item.tag.endswith("path") or item.get("d", "").count("C") != 8:
            continue
        matched = re.match(
            r"fill-rule:nonzero;fill:rgb\(([^)]*)\);fill-opacity:1;stroke-width:0.5;",
            item.get("style", ""),
        )
        if matched is None or matched[1] not in by_color:
            continue
        placement = re.fullmatch(r"matrix\((.*)\)", item.get("transform", ""))
        if placement is None:
            continue
        a, b, c, d, x, y = map(float, placement[1].split(","))
        if (a, b, c, d) == (0.998785, 0., 0., -0.998785) and x0 <= x <= x18 and y1 - .001 <= y <= y0 + .001:
            by_color[matched[1]].append((x, y))
    by_offset = {offset: _markers_to_mtf(by_color[color]) for color, offset in MEASURED_COLORS.items()}
    return {
        "source": SOURCE_PDF,
        "source_sha256": SOURCE_SHA256,
        "figure": 5,
        "method": "Published vector measurement markers, excluding the legend and fitted curves.",
        "axes_pdf_pt": dict(zip(("x_0", "x_1.8", "y_0", "y_1"), AXES_PDF_PT)),
        "source_to_detector_mm": 1080.0,
        "source_to_edge_mm": 400.0,
        "detector_contact_mtf": by_offset.pop(None),
        "system_mtf": [{"edge_offset_mm": offset, "points": points} for offset, points in by_offset.items()],
    }


def _measurements(data):
    contact = np.asarray(data["detector_contact_mtf"])
    measurements = []
    for curve in data["system_mtf"]:
        points = np.asarray(curve["points"])
        # Keep the common detector-frequency range without extrapolation.
        frequency, observed = points[points[:, 0] <= contact[-1, 0]].T
        detector = np.interp(frequency, *contact.T)
        measurements.append((curve["edge_offset_mm"], frequency, observed, detector))
    return measurements


def _fit_apparent_width(frequency, observed, detector, magnification, *, device):
    return fit_rectangular_focal_spot_mtf(
        frequency, observed, detector, magnification=magnification, max_width_mm=3.0, device=device,
    ).width_mm


def _source_only_mtf(profile, frequency):
    line_spread = -np.diff(profile.astype(np.float64))
    axis_mm = (np.arange(line_spread.size) - (line_spread.size - 1) / 2) * DETECTOR_PITCH_MM
    transform = np.exp(-2j * np.pi * frequency[:, None] * axis_mm) @ line_spread
    return abs(transform) / abs(line_spread.sum())


def _edge_scanner(offsets, source_edge, source_detector, device, *, detector_samples, detector_offset):
    lateral_extent = 2 * round((max(map(abs, offsets)) + 8) / PIXEL_SIZE_MM) + 1
    geometry = FanBeamGeometry(
        (lateral_extent, 5), 1, detector_samples,
        source_distance=source_edge,
        detector_distance=source_detector - source_edge,
        detector_spacing=DETECTOR_PITCH_MM,
        detector_offset=detector_offset,
        pixel_size=PIXEL_SIZE_MM,
    )
    lateral_mm = (np.arange(lateral_extent) - (lateral_extent - 1) / 2) * PIXEL_SIZE_MM
    # One radial voxel approximates the planar edge. Fractional occupancy
    # aligns its effective boundary with the measured physical offset.
    scene = torch.zeros((1, 1, lateral_extent, 5), device=device)
    # Alternate opaque and transparent strips so each isolated edge can
    # be measured in the same projection.
    edge = np.zeros_like(lateral_mm)
    for index, offset in enumerate(offsets):
        edge += (-1) ** index * np.clip((lateral_mm - offset) / PIXEL_SIZE_MM + 0.5, 0, 1)
    scene[0, 0, :, 2] = torch.as_tensor(edge, dtype=torch.float32, device=device)
    parameters = {
        "geometry": geometry,
        "spectrum": XRaySpectrum(np.array([60.0]), np.array([[1.0]])),
        "attenuation_mm_inv": np.array([[35.0]]),
        "detector": PhotonCountingDetector(),
        "execution": ExecutionConfig(device=device),
    }
    return scene, parameters


def _simulate_source_mtf(offset, source_edge, source_detector, frequency, width, device):
    scene, parameters = _edge_scanner(
        (offset,), source_edge, source_detector, device,
        detector_samples=DETECTOR_SAMPLES, detector_offset=source_detector / source_edge * offset,
    )
    with torch.no_grad():
        point = SpectralCT(**parameters).simulate(scene).flatten().cpu().numpy()
        basis = _source_only_mtf(point, frequency)
        spot = FocalSpot.rectangle(width, samples_u=REPLAY_SAMPLES)
        finite = SpectralCT(**parameters, focal_spot=spot).simulate(scene).flatten().cpu().numpy()
    # Remove the common projected edge discretization from the measured PSF
    # ratio. The actual detector-contact MTF is applied separately.
    return _source_only_mtf(finite, frequency) / basis


def _fit_contact_spread(contact):
    frequency, observed = contact.T
    widths = np.geomspace(0.03, 1.2, 180)
    candidates = np.exp(-2 * (np.pi * widths[:, None] * frequency)**2)
    narrow, broad = np.triu_indices(len(widths), k=1)
    difference = candidates[narrow] - candidates[broad]
    residual = observed - candidates[broad]
    fractions = np.clip((residual * difference).sum(axis=1) / (difference**2).sum(axis=1), 0, 1)
    error = ((residual - fractions[:, None] * difference)**2).mean(axis=1)
    winner = np.argmin(error)
    sigmas = widths[[narrow[winner], broad[winner]]]
    fractions = np.array([fractions[winner], 1 - fractions[winner]])
    radius = int(np.ceil(6 * max(sigmas) / DETECTOR_PITCH_MM))
    distance = np.arange(-radius, radius + 1) * DETECTOR_PITCH_MM
    components = np.exp(-0.5 * (distance[None, :] / sigmas[:, None])**2)
    weights = fractions @ (components / components.sum(axis=1, keepdims=True))
    return DetectorSpread(weights, DETECTOR_PITCH_MM), {
        "sigma_mm": sigmas.tolist(), "component_weights": fractions.tolist(),
        "contact_mtf_rmse": float(np.sqrt(error[winner])),
    }


def _whole_panel(curves, heldout, contact, source_edge, source_detector, fixed_width, tilted_fit, device):
    magnification = source_detector / source_edge
    offsets = sorted(row[0] for row in curves)
    half_window = DETECTOR_SAMPLES // 2
    panel_center = int(np.ceil(max(map(abs, offsets)) * magnification / DETECTOR_PITCH_MM)) + half_window
    half_step = min(np.diff(offsets)) * magnification / (2 * DETECTOR_PITCH_MM)
    if half_window + 1 >= half_step:
        raise ValueError("The detector windows of neighboring edges must be disjoint.")
    panel_size = 2 * panel_center + 1
    scene, parameters = _edge_scanner(
        offsets, source_edge, source_detector, device, detector_samples=panel_size, detector_offset=0.0,
    )
    spots = {
        "point_source": None,
        "constant_width": FocalSpot.rectangle(fixed_width, samples_u=REPLAY_SAMPLES),
        "tilted_source": tilted_fit.focal_spot(samples_u=REPLAY_SAMPLES),
    }
    spread, calibration = _fit_contact_spread(contact)
    # Match the original unit open signal at 60 keV after energy deposition.
    panel_parameters = {**parameters, "detector": EnergyIntegratingDetector(gain=1 / 60, spread=spread)}
    with torch.no_grad():
        profiles = {
            name: SpectralCT(**parameters, focal_spot=spot).simulate(scene).flatten().cpu().numpy()
            for name, spot in spots.items()
        }
        coupled_profiles = {
            name: SpectralCT(**panel_parameters, focal_spot=spot).simulate(scene).flatten().cpu().numpy()
            for name, spot in spots.items()
        }
    measurements = []
    for offset, frequency, observed, detector in heldout:
        center = panel_center + round(offset * magnification / DETECTOR_PITCH_MM)
        window = slice(center - half_window, center + half_window + 1)
        point = _source_only_mtf(profiles["point_source"][window], frequency)
        predictions = {"point_source": detector}
        for name in ("constant_width", "tilted_source"):
            predictions[name] = detector * _source_only_mtf(profiles[name][window], frequency) / point
        coupled = {
            name: _source_only_mtf(profile[window], frequency) / point for name, profile in coupled_profiles.items()
        }
        measurements.append({
            "edge_offset_mm": offset,
            "mtf_rmse": {name: float(np.sqrt(np.mean((predicted - observed) ** 2)))
                         for name, predicted in predictions.items()},
            "frequency_per_mm": frequency.tolist(),
            "measured_mtf": observed.tolist(),
            "predicted_mtf": {name: predicted.tolist() for name, predicted in predictions.items()},
            "direct_simulation_mtf": {name: predicted.tolist() for name, predicted in coupled.items()},
            "direct_simulation_mtf_rmse": {name: float(np.sqrt(np.mean((predicted - observed) ** 2)))
                                            for name, predicted in coupled.items()},
        })
    return {
        "detector_samples": panel_size,
        "detector_pitch_mm": DETECTOR_PITCH_MM,
        "direct_detector_calibration": calibration,
        "heldout": measurements,
        "heldout_mean_mtf_rmse": {
            name: float(np.mean([measurement["mtf_rmse"][name] for measurement in measurements]))
            for name in spots
        },
        "direct_heldout_mean_mtf_rmse": {
            name: float(np.mean([measurement["direct_simulation_mtf_rmse"][name] for measurement in measurements]))
            for name in spots
        },
    }


def validate(data, *, device="cpu"):
    source_edge = data["source_to_edge_mm"]
    source_detector = data["source_to_detector_mm"]
    magnification = source_detector / source_edge
    curves = _measurements(data)
    training, heldout = curves[::2], curves[1::2]
    fitted = np.array([
        _fit_apparent_width(frequency, observed, detector, magnification, device=device)
        for _, frequency, observed, detector in training
    ])
    training_offsets = [row[0] for row in training]
    tilted_fit = fit_tilted_focal_spot(training_offsets, fitted, source_to_edge_mm=source_edge, device=device)
    angle = np.radians(tilted_fit.anode_angle_deg)
    intercept = tilted_fit.length_mm * abs(np.sin(angle))
    slope = tilted_fit.length_mm * np.copysign(np.cos(angle), angle)
    fixed = _fit_apparent_width(
        *[np.concatenate([row[column] for row in training]) for column in (1, 2, 3)],
        magnification, device=device,
    )
    rows = []
    for offset, frequency, observed, detector in heldout:
        width = float(intercept + slope * offset / source_edge)
        predicted_source = _simulate_source_mtf(
            offset, source_edge, source_detector, frequency, width, device,
        )
        fixed_source = abs(np.sinc(frequency * (magnification - 1) * fixed))

        def rmse(predicted):
            return float(np.sqrt(np.mean((detector * predicted - observed) ** 2)))

        rows.append({
            "edge_offset_mm": offset,
            "frequency_sample_count": len(frequency),
            "predicted_source_width_mm": width,
            "point_source_mtf_rmse": rmse(1),
            "constant_width_mtf_rmse": rmse(fixed_source),
            "finite_projector_mtf_rmse": rmse(predicted_source),
            "finite_projector_vs_rectangular_mtf_rmse": float(np.sqrt(np.mean(
                (predicted_source - abs(np.sinc(frequency * (magnification - 1) * width))) ** 2
            ))),
        })
    return {
        "source": data["source"],
        "device": device,
        "magnification": magnification,
        "training_edge_offsets_mm": training_offsets,
        "training_fitted_apparent_widths_mm": fitted.tolist(),
        "fitted_constant_width_mm": fixed,
        "fitted_source_axis_center_width_mm": float(intercept),
        "fitted_first_order_anode_angle_deg": tilted_fit.anode_angle_deg,
        "fitted_first_order_anode_length_mm": tilted_fit.length_mm,
        "training_width_rmse_mm": tilted_fit.width_rmse_mm,
        "heldout": rows,
        "heldout_mean_mtf_rmse": {
            label: float(np.mean([row[label] for row in rows]))
            for label in ("point_source_mtf_rmse", "constant_width_mtf_rmse", "finite_projector_mtf_rmse")
        },
        "whole_panel": _whole_panel(
            curves, heldout, np.asarray(data["detector_contact_mtf"]), source_edge, source_detector, fixed, tilted_fit, device,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_FILE)
    parser.add_argument("--extract-pdf", type=Path,
                        help="Extract the measurements from a local copy of the cited arXiv PDF.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.extract_pdf:
        result = extract_fig5(args.extract_pdf)
    else:
        data = json.loads(args.data.read_text(encoding="utf-8"))
        result = validate(data, device=args.device)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
