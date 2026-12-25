"""Calibrate energy-resolved scatter kernels and test independent water slabs."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from tactomo.ct import AdaptiveScatter, RedistributionScatter, ScatterFootprint, ScatterTransition
from tactomo.ct.scatter_redistribution import _RedistributionBlur
from tactomo.ct.scatter_transport import simulate_compton_slab
from validate_compton_transport import water_transport_slab


def primary_loss(slab):
    return float(-np.expm1(-slab.thickness_mm * slab._attenuation(slab.energy_kev)))


def fit_kernel(slab, measured, loss):
    """Fit a separable width per energy window at the known scatter probability."""
    u = (slab.u_edges_mm[1:] + slab.u_edges_mm[:-1]) / 2
    pitch = float(np.diff(u)[0])
    widths = np.geomspace(pitch / 3, 4 * u[-1], 180)
    offsets = np.arange(1 - len(u), len(u))
    radius = np.ceil(np.minimum(4 * widths / pitch, len(u) - 1))
    axes = np.exp(-0.5 * (offsets[None, :] * pitch / widths[:, None])**2)
    axes = axes * (abs(offsets)[None, :] <= radius[:, None])
    axes /= axes.sum(axis=1, keepdims=True)
    visible = axes[:, len(u) // 2 : len(u) // 2 + len(u)]
    footprints = visible[:, :, None] * visible[:, None, :]
    visible_mass = footprints.sum(axis=(1, 2))
    transitions = []
    for window, reference in enumerate(measured):
        fraction = reference.sum() / (loss * visible_mass)
        errors = np.square(fraction[:, None, None] * loss * footprints - reference).sum(axis=(1, 2))
        selected = np.argmin(np.where(fraction <= 1, errors, np.inf))
        transitions.append(ScatterTransition(len(measured) - 1, window, float(fraction[selected]), float(widths[selected])))
    return RedistributionScatter(tuple(transitions), sigma_mm=0.0)


def run_kernel(model, slab):
    panel = slab.shape[1:]
    pitch = tuple(float(np.diff(axis)[0]) for axis in (slab.u_edges_mm, slab.v_edges_mm))
    energies = slab.shape[0]
    incident = torch.zeros((1, energies), dtype=torch.float32)
    incident[0, -1] = 1
    transmission = torch.ones((1, 1, *panel, energies), dtype=torch.float32)
    transmission[0, 0, panel[0] // 2, panel[1] // 2, -1] = 1 - primary_loss(slab)
    blur = _RedistributionBlur(model, panel, pitch, energies)
    return blur(transmission, incident)[0, 0, ..., 0, :].movedim(-1, 0).numpy().astype(np.float64)


def fit_footprints(slab, measured, loss):
    pitch = float(np.diff(slab.u_edges_mm)[0])
    transitions = []
    for window, pattern in enumerate(measured):
        # Use the known square-panel symmetries to reduce sampled noise.
        rotations = [np.rot90(pattern, k) for k in range(4)]
        symmetric = np.mean(rotations + [np.fliplr(pattern) for pattern in rotations], axis=0)
        footprint = ScatterFootprint(symmetric, pitch)
        transitions.append(ScatterTransition(len(measured) - 1, window, float(pattern.sum() / loss), footprint=footprint))
    return RedistributionScatter(tuple(transitions), sigma_mm=0.0)


def metrics(pattern, reference):
    predicted = pattern.sum(axis=(1, 2))
    true = reference.sum(axis=(1, 2))
    return {
        "count_by_energy_window": predicted.tolist(),
        "total_count_relative_bias": float(predicted.sum() / true.sum() - 1),
        "energy_window_count_relative_l2": float(np.linalg.norm(predicted - true) / np.linalg.norm(true)),
        "panel_relative_l2": float(np.linalg.norm(pattern - reference) / np.linalg.norm(reference)),
        "energy_summed_panel_relative_l2": float(
            np.linalg.norm((pattern - reference).sum(axis=0)) / np.linalg.norm(reference.sum(axis=0)),
        ),
    }


def compare(histories, seed, *, device="cpu"):
    calibration_thickness = (30, 90, 150)
    condition = ((55, 60, 33), (120, 60, 33), (120, 60, 27), (120, 90, 33))
    reference_conditions = [water_transport_slab(thickness) for thickness in calibration_thickness]
    reference_scans = [
        simulate_compton_slab(slab, histories, seed=seed + index, device=device).detected_probability[1:].sum(axis=0)
        for index, slab in enumerate(reference_conditions)
    ]
    knots = tuple(primary_loss(slab) for slab in reference_conditions)
    kernels = tuple(fit_kernel(slab, scan, loss) for slab, scan, loss in zip(reference_conditions, reference_scans, knots))
    adaptive = AdaptiveScatter(knots, kernels)
    footprints = AdaptiveScatter(knots, tuple(
        fit_footprints(slab, scan, loss) for slab, scan, loss in zip(reference_conditions, reference_scans, knots)
    ))
    fixed = fit_kernel(reference_conditions[0], np.mean(reference_scans, axis=0), float(np.mean(knots)))
    holdout = []
    for index, (thickness, gap, pixels) in enumerate(condition, len(calibration_thickness)):
        edges = np.linspace(-148.5, 148.5, pixels + 1)
        slab = replace(water_transport_slab(thickness), air_gap_mm=gap, u_edges_mm=edges, v_edges_mm=edges)
        measured = simulate_compton_slab(slab, histories, seed=seed + index, device=device).detected_probability[1:].sum(0)
        holdout.append({
            "thickness_mm": thickness,
            "air_gap_mm": gap,
            "panel_shape": [pixels, pixels],
            "mc_count_by_energy_window": measured.sum(axis=(1, 2)).tolist(),
            "stationary": metrics(run_kernel(fixed, slab), measured),
            "adaptive": metrics(run_kernel(adaptive, slab), measured),
            "adaptive_tabulated": metrics(run_kernel(footprints, slab), measured),
        })
    return {
        "seed": seed,
        "transport_device": device,
        "histories_per_condition": histories,
        "incident_energy_kev": 80,
        "energy_window_edges_kev": reference_conditions[0].energy_edges_kev.tolist(),
        "calibration_thickness_mm": calibration_thickness,
        "calibration_air_gap_mm": 60,
        "calibration_primary_loss": knots,
        "heldout_transport": holdout,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--histories", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=30419)
    parser.add_argument("--device", default="cpu", help="Monte Carlo transport device.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.histories < 10000:
        parser.error("Use at least 10,000 histories so each energy window is sampled.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    output = json.dumps(compare(args.histories, args.seed, device=args.device), indent=2, allow_nan=False)
    if args.output is not None:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
