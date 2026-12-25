"""Quantify single-scatter transport and a Gaussian kernel's thickness transfer."""

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from tactomo.ct.scatter import GaussianScatter, _ScatterBlur
from tactomo.ct.scatter_reference import ComptonPencilSlab


def water_slab(thickness):
    panel_edges = (np.arange(34) - 16.5) * 9
    return ComptonPencilSlab(
        energy_kev=80,
        thickness_mm=thickness,
        air_gap_mm=60,
        electron_density_mm3=3.3428e20,
        attenuation_energies_kev=(60, 80, 100),
        attenuation_mm_inv=(0.02059, 0.01837, 0.01707),
        u_edges_mm=panel_edges,
        v_edges_mm=panel_edges,
        energy_edges_kev=(68, 74, 77, 81),
    )


def gaussian_response(slab, fraction, sigma):
    panel_shape = slab.shape[1:]
    pitch = np.diff(slab.u_edges_mm)[0]
    blur = _ScatterBlur(GaussianScatter(fraction=fraction, sigma_mm=sigma), panel_shape, (pitch, pitch))
    # The single lit ray loses photons to attenuation. No incident photons at
    # other pixels are represented by zero removed fluence there.
    transmission = torch.ones(1, 1, *panel_shape, 1)
    attenuation = np.interp(slab.energy_kev, slab.attenuation_energies_kev, slab.attenuation_mm_inv)
    transmission[0, 0, panel_shape[0] // 2, panel_shape[1] // 2, 0] = math.exp(-attenuation * slab.thickness_mm)
    return blur(transmission)[0, 0, :, :, 0].numpy().astype(np.float64)


def fit_gaussian(slab, reference):
    # Fit one width and a constrained amplitude to the energy-summed response.
    best = (math.inf, None, None)
    for sigma in np.geomspace(9.0, 600.0, 100):
        unit_response = gaussian_response(slab, fraction=1, sigma=sigma)
        fraction = float(np.clip(np.sum(unit_response * reference) / np.square(unit_response).sum(), 0, 1))
        error = float(np.linalg.norm(unit_response * fraction - reference))
        if error < best[0]:
            best = (error, fraction, float(sigma))
    return best[1:]


def compare(slab, reference, fraction, sigma):
    predicted = gaussian_response(slab, fraction, sigma)
    truth = reference.scatter.sum(axis=0)
    energy_counts = reference.scatter.sum(axis=(1, 2))
    return {
        "thickness_mm": slab.thickness_mm,
        "primary_per_incident": float(reference.primary.sum()),
        "compton_per_incident_by_window": energy_counts.tolist(),
        "gaussian_per_incident_by_window": [0.0, 0.0, float(predicted.sum())],
        "scatter_to_primary": float(truth.sum() / reference.primary.sum()),
        "compton_mean_scatter_energy_kev": float(reference.scattered_energy_kev.sum() / truth.sum()),
        "gaussian_scatter_relative_bias": float(predicted.sum() / truth.sum() - 1),
        "gaussian_panel_relative_l2": float(np.linalg.norm(predicted - truth) / np.linalg.norm(truth)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--histories", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=30415)
    parser.add_argument("--device", default="cpu", help="Device for independent quadrature and transport.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))

    fitted_slab = water_slab(30)
    moderate = fitted_slab.quadrature(depth_order=12, pixel_order=8, device=args.device)
    reference = fitted_slab.quadrature(depth_order=28, pixel_order=16, device=args.device)
    mc = fitted_slab.monte_carlo(args.histories, seed=args.seed, device=args.device)
    fraction, sigma = fit_gaussian(fitted_slab, reference.scatter.sum(axis=0))
    precise = reference.scatter.sum(axis=(1, 2))
    sampled = mc.scatter.sum(axis=(1, 2))
    standard_error = np.sqrt(precise * (1 - precise) / args.histories)
    report = {
        "incident_energy_kev": fitted_slab.energy_kev,
        "reference_device": args.device,
        "air_gap_mm": fitted_slab.air_gap_mm,
        "energy_window_edges_kev": fitted_slab.energy_edges_kev.tolist(),
        "quadrature_relative_error_by_window": ((moderate.scatter.sum(axis=(1, 2)) - precise) / precise).tolist(),
        "mc_histories": args.histories,
        "mc_seed": args.seed,
        "mc_primary_per_incident": float(mc.primary.sum()),
        "mc_scatter_per_incident_by_window": sampled.tolist(),
        "mc_difference_in_standard_errors_by_window": ((sampled - precise) / standard_error).tolist(),
        "gaussian_fit_thickness_mm": 30,
        "gaussian_fit_fraction": fraction,
        "gaussian_fit_sigma_mm": sigma,
        "thickness_transfer": [compare(fitted_slab, reference, fraction, sigma)],
    }
    for thickness in (90, 150):
        slab = replace(fitted_slab, thickness_mm=thickness)
        transfer = slab.quadrature(depth_order=28, pixel_order=16, device=args.device)
        report["thickness_transfer"].append(compare(slab, transfer, fraction, sigma))
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.write_text(serialized + "\n")
    print(serialized)


if __name__ == "__main__":
    main()
