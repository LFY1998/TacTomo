"""Compare single- and multiple-scatter contributions in the water slab benchmark."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from tactomo.ct.scatter_transport import simulate_compton_slab
from validate_compton_scatter import water_slab


def water_transport_slab(thickness):
    # NIST liquid-water total mass attenuation at 1 g/cm³, converted to mm⁻¹.
    # https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/water.html
    return replace(
        water_slab(thickness),
        attenuation_energies_kev=(1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 40, 50, 60, 80, 100),
        attenuation_mm_inv=(
            407.8, 137.6, 61.73, 19.29, 8.278, 4.258, 2.464, 1.037, 0.5329, 0.1673, 0.08096,
            0.03756, 0.02683, 0.02269, 0.02059, 0.01837, 0.01707,
        ),
    )


def compare(thickness, *, histories, seed, batch_size, max_scatter_order, device="cpu"):
    slab = water_transport_slab(thickness)
    start = perf_counter()
    mc = simulate_compton_slab(
        slab, histories, seed=seed, batch_size=batch_size, max_scatter_order=max_scatter_order, device=device,
    )
    transit_ms = (perf_counter() - start) * 1000
    reference = slab.quadrature(depth_order=28, pixel_order=16, device=device)
    counts = mc.detected_counts.sum(axis=(2, 3))
    p = counts / histories
    standard_error = np.sqrt(p * (1 - p) / histories)
    exact_single = reference.scatter.sum(axis=(1, 2))
    fixed_reference_error = np.sqrt(exact_single * (1 - exact_single) / histories)
    one, multiple = p[1:].sum(axis=1)
    total = one + multiple
    return {
        "thickness_mm": thickness,
        "incident_energy_kev": slab.energy_kev,
        "energy_window_edges_kev": slab.energy_edges_kev.tolist(),
        "transport_ms": transit_ms,
        "uncollided_per_incident": float(p[0].sum()),
        "single_scatter_per_incident_by_window": p[1].tolist(),
        "single_scatter_quadrature_per_incident_by_window": exact_single.tolist(),
        "single_scatter_difference_in_standard_errors": ((p[1] - exact_single) / fixed_reference_error).tolist(),
        "multiple_scatter_per_incident_by_window": p[2].tolist(),
        "multiple_scatter_standard_error_by_window": standard_error[2].tolist(),
        "multiple_fraction_of_detected_scatter": float(multiple / total) if total else None,
        "multiple_fraction_of_detected_scatter_standard_error": (
            float(np.sqrt(multiple * one / (total**3 * histories))) if total else None
        ),
        "detected_scatter_to_uncollided": float(total / p[0].sum()) if p[0].sum() else None,
        "absorbed_histories": mc.absorbed,
        "upstream_escape_histories": mc.upstream_escape,
        "panel_miss_histories": mc.panel_miss,
        "energy_miss_histories": mc.energy_miss,
        "collision_limit_histories": mc.collision_limit,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--histories", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=30415)
    parser.add_argument("--batch-size", type=int, default=100_000)
    parser.add_argument("--max-scatter-order", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {
        "histories_per_thickness": args.histories,
        "base_seed": args.seed,
        "batch_size": args.batch_size,
        "max_scatter_order": args.max_scatter_order,
        "device": args.device,
        "results": [
            compare(
                thickness, histories=args.histories, seed=args.seed + index, batch_size=args.batch_size,
                max_scatter_order=args.max_scatter_order, device=args.device,
            )
            for index, thickness in enumerate((30, 90, 150))
        ],
    }
    serialized = json.dumps(result, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.write_text(serialized + "\n")
    print(serialized)


if __name__ == "__main__":
    main()
