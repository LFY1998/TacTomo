"""Benchmark calibrated photon-counting transport and its material gradient.

Use --compare-heel for paired uniform and heel scans at two chunk sizes.
The timing and extra CUDA allocation exclude model construction.
"""

import argparse
from dataclasses import replace
import json
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    AdaptiveScatter,
    AnodeHeelEffect,
    CTSimulator,
    FanBeamGeometry,
    FocalSpot,
    PhotonCountingDetector,
    RedistributionScatter,
    ScatterFootprint,
    ScatterTransition,
    SpectralCT,
    XRaySpectrum,
)
from tactomo.ct import spectral
from tactomo.ct.scatter_redistribution import _RedistributionBlur


def inputs(size, views, detector_pixels, energies, device):
    grid = torch.linspace(-1, 1, size, device=device)
    x, y = torch.meshgrid(grid, grid, indexing="xy")
    material = torch.stack([(x.square() + y.square() < 0.5), ((x - 0.2).square() + y.square() < 0.12)])
    scene = material[None].to(torch.float32) * 0.4
    energy = torch.linspace(25, 110, energies, device=device)
    ratio = 45 / energy
    attenuation = torch.stack([0.014 + 0.012 * ratio**3, 0.025 + 0.05 * ratio**3])
    photons = 1000 * torch.stack([torch.exp(-((energy - 45) / 18)**2), torch.exp(-((energy - 75) / 18)**2)])
    response = torch.nn.functional.one_hot(torch.arange(energies, device=device) * 4 // energies, 4).T.float()
    geometry = FanBeamGeometry(
        size, views, detector_pixels, source_distance=2.0 * size,
        detector_distance=size, detector_spacing=1.0, pixel_size=1.0,
    )
    return geometry, scene, energy, photons, response, attenuation


def measure(operation, repeats, device):
    timings, peaks = [], []
    operation()
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        operation()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peaks.append((torch.cuda.max_memory_allocated(device) - baseline) / 1024**2)
        timings.append((perf_counter() - start) * 1000)
    return {"median_ms": median(timings), "peak_extra_mib": max(peaks, default=None)}


@torch.no_grad()
def predict(model, scene):
    return model(scene)


def material_gradient(model, scene):
    materials = scene.detach().requires_grad_(True)
    counts = model(materials)
    return torch.autograd.grad(counts.square().mean(), materials)[0]


def relative_l2(actual, reference):
    return float((actual - reference).norm() / reference.norm())


def benchmark_heel(geometry, scene, options, chunk_sizes, repeats, device, plain_backward):
    spectrum = options["spectrum"]
    # Smooth synthetic anode coefficients spanning the same energies in both modes.
    heel = AnodeHeelEffect(
        16.0, 0.025, 0.5 + 2.0 * (45.0 / spectrum.energy_kev) ** 3,
        include_geometric_falloff=True,
    )
    spectra = {"uniform": spectrum, "heel": replace(spectrum, field=heel)}
    execution = ExecutionConfig(device=device, differentiable=True)
    references = {}
    reports = {}
    for chunk in chunk_sizes:
        cases = {}
        for illumination, source in spectra.items():
            model = SpectralCT(
                geometry, **(options | {"spectrum": source}), execution=execution, ray_chunk_size=chunk,
            )
            counts = predict(model, scene)
            gradient = material_gradient(model, scene)
            reference_counts, reference_gradient = references.setdefault(illumination, (counts, gradient))
            forward_error = relative_l2(counts, reference_counts)
            gradient_error = relative_l2(gradient, reference_gradient)
            if not (forward_error < 5e-5 and gradient_error < 5e-5):
                raise RuntimeError(f"{illumination} result changed with ray_chunk_size={chunk}")
            del counts, gradient
            forward = measure(lambda: predict(model, scene), repeats, device)
            if plain_backward:
                with patch.object(spectral, "_transmission", spectral._energy_transmission):
                    training = measure(lambda: material_gradient(model, scene), repeats, device)
            else:
                training = measure(lambda: material_gradient(model, scene), repeats, device)
            cases[illumination] = {
                "count_relative_l2_vs_first_chunk": forward_error,
                "gradient_relative_l2_vs_first_chunk": gradient_error,
                "expected_counts": forward,
                "forward_backward": training,
            }
        reports[chunk] = cases
    uniform_counts, uniform_gradient = references["uniform"]
    heel_counts, heel_gradient = references["heel"]
    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch": torch.__version__,
        "measurement_layout": model.measurement_layout,
        "measurement_shape": model.measurement_shape,
        "scene_shape": tuple(scene.shape),
        "energy_bins": spectrum.energy_kev.numel(),
        "repeats": repeats,
        "cpu_threads": torch.get_num_threads() if device.type == "cpu" else None,
        "transmission_backward": "saved_energies" if plain_backward else "replayed_energies",
        "heel_angle_deg": heel.anode_angle_deg,
        "heel_emission_depth_mm": heel.emission_depth_mm,
        "heel_counts_relative_l2_vs_uniform": relative_l2(heel_counts, uniform_counts),
        "heel_gradient_relative_l2_vs_uniform": relative_l2(heel_gradient, uniform_gradient),
        "by_requested_ray_chunk_size": reports,
    }


def benchmark_redistribution(repeats, device, tabulated):
    shape = (1, 45, 192, 96, 12)
    energies = shape[-1]
    widths = (0.8, 1.0)
    transitions = tuple(ScatterTransition(src, max(0, src - 1), 0.3) for src in range(energies))
    calibration = RedistributionScatter(transitions, widths)
    if tabulated:
        axis = torch.arange(-16., 17.)
        radius = axis[:, None].square() + axis[None, :].square()
        profiles = []
        for center in (15, 65):
            footprint = ScatterFootprint(torch.exp(-((radius - center) / 60).square()), widths)
            profiles.append(RedistributionScatter(tuple(
                ScatterTransition(src, max(0, src - 1), 0.3, footprint=footprint) for src in range(energies)
            ), sigma_mm=0.0))
        calibration = AdaptiveScatter((0.3, 0.8), tuple(profiles))
    model = _RedistributionBlur(calibration, shape[2:-1], widths, energies).to(device)
    generator = torch.Generator(device=device).manual_seed(5017)
    transmission = torch.rand(shape, device=device, generator=generator).requires_grad_()
    incident = 2000 * torch.rand((2, energies), device=device, generator=generator)
    cotangent = torch.rand((*shape[:-1], *incident.shape), device=device, generator=generator)

    @torch.no_grad()
    def predict():
        return model(transmission, incident)

    def train():
        return torch.autograd.grad(model(transmission, incident), transmission, cotangent)[0]

    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch": torch.__version__,
        "transmission_shape": shape,
        "incident_spectrum_shape": tuple(incident.shape),
        "transitions": len(transitions) * (2 if tabulated else 1),
        "scatter_kernel": "adaptive_tabulated" if tabulated else "stationary_gaussian",
        "scatter_photons": measure(predict, repeats, device),
        "forward_backward": measure(train, repeats, device),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--views", type=int, default=180)
    parser.add_argument("--detector-pixels", type=int, default=192)
    parser.add_argument("--energies", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--ray-chunk-size", type=int, default=8192)
    parser.add_argument(
        "--compare-heel", action="store_true", help="Compare uniform and heel illumination on identical scans.",
    )
    parser.add_argument("--comparison-ray-chunk-size", type=int, help="Second chunk size for the heel comparison.")
    parser.add_argument("--focal-width-mm", type=float, default=0, help="Focal extent, measured along the anode when tilted.")
    parser.add_argument("--focal-tilt-deg", type=float, help="Signed anode angle for an inclined focal spot.")
    parser.add_argument("--redistribution-only", action="store_true", help="Measure scatter without the projector or detector.")
    parser.add_argument("--tabulated-scatter", action="store_true", help="Use two scatter calibrations of 33×33 kernels.")
    parser.add_argument("--plain-backward", action="store_true", help="Retain energy activations for the memory baseline.")
    args = parser.parse_args()
    if min(args.size, args.views, args.detector_pixels, args.repeats, args.ray_chunk_size) < 1 or args.energies < 4:
        parser.error("Use positive dimensions and at least four energies.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    if args.comparison_ray_chunk_size is not None and not args.compare_heel:
        parser.error("--comparison-ray-chunk-size requires --compare-heel")
    if args.redistribution_only:
        if args.compare_heel:
            parser.error("--compare-heel requires a full scan")
        print(json.dumps(benchmark_redistribution(args.repeats, device, args.tabulated_scatter), indent=2, allow_nan=False))
        return
    if args.tabulated_scatter:
        parser.error("--tabulated-scatter requires --redistribution-only")
    geometry, scene, energy, photons, response, attenuation = inputs(
        args.size, args.views, args.detector_pixels, args.energies, device,
    )
    if args.focal_tilt_deg is not None:
        if args.focal_width_mm <= 0:
            parser.error("--focal-tilt-deg requires a positive --focal-width-mm")
        focal = FocalSpot.tilted_rectangle(args.focal_width_mm, args.focal_tilt_deg)
    else:
        focal = None if args.focal_width_mm == 0 else FocalSpot.rectangle(args.focal_width_mm)
    options = {
        "spectrum": XRaySpectrum(energy, photons),
        "detector": PhotonCountingDetector(response),
        "attenuation_mm_inv": attenuation,
        "focal_spot": focal,
    }
    if args.compare_heel:
        comparison_chunk = args.comparison_ray_chunk_size
        if comparison_chunk is None:
            comparison_chunk = max(1, args.detector_pixels // 2 + 1)
            if comparison_chunk == args.ray_chunk_size:
                comparison_chunk += 1
        if comparison_chunk < 1 or comparison_chunk == args.ray_chunk_size:
            parser.error("Use two distinct positive chunk sizes for the heel comparison.")
        if device.type == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 4))
        report = benchmark_heel(
            geometry, scene, options, (args.ray_chunk_size, comparison_chunk), args.repeats, device, args.plain_backward,
        )
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    model = SpectralCT(
        geometry, **options, execution=ExecutionConfig(device=device, differentiable=True),
        ray_chunk_size=args.ray_chunk_size,
    )

    expected = predict(model, scene)
    if focal is None:
        # Compare the spectral calculation on identical material path lengths
        # against an explicit double precision energy sum.
        paths = CTSimulator(geometry, execution=ExecutionConfig(device=device)).project(scene)
        exponent = torch.einsum("bcau,ce->baue", paths.double(), attenuation.double())
        reference = torch.einsum("baue,se,ke->bskau", (-exponent).exp(), photons.double(), response.double())
    else:
        # This checks consistency across focal chunk sizes. Independent
        # fixed-panel ray geometry checks are in tests/test_ct_focal.py.
        reference = SpectralCT(geometry, **options, execution=ExecutionConfig(device=device),
                               ray_chunk_size=args.views * args.detector_pixels)(scene)
    error = relative_l2(expected, reference)
    del expected, reference
    forward = measure(lambda: predict(model, scene), args.repeats, device)
    if args.plain_backward:
        with patch.object(spectral, "_transmission", spectral._energy_transmission):
            training = measure(lambda: material_gradient(model, scene), args.repeats, device)
    else:
        training = measure(lambda: material_gradient(model, scene), args.repeats, device)
    print(json.dumps({
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch": torch.__version__,
        "layout": model.measurement_layout,
        "measurement_shape": model.measurement_shape,
        "energy_bins": args.energies,
        "focal_width_mm": args.focal_width_mm,
        "focal_tilt_deg": args.focal_tilt_deg,
        "focal_samples": 0 if focal is None else len(focal.weights),
        "ray_chunk_size": args.ray_chunk_size,
        "transmission_backward": "saved_energies" if args.plain_backward else "replayed_energies",
        "relative_l2": error,
        "reference": "explicit_float64_energy_sum" if focal is None else "unchunked_focal_transport",
        "expected_counts": forward,
        "forward_backward": training,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
