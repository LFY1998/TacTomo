"""Recover two fan-beam materials from pileup-affected spectral counts."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FanBeamGeometry, PhotonCountingDetector, PulsePileup, SpectralCT, XRaySpectrum

if __package__:
    from .benchmark_spectral_ct import measure
else:
    from benchmark_spectral_ct import measure


def _fixture(device):
    geometry = FanBeamGeometry(
        (24, 24), n_angles=40, n_detectors=36, source_distance=70, detector_distance=40,
        detector_spacing=1.5, detector_offset=0.7,
    )
    coordinates = torch.arange(24, device=device) - 11.5
    x, y = torch.meshgrid(coordinates, coordinates, indexing="xy")
    first = 0.7 * (1 - ((x + 0.8) / 9)**2 - (y / 10)**2).clamp_min(0).square()
    second = 0.5 * (1 - ((x - 3.1) / 5)**2 - ((y + 1.8) / 6)**2).clamp_min(0).square()
    materials = torch.stack((first, second))[None]
    energy = torch.tensor([28.0, 48.0, 65.0, 85.0])
    photons = torch.tensor([[60.0, 28.0, 8.0, 4.0], [10.0, 22.0, 33.0, 55.0]])
    attenuation = torch.tensor([[0.12, 0.082, 0.061, 0.052], [0.31, 0.13, 0.093, 0.069]])
    u = torch.linspace(-1, 1, geometry.n_detectors)[:, None]
    field = (1 - 0.12 * u.square()) * (1 + u * torch.tensor([0.27, 0.18, 0.12, 0.08]))
    spectrum = XRaySpectrum(energy, photons, field=field)
    pileup = PulsePileup(
        dead_time_s=1e-4, exposure_time_s=(0.010, 0.013), energy_thresholds_kev=(20, 42, 64, 82),
        integration_time_s=5.5e-5, efficiency=torch.tensor([0.80, 0.91, 0.94, 0.96]),
        pulse_height_kev=(12, 28, 46, 66, 86),
        pulse_height_response=torch.tensor([
            [0.27, 0.68, 0.05, 0.0, 0.0],
            [0.13, 0.20, 0.58, 0.09, 0.0],
            [0.08, 0.07, 0.25, 0.51, 0.09],
            [0.06, 0.05, 0.11, 0.27, 0.51],
        ]),
    )
    return geometry, materials, spectrum, attenuation, pileup


def _accuracy(actual, expected):
    error = (actual - expected).flatten(2)
    relative = error.norm(dim=-1) / expected.flatten(2).norm(dim=-1)
    return {
        "rmse_per_material": error.square().mean(dim=-1).sqrt()[0].tolist(),
        "relative_l2_per_material": relative[0].tolist(),
    }


def _train_count_correction(model, raw, reference, iterations, steps):
    # Learn a residual count correction from material-path supervision.
    channels = raw.flatten(1, 2)
    gains = torch.linspace(0.88, 1.12, channels.shape[1], device=raw.device).view(1, -1, 1, 1)
    observed = channels * gains
    features = observed / observed.mean(dim=(-2, -1), keepdim=True).clamp_min(1)
    correction = torch.nn.Conv2d(channels.shape[1], channels.shape[1], 1, device=raw.device)
    torch.nn.init.zeros_(correction.weight)
    torch.nn.init.zeros_(correction.bias)
    optimizer = torch.optim.Adam(correction.parameters(), lr=0.0025)

    def loss():
        corrected = (observed * correction(features).exp()).reshape_as(raw)
        paths = model.decompose_material_paths(corrected, iterations=iterations)
        return (paths - reference).square().mean()

    history = []
    grad_l2 = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        error = loss()
        error.backward()
        gradient = torch.linalg.vector_norm(correction.weight.grad)
        if not torch.isfinite(gradient) or not gradient > 0:
            raise RuntimeError("Expected a finite, nonzero gradient on the trainable count correction.")
        history.append(float(error.detach()))
        grad_l2.append(float(gradient.detach()))
        optimizer.step()
    with torch.no_grad():
        history.append(float(loss()))
    if not history[-1] < history[0]:
        raise RuntimeError("Count-correction training failed to improve the synthetic material-path loss.")
    return {"loss_mm2": history, "weight_gradient_l2": grad_l2}


def validate(*, chunks, iterations, repeats, device, training_steps=0, dead_time_model="nonparalyzable"):
    geometry, materials, spectrum, attenuation, pileup = _fixture(device)
    pileup = replace(pileup, dead_time_model=dead_time_model)
    execution = ExecutionConfig(device=device, differentiable=True, output="torch")
    ct = CTSimulator(geometry, layout="BCHW", execution=execution)

    def scanner(config, chunk):
        return SpectralCT(
            geometry, spectrum=spectrum, attenuation_mm_inv=attenuation, layout="BCHW",
            detector=PhotonCountingDetector(pileup=config), execution=execution, ray_chunk_size=chunk,
        )

    actual = scanner(pileup, max(chunks))
    baseline = scanner(replace(pileup, integration_time_s=0.0), max(chunks))
    with torch.no_grad():
        raw = actual.simulate(materials)
        reference = ct.project(materials)
        reconstruction_floor = ct.reconstruct(reference)
        ignored_summing = baseline.decompose_material_paths(raw, iterations=iterations)
        baseline_report = {
            "paths_mm": _accuracy(ignored_summing, reference),
            "images": _accuracy(ct.reconstruct(ignored_summing), materials),
        }

    results = []
    for chunk in chunks:
        model = scanner(pileup, chunk)

        @torch.inference_mode()
        def infer():
            return model.decompose_material_paths(raw, iterations=iterations)

        def raw_gradient():
            measured = raw.detach().requires_grad_()
            paths = model.decompose_material_paths(measured, iterations=iterations)
            return torch.autograd.grad(paths.square().mean(), measured)[0]

        with torch.no_grad():
            recovered = infer()
            accuracy = {
                "paths_mm": _accuracy(recovered, reference),
                "images": _accuracy(ct.reconstruct(recovered), materials),
            }
        gradient = raw_gradient()
        if not torch.isfinite(gradient).all() or not (gradient.norm() > 0):
            raise RuntimeError("A valid path fit must propagate finite, nonzero gradients to raw counts.")
        results.append({
            "ray_chunk_size": chunk,
            "accuracy": accuracy,
            "raw_gradient_l2": float(gradient.norm()),
            "inference": measure(infer, repeats, device),
            "inference_and_raw_gradient": measure(raw_gradient, repeats, device),
        })

    report = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": torch.__version__,
        "setup": (
            "Noiseless synthetic fan CT with two materials, two exposures, a spatial incident field, and an "
            "energy-dependent probability of pulse heights including those below the first threshold. "
            "Both inverse models receive the same absolute raw counts and model the same dead time. "
            "The baseline sets the pulse-summing window to zero."
        ),
        "material_path_reference": "Direct geometry projection in mm of both known material maps.",
        "image_shape": list(materials.shape),
        "raw_count_shape": list(raw.shape),
        "source_energy_kev": spectrum.energy_kev.tolist(),
        "pulse_height_kev": list(pileup.pulse_height_kev),
        "thresholds_kev": list(pileup.energy_thresholds_kev),
        "dead_time_s": pileup.dead_time_s,
        "dead_time_model": pileup.dead_time_model,
        "integration_time_s": pileup.integration_time_s,
        "exposure_time_s": list(pileup.exposure_time_s),
        "iterations": iterations,
        "repeats": repeats,
        "direct_path_fbp_images": _accuracy(reconstruction_floor, materials),
        "zero_integration_baseline": baseline_report,
        "calibrated_pileup": results,
    }
    if training_steps:
        report["trainable_count_correction"] = _train_count_correction(actual, raw, reference, iterations, training_steps)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--chunks", type=int, nargs=2, default=(144, 576), metavar=("SMALL", "LARGE"))
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--dead-time-model", choices=("nonparalyzable", "paralyzable"), default="nonparalyzable")
    parser.add_argument("--training-steps", type=int, default=0, help="Run Adam on a PyTorch count-correction layer.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0 < args.chunks[0] < args.chunks[1] or min(args.iterations, args.repeats) < 1:
        parser.error("Use increasing positive chunk sizes and positive iteration and repeat counts.")
    if args.training_steps < 0:
        parser.error("Training steps must be nonnegative.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    report = validate(
        chunks=args.chunks, iterations=args.iterations, repeats=args.repeats,
        device=torch.device(args.device), training_steps=args.training_steps, dead_time_model=args.dead_time_model,
    )
    result = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
