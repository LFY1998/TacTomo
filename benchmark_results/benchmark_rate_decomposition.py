"""Benchmark forward and differentiated nonlinear material decomposition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, PhotonCountingDetector, RateDependentResponse, SpectralCT, XRaySpectrum
from tactomo.ct import _decomposition

if __package__:
    from .benchmark_spectral_ct import inputs, measure
else:
    from benchmark_spectral_ct import inputs, measure


def _relative_l2(actual, reference):
    return float((actual - reference).norm() / reference.norm())


def validate(*, size, views, detector_pixels, energies, chunk, iterations, repeats, device):
    geometry, materials, energy, source, response, attenuation = inputs(size, views, detector_pixels, energies, device)
    redistributed = response.roll(-1, dims=0)
    response_table = torch.stack((0.90 * response, 0.81 * response + 0.07 * redistributed, 0.61 * response + 0.18 * redistributed))
    detector = PhotonCountingDetector(rate_response=RateDependentResponse(
        rate_knots_hz=(0.0, 8e5, 4e6), response=response_table, exposure_time_s=(0.006, 0.010), dead_time_s=1e-7,
    ))
    execution = ExecutionConfig(device=device, differentiable=True)
    scanner = SpectralCT(
        geometry, spectrum=XRaySpectrum(energy, source), attenuation_mm_inv=attenuation,
        detector=detector, execution=execution, ray_chunk_size=chunk,
    )
    with torch.no_grad():
        raw = scanner.simulate(materials)
        reference = CTSimulator(geometry, execution=execution).project(materials)

    @torch.no_grad()
    def infer():
        return scanner.decompose_material_paths(raw, iterations=iterations)

    def differentiate():
        measured = raw.detach().requires_grad_(True)
        paths = scanner.decompose_material_paths(measured, iterations=iterations)
        gradient, = torch.autograd.grad(paths.square().mean(), measured)
        return paths.detach(), gradient

    prediction = infer()
    inference_timing = measure(infer, repeats, device)
    replay, replay_gradient = differentiate()
    replay_timing = measure(differentiate, repeats, device)

    # Retain the same iterate and line-search operations, while keeping their
    # activations on the tape to measure the unrolled reference.
    with patch.object(_decomposition, "checkpoint", lambda function, *args, **kwargs: function(*args)):
        unrolled, unrolled_gradient = differentiate()
        unrolled_timing = measure(differentiate, repeats, device)

    torch.testing.assert_close(prediction, unrolled, rtol=2e-6, atol=1e-6)
    torch.testing.assert_close(replay, unrolled, rtol=2e-6, atol=1e-6)
    torch.testing.assert_close(replay_gradient, unrolled_gradient, rtol=2e-5, atol=1e-9)
    if not torch.isfinite(replay_gradient).all() or not replay_gradient.norm() > 0:
        raise RuntimeError("The count gradient must be finite and nonzero")

    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
        "image_shape": tuple(materials.shape),
        "raw_count_shape": tuple(raw.shape),
        "material_path_shape": tuple(reference.shape),
        "energy_bins": energies,
        "ray_chunk_size": chunk,
        "iterations": iterations,
        "repeats": repeats,
        "material_path_reference": "direct geometry projection of the known phantom materials",
        "relative_l2_material_paths": _relative_l2(prediction, reference),
        "relative_l2_material_paths_replay_vs_unrolled": _relative_l2(replay, unrolled),
        "relative_l2_raw_count_gradient_replay_vs_unrolled": _relative_l2(replay_gradient, unrolled_gradient),
        "inference": inference_timing,
        "forward_backward_replay": replay_timing,
        "forward_backward_unrolled": unrolled_timing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--views", type=int, default=72)
    parser.add_argument("--detector-pixels", type=int, default=96)
    parser.add_argument("--energies", type=int, default=32)
    parser.add_argument("--ray-chunk-size", type=int, default=1728)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.size, args.views, args.detector_pixels, args.iterations, args.repeats, args.ray_chunk_size, args.threads) < 1:
        parser.error("Geometry and work sizes must be positive")
    if args.energies < 4:
        parser.error("Specify at least four energy bins")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    torch.set_num_threads(args.threads)
    report = validate(
        size=args.size, views=args.views, detector_pixels=args.detector_pixels, energies=args.energies,
        chunk=args.ray_chunk_size, iterations=args.iterations, repeats=args.repeats, device=torch.device(args.device),
    )
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
