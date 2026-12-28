"""Benchmark plane-wave RF and coherent beamforming and verify eager training.

    python benchmark_results/benchmark_ultrasound_plane_wave.py --device cuda --compare-torch
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import statistics
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ultrasound import PlaneWaveGeometry, PlaneWaveUltrasound, _plane_wave_cuda


MIB = 2**20
SAMPLE_RATE = 20.832e6
SOUND_SPEED = 1540.0
SEED = 4107


def pulse_shape():
    time = (np.arange(13) - 6) / SAMPLE_RATE
    pulse = (np.cos(2 * np.pi * 4.5e6 * time) * np.exp(-0.5 * (time / 140e-9)**2)).astype(np.float32)
    return pulse, float(time[0])


def benchmark_geometry(size, transmits, receivers, samples):
    travel = (samples - 1) / SAMPLE_RATE * SOUND_SPEED
    aperture = min(0.0003 * (receivers - 1), 0.30 * travel)
    rx = np.linspace(-0.5, 0.5, receivers) * aperture
    angles = np.deg2rad(np.linspace(-16, 16, transmits)) if transmits > 1 else (0.0,)
    lateral = min(0.018, 0.20 * travel)
    x0 = -lateral / 2 if size > 1 else 0.0
    return PlaneWaveGeometry(
        image_shape=(size, size), pixel_spacing=(0.33 * travel / max(1, size - 1), lateral / max(1, size - 1)),
        image_origin=(x0, 0.08 * travel), receive_positions=tuple((x, 0.0) for x in rx),
        transmit_angles=angles, n_samples=samples, sample_rate=SAMPLE_RATE, sound_speed=SOUND_SPEED,
    )


def measure(operation, device, warmup, runs):
    cuda = device.type == "cuda"
    for _ in range(warmup):
        operation()
    if cuda:
        torch.cuda.synchronize(device)
    times = []
    peak = None
    for _ in range(runs):
        if cuda:
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        result = operation()
        if cuda:
            torch.cuda.synchronize(device)
        times.append(1000 * (perf_counter() - start))
        if cuda:
            extra = torch.cuda.max_memory_allocated(device) - baseline
            peak = extra if peak is None else max(extra, peak)
        del result
    return {"median_ms": statistics.median(times), "cuda_peak_extra_mib": None if peak is None else peak / MIB}


def relative_l2(actual, reference):
    expected = reference.double()
    return float((actual.double() - expected).norm() / expected.norm().clamp_min(1e-30))


@torch.inference_mode()
def benchmark(system, image, probe, device, warmup, runs, compare_torch, save_outputs=None, reference_file=None):
    native = device.type == "cuda" and _plane_wave_cuda.available(False, device.index)
    backends = ("native_cuda", "torch") if compare_torch else ("native_cuda" if native else "torch",)
    operations = {
        "simulate": lambda: system.simulate(image),
        "adjoint": lambda: system.adjoint(probe),
        "simulate_then_adjoint": lambda: system.adjoint(system.simulate(image)),
        "beamform_envelope": lambda: system.beamform(
            probe, receive_f_number=1.75, receive_window="tukey25", envelope=True,
        ),
    }
    measurements = []
    reference = None
    for backend in backends:
        dispatch = patch.object(_plane_wave_cuda, "available", return_value=False) if compare_torch and (
            backend == "torch"
        ) else nullcontext()
        with dispatch:
            timings = {name: measure(op, device, warmup, runs) for name, op in operations.items()}
            outputs = {name: op().cpu() for name, op in operations.items()}
        expected_inner = (image.cpu().double() * outputs["adjoint"].double()).sum()
        actual_inner = (probe.cpu().double() * outputs["simulate"].double()).sum()
        error = (actual_inner - expected_inner).abs() / max(actual_inner.abs(), expected_inner.abs(), 1e-30)
        record = {"backend": backend, "timings": timings, "relative_adjoint_dot_error": float(error)}
        if reference is None:
            reference = outputs
            if save_outputs:
                np.savez(save_outputs, **{name: value.numpy() for name, value in outputs.items()})
            if reference_file:
                with np.load(reference_file) as stored:
                    errors = {}
                    for name, value in outputs.items():
                        expected = torch.from_numpy(stored[name])
                        if expected.shape != value.shape:
                            raise ValueError(f"Reference shape mismatch for {name}.")
                        errors[name] = relative_l2(value, expected)
                record["relative_l2_against_file"] = errors
        else:
            record["relative_l2_against_native"] = {
                name: relative_l2(actual, reference[name]) for name, actual in outputs.items()
            }
        measurements.append(record)
    return measurements


def analytic_point_rf(geometry, reflectivity, pulse, pulse_start):
    """Independent continuous piecewise-linear pulse samples for sparse points."""
    t = np.arange(geometry.n_samples) / geometry.sample_rate
    pulse_t = np.arange(-1, len(pulse) + 1) / geometry.sample_rate
    pulse = np.pad(pulse.astype(np.float64), (1, 1))
    traces = np.zeros((*reflectivity.shape[:2], *geometry.measurement_shape), dtype=np.float64)
    for batch, channel, row, column in np.argwhere(reflectivity != 0):
        x0, z0 = geometry.image_origin
        dz, dx = geometry.pixel_spacing
        x, z = x0 + column * dx, z0 + row * dz
        scale = reflectivity[batch, channel, row, column]
        for tx, angle in enumerate(geometry.transmit_angles):
            outgoing = x * math.sin(angle) + z * math.cos(angle)
            for rx, (rx_x, rx_z) in enumerate(geometry.receive_positions):
                returning = math.hypot(rx_x - x, rx_z - z)
                arrival = (outgoing + returning) / geometry.sound_speed + pulse_start
                delayed = t + geometry.time_origin[tx] - arrival
                traces[batch, channel, tx, rx] += scale * np.interp(delayed, pulse_t, pulse, left=0, right=0)
    return traces.astype(np.float32)


def train(device, steps):
    torch.manual_seed(SEED)
    geometry = PlaneWaveGeometry(
        image_shape=(9, 10), pixel_spacing=(0.00055, 0.00055), image_origin=(-0.002475, 0.0035),
        receive_positions=tuple((x, 0.0) for x in np.linspace(-0.0014, 0.0014, 9)),
        transmit_angles=(-0.17, 0.0, 0.17), sample_rate=SAMPLE_RATE, n_samples=256,
        sound_speed=SOUND_SPEED, time_origin=(0.25e-6, 0.0, -0.25e-6),
    )
    pulse, pulse_start = pulse_shape()
    system = PlaneWaveUltrasound(
        geometry, pulse, pulse_start=pulse_start, execution=ExecutionConfig(device=device, differentiable=True),
    )
    reflectivity = torch.zeros((2, 1, *geometry.image_shape))
    reflectivity[0, 0, 1, 2], reflectivity[0, 0, 6, 7] = 1.0, -0.65
    reflectivity[1, 0, 3, 6], reflectivity[1, 0, 7, 3] = 0.8, 0.55
    target = torch.from_numpy(analytic_point_rf(geometry, reflectivity.numpy(), pulse, pulse_start)).to(device)
    features = (reflectivity + 0.02 * torch.randn_like(reflectivity)).to(device)
    reflectivity = reflectivity.to(device)
    network = torch.nn.Sequential(
        torch.nn.Conv2d(1, 8, 3, padding=1), torch.nn.GELU(), torch.nn.Conv2d(8, 1, 1),
    ).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.025)
    scale = target.square().mean()
    gradient_norms = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = (system.simulate(network(features)) - target).square().mean() / scale
        if step == 0:
            initial_loss = float(loss.detach())
        loss.backward()
        gradient = torch.cat([parameter.grad.detach().reshape(-1) for parameter in network.parameters()])
        gradient_norms.append(float(gradient.norm()))
        optimizer.step()
    with torch.no_grad():
        final = network(features)
        final_loss = (system.simulate(final) - target).square().mean() / scale
        rf_error = relative_l2(system.simulate(reflectivity), target)
    return {
        "seed": SEED,
        "steps": steps,
        "objective": "RF MSE divided by target mean square",
        "target": "Independent NumPy piecewise-linear pulse response for four known point scatterers",
        "truth_forward_relative_l2": rf_error,
        "initial_loss": initial_loss,
        "final_loss": float(final_loss),
        "first_parameter_gradient_norm": gradient_norms[0],
        "last_parameter_gradient_norm": gradient_norms[-1],
        "all_gradients_finite": all(math.isfinite(norm) for norm in gradient_norms),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--transmits", type=int, default=9)
    parser.add_argument("--receivers", type=int, default=64)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--training-steps", type=int, default=25)
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--save-outputs", metavar="FILE.npz", help="Save primary backend outputs for comparison.")
    files.add_argument("--reference", metavar="FILE.npz", help="Compare outputs from the same seeded geometry.")
    parser.add_argument(
        "--compare-torch", action="store_true", help="Time the PyTorch fallback on the same CUDA device.",
    )
    args = parser.parse_args()
    if min(args.size, args.transmits, args.receivers, args.batch, args.runs, args.threads) < 1:
        parser.error("Size, transmits, receivers, batch, runs and threads must be positive.")
    if args.samples < 32 or min(args.warmup, args.training_steps) < 0:
        parser.error("Use at least 32 samples and nonnegative warmup and training step counts.")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("Choose CPU or an available CUDA device.")
    if args.compare_torch and (device.type != "cuda" or not _plane_wave_cuda.available(False, device.index)):
        parser.error("--compare-torch requires native CUDA plane-wave dispatch.")
    torch.set_num_threads(args.threads)
    geometry = benchmark_geometry(args.size, args.transmits, args.receivers, args.samples)
    pulse, pulse_start = pulse_shape()
    system = PlaneWaveUltrasound(geometry, pulse, pulse_start=pulse_start, execution=ExecutionConfig(device=device))
    generator = torch.Generator().manual_seed(SEED)
    image = torch.randn((args.batch, 1, *geometry.image_shape), generator=generator).to(device)
    probe = torch.randn((args.batch, 1, *geometry.measurement_shape), generator=generator).to(device)
    report = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "seed": SEED,
        "dtype": str(image.dtype),
        "input_shape": tuple(image.shape),
        "rf_shape": tuple(probe.shape),
        "pulse_taps": len(pulse),
        "warmup": args.warmup,
        "runs": args.runs,
        "memory_metric": "PyTorch CUDA allocator peak above live allocations at operation start",
        "measurements": benchmark(
            system, image, probe, device, args.warmup, args.runs, args.compare_torch, args.save_outputs, args.reference,
        ),
    }
    if args.training_steps:
        report["training"] = train(device, args.training_steps)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
