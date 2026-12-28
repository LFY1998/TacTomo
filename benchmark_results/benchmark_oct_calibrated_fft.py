"""Compare calibrated OCT FFT with an equivalent, cached dense transform.

    python benchmark_results/benchmark_oct_calibrated_fft.py --device cuda --lines 2048 --chunk-size 256

The dense matrix folds in independently computed linear interpolation,
apodization and phase correction. Timings exclude the setup of both models.
"""

from __future__ import annotations

import argparse
import json
import math
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.oct import OCTCalibration, OCTFFTReconstructor
from tactomo.oct import _fft_cuda


def data_and_calibration(lines, samples, fft_size):
    coordinate = np.linspace(-1, 1, samples)
    wave = 4680 + 385 * (0.5 * (coordinate + 1) + 0.04 * (1 - coordinate**2))
    phase = 7.3 * coordinate**2 + 1.4 * coordinate**3
    background = 10.0 + 0.32 * np.cos(4 * coordinate)
    calibration = OCTCalibration(wave, background=background, dispersion_phase_rad=phase, refractive_index=1.37)
    step = (wave[-1] - wave[0]) / (samples - 1)
    depth = math.pi / (calibration.refractive_index * fft_size * step)
    # Independent fringes from two reflectors over a mildly varying surface.
    lateral = np.arange(lines) / lines
    optical_depth = depth * (0.10 * fft_size + 0.02 * fft_size * np.sin(4 * lateral))
    deeper = optical_depth + depth * (0.065 * fft_size)
    sample = (0.45 + 0.21j) * np.exp(2j * calibration.refractive_index * optical_depth[:, None] * wave)
    sample += (0.13 - 0.16j) * np.exp(2j * calibration.refractive_index * deeper[:, None] * wave)
    fringe = 2 * (sample * np.exp(1j * phase)).real
    return (fringe + background).astype(np.float32), calibration


def dense_operator(calibration, fft_size, device):
    wave = np.asarray(calibration.wavenumbers)
    uniform = np.linspace(wave[0], wave[-1], wave.size)
    physical = math.pi * np.arange((fft_size + 1) // 2) / (
        calibration.refractive_index * ((wave[-1] - wave[0]) / (wave.size - 1)) * fft_size
    )
    phase = np.interp(uniform, wave, calibration.dispersion_phase_rad)
    window = np.hanning(wave.size)
    weight = window / window.sum() * np.exp(-1j * phase)
    basis = weight[:, None] * np.exp(-2j * calibration.refractive_index * np.outer(uniform, physical))
    bins = np.clip(np.searchsorted(wave, uniform, side="right"), 1, wave.size - 1)
    fraction = (uniform - wave[bins - 1]) / (wave[bins] - wave[bins - 1])
    matrix = np.zeros_like(basis)
    np.add.at(matrix, bins - 1, basis * (1 - fraction[:, None]))
    np.add.at(matrix, bins, basis * fraction[:, None])
    return torch.from_numpy(matrix.astype(np.complex64)).to(device)


def measure(operation, repeats, device):
    operation()
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    seconds = []
    for _ in range(repeats):
        start = perf_counter()
        result = operation()
        if cuda:
            torch.cuda.synchronize(device)
        seconds.append(perf_counter() - start)
        del result
    return {
        "median_ms": float(1000 * np.median(seconds)),
        "cuda_extra_peak_mib": (torch.cuda.max_memory_allocated(device) - baseline) / 2**20 if cuda else None,
    }


def relative_l2(actual, reference):
    return float(((actual - reference).norm() / reference.norm()).detach())


def train(calibration, raw_cpu, fft_size, device):
    count = min(32, len(raw_cpu))
    model = OCTFFTReconstructor(
        calibration, layout="XZ", fft_size=fft_size, execution=ExecutionConfig(device=device, differentiable=True),
    )
    clean = torch.from_numpy(raw_cpu[:count]).to(device)
    target = model(clean).detach()
    generator = torch.Generator(device=device).manual_seed(132)
    noise = torch.randn(clean.shape, generator=generator, device=device) * 0.13
    # Include a fixed pixel-pattern error that repeated lateral samples can learn.
    axis = torch.linspace(0, math.tau * 32, clean.shape[-1], device=device)
    noisy = clean + noise + 0.25 * axis.sin()
    background = torch.tensor(calibration.background, dtype=clean.dtype, device=device)
    features = (noisy - background).reshape(1, 1, *noisy.shape)
    torch.manual_seed(139)
    network = torch.nn.Sequential(
        torch.nn.Conv2d(1, 8, 3, padding=1), torch.nn.Tanh(), torch.nn.Conv2d(8, 1, 3, padding=1),
    ).to(device)
    torch.nn.init.zeros_(network[-1].weight)
    torch.nn.init.zeros_(network[-1].bias)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.009)
    losses = []
    for iteration in range(13):
        corrected = noisy + network(features)[0, 0]
        loss = (model(corrected) - target).abs().square().sum() / target.abs().square().sum()
        losses.append(float(loss.detach()))
        if iteration < 12:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in network.parameters()):
                raise RuntimeError("Expected finite network gradients through the calibrated FFT.")
            optimizer.step()
    return losses


def evaluate(args, device):
    raw_cpu, calibration = data_and_calibration(args.lines, args.samples, args.fft_size)
    raw = torch.from_numpy(raw_cpu).to(device)

    def fft():
        return OCTFFTReconstructor(
            calibration, layout="XZ", fft_size=args.fft_size, line_chunk_size=args.chunk_size,
            execution=ExecutionConfig(device=device, differentiable=True),
        )

    model = fft()
    matrix = dense_operator(calibration, args.fft_size, device)
    background = torch.tensor(calibration.background, dtype=raw.dtype, device=device)
    generator = torch.Generator(device=device).manual_seed(881)
    probe = torch.randn((args.lines, model.image_shape[0]), dtype=matrix.dtype, device=device, generator=generator)
    differentiable = raw.detach().requires_grad_()

    def dense(data):
        return (data - background).to(dtype=matrix.dtype) @ matrix

    def derivative(operator):
        return torch.autograd.grad(operator(differentiable), differentiable, probe)[0]

    results = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "fft_regridding": "native_cuda" if model._plan.cuda_regridding is not None else "torch",
        "torch": torch.__version__, "lines": args.lines, "samples": args.samples, "fft_size": args.fft_size,
        "positive_depth_bins": model.image_shape[0], "repeats": args.repeats, "line_chunk_size": args.chunk_size,
        "dense_matrix_mib": matrix.numel() * matrix.element_size() / 2**20,
        "relative_l2": {
            "profile": relative_l2(model(raw), dense(raw)),
            "raw_gradient": relative_l2(derivative(model), derivative(dense)),
        },
    }
    operators = {"calibrated_fft": model, "cached_dense": dense}
    if args.compare_torch:
        with patch.object(_fft_cuda, "available", return_value=False):
            operators["pure_torch_fft"] = fft()
    for name, operator in operators.items():
        results[name] = {
            "forward": measure(lambda: operator(raw), args.repeats, device),
            "forward_backward": measure(lambda: derivative(operator), args.repeats, device),
        }
    if args.train:
        results["synthetic_conv2d_training_relative_mse"] = train(calibration, raw_cpu, args.fft_size, device)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lines", type=int, default=512)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--fft-size", type=int)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--compare-torch", action="store_true", help="Include the Torch regridding path")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if args.fft_size is None:
        args.fft_size = args.samples
    if args.samples < 8 or args.fft_size < args.samples or min(args.lines, args.chunk_size, args.repeats, args.threads) < 1:
        parser.error("Use at least eight samples, fft-size >= samples and positive lines, chunk size, repeats and threads.")
    torch.set_num_threads(args.threads)
    print(json.dumps(evaluate(args, torch.device(args.device)), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
