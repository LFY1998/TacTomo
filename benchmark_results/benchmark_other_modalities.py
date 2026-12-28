"""Check and time SPECT, PET, pulse echo ultrasound and spectral-domain OCT.

Phantoms use deterministic measurements in each model's native units. The
operator checks use seeded signed input and measurement probes. The wall-time
measurements include device synchronization and exclude model construction
and input transfers. CUDA allocation peaks report extra PyTorch-allocated
memory above the model and inputs after warmup.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.oct import SpectralDomainOCT, SpectralGeometry
from tactomo.pet import RingGeometry, RingPET
from tactomo.spect import ParallelHoleCollimator, ParallelHoleGeometry, ParallelHoleSPECT
from tactomo.ultrasound import PulseEchoGeometry, PulseEchoUltrasound


_MIB = 1024**2
_CHECK_TOLERANCE = 1e-4


def _emission_phantom():
    axis = torch.linspace(-1, 1, 64)
    y, x = axis[:, None], axis[None, :]
    body = (x / 0.76).square() + (y / 0.83).square() <= 1
    left = ((x + 0.23) / 0.19).square() + ((y - 0.17) / 0.30).square() <= 1
    right = ((x - 0.28) / 0.14).square() + ((y + 0.27) / 0.16).square() <= 1
    return 0.26 * body + 0.66 * left + 0.38 * right, body


def _spect(execution):
    phantom, body = _emission_phantom()
    geometry = ParallelHoleGeometry(
        tuple(phantom.shape), n_detectors=96, detector_spacing=1.0,
        angles=np.linspace(0, math.tau, 60, endpoint=False), dwell_time=4.0, detector_efficiency=0.3,
    )
    return ParallelHoleSPECT(
        geometry, layout="HW", attenuation=0.012 * body, detector_response=(0.08, 0.84, 0.08),
        execution=execution,
    ), phantom


def _spect_collimator(execution):
    phantom, body = _emission_phantom()
    angles = np.linspace(0, math.tau, 60, endpoint=False)
    geometry = ParallelHoleGeometry(
        tuple(phantom.shape), n_detectors=96, detector_spacing=3.0,
        angles=angles, pixel_spacing=(3.0, 3.0), orbit_radius_mm=150 + 18 * np.cos(2 * angles),
        dwell_time=4.0, detector_efficiency=0.3,
    )
    return ParallelHoleSPECT(
        geometry, layout="HW", attenuation=0.012 * body,
        collimator=ParallelHoleCollimator(2.5, 40.0, intrinsic_fwhm_mm=3.8), execution=execution,
    ), phantom


def _pet(execution):
    phantom, body = _emission_phantom()
    geometry = RingGeometry(tuple(phantom.shape), n_detectors=64, detector_radius=50.0, dwell_time=3.0)
    return RingPET(
        geometry, layout="HW", attenuation=0.01 * body, sensitivity=0.28, execution=execution,
    ), phantom


def _ultrasound(execution):
    sample_rate = 16e6
    sensors = tuple((float(x), 0.0) for x in np.linspace(-0.009, 0.009, 11))
    geometry = PulseEchoGeometry(
        image_shape=(40, 48), pixel_spacing=(0.00045, 0.00035), image_origin=(-0.008225, 0.0045),
        transmit_positions=sensors, sample_rate=sample_rate, n_samples=640,
    )
    offsets = np.arange(-6, 7)
    pulse = np.cos(2 * np.pi * 3.2e6 * offsets / sample_rate) * np.exp(-0.5 * (offsets / 2.3)**2)
    phantom = torch.zeros(geometry.image_shape)
    phantom[8, 12], phantom[18, 32], phantom[31, 20] = 1.0, -0.75, 0.6
    return PulseEchoUltrasound(
        geometry, pulse, pulse_start=-6 / sample_rate, layout="HW", execution=execution,
    ), phantom


def _oct(execution, *, samples=192, depths=80, dk=18.0):
    refractive_index = 1.38
    depth_grid = (math.pi / (refractive_index * samples * dk)) * np.arange(1, depths + 1)
    geometry = SpectralGeometry(4850.0 + dk * np.arange(samples), depth_grid, refractive_index=refractive_index)
    lateral = torch.arange(128)
    first_layer = 19 + torch.round(3 * torch.sin(lateral * 0.09)).long()
    second_layer = 54 + torch.round(4 * torch.cos(lateral * 0.055)).long()
    phantom = torch.zeros((len(lateral), geometry.n_depths), dtype=torch.complex64)
    phantom[lateral, first_layer] = 0.04 * torch.exp(1j * lateral * 0.06)
    phantom[lateral[14:116], second_layer[14:116]] = 0.022 - 0.013j
    return SpectralDomainOCT(geometry, layout="XZ", reference=2.0, execution=execution), phantom


_FACTORIES = {"spect": _spect, "pet": _pet, "ultrasound": _ultrasound, "oct": _oct}
_DEFAULT_MODALITIES = tuple(_FACTORIES)
_FACTORIES["spect_collimator"] = _spect_collimator
_FACTORIES["oct_matched"] = lambda execution: _oct(execution, samples=1024, depths=384, dk=3.0)


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure(operation, device, repeats, warmup):
    for _ in range(warmup):
        operation()
    _synchronize(device)
    times = []
    peak = None
    for _ in range(repeats):
        if device.type == "cuda":
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        result = operation()
        _synchronize(device)
        times.append((time.perf_counter() - start) * 1000)
        if device.type == "cuda":
            extra = torch.cuda.max_memory_allocated(device) - baseline
            peak = extra if peak is None else max(peak, extra)
        del result
    return {"median_ms": statistics.median(times), "cuda_peak_extra_mib": None if peak is None else peak / _MIB}


def _norm(tensor):
    dtype = torch.complex128 if tensor.is_complex() else torch.float64
    return torch.linalg.vector_norm(tensor.to(dtype))


def _relative_l2(actual, expected):
    return float(_norm(actual - expected) / _norm(expected).clamp_min(torch.finfo(torch.float64).tiny))


def _reconstruction_error(actual, expected):
    return {
        "rmse": float(_norm(actual - expected) / math.sqrt(expected.numel())),
        "relative_l2": _relative_l2(actual, expected),
    }


def _check_relative_errors(name, errors):
    for quantity, error in errors.items():
        if not math.isfinite(error) or error > _CHECK_TOLERANCE:
            raise RuntimeError(f"{name} {quantity} relative error {error:.3g} exceeds {_CHECK_TOLERANCE:.3g}.")


def _train_spect(model, phantom, measurements):
    features = (phantom / phantom.max()).sqrt()[None, None]
    support = phantom > 0
    network = torch.nn.Conv2d(1, 1, 1, device=phantom.device)
    torch.nn.init.zeros_(network.weight)
    torch.nn.init.zeros_(network.bias)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.08)
    scale = measurements.square().mean()

    def objective():
        activity = torch.nn.functional.softplus(network(features)[0, 0]) * support
        return (model.simulate(activity) - measurements).square().mean() / scale

    errors = []
    for _ in range(6):
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        if not torch.isfinite(network.weight.grad).all() or not network.weight.grad.abs().sum() > 0:
            raise RuntimeError("Expected a finite nonzero activity-network gradient through SPECT.")
        errors.append(float(loss.detach()))
        optimizer.step()
    with torch.no_grad():
        errors.append(float(objective()))
    if not errors[-1] < errors[0]:
        raise RuntimeError("SPECT network training did not improve the simulated count loss.")
    return {"relative_count_mse": errors}


def _run_modality(name, device, repeats, warmup, iterations, seed, compare_spect_autograd):
    execution = ExecutionConfig(device=device, differentiable=True)
    _synchronize(device)
    if device.type == "cuda":
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    model, cpu_phantom = _FACTORIES[name](execution)
    _synchronize(device)
    setup = {"ms": (time.perf_counter() - start) * 1000}
    if device.type == "cuda":
        setup["cuda_retained_mib"] = (torch.cuda.memory_allocated(device) - baseline) / _MIB
        setup["cuda_peak_extra_mib"] = (torch.cuda.max_memory_allocated(device) - baseline) / _MIB
    phantom = cpu_phantom.to(device)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    image = torch.randn(phantom.shape, dtype=phantom.dtype, generator=generator).to(device)
    with torch.no_grad():
        measurements = model.simulate(phantom)
        encoded_image = model.simulate(image)
    probe = torch.randn(measurements.shape, dtype=measurements.dtype, generator=generator).to(device)
    differentiable_image = image.requires_grad_()

    def backward():
        simulated = model.simulate(differentiable_image)
        return torch.autograd.grad(simulated, differentiable_image, probe)[0]

    reconstruction_options = {"iterations": iterations} if name in ("spect", "spect_collimator", "pet") else {}
    with torch.no_grad():
        adjoint = model.adjoint(probe)
        reconstruction = model.reconstruct(measurements, **reconstruction_options)
    derivative = backward()
    reduction_dtype = torch.complex128 if image.is_complex() else torch.float64
    left = torch.vdot(encoded_image.flatten().to(reduction_dtype), probe.flatten().to(reduction_dtype))
    right = torch.vdot(image.flatten().to(reduction_dtype), adjoint.flatten().to(reduction_dtype))
    inner_error = float(
        ((left - right).abs() / torch.maximum(left.abs(), right.abs()).clamp_min(1e-30)).detach()
    )
    checks = {"adjoint_inner_product": inner_error, "input_gradient_vs_adjoint": _relative_l2(derivative, adjoint)}
    _check_relative_errors(name, checks)

    options = {
        "simulate": lambda: model.simulate(phantom),
        "adjoint": lambda: model.adjoint(probe),
        "reconstruct": lambda: model.reconstruct(measurements, **reconstruction_options),
    }
    references = {
        "simulate": measurements, "adjoint": adjoint, "input_gradient": derivative, "reconstruct": reconstruction,
    }
    is_oct = isinstance(model, SpectralDomainOCT)
    reconstruction_errors = {"linear_field" if is_oct else "noiseless": _reconstruction_error(reconstruction, phantom)}
    with torch.no_grad():
        if is_oct:
            raw = model.interferogram(phantom)
            _synchronize(device)
            start = time.perf_counter()
            recovered = model.reconstruct_interferogram(raw)
            _synchronize(device)
            setup["first_interferogram_reconstruction_ms"] = (time.perf_counter() - start) * 1000
            reconstruction_errors["interferogram"] = _reconstruction_error(recovered, phantom)
            options["interferogram"] = lambda: model.interferogram(phantom)
            options["reconstruct_interferogram"] = lambda: model.reconstruct_interferogram(raw)
            references.update(interferogram=raw, reconstruct_interferogram=recovered)
        timings = {operation: _measure(call, device, repeats, warmup) for operation, call in options.items()}
    timings["forward_backward"] = _measure(backward, device, repeats, warmup)
    report = {
        "image_shape": tuple(phantom.shape),
        "measurement_shape": tuple(measurements.shape),
        "dtype": str(phantom.dtype).removeprefix("torch."),
        "setup": setup,
        "reconstruction_options": reconstruction_options,
        "checks": checks,
        "reconstruction_error": reconstruction_errors,
        "timings": timings,
    }
    if name == "spect_collimator":
        report["network_training"] = _train_spect(model, phantom, measurements)
        if compare_spect_autograd:
            from unittest.mock import patch

            from tactomo.core._linear import MatchedLinearTransform

            with patch.object(MatchedLinearTransform, "apply", new=lambda data, operator, transpose: operator.evaluate(data, transpose)):
                generic = backward()
                timings["forward_backward_generic_autograd"] = _measure(backward, device, repeats, warmup)
            error = _relative_l2(generic, derivative)
            _check_relative_errors("SPECT collimator gradient", {"generic_autograd_vs_cached_transpose": error})
            checks["generic_autograd_vs_cached_transpose"] = error
    return report, {operation: value.detach().cpu() for operation, value in references.items()}


def run(devices, modalities, repeats, warmup, iterations, seed, compare_spect_autograd=False):
    runs = {str(device): {} for device in devices}
    parity = {}
    for name in modalities:
        reference = None
        for device in devices:
            report, outputs = _run_modality(name, device, repeats, warmup, iterations, seed, compare_spect_autograd)
            runs[str(device)][name] = report
            if device.type == "cpu":
                reference = outputs
            elif reference is not None:
                errors = {key: _relative_l2(outputs[key], data) for key, data in reference.items()}
                _check_relative_errors(f"{name} CPU/CUDA", errors)
                parity[name] = errors
    return {
        "torch": torch.__version__,
        "torch_cpu_threads": torch.get_num_threads(),
        "gpu": next((torch.cuda.get_device_name(device) for device in devices if device.type == "cuda"), None),
        "seed": seed,
        "repeats": repeats,
        "warmup": warmup,
        "adjoint_gradient_and_parity_relative_tolerance": _CHECK_TOLERANCE,
        "runs": runs,
        "cpu_cuda_relative_l2": parity,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, cuda:N, or both for CPU/CUDA comparison")
    parser.add_argument("--modalities", nargs="+", choices=tuple(_FACTORIES), default=_DEFAULT_MODALITIES)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=18, help="Number of ML-EM iterations for SPECT and PET")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument("--compare-spect-autograd", action="store_true", help="Replay the collimator benchmark with generic PyTorch autograd.")
    args = parser.parse_args()
    if min(args.repeats, args.warmup, args.iterations, args.threads) < 1:
        parser.error("Warmup, repeats, iterations, and threads must be positive.")
    if args.compare_spect_autograd and "spect_collimator" not in args.modalities:
        parser.error("--compare-spect-autograd requires --modalities spect_collimator.")
    if args.device == "both":
        devices = (torch.device("cpu"), torch.device("cuda"))
    else:
        try:
            devices = (torch.device(args.device),)
        except RuntimeError:
            parser.error("Choose cpu, cuda, cuda:N, or both.")
    for device in devices:
        if device.type not in ("cpu", "cuda"):
            parser.error("Choose cpu, cuda, cuda:N, or both.")
        if device.type == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable.")
    torch.set_num_threads(args.threads)
    report = run(devices, args.modalities, args.repeats, args.warmup, args.iterations, args.seed, args.compare_spect_autograd)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
