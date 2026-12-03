"""Compare OS-SART training costs by running with each checkout on PYTHONPATH.

The default keeps the historical 64³ replay benchmark. Larger presets use
independent analytic sphere chord integrals and a fixed, shuffled view order.

    python benchmark_results/compare_ossart.py --device cuda:1 --preset cone128 \
        --nonnegative-only --iterations 4 8 --subsets 8 --cache-mib 0 128

Use --optimizer-steps to train an upstream gain correction against the analytic
volume, then evaluate the reconstruction on a disjoint set of source angles.
CUDA allocator peaks exclude materials and inputs already live at entry. The
saved-tensor inventory comes from a separate untimed forward on the same input.
"""

import argparse
from dataclasses import replace
from inspect import signature
from itertools import product
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter
import weakref

import torch

import tactomo
from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, OSSARTConfig

from benchmark_fdk_scale import SPHERES, analytic_projection


MIB = 1024**2
PRESETS = {
    "legacy": ConeBeamGeometry((64, 64, 64), 20, (88, 80), (1.2, 1.2), 135.0, 45.0),
    "cone128": ConeBeamGeometry((128, 128, 128), 64, (192, 176), (1.15, 1.15), 450.0, 270.0),
    "cone160": ConeBeamGeometry((160, 160, 160), 80, (224, 208), (1.0, 1.0), 450.0, 270.0,
                                voxel_size=(0.8, 0.8, 0.8)),
}


def make_simulator(geometry, device, iterations, nonnegative, *, subsets=4, cache_bytes=0, activity_bytes=None):
    activity_options = {"activity_cache_bytes": activity_bytes} if activity_bytes is not None else {}
    return CTSimulator(
        geometry,
        layout="BCXYZ",
        execution=ExecutionConfig(device=device, differentiable=True),
        reconstruction=OSSARTConfig(
            max_iterations=iterations,
            n_subsets=subsets,
            tolerance=0.0,
            sensitivity_cache_bytes=cache_bytes,
            nonnegative=nonnegative,
            shuffle_seed=17,
            **activity_options,
        ),
    )


def measure(simulator, projections, probe):
    measured = projections.clone().requires_grad_()
    device = measured.device
    torch.cuda.synchronize(device)
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()

    reconstruction = simulator.reconstruct(measured)
    torch.cuda.synchronize(device)
    forward_ms = (perf_counter() - start) * 1000.0
    forward_peak = torch.cuda.max_memory_allocated(device) - baseline
    forward_live = torch.cuda.memory_allocated(device) - baseline
    forward_bytes_excluding_result = forward_live - reconstruction.untyped_storage().nbytes()

    torch.cuda.reset_peak_memory_stats(device)
    backward_start = perf_counter()
    (gradient,) = torch.autograd.grad(reconstruction, measured, probe)
    torch.cuda.synchronize(device)
    elapsed_ms = (perf_counter() - start) * 1000.0
    backward_ms = (perf_counter() - backward_start) * 1000.0
    backward_peak = torch.cuda.max_memory_allocated(device) - baseline
    return reconstruction.detach(), gradient.detach(), {
        "entry_allocated_mib": baseline / MIB,
        "forward_peak_mib": forward_peak / MIB,
        "forward_live_mib": forward_live / MIB,
        "forward_live_excluding_result_mib": forward_bytes_excluding_result / MIB,
        "backward_peak_mib": backward_peak / MIB,
        "forward_backward_peak_mib": max(forward_peak, backward_peak) / MIB,
        "forward_time_ms": forward_ms,
        "backward_time_ms": backward_ms,
        "time_ms": elapsed_ms,
    }


def measure_hvp(simulator, projections, phantom, direction):
    """Measure a real Hessian-vector product of the squared volume loss."""
    measured = projections.clone().requires_grad_()
    device = measured.device
    torch.cuda.synchronize(device)
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    output = simulator.reconstruct(measured)
    loss = 0.5 * (output - phantom).square().sum() / phantom.numel()
    (gradient,) = torch.autograd.grad(loss, measured, create_graph=True)
    torch.cuda.synchronize(device)
    graph_peak = torch.cuda.max_memory_allocated(device) - baseline
    graph_live = torch.cuda.memory_allocated(device) - baseline

    torch.cuda.reset_peak_memory_stats(device)
    (hvp,) = torch.autograd.grad(gradient, measured, direction)
    torch.cuda.synchronize(device)
    training_peak = max(graph_peak, torch.cuda.max_memory_allocated(device) - baseline)
    elapsed_ms = (perf_counter() - start) * 1000
    if not torch.isfinite(hvp).all().item():
        raise RuntimeError("OS-SART produced a non-finite Hessian-vector product.")
    return hvp, {
        "create_graph_peak_mib": graph_peak / MIB,
        "create_graph_live_mib": graph_live / MIB,
        "hvp_training_peak_mib": training_peak / MIB,
        "hvp_time_ms": elapsed_ms,
        "hvp_l2": float(torch.linalg.vector_norm(hvp)),
    }


def saved_tensor_inventory(simulator, projections):
    callbacks = []

    def pack(tensor):
        payload = tensor.detach()
        if payload.numel():
            storage = payload.untyped_storage()
            callbacks.append((weakref.ref(payload), payload.device, storage.data_ptr(), storage.nbytes(),
                              str(payload.dtype), payload.device.type == "cpu" and payload.is_pinned()))
        return payload

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        reconstruction = simulator.reconstruct(projections.clone().requires_grad_())
    retained = {"cuda": {}, "host": {}}
    count = {"cuda": 0, "host": 0}
    for payload, device, pointer, storage_bytes, dtype, pinned in callbacks:
        if payload() is not None:
            side = "cuda" if device.type == "cuda" else "host"
            retained[side][device, pointer] = (storage_bytes, dtype, pinned)
            count[side] += 1
    del reconstruction
    result = {"autograd_saved_tensor_count": sum(count.values())}
    for side, storages in retained.items():
        by_dtype = {}
        count_by_dtype = {}
        for storage_bytes, dtype, _ in storages.values():
            by_dtype[dtype] = by_dtype.get(dtype, 0) + storage_bytes
            count_by_dtype[dtype] = count_by_dtype.get(dtype, 0) + 1
        result[f"autograd_saved_{side}_tensor_count"] = count[side]
        result[f"autograd_saved_{side}_storage_count"] = len(storages)
        result[f"autograd_saved_{side}_storage_bytes"] = sum(by_dtype.values())
        result[f"autograd_saved_{side}_storage_bytes_by_dtype"] = by_dtype
        result[f"autograd_saved_{side}_storage_count_by_dtype"] = count_by_dtype
    result["autograd_saved_pinned_host_storage_bytes"] = sum(
        nbytes for nbytes, _, pinned in retained["host"].values() if pinned
    )
    return result


def build_phantom(geometry, simulator, device, analytic):
    if not analytic:
        coordinates = [torch.linspace(-1, 1, n, dtype=torch.float32, device=device) for n in geometry.volume_size]
        x, y, z = coordinates
        radius2 = x[:, None, None].square() + y[None, :, None].square() + z[None, None, :].square()
        phantom = (0.65 + 0.35 * (-3 * radius2).exp())[None, None]
        return phantom, simulator.project(phantom)
    x, y, z = [
        (torch.arange(n, dtype=torch.float32, device=device) - (n - 1) / 2) * d
        for n, d in zip(geometry.volume_size, geometry.voxel_size)
    ]
    phantom = torch.zeros(geometry.volume_size, dtype=torch.float32, device=device)
    for _, (cx, cy, cz), radius, attenuation in SPHERES:
        distance2 = (x[:, None, None] - cx).square() + (y[None, :, None] - cy).square() + (z[None, None, :] - cz).square()
        phantom.add_((distance2 <= radius**2).to(phantom.dtype), alpha=attenuation)
    return phantom[None, None], analytic_projection(geometry, 4)[None, None].to(device)


def held_out_data(geometry, phantom, count, device, analytic):
    step = math.tau / geometry.n_angles
    start = step / 2
    stop = start + step * (geometry.n_angles // count) * count
    heldout = replace(geometry, n_angles=count, angle_range=(start, stop), angle_endpoint=False)
    scanner = CTSimulator(heldout, layout="BCXYZ", execution=ExecutionConfig(device=device))
    reference = analytic_projection(heldout, 4)[None, None].to(device) if analytic else scanner.project(phantom)
    return scanner, reference


def relative_l2(value, reference):
    return float(torch.linalg.vector_norm(value - reference) / torch.linalg.vector_norm(reference))


def train_gain(simulator, projections, phantom, heldout, reference, steps, learning_rate):
    # Deliberately perturb the upstream sinogram by a fixed physical gain. The
    # reconstruction sees only the training views. Its volume loss trains the
    # positive correction through the public differentiable route.
    attenuation = 0.70
    measured = projections * attenuation
    log_gain = torch.nn.Parameter(measured.new_zeros(()))
    optimizer = torch.optim.Adam([log_gain], lr=learning_rate)
    normalizer = phantom.square().sum()

    @torch.no_grad()
    def assess():
        output = simulator.reconstruct(measured * log_gain.exp())
        return {
            "image_relative_l2": relative_l2(output, phantom),
            "heldout_projection_relative_l2": relative_l2(heldout.project(output), reference),
            "gain": float(log_gain.exp()),
        }

    initial = assess()
    losses, gradients, peaks = [], [], []
    device = projections.device
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        output = simulator.reconstruct(measured * log_gain.exp())
        loss = (output - phantom).square().sum() / normalizer
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize(device)
        peaks.append((torch.cuda.max_memory_allocated(device) - baseline) / MIB)
        losses.append(float(loss.detach()))
        gradients.append(float(log_gain.grad))
        del output, loss
    return {
        "steps": steps,
        "learning_rate": learning_rate,
        "injected_gain": attenuation,
        "heldout_angles_rad": heldout.geometry.angles.tolist(),
        "initial": initial,
        "final": assess(),
        "training_loss": losses,
        "gain_log_gradients": gradients,
        "optimizer_step_peak_mib": max(peaks),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, nargs="+", default=(1, 8))
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preset", choices=tuple(PRESETS), default="legacy")
    parser.add_argument("--volume-size", type=int, nargs=3, metavar=("NX", "NY", "NZ"))
    parser.add_argument("--detector-size", type=int, nargs=2, metavar=("NU", "NV"))
    parser.add_argument("--detector-spacing", type=float, nargs=2, metavar=("DU", "DV"))
    parser.add_argument("--voxel-size", type=float, nargs=3, metavar=("DX", "DY", "DZ"))
    parser.add_argument("--source-distance", type=float)
    parser.add_argument("--detector-distance", type=float)
    parser.add_argument("--views", type=int)
    parser.add_argument("--subsets", type=int, default=4)
    parser.add_argument("--cache-mib", type=float, nargs="+", default=(0.0,),
                        help="One or more sensitivity cache limits, in MiB.")
    parser.add_argument("--activity-cache-mib", type=float, nargs="+",
                        help="CUDA clamp-mask limits in MiB. Omit to use the installed version's default.")
    constraint = parser.add_mutually_exclusive_group()
    constraint.add_argument("--nonnegative-only", action="store_true")
    constraint.add_argument("--unconstrained-only", action="store_true")
    parser.add_argument("--optimizer-steps", type=int, default=0)
    parser.add_argument("--higher-order", action="store_true", help="Measure one Hessian-vector product per case.")
    parser.add_argument("--learning-rate", type=float, default=0.06)
    parser.add_argument("--holdout-views", type=int, default=8)
    parser.add_argument("--save-arrays", type=Path, help="Save each final reconstruction and gradient as CPU tensors.")
    args = parser.parse_args()
    if min(*args.iterations, args.repeat, args.subsets, args.holdout_views) <= 0:
        parser.error("Iterations, repeat, subsets and holdout view count must be positive.")
    if min(args.warmup, args.optimizer_steps) < 0 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Warmup and optimizer steps must be nonnegative and learning rate must be positive.")
    if any(not math.isfinite(mib) or not 0 <= mib * MIB < 2**63
           for mib in (*args.cache_mib, *(args.activity_cache_mib or ()))):
        parser.error("Cache sizes must be nonnegative and fit in 64-bit bytes.")
    if args.activity_cache_mib and "activity_cache_bytes" not in signature(OSSARTConfig).parameters:
        parser.error("The selected TacTomo version does not support --activity-cache-mib. Omit for the baseline.")
    if not torch.cuda.is_available():
        parser.error("This benchmark measures PyTorch allocations on CUDA.")
    device = torch.device(args.device)
    if device.type != "cuda" or (device.index is not None and device.index >= torch.cuda.device_count()):
        parser.error("--device must select an available CUDA device.")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    overrides = {
        "volume_size": args.volume_size,
        "detector_size": args.detector_size,
        "detector_spacing": args.detector_spacing,
        "voxel_size": args.voxel_size,
        "source_distance": args.source_distance,
        "detector_distance": args.detector_distance,
        "n_angles": args.views,
    }
    geometry = replace(PRESETS[args.preset], **{key: value for key, value in overrides.items() if value is not None})
    if args.optimizer_steps and args.holdout_views > geometry.n_angles:
        parser.error("--holdout-views cannot exceed the number of training views.")
    analytic = args.preset != "legacy"
    simulator = make_simulator(geometry, device, 1, False)
    with torch.no_grad():
        phantom, projections = build_phantom(geometry, simulator, device, analytic)
        generator = torch.Generator(device=device).manual_seed(7)
        probe = torch.randn(phantom.shape, dtype=torch.float32, device=device, generator=generator)
        if args.higher_order:
            direction = torch.randn(projections.shape, dtype=projections.dtype, device=device, generator=generator)
        if args.optimizer_steps:
            heldout, heldout_reference = held_out_data(geometry, phantom, args.holdout_views, device, analytic)

    print(json.dumps({
        "module": str(Path(tactomo.__file__).resolve()),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "image_shape": geometry.volume_size,
        "measurement_shape": simulator.projection_shape,
        "preset": args.preset,
        "voxel_size_mm": geometry.voxel_size,
        "detector_spacing_mm": geometry.detector_spacing,
        "source_to_isocenter_mm": geometry.source_distance,
        "source_to_detector_mm": geometry.source_distance + geometry.detector_distance,
        "projection_source": "analytic_sphere_chords" if analytic else "joseph_dense_smooth_volume",
        "subsets": min(args.subsets, geometry.n_angles),
        "repeat": args.repeat,
        "warmup": args.warmup,
    }), flush=True)

    outputs = {}
    constraints = (True,) if args.nonnegative_only else (False,) if args.unconstrained_only else (False, True)
    activities = args.activity_cache_mib or (None,)
    for nonnegative, iterations, cache_mib, activity_mib in product(
        constraints, args.iterations, args.cache_mib, activities,
    ):
        cache_bytes = int(cache_mib * MIB)
        activity_bytes = int(activity_mib * MIB) if activity_mib is not None else None
        simulator = make_simulator(
            geometry, device, iterations, nonnegative, subsets=args.subsets, cache_bytes=cache_bytes,
            activity_bytes=activity_bytes,
        )
        name = f"{'nonnegative' if nonnegative else 'unconstrained'}_{iterations}"
        if len(args.cache_mib) > 1:
            name += f"_cache_{cache_bytes}"
        if len(activities) > 1:
            name += f"_activity_{activity_bytes}"
        for _ in range(args.warmup):
            measure(simulator, projections, probe)
        samples = []
        for sample_index in range(args.repeat):
            reconstruction, gradient, sample = measure(simulator, projections, probe)
            samples.append(sample)
            if sample_index == args.repeat - 1:
                image_error = relative_l2(reconstruction, phantom)
                if not torch.isfinite(gradient).all().item():
                    raise RuntimeError("OS-SART produced a non-finite input gradient.")
                if args.save_arrays is not None:
                    outputs[name] = {"reconstruction": reconstruction.cpu(), "gradient": gradient.cpu()}
            del reconstruction, gradient
        metrics = {
            key: (median if key.endswith("time_ms") else max)(sample[key] for sample in samples)
            for key in samples[0]
        }
        report = {
            "nonnegative": nonnegative, "iterations": iterations, "sensitivity_cache_bytes": cache_bytes,
            "activity_cache_bytes": getattr(simulator.reconstruction_config, "activity_cache_bytes", None),
            "image_relative_l2": image_error,
            "projection_mse_by_iteration": list(simulator.reconstructor.convergence_history),
            **metrics, **saved_tensor_inventory(simulator, projections),
        }
        if args.higher_order:
            hvp, report["higher_order"] = measure_hvp(simulator, projections, phantom, direction)
            if args.save_arrays is not None:
                outputs[name]["hvp"] = hvp.cpu()
            del hvp
        if args.optimizer_steps:
            report["optimizer"] = train_gain(
                simulator, projections, phantom, heldout, heldout_reference, args.optimizer_steps, args.learning_rate,
            )
        print(json.dumps(report, allow_nan=False), flush=True)

    if args.save_arrays is not None:
        torch.save(outputs, args.save_arrays)


if __name__ == "__main__":
    main()
