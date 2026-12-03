"""Independent event simulation and PyTorch benchmarks for binned TOF PET."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.core._linear import MatchedLinearTransform
from tactomo.pet import PETTimeOfFlight, RingGeometry, RingPET

if __package__:
    from .benchmark_other_modalities import _measure, _relative_l2, _synchronize
else:
    from benchmark_other_modalities import _measure, _relative_l2, _synchronize


LIGHT_MM_PS = 0.299792458


def _phantom(dwell_time):
    size, pitch, count, radius = 64, 3.0, 112, 162.0
    axis = (np.arange(size) - (size - 1) / 2) * pitch
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    body = (xx / 78)**2 + (yy / 86)**2 <= 1
    hot = (xx + 25)**2 + (yy - 18)**2 <= 14**2
    small = (xx - 31)**2 + (yy + 28)**2 <= 9**2
    cold = (xx - 9)**2 + (yy - 29)**2 <= 16**2
    activity = 0.8 * body + 2.1 * hot + 2.7 * small - 0.8 * cold
    attenuation = 0.0096 * body + 0.0034 * (body & (xx > 20))
    angles = np.arange(count) * (math.tau / count)
    detectors = radius * np.column_stack((np.cos(angles), np.sin(angles)))
    i, j = np.triu_indices(count, 1)
    near_body = np.linalg.norm((detectors[i] + detectors[j]) / 2, axis=-1) < 96.0
    pairs = np.column_stack((i[near_body], j[near_body]))
    sensitivity = 0.76 + 0.14 * np.cos(angles[pairs[:, 0]] + angles[pairs[:, 1]])
    tof = PETTimeOfFlight(
        (-math.inf, *(55 * np.arange(-7.5, 8.5)), math.inf), 214.0,
        timing_offset_ps=16 * np.sin(angles[pairs[:, 0]] - angles[pairs[:, 1]]),
    )
    geometry = RingGeometry((size, size), count, radius, detector_pairs=pairs, pixel_spacing=(pitch, pitch), dwell_time=dwell_time)
    return geometry, tof, detectors, activity, attenuation, sensitivity


def _intersect_pixels(geometry, hit_a, hit_b):
    height, width = geometry.image_shape
    dy, dx = geometry.pixel_spacing
    y0 = (np.arange(height) - height / 2) * dy
    x0 = (np.arange(width) - width / 2) * dx
    span = np.linalg.norm(hit_b - hit_a)
    direction = (hit_b - hit_a) / span
    enter, leave = np.zeros((height, width)), np.full((height, width), span)
    for point, step, lower, pitch in zip(hit_a, direction, (x0[None, :], y0[:, None]), (dx, dy), strict=True):
        if abs(step) <= 1e-13:
            leave = np.where((point >= lower) & (point < lower + pitch), leave, enter)
        else:
            edge1, edge2 = (lower - point) / step, (lower + pitch - point) / step
            enter = np.maximum(enter, np.minimum(edge1, edge2))
            leave = np.minimum(leave, np.maximum(edge1, edge2))
    # Clipping one axis after a stationary axis may have moved the entry.
    return enter, np.maximum(leave - enter, 0), span


def _simulate_events(geometry, tof, detectors, activity, attenuation, sensitivity, seed, background):
    rng = np.random.default_rng(seed)
    data = np.empty((geometry.n_lors, tof.n_bins), dtype=np.float32)
    timing_width = tof.coincidence_fwhm_ps / math.sqrt(8 * math.log(2))
    for row, (i, j) in enumerate(geometry.detector_pairs):
        enter, length, span = _intersect_pixels(geometry, detectors[i], detectors[j])
        optical_depth = np.sum(attenuation * length)
        weights = (activity * length).ravel()
        intensity = weights.sum() * np.exp(-optical_depth) * geometry.dwell_time * sensitivity[row]
        n_events = rng.poisson(intensity)
        bins = rng.poisson(background, size=tof.n_bins)
        if n_events:
            cell = rng.choice(len(weights), size=n_events, p=weights / weights.sum())
            positions = enter.ravel()[cell] + length.ravel()[cell] * rng.uniform(size=n_events)
            time = (2 * positions - span) / LIGHT_MM_PS + tof.timing_offset_ps[row]
            time += rng.normal(scale=timing_width, size=n_events)
            bins += np.histogram(time, bins=tof.bin_edges_ps)[0]
        data[row] = bins
    return torch.from_numpy(data)


def _train(model, scene, steps):
    target = model.simulate(scene)
    features = (scene / scene.max()).sqrt()[None, None]
    mask = scene > 0
    layer = torch.nn.Conv2d(1, 1, 1, device=scene.device)
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()
    optimizer = torch.optim.Adam(layer.parameters(), lr=0.035)
    normalizer = target.square().mean()

    def objective():
        activity = torch.nn.functional.softplus(layer(features)[0, 0]) * mask
        return (model.simulate(activity) - target).square().mean() / normalizer

    loss = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        value = objective()
        value.backward()
        if not torch.isfinite(layer.weight.grad).all() or not layer.weight.grad.abs().sum() > 0:
            raise RuntimeError("Expected a finite, nonzero trainable gradient through TOF PET.")
        loss.append(float(value.detach()))
        optimizer.step()
    with torch.no_grad():
        loss.append(float(objective()))
    if not loss[-1] < loss[0]:
        raise RuntimeError("PET training did not reduce the count loss.")
    return loss


def _plot(scene, images, histories, early_iteration, filename):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 4, figsize=(11.1, 3.4), layout="constrained")
    panels = (scene, images["no_tof"], images["tof"])
    titles = ("Activity reference", "Non-TOF", "TOF")
    maximum = float(scene.max())
    for axis, panel, title in zip(axes[:3], panels, titles, strict=True):
        artist = axis.imshow(panel.detach().cpu(), cmap="magma", vmin=0, vmax=maximum, origin="lower")
        axis.set_title(title)
        axis.set_axis_off()
    figure.colorbar(artist, ax=axes[:3], shrink=0.77, label="Activity in phantom units")
    for name, title, color in (("no_tof", "Non-TOF", "#9a4d36"), ("tof", "TOF", "#116582")):
        axes[3].plot([v[0] for v in histories[name]], [100 * v[1] for v in histories[name]],
                     marker="o", markersize=4, color=color, label=title)
    axes[3].set(xlabel="ML-EM iterations", ylabel="Relative L2 error (%)", title="Activity error")
    axes[3].axvline(early_iteration, color="0.7", linestyle="--", linewidth=1)
    axes[3].spines[["top", "right"]].set_visible(False)
    axes[3].legend(frameon=False)
    figure.suptitle(f"Same coincidence events, images after {early_iteration} ML-EM iterations")
    figure.savefig(filename, dpi=180)
    plt.close(figure)


def validate(device, repeats, warmup, iterations, seed, training_steps, compare_autograd, dwell_time, figure=None):
    geometry, tof, detectors, activity, attenuation, sensitivity = _phantom(dwell_time)
    background = 0.05
    observed = _simulate_events(geometry, tof, detectors, activity, attenuation, sensitivity, seed, background).to(device)
    scene = torch.as_tensor(activity, dtype=torch.float32, device=device)
    execution = ExecutionConfig(device=device, differentiable=True)
    reports, predicted, early_images = {}, {}, {}
    early_iteration = min(iterations, 4)
    checkpoints = sorted({iterations, early_iteration, *(step for step in (1, 2, 8, 16, 24, 32) if step <= iterations)})
    for name in ("tof", "no_tof"):
        binned = name == "tof"
        measurements = observed if binned else observed.sum(-1)
        noise = background if binned else background * tof.n_bins
        start = perf_counter()
        if device.type == "cuda":
            baseline = torch.cuda.memory_allocated(device)
        model = RingPET(
            geometry, layout="HW", attenuation=attenuation, sensitivity=sensitivity,
            tof=tof if binned else None, execution=execution,
        )
        _synchronize(device)
        setup = {"ms": (perf_counter() - start) * 1000}
        if device.type == "cuda":
            setup["cuda_retained_mib"] = (torch.cuda.memory_allocated(device) - baseline) / 2**20

        def reconstruct():
            return model.reconstruct(measurements, background=noise, iterations=iterations)

        def reverse():
            image = scene.detach().requires_grad_()
            return torch.autograd.grad(model.simulate(image).square().mean(), image)[0]

        with torch.no_grad():
            expected = model.simulate(scene)
            reconstruction = _measure(reconstruct, device, repeats, warmup)
            image, last_iteration = None, 0
            history = []
            for step in checkpoints:
                image = model.reconstruct(measurements, background=noise, iterations=step - last_iteration, initial=image)
                last_iteration = step
                history.append((step, _relative_l2(image, scene)))
                if step == early_iteration:
                    early_images[name] = image
        timings = {"forward_backward": _measure(reverse, device, repeats, warmup), "reconstruct": reconstruction}
        train = None if not (binned and training_steps) else _train(model, scene, training_steps)
        if binned and compare_autograd:
            reference = reverse()
            with patch.object(MatchedLinearTransform, "apply", new=lambda values, operator, transpose: operator.evaluate(values, transpose)):
                generic = reverse()
                timings["generic_autograd_forward_backward"] = _measure(reverse, device, repeats, warmup)
            timings["gradient_rel_l2"] = _relative_l2(reference, generic)
        reports[name] = {"setup": setup, "image_relative_l2": _relative_l2(image, scene), "timings": timings}
        reports[name]["image_relative_l2_by_iteration"] = history
        if train is not None:
            reports[name]["network_relative_count_mse"] = train
        predicted[name] = expected
        del model, reconstruct, reverse

    aggregate_error = _relative_l2(predicted["tof"].sum(-1), predicted["no_tof"])
    if aggregate_error > 1e-5:
        raise RuntimeError("Open-ended timing bins should conserve the non-TOF counts.")
    if figure is not None:
        histories = {name: report["image_relative_l2_by_iteration"] for name, report in reports.items()}
        _plot(scene, early_images, histories, early_iteration, figure)
    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": torch.__version__, "seed": seed, "repeats": repeats, "warmup": warmup,
        "fwhm_ps": tof.coincidence_fwhm_ps, "image_shape": list(geometry.image_shape),
        "n_lors": geometry.n_lors, "n_timing_bins": tof.n_bins, "dwell_time_s": geometry.dwell_time,
        "iterations": iterations, "simulated_coincidences": int(observed.sum()),
        "tof_count_conservation_relative_l2": aggregate_error, "models": reports,
        "reference": "Independent per-pixel box intersections, Poisson event generation, and Gaussian arrival-time draws.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--iterations", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=9017)
    parser.add_argument("--training-steps", type=int, default=6)
    parser.add_argument("--dwell-time-s", type=float, default=1.0)
    parser.add_argument("--compare-autograd", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    if min(args.iterations, args.warmup, args.repeats) < 1 or args.training_steps < 0:
        parser.error("Use positive iterations, warmups, and repeats, and nonnegative training steps.")
    if not math.isfinite(args.dwell_time_s) or args.dwell_time_s <= 0:
        parser.error("Use a positive finite dwell time.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    result = validate(torch.device(args.device), args.repeats, args.warmup, args.iterations, args.seed,
                      args.training_steps, args.compare_autograd, args.dwell_time_s, args.figure)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
