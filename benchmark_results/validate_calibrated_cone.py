"""Validate the common CBCT interface with public C-arm poses and measured data.

CONRAD supplies real C-arm calibration matrices. A known uniform box provides
independent line integrals for that geometry. A separate CBCT scan supplies
measured intensities and a nominal scanner model. An uneven subset of that
scan tests that missing views can be represented without changing the solver.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, OSSARTConfig, intensity_to_line_integrals


CONRAD_URL = "https://www5.cs.fau.de/fileadmin/research/Projekte/Conrad/projtable_133.txt"
CONRAD_SHA256 = "9ebff2e9d6879a05d5cad2f2740505b6c48d4e5b378aae0d3cbcf62aaf7f3dba"
CBCT_SOURCE = "https://github.com/thmspllgr/CBCT-Reconstruction/tree/530e74944a28c030ebfc10ea18983dca8609af6f"


def relative_l2(prediction, reference):
    return float(torch.linalg.vector_norm(prediction - reference) / torch.linalg.vector_norm(reference))


def conrad_box_lengths(matrices, pixels, half_extent):
    left = matrices[:, :, :3]
    source = -np.linalg.solve(left, matrices[:, :, 3:])[:, :, 0]
    # Published world origin is the isocenter. The detector is beyond this box.
    rays = np.linalg.solve(left, pixels.T[None, ...]).transpose(0, 2, 1)
    rays *= np.sign(matrices[:, 2, 3])[:, None, None]
    unit_rays = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    source = source[:, None, :]
    parallel = unit_rays == 0
    outside = (np.abs(source) > half_extent) & parallel
    with np.errstate(divide="ignore", invalid="ignore"):
        first = (-half_extent - source) / unit_rays
        second = (half_extent - source) / unit_rays
    enter = np.maximum(0, np.where(parallel, -np.inf, np.minimum(first, second)).max(-1))
    leave = np.where(parallel, np.inf, np.maximum(first, second)).min(-1)
    return np.where(outside.any(-1), 0, np.maximum(0, leave - enter))


def validate_conrad(path, device):
    if hashlib.sha256(path.read_bytes()).hexdigest() != CONRAD_SHA256:
        raise ValueError("Unexpected CONRAD projection table checksum.")
    matrices = np.loadtxt(path).reshape(133, 3, 4)
    panel = (63, 49)
    stride = 16
    start_u, start_v = (1240 - (panel[0] - 1) * stride) // 2, (960 - (panel[1] - 1) * stride) // 2
    resample = np.array([[1, 0, -start_u], [0, 1, -start_v], [0, 0, stride]]) / stride
    geometry = ConeBeamGeometry.from_projection_matrices(
        (48, 42, 36), panel, resample @ matrices, detector_u_spacing=0.308 * stride, voxel_size=(1.2, 1.2, 1.8),
    )
    grid_u, grid_v = np.meshgrid(np.arange(panel[0]), np.arange(panel[1]), indexing="ij")
    pixels = np.column_stack((start_u + stride * grid_u.ravel(), start_v + stride * grid_v.ravel(), np.ones(grid_u.size)))
    reference = conrad_box_lengths(matrices, pixels, np.asarray(geometry.fov) / 2).reshape(133, *panel)
    system = CTSimulator(geometry, layout="XYZ", execution=ExecutionConfig(device=device))
    box = torch.ones(geometry.volume_size, device=device)
    computed = system.project(box)
    expected = torch.as_tensor(reference, device=device, dtype=computed.dtype)
    probe = torch.rand(computed.shape, device=device, generator=torch.Generator(device=device).manual_seed(241))
    forward_inner = (computed.double() * probe).sum()
    adjoint_inner = system.adjoint(probe).double().sum()
    return {
        "source": CONRAD_URL,
        "source_sha256": CONRAD_SHA256,
        "measurement_shape_auv": list(computed.shape),
        "source_world_z_span_mm": float(np.ptp(geometry.view_vectors[:, 2])),
        "box_length_rmse_mm": float((computed - expected).square().mean().sqrt()),
        "max_abs_length_error_mm": float((computed - expected).abs().max()),
        "relative_l2": relative_l2(computed, expected),
        "adjoint_inner_product_relative_error": float((forward_inner - adjoint_inner).abs() / forward_inner.abs()),
    }


def load_cbct_frames(directory, views):
    from PIL import Image

    frames = []
    for view in views:
        with Image.open(directory / f"Projection{view}.png") as image:
            pixels = np.asarray(image)
        if pixels.shape != (350, 350):
            raise ValueError(f"Expected 350×350 grayscale data for frame {view}.")
        frames.append(pixels.reshape(70, 5, 70, 5).mean(axis=(1, 3), dtype=np.float32))
    return np.stack(frames)


def validate_measured(directory, device):
    ideal = ConeBeamGeometry(
        (72, 72, 72), 360, (70, 70), (5 * 127 / 343,) * 2, 308.7, 149.0, angle_range=(0, -math.tau),
    )
    groups = np.arange(0, 360, 10)
    fit = np.stack((groups, groups + 4), axis=1).ravel()
    heldout = groups + 7
    raw = load_cbct_frames(directory, np.r_[fit, heldout])
    # This dataset uses an air strip in the first frame as a flat proxy.
    flat = raw[0, :, :4].mean(axis=1, keepdims=True)
    line_integrals = intensity_to_line_integrals(raw, flat=flat).clip(0, None)
    inputs = torch.as_tensor(line_integrals[:len(fit)], device=device)
    reference = torch.as_tensor(line_integrals[len(fit):], device=device)
    fitting_geometry, heldout_geometry = (
        ConeBeamGeometry.from_vectors(ideal.volume_size, ideal.detector_size, ideal.view_vectors[views])
        for views in (fit, heldout)
    )
    config = ExecutionConfig(device=device)
    scoring = CTSimulator(heldout_geometry, layout="XYZ", execution=config)
    report = {}
    for count in (1, 6):
        system = CTSimulator(
            fitting_geometry, layout="XYZ", execution=config,
            reconstruction=OSSARTConfig(
                max_iterations=count, n_subsets=6, tolerance=0, shuffle_subsets=False, nonnegative=True,
            ),
        )
        estimate = system.reconstruct(inputs)
        report[str(count)] = relative_l2(scoring.project(estimate), reference)
    return {
        "source": CBCT_SOURCE,
        "view_geometry": "Measured frames use their published scanner model and frame angles. No per-frame pose corrections are provided.",
        "fit_view_count": len(fit),
        "heldout_view_count": len(heldout),
        "heldout_relative_l2_by_iterations": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conrad-matrices", type=Path, help="Path to the public projtable_133.txt")
    parser.add_argument("--cbct-data", type=Path, help="Path to CBCT-Reconstruction/data/360")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not (args.conrad_matrices or args.cbct_data):
        parser.error("Choose at least one data source.")
    if args.torch_threads < 1:
        parser.error("--torch-threads must be positive.")
    torch.set_num_threads(args.torch_threads)
    report = {"device": args.device}
    with torch.inference_mode():
        if args.conrad_matrices:
            report["measured_conrad_calibration"] = validate_conrad(args.conrad_matrices, args.device)
        if args.cbct_data:
            report["measured_cbct_intensities"] = validate_measured(args.cbct_data, args.device)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
