"""Compare TacTomo and ASTRA FDK on analytic and optional measured projections."""

import argparse
import json
import math
from pathlib import Path

import astra
import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, FDKConfig, intensity_to_line_integrals


def detector_vectors(geometry):
    angles = geometry.angles.astype(np.float64)
    cosine, sine = np.cos(angles), np.sin(angles)
    zeros = np.zeros_like(angles)
    radial = np.stack((cosine, sine, zeros), axis=1)
    tangent = np.stack((-sine, cosine, zeros), axis=1)
    vertical = np.array([0.0, 0.0, 1.0])
    source = -geometry.source_distance * radial
    du, dv = geometry.detector_spacing
    u0, v0 = geometry.detector_offset
    detector = geometry.detector_distance * radial + u0 * tangent + v0 * vertical
    row_step = np.broadcast_to(dv * vertical, source.shape)
    return np.column_stack((source, detector, du * tangent, row_step))


def analytic_spheres(geometry):
    source, detector, u_step, v_step = np.split(detector_vectors(geometry), 4, axis=1)
    nu, nv = geometry.detector_size
    u = np.arange(nu) - (nu - 1) / 2
    v = np.arange(nv) - (nv - 1) / 2
    direction = (
        (detector - source)[:, None, None, :]
        + u[None, :, None, None] * u_step[:, None, None, :]
        + v[None, None, :, None] * v_step[:, None, None, :]
    )
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    axes = [
        (np.arange(size) - (size - 1) / 2) * spacing
        for size, spacing in zip(geometry.volume_size, geometry.voxel_size)
    ]
    coordinates = np.meshgrid(*axes, indexing="ij", sparse=True)

    projection = np.zeros(direction.shape[:-1], dtype=np.float32)
    phantom = np.zeros(geometry.volume_size, dtype=np.float32)
    cores = []
    for center, radius, attenuation in (
        ((-4.0, 1.3, -1.1), 6.0, 0.034),
        ((7.5, -5.0, 4.8), 3.5, 0.022),
        ((3.5, 7.2, -5.1), 2.7, 0.045),
    ):
        delta = np.asarray(center) - source
        dot = np.einsum("auvi,ai->auv", direction, delta)
        perpendicular_sq = np.sum(delta**2, axis=1)[:, None, None] - dot**2
        projection += 2 * attenuation * np.sqrt(np.maximum(radius**2 - perpendicular_sq, 0))
        radius_sq = sum((axis - origin)**2 for axis, origin in zip(coordinates, center))
        phantom[radius_sq <= radius**2] = attenuation
        cores.append((radius_sq <= (0.5 * radius)**2, attenuation))
    return projection, phantom, cores


def astra_reconstruct(projection, geometry):
    # TacTomo uses AUV/XYZ. ASTRA uses VAU/ZYX in its NumPy interface.
    nu, nv = geometry.detector_size
    nx, ny, nz = geometry.volume_size
    extents = [limit * extent / 2 for extent in geometry.fov for limit in (-1, 1)]
    volume = astra.create_vol_geom(ny, nx, nz, *extents)
    panel = astra.create_proj_geom("cone_vec", nv, nu, detector_vectors(geometry))
    data_ids = []
    try:
        data_ids.append(astra.data3d.create("-sino", panel, np.ascontiguousarray(projection.transpose(2, 0, 1))))
        data_ids.append(astra.data3d.create("-vol", volume))
        scan, output = data_ids
        config = astra.astra_dict("FDK_CUDA")
        config["ProjectionDataId"] = scan
        config["ReconstructionDataId"] = output
        config["option"] = {"FilterType": "ram-lak", "GPUindex": torch.cuda.current_device()}
        algorithm = astra.algorithm.create(config)
        try:
            astra.algorithm.run(algorithm)
            return astra.data3d.get(output).transpose(2, 1, 0)
        finally:
            astra.algorithm.delete(algorithm)
    finally:
        astra.data3d.delete(data_ids)


def relative_l2(result, reference):
    return float(np.linalg.norm(result - reference) / np.linalg.norm(reference))


def tactomo_reconstruct(projections, geometry, *, workspace_bytes):
    full = CTSimulator(
        geometry, layout="XYZ", execution=ExecutionConfig(device="cuda"),
        reconstruction=FDKConfig(memory_mode="full"),
    )
    stream = CTSimulator(
        geometry, layout="XYZ", execution=ExecutionConfig(device="cuda"),
        reconstruction=FDKConfig(memory_mode="stream", offload_output=True, workspace_bytes=workspace_bytes),
    )
    data = torch.from_numpy(projections)
    return full.reconstruct(data.to(full.device)).cpu().numpy(), stream.reconstruct(data).numpy()


def run_case(offset):
    geometry = ConeBeamGeometry(
        volume_size=(64, 56, 48), n_angles=180,
        detector_size=(120, 88), detector_spacing=(0.6, 0.6),
        source_distance=100, detector_distance=60, detector_offset=offset,
        voxel_size=(0.6, 0.6, 0.6),
    )
    projections, phantom, cores = analytic_spheres(geometry)
    astra_result = astra_reconstruct(projections, geometry)
    native, streamed = tactomo_reconstruct(projections, geometry, workspace_bytes=256 * 1024)
    return {
        "detector_offset_mm": offset,
        "astra_relative_l2_to_phantom": relative_l2(astra_result, phantom),
        "tactomo_relative_l2_to_phantom": relative_l2(native, phantom),
        "tactomo_relative_l2_to_astra": relative_l2(native, astra_result),
        "stream_relative_l2_to_full": relative_l2(streamed, native),
        "core_relative_errors_tactomo": [float(native[mask].mean() / value - 1) for mask, value in cores],
        "core_relative_errors_astra": [float(astra_result[mask].mean() / value - 1) for mask, value in cores],
    }


def run_measured_case(directory):
    """Use the published thmspllgr/CBCT-Reconstruction data/360 scan."""
    from PIL import Image

    geometry = ConeBeamGeometry(
        volume_size=(128, 128, 128), n_angles=180,
        detector_size=(175, 175), detector_spacing=(2 * 127 / 343,) * 2,
        source_distance=308.7, detector_distance=149.0,
        angle_range=(0.0, -math.tau), voxel_size=(0.6, 0.6, 0.6),
    )
    raw = np.empty((geometry.n_angles, *geometry.detector_size), dtype=np.float32)
    for index in range(geometry.n_angles):
        with Image.open(directory / f"Projection{2 * index}.png") as frame:
            pixels = np.asarray(frame)
        if pixels.shape != (350, 350):
            raise ValueError(f"Expected a grayscale 350×350 frame, got {pixels.shape}.")
        raw[index] = pixels.reshape(175, 2, 175, 2).mean(axis=(1, 3))
    # The rotation axis runs along the image columns (V). Use the first
    # frame's left air strip, as the publisher does, for the per-U intensity.
    air = raw[0, :, :10].mean(axis=1, keepdims=True)
    projections = intensity_to_line_integrals(raw, flat=air).clip(0, None)
    astra_result = astra_reconstruct(projections, geometry)
    native, streamed = tactomo_reconstruct(projections, geometry, workspace_bytes=4 * 1024**2)
    x = (np.arange(geometry.volume_size[0]) - (geometry.volume_size[0] - 1) / 2) * geometry.voxel_size[0]
    covered = x[:, None] ** 2 + x[None, :] ** 2 <= 30**2
    return {
        "projection_shape_auv": projections.shape,
        "volume_shape_xyz": native.shape,
        "tactomo_relative_l2_to_astra": relative_l2(native, astra_result),
        "tactomo_relative_l2_to_astra_inside_30mm_radius": relative_l2(native[covered], astra_result[covered]),
        "stream_relative_l2_to_full": relative_l2(streamed, native),
        "stream_matches_full_elementwise": np.array_equal(streamed, native),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measured-dir", type=Path, help="Path to CBCT-Reconstruction/data/360")
    args = parser.parse_args()
    with torch.inference_mode():
        report = {
            "torch": torch.__version__, "astra": astra.__version__,
            "gpu": torch.cuda.get_device_name(),
            "analytic_cases": [run_case((0.0, 0.0)), run_case((2.4, -1.8))],
        }
        if args.measured_dir is not None:
            report["measured_case"] = run_measured_case(args.measured_dir)
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
