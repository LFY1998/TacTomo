"""Reconstruct two spheres from analytic helical cone-beam line integrals."""

import argparse
import json
import math

import numpy as np
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, OSSARTConfig


_SPHERES = (
    ((-2.0, 0.8, -5.5), 3.6, 0.023),
    ((1.6, -1.7, 4.7), 4.2, 0.014),
)


def sphere_projections(geometry):
    """Integrate uniform spheres along finite source-to-detector segments."""
    vectors = geometry.view_vectors[:, None, None, :]
    u, v = (
        np.arange(size) - center
        for size, center in zip(geometry.detector_size, geometry.detector_center)
    )
    source = vectors[..., :3]
    pixels = vectors[..., 3:6] + u[None, :, None, None] * vectors[..., 6:9]
    pixels = pixels + v[None, None, :, None] * vectors[..., 9:12]
    ray = pixels - source
    length = np.linalg.norm(ray, axis=-1)
    direction = ray / length[..., None]
    sinogram = np.zeros_like(length)
    for center, radius, attenuation in _SPHERES:
        displacement = np.asarray(center) - source
        along = np.sum(displacement * direction, axis=-1)
        perpendicular = displacement - along[..., None] * direction
        half_chord = np.sqrt(np.maximum(0.0, radius**2 - np.sum(perpendicular**2, axis=-1)))
        entry = np.maximum(0.0, along - half_chord)
        exit = np.minimum(length, along + half_chord)
        sinogram += attenuation * np.maximum(0.0, exit - entry)
    return sinogram


def sphere_volume(geometry):
    axes = [
        center + (np.arange(size) - (size - 1) / 2) * spacing
        for size, spacing, center in zip(geometry.volume_size, geometry.voxel_size, geometry.volume_center)
    ]
    grid = np.meshgrid(*axes, indexing="ij", sparse=True)
    volume = np.zeros(geometry.volume_size, dtype=np.float32)
    for center, radius, attenuation in _SPHERES:
        squared_distance = sum((coordinate - origin)**2 for coordinate, origin in zip(grid, center))
        volume[squared_distance <= radius**2] += attenuation
    return volume


def relative_l2(estimate, reference):
    return float(torch.linalg.vector_norm(estimate - reference) / torch.linalg.vector_norm(reference))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--verify", action="store_true", help="Check shape and error on the fixed phantom.")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    geometry = ConeBeamGeometry.from_helix(
        (18, 18, 24), 120, (32, 18),
        detector_spacing=(1.15, 1.15), source_distance=60.0, detector_distance=40.0,
        axial_travel_per_turn=7.0, angle_range=(0.0, 4 * math.tau),
    )
    scanner = CTSimulator(
        geometry, layout="XYZ", execution=ExecutionConfig(device=args.device),
        reconstruction=OSSARTConfig(max_iterations=10, n_subsets=6, tolerance=0, nonnegative=True),
    )
    projections = torch.as_tensor(sphere_projections(geometry), dtype=torch.float32, device=args.device)
    reference = torch.as_tensor(sphere_volume(geometry), device=args.device)
    with torch.inference_mode():
        reconstructed = scanner.reconstruct(projections)
        reprojections = scanner.project(reconstructed)
        reference_projections = scanner.project(reference)

    report = {
        "device": str(reconstructed.device),
        "projection_shape_auv": list(projections.shape),
        "reconstruction_shape_xyz": list(reconstructed.shape),
        "source_z_span_mm": float(np.ptp(geometry.view_vectors[:, 2])),
        "volume_relative_l2": relative_l2(reconstructed, reference),
        "reprojection_relative_l2": relative_l2(reprojections, projections),
        "sampled_reference_projection_relative_l2": relative_l2(reference_projections, projections),
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.verify and not (
        tuple(reconstructed.shape) == geometry.volume_size
        and projections.shape == reprojections.shape == (geometry.n_views, *geometry.detector_size)
        and report["volume_relative_l2"] < 0.30
        and report["reprojection_relative_l2"] < 0.12
    ):
        raise SystemExit("Helical phantom verification failed.")


if __name__ == "__main__":
    main()
