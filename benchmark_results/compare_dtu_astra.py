"""Independently reproject DTU reconstructions with ASTRA's CPU line projector."""

import argparse
import json
from pathlib import Path

import astra
import numpy as np


# Physical geometry from the DTU data release's fan_vec_custom example.
SOURCE_TO_AXIS_MM = 81.66
SOURCE_TO_DETECTOR_MM = 114.19
DETECTOR_PITCH_MM = 0.08025
DETECTOR_OFFSET_MM = 4.41 * DETECTOR_PITCH_MM


def scanner_vectors(angles):
    radial = np.column_stack((-np.sin(angles), np.cos(angles)))
    tangent = np.column_stack((np.cos(angles), np.sin(angles)))
    source = -SOURCE_TO_AXIS_MM * radial
    detector = (SOURCE_TO_DETECTOR_MM - SOURCE_TO_AXIS_MM) * radial - DETECTOR_OFFSET_MM * tangent
    return np.column_stack((source, detector, DETECTOR_PITCH_MM * tangent))


def projector_for(angles, detector_count, volume_geometry):
    projection = astra.create_proj_geom("fanflat_vec", detector_count, scanner_vectors(angles))
    return astra.create_projector("line_fanflat", projection, volume_geometry)


def project_in_publisher_order(image, projector):
    # TacTomo rows increase with y. ASTRA row zero is at the maximum y.
    sinogram_id, prediction = astra.create_sino(np.ascontiguousarray(image[::-1]), projector)
    astra.data2d.delete(sinogram_id)
    return prediction


def verify_orientation(image_size, detector_count, pitch, volume):
    """Check the detector centroids of an asymmetric point against geometric rays."""
    angles = np.deg2rad((37, 89, 142))
    projector = projector_for(angles, detector_count, volume)
    x_index, y_index = int(0.61 * image_size), int(0.34 * image_size)
    y, x = np.ogrid[:image_size, :image_size]
    point = np.asarray((x_index, y_index)) - (image_size - 1) / 2
    point *= pitch
    image = ((x - x_index) ** 2 + (y - y_index) ** 2 <= 4**2).astype(np.float32)
    try:
        predictions = project_in_publisher_order(image, projector)
    finally:
        astra.projector.delete(projector)
    tangent = np.column_stack((np.cos(angles), np.sin(angles))) @ point
    radial = np.column_stack((-np.sin(angles), np.cos(angles))) @ point
    location = SOURCE_TO_DETECTOR_MM * tangent / (SOURCE_TO_AXIS_MM + radial) + DETECTOR_OFFSET_MM
    expected = (detector_count - 1) / 2 + location / DETECTOR_PITCH_MM
    observed = (predictions * np.arange(detector_count)).sum(axis=1) / predictions.sum(axis=1)
    error = float(np.max(np.abs(observed - expected)))
    if not np.isfinite(error) or error > 0.5:
        raise ValueError(f"ASTRA orientation check exceeded half a detector pixel ({error:.3g} pixels)")
    return error


def ray_metrics(prediction, reference, mask):
    valid_reference = np.asarray(reference[mask], dtype=np.float64)
    residual = prediction[mask] - valid_reference
    if not residual.size or not np.isfinite(residual).all():
        raise ValueError("Expected finite predictions and a nonempty measured ray mask")
    reference_norm = np.linalg.norm(valid_reference)
    return {
        "ray_count": int(residual.size),
        "log_rmse": float(np.sqrt(np.mean(residual**2))),
        "log_bias": float(np.mean(residual)),
        "relative_l2_error": float(np.linalg.norm(residual) / reference_norm) if reference_norm else None,
    }


def compare(path):
    with np.load(path, allow_pickle=False) as data:
        channels = data["channels"]
        heldout = data["holdout_view_indices"]
        pitch = float(data["pixel_size_mm"])
        measurements = data["observed_line_integrals"][:, heldout]
        valid = data["measured_valid"][:, heldout]
        detector_count = measurements.shape[-1]
        if detector_count != 656:
            raise ValueError("ASTRA comparison expects the 656-pixel DTU geometry with module gaps")
        # The publisher sets angle zero for scan view zero, with one degree per view.
        angles = np.deg2rad(heldout)
        np.testing.assert_allclose(data["view_angles_rad"][heldout], angles + np.pi / 2, atol=1e-6, rtol=0)
        methods = [name for name in ("fbp", "ossart") if f"{name}_reconstruction_mm_inv" in data]
        if not methods:
            raise ValueError("No FBP or OS-SART arrays in the TacTomo validation output")
        image_size = data[f"{methods[0]}_reconstruction_mm_inv"].shape[-1]
        limit = image_size * pitch / 2
        volume = astra.create_vol_geom(image_size, image_size, -limit, limit, -limit, limit)
        centering_error = verify_orientation(image_size, detector_count, pitch, volume)
        projector = projector_for(angles, detector_count, volume)
        report = {
            "astra_version": astra.__version__,
            "astra_projector": "CPU line_fanflat",
            "dataset": "https://doi.org/10.5281/zenodo.4482071",
            "orient_check_max_detector_pixel_error": centering_error,
            "methods": {},
        }
        try:
            for method in methods:
                images = data[f"{method}_reconstruction_mm_inv"]
                tactomo = data[f"{method}_predicted_line_integrals"][:, heldout]
                astra_predictions = np.stack(
                    [project_in_publisher_order(image, projector)[:, ::-1] for image in images]
                )
                report["methods"][method] = {
                    str(channel): {
                        "astra_vs_measured": ray_metrics(astra_predictions[i], measurements[i], valid[i]),
                        "tactomo_vs_measured": ray_metrics(tactomo[i], measurements[i], valid[i]),
                        "tactomo_vs_astra": ray_metrics(tactomo[i], astra_predictions[i], valid[i]),
                    }
                    for i, channel in enumerate(channels)
                }
        finally:
            astra.projector.delete(projector)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ saved by validate_dtu_pcct.py --save-arrays")
    parser.add_argument("--output", type=Path, help="Also save the JSON report")
    options = parser.parse_args()
    result = json.dumps(compare(options.input), indent=2, allow_nan=False)
    if options.output is not None:
        options.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
