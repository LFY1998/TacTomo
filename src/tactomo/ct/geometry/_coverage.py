"""Detector coverage of the physical image or volume support at sampled views."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..types import GeometryType

if TYPE_CHECKING:
    from .base import CTGeometry


_ROUNDING_TOLERANCE = 8 * np.finfo(np.float32).eps


def _clip_polygon(points: np.ndarray, normal: tuple[float, float], bound: float) -> np.ndarray:
    """Clip a convex polygon to normal · point >= bound."""
    if not len(points):
        return points
    distances = points @ normal - bound
    if np.all(distances >= 0):
        return points
    if np.all(distances < 0):
        return points[:0]

    polygon = []
    start, start_distance = points[-1], distances[-1]
    for end, end_distance in zip(points, distances):
        if (start_distance >= 0) != (end_distance >= 0):
            fraction = start_distance / (start_distance - end_distance)
            polygon.append(start + fraction * (end - start))
        if end_distance >= 0:
            polygon.append(end)
        start, start_distance = end, end_distance
    return np.asarray(polygon)


def _has_visible_area(
    footprint: np.ndarray, panel: np.ndarray, sdd: float, half_z: float | None,
) -> bool:
    # Coordinates are (depth from source, U tangent position before scaling).
    # Only the part between the source and detector can contribute to a ray.
    upper_depth = sdd
    if half_z is not None:
        v_min, v_max = panel[1]
        distance_to_v_axis = max(v_min, -v_max, 0.0)
        if distance_to_v_axis:
            # At any given depth the projected Z extent is symmetric about V=0.
            # Its nearest intersection with the V panel limits the far depth.
            upper_depth = min(upper_depth, half_z * sdd / distance_to_v_axis)

    u_min, u_max = panel[0]
    visible = _clip_polygon(footprint, (1.0, 0.0), 0.0)
    visible = _clip_polygon(visible, (-1.0, 0.0), -upper_depth)
    visible = _clip_polygon(visible, (-u_min / sdd, 1.0), 0.0)
    visible = _clip_polygon(visible, (u_max / sdd, -1.0), 0.0)
    if len(visible) < 3:
        return False

    # Subtract an origin first so points with large absolute offsets do not
    # hide a small intersection. A zero-area tangency has no detector coverage.
    edges = visible[1:] - visible[0]
    twice_area = abs(np.sum(edges[:-1, 0] * edges[1:, 1] - edges[:-1, 1] * edges[1:, 0]))
    scale = np.prod(np.ptp(footprint, axis=0))
    return bool(twice_area > 16 * np.finfo(np.float64).eps * scale)


def _divergent_support(
    angles: np.ndarray, half_x: float, half_y: float, half_z: float | None,
    source: float, detector: float, panel: np.ndarray, tolerance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    corners = np.array([[-half_x, -half_y], [half_x, -half_y], [half_x, half_y], [-half_x, half_y]])
    cosine, sine = np.cos(angles), np.sin(angles)
    sdd = source + detector
    depth = source + np.stack((cosine, sine), axis=-1) @ corners.T
    tangent = np.stack((-sine, cosine), axis=-1) @ corners.T
    depth_contained = (depth.min(axis=1) > 0) & (
        depth.max(axis=1) <= sdd + _ROUNDING_TOLERANCE * sdd
    )

    # The extrema of a perspective coordinate, when its depth is positive
    # everywhere on the box, occur at corners.
    safe_depth = np.where(depth_contained[:, None], depth, 1.0)
    projected_u = sdd * tangent / safe_depth
    lower = projected_u.min(axis=1, keepdims=True)
    upper = projected_u.max(axis=1, keepdims=True)
    if half_z is not None:
        projected_v = (sdd * half_z / safe_depth.min(axis=1))[:, None]
        lower = np.concatenate((lower, -projected_v), axis=1)
        upper = np.concatenate((upper, projected_v), axis=1)

    full = depth_contained & np.all(
        (lower >= panel[:, 0] - tolerance) & (upper <= panel[:, 1] + tolerance), axis=1,
    )
    visible = full.copy()
    might_overlap = ~depth_contained | np.all(
        (lower < panel[:, 1]) & (upper > panel[:, 0]), axis=1,
    )
    for view in np.flatnonzero(~full & might_overlap):
        footprint = np.stack((depth[view], tangent[view]), axis=-1)
        visible[view] = _has_visible_area(footprint, panel, sdd, half_z)
    status = np.where(full, "full", np.where(visible, "partial", "off_panel"))
    return status, depth_contained, np.stack((lower, upper), axis=-1)


def detector_coverage(geometry: CTGeometry) -> tuple[dict, dict]:
    """Return detector coverage diagnostics and sizing suggestions."""
    kind = geometry.get_type()
    if kind == GeometryType.CONEBEAM:
        half_x, half_y, half_z = (0.5 * size for size in geometry.fov)
        counts, spacing, center = geometry.detector_size, geometry.detector_spacing, geometry.detector_offset
        labels = ("_u", "_v")
    else:
        half_y, half_x = (0.5 * size for size in geometry.fov_2d)
        half_z = None
        counts = (geometry.n_detectors,)
        spacing = (geometry.detector_spacing,)
        center = (geometry.detector_offset,)
        labels = ("",)

    center = np.asarray(center)
    span = np.multiply(counts, spacing)
    panel = np.column_stack((center - 0.5 * span, center + 0.5 * span))
    tolerance = _ROUNDING_TOLERANCE * np.max(np.abs(panel), axis=1)
    angles = geometry.angles.astype(np.float64)

    if kind == GeometryType.PARALLEL:
        # The parallel kernel indexes detector U along (cos(theta), sin(theta)).
        half_support = abs(np.cos(angles)) * half_x + abs(np.sin(angles)) * half_y
        full = (-half_support >= panel[0, 0] - tolerance[0]) & (
            half_support <= panel[0, 1] + tolerance[0]
        )
        visible = (-half_support < panel[0, 1]) & (half_support > panel[0, 0])
        status = np.where(full, "full", np.where(visible, "partial", "off_panel"))
        depth_contained = np.ones_like(full)
        support = np.stack((-half_support, half_support), axis=-1)[:, None, :]
    else:
        status, depth_contained, support = _divergent_support(
            angles, half_x, half_y, half_z, geometry.source_distance,
            geometry.detector_distance, panel, tolerance,
        )

    full_views = int(np.count_nonzero(status == "full"))
    off_panel_views = int(np.count_nonzero(status == "off_panel"))
    partial_views = len(angles) - full_views - off_panel_views
    depth_clipped_views = int(np.count_nonzero(~depth_contained))
    mode = "full" if full_views == len(angles) else (
        "off_panel" if off_panel_views == len(angles) else "partial"
    )
    report = {
        "passed": mode == "full",
        "status": mode,
        "view_status": tuple(status.tolist()),
        "full_views": full_views,
        "partial_views": partial_views,
        "off_panel_views": off_panel_views,
        "depth_clipped_views": depth_clipped_views,
        "detector_bounds": tuple(map(tuple, panel.tolist())),
        "message": (
            f"Detector coverage: {mode.replace('_', ' ')} "
            f"({full_views}/{len(angles)} full, {partial_views} partial, {off_panel_views} off-panel, "
            f"{depth_clipped_views} clipped by source or detector plane)."
        ),
    }
    recommendations = {}
    if depth_clipped_views:
        report.update({f"ratio{label}": 0.0 for label in labels})
        recommendations["note"] = "Place the full image support between the source and detector at every view."
        return report, recommendations

    projected = np.column_stack((support[:, :, 0].min(axis=0), support[:, :, 1].max(axis=0)))
    required_span = 2 * np.max(np.abs(projected - center[:, None]), axis=1)
    centered_offset = projected.mean(axis=1)
    report["projected_bounds"] = tuple(map(tuple, projected.tolist()))
    for axis, label in enumerate(labels):
        # Width ratio at the configured offset, even when the entire support
        # and detector are disjoint. Values greater than one give spare room.
        report[f"ratio{label}"] = float(span[axis] / required_span[axis])
        if mode != "full":
            recommended = required_span[axis] * 1.05
            count = max(1, int(np.ceil(recommended / spacing[axis])))
            recommendations[f"current{label}"] = float(span[axis])
            recommendations[f"minimum{label}"] = float(required_span[axis])
            recommendations[f"recommended{label}"] = float(recommended)
            recommendations[f"n_detectors{label}_recommended"] = count
            recommendations[f"detector_offset{label}_recommended"] = float(centered_offset[axis])
            if kind == GeometryType.FANBEAM:
                recommendations["detector_spacing_alternative"] = float(recommended / counts[axis])
    return report, recommendations
