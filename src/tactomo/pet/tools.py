"""Convert PET coincidence events to the configured count layout."""

from __future__ import annotations

import numpy as np
import torch

from ..core import TensorType
from ..core._mlem import real_tensor
from .geometry import RingGeometry
from .tof import PETTimeOfFlight

__all__ = ["histogram_coincidences"]


_INDEX_DTYPES = (
    torch.int8, torch.int16, torch.int32, torch.int64,
    torch.uint8, torch.uint16, torch.uint32, torch.uint64,
)


@torch.no_grad()
def histogram_coincidences(
    geometry: RingGeometry,
    detector_pairs: TensorType,
    *,
    tof: PETTimeOfFlight | None = None,
    time_difference_ps: TensorType | None = None,
) -> TensorType:
    """Bin list-mode events into integer ``L`` or ``LT`` counts for one slice.

    The input is an ``(events, 2)`` array of integer detector IDs. The L
    axis follows ``geometry.detector_pairs``. Self pairs and pairs outside
    that selection are discarded. IDs outside the geometry raise an error.

    For TOF, give one difference per event, first ID's arrival time minus
    second ID's arrival time, in picoseconds. Reversing both IDs reverses
    the recorded difference before binning. Timing bins include their left
    edge and exclude their right edge. Counts outside the window are
    discarded. Times are kept in the measured frame of the TOF model.

    The result preserves the detector array type and its device. Counts
    from disjoint chunks can be added without changing the histogram.
    """
    if not isinstance(geometry, RingGeometry):
        raise TypeError("geometry must be a RingGeometry.")
    if tof is not None and not isinstance(tof, PETTimeOfFlight):
        raise TypeError("tof must be a PETTimeOfFlight.")
    if (tof is None) != (time_difference_ps is None):
        raise ValueError("Provide both tof and time_difference_ps to bin TOF events.")

    pairs = real_tensor(detector_pairs, "detector_pairs")
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("detector_pairs must have shape (events, 2).")
    if pairs.dtype not in _INDEX_DTYPES:
        raise TypeError("detector_pairs must contain integer detector IDs.")
    pairs = pairs.to(dtype=torch.int64)
    detectors = geometry.n_detectors
    if not bool(((pairs >= 0) & (pairs < detectors)).all()):
        raise ValueError("Detector IDs must be in the range defined by the geometry.")

    first, second = pairs.unbind(dim=1)
    event_keys = torch.minimum(first, second) * detectors + torch.maximum(first, second)
    configured_pairs = torch.tensor(geometry.detector_pairs, device=pairs.device, dtype=torch.int64)
    keys, indices = (configured_pairs[:, 0] * detectors + configured_pairs[:, 1]).sort()
    match = torch.searchsorted(keys, event_keys).clamp_max(geometry.n_lors - 1)
    selected = keys[match] == event_keys
    lor = indices[match]

    if tof is None:
        counts = torch.bincount(lor[selected], minlength=geometry.n_lors)
    else:
        times = real_tensor(time_difference_ps, "time_difference_ps")
        if times.shape != first.shape:
            raise ValueError("time_difference_ps must contain one value per event.")
        if isinstance(time_difference_ps, torch.Tensor) and times.device != pairs.device:
            raise ValueError("Move detector_pairs and time_difference_ps to the same device.")
        times = times.to(device=pairs.device, dtype=torch.float64)
        if not bool(torch.isfinite(times).all()):
            raise ValueError("time_difference_ps must contain finite timing differences.")
        measured = torch.where(first <= second, times, -times)
        edges = torch.tensor(tof.bin_edges_ps, device=pairs.device, dtype=torch.float64)
        timing_bins = torch.searchsorted(edges, measured, right=True) - 1
        selected &= (timing_bins >= 0) & (timing_bins < tof.n_bins)
        bins = lor[selected] * tof.n_bins + timing_bins[selected]
        counts = torch.bincount(bins, minlength=geometry.n_lors * tof.n_bins).reshape(-1, tof.n_bins)

    return counts.numpy() if isinstance(detector_pairs, np.ndarray) else counts
