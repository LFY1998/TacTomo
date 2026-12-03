"""Count-domain tools match the conventions of PET and SPECT reconstruction."""

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.pet import PETTimeOfFlight, RingGeometry, RingPET
from tactomo.pet.tools import histogram_coincidences
from tactomo.spect.tools import triple_energy_window_scatter


_CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))


def _scanner_geometry():
    return RingGeometry.from_detector_positions(
        (4, 4), ((-8, 0), (0, -8), (8, 0), (0, 8), (10, 12)), detector_pairs=((3, 1), (2, 0), (3, 4)),
    )


def test_pet_non_tof_numpy_counts_follow_pair_order():
    geometry = _scanner_geometry()
    events = np.array([[1, 3], [3, 1], [0, 2], [3, 4], [4, 3], [0, 4], [1, 1]], dtype=np.uint16)
    counts = histogram_coincidences(geometry, events[::-1])
    assert isinstance(counts, np.ndarray) and counts.dtype == np.int64
    np.testing.assert_array_equal(counts, [2, 1, 2])
    np.testing.assert_array_equal(histogram_coincidences(geometry, events[:0]), [0, 0, 0])


@pytest.mark.parametrize("device", ["cpu", _CUDA])
def test_pet_tof_histogram_can_feed_ring_reconstruction(device):
    geometry = _scanner_geometry()
    tof = PETTimeOfFlight((-20, -4, 1, 7, 20), 130, timing_offset_ps=(3.0, 10.0, 5.0))
    events = torch.tensor([
        [1, 3], [3, 1], [3, 1], [1, 3], [1, 3], [3, 1],
        [2, 0], [2, 0], [0, 2], [0, 4], [1, 1],
    ], device=device, dtype=torch.int32)
    times = torch.tensor([
        -20, 20, 4, 1, 7, -20, -3, 20.00000000001, 6.99999999999, 2, 0,
    ], device=device, dtype=torch.float64)
    expected = events.new_tensor([[2, 1, 1, 1], [0, 0, 2, 0], [0, 0, 0, 0]], dtype=torch.int64)

    counts = histogram_coincidences(geometry, events, tof=tof, time_difference_ps=times)
    torch.testing.assert_close(counts, expected)
    combined = sum(
        histogram_coincidences(geometry, part, tof=tof, time_difference_ps=timing)
        for part, timing in zip(events.split(3), times.split(3), strict=True)
    )
    torch.testing.assert_close(combined, expected)
    scanner = RingPET(geometry, layout="HW", tof=tof, execution=ExecutionConfig(device=device))
    assert scanner.measurement_shape == counts.shape
    estimate = scanner.reconstruct(counts, iterations=2, background=0.01)
    assert torch.isfinite(estimate).all() and estimate.max() > 0


def test_pet_infinite_timing_tails_preserve_the_non_tof_total():
    geometry = _scanner_geometry()
    tof = PETTimeOfFlight((-np.inf, 0, np.inf), 150)
    pairs = np.array([[1, 3], [3, 1], [4, 3], [0, 2], [0, 4]])
    times = np.array([-1e6, 1e6, 0, 1e6, 15.0])
    counts = histogram_coincidences(geometry, pairs, tof=tof, time_difference_ps=times)
    np.testing.assert_array_equal(counts, [[2, 0], [0, 1], [0, 1]])
    np.testing.assert_array_equal(counts.sum(axis=-1), histogram_coincidences(geometry, pairs))


def test_pet_histogram_rejects_invalid_events():
    geometry = _scanner_geometry()
    with pytest.raises(ValueError, match="range"):
        histogram_coincidences(geometry, np.array([[0, 5]]))
    with pytest.raises(TypeError, match="integer"):
        histogram_coincidences(geometry, np.array([[0, 2.5]]))
    pairs = np.array([[0, 2]])
    tof = PETTimeOfFlight((-15, 0, 15), 100)
    with pytest.raises(ValueError, match="both tof and time_difference_ps"):
        histogram_coincidences(geometry, pairs, tof=tof)
    with pytest.raises(ValueError, match="per event"):
        histogram_coincidences(geometry, pairs, tof=tof, time_difference_ps=np.array([0, 1]))
    with pytest.raises(ValueError, match="finite timing"):
        histogram_coincidences(geometry, pairs, tof=tof, time_difference_ps=np.array([np.nan]))


def test_spect_scatter_and_variance_match_unequal_width_oracles():
    lower = np.array([[1, 2], [3, 4]], dtype=np.uint16)
    upper = np.array([[12, 7], [10, 6]], dtype=np.float64)
    mean, variance = triple_energy_window_scatter(
        lower, upper, lower_width_kev=5, photopeak_width_kev=20, upper_width_kev=10, return_variance=True,
    )
    assert isinstance(mean, np.ndarray) and mean.dtype == variance.dtype == np.float64
    np.testing.assert_array_equal(mean, [[14, 11], [16, 14]])
    np.testing.assert_array_equal(variance, [[16, 15], [22, 22]])


@pytest.mark.parametrize("device", ["cpu", _CUDA])
def test_spect_scatter_preserves_device_and_gradients(device):
    lower = torch.tensor([2, 3], dtype=torch.float32, device=device, requires_grad=True)
    upper = torch.tensor([8, 7], dtype=torch.float32, device=device, requires_grad=True)
    mean, variance = triple_energy_window_scatter(
        lower, upper, lower_width_kev=5, photopeak_width_kev=20, upper_width_kev=10, return_variance=True,
    )
    torch.testing.assert_close(mean, lower.new_tensor([12, 13]))
    torch.testing.assert_close(variance, lower.new_tensor([16, 19]))
    ((3 * mean + variance).sum()).backward()
    torch.testing.assert_close(lower.grad, lower.new_tensor([10, 10]))
    torch.testing.assert_close(upper.grad, lower.new_tensor([4, 4]))


def test_spect_scatter_rejects_misaligned_or_nonphysical_counts():
    options = {"lower_width_kev": 5, "photopeak_width_kev": 20, "upper_width_kev": 10}
    with pytest.raises(ValueError, match="equal shapes"):
        triple_energy_window_scatter(np.ones(2), np.ones(1), **options)
    with pytest.raises(ValueError, match="nonnegative"):
        triple_energy_window_scatter(np.ones(2), np.array([1.0, -2.0]), **options)
    with pytest.raises(ValueError, match="photopeak_width_kev"):
        triple_energy_window_scatter(np.ones(2), np.ones(2), **(options | {"photopeak_width_kev": 0}))
