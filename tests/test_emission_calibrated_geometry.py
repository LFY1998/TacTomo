"""Calibrated PET detector centers and per-view SPECT detector offsets."""

from dataclasses import replace
import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.pet import PETTimeOfFlight, RingGeometry, RingPET
from tactomo.spect import ParallelHoleCollimator, ParallelHoleGeometry, ParallelHoleSPECT


@pytest.fixture(params=("cpu", "cuda"))
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


def test_pet_ideal_detector_positions_can_be_imported_without_changing_counts(device):
    ideal = RingGeometry((11, 11), 12, 5.0, dwell_time=2.0)
    points = ideal.detector_positions_xy_mm
    measured = RingGeometry.from_detector_positions(
        ideal.image_shape, points, detector_pairs=ideal.detector_pairs, dwell_time=ideal.dwell_time,
    )
    points.fill(100)
    np.testing.assert_array_equal(measured.detector_positions_xy_mm, ideal.detector_positions_xy_mm)
    execution = ExecutionConfig(device=device)
    image = torch.arange(121, dtype=torch.float32, device=device).reshape(11, 11)
    ideal_model = RingPET(ideal, layout="HW", execution=execution)
    measured_model = RingPET(measured, layout="HW", execution=execution)
    torch.testing.assert_close(measured_model(image), ideal_model(image), atol=0, rtol=0)


def test_pet_non_circular_detector_centers_set_attenuated_tof_lors(device):
    positions = ((-9.0, -1.0), (5.0, -1.0), (0.0, 7.0), (0.0, -5.0))
    geometry = RingGeometry.from_detector_positions(
        (2, 3), positions, pixel_spacing=(2.0, 2.0), detector_pairs=((3, 2), (1, 0)), dwell_time=1.7,
    )
    assert geometry.detector_pairs == ((2, 3), (0, 1))
    attenuation = np.array([[0.12, 0.08, 0.03], [0.14, 0.19, 0.21]])
    sensitivity = (0.75, 0.48)
    offsets_ps = (1.6, -0.3)
    fwhm_ps = 13.0
    tof = PETTimeOfFlight((-math.inf, 0, math.inf), fwhm_ps, timing_offset_ps=offsets_ps)
    scanner = RingPET(
        geometry, layout="HW", attenuation=attenuation, sensitivity=sensitivity, tof=tof,
        execution=ExecutionConfig(device=device, differentiable=True),
    )

    # The first LOR crosses the middle column in -Y. The second crosses
    # the bottom row in +X. Every traversed pixel contributes exactly 2 mm.
    crossed = ([(1, 1), (0, 1)], [(0, 0), (0, 1), (0, 2)])
    nodes, weights = np.polynomial.legendre.leggauss(20)
    sigma = fwhm_ps / math.sqrt(8 * math.log(2))
    reference = np.zeros((2, 2, *geometry.image_shape))
    for ray, (cells, (first, second)) in enumerate(zip(crossed, geometry.detector_pairs)):
        start, stop = np.array(positions)[[first, second]]
        axis = (stop - start) / np.linalg.norm(stop - start)
        middle = (stop + start) / 2
        exposure = geometry.dwell_time * sensitivity[ray] * math.exp(-2 * sum(attenuation[cell] for cell in cells))
        for row, col in cells:
            center = np.array([2.0 * (col - 1), 2.0 * (row - 0.5)])
            axial = (center - middle) @ axis + nodes
            means = 2 * axial / 0.299792458 + offsets_ps[ray]
            area = sum(w * 0.5 * math.erfc(t / (math.sqrt(2) * sigma)) for t, w in zip(means, weights))
            reference[ray, :, row, col] = exposure * np.array([area, 2 - area])

    matrix = torch.tensor(reference, device=device, dtype=torch.float32).flatten(2)
    activity = torch.arange(1, 7, device=device, dtype=torch.float32).reshape(2, 3).requires_grad_()
    probe = torch.tensor([[0.6, 0.9], [0.13, 2.2]], device=device)
    projected = scanner(activity)
    torch.testing.assert_close(projected, matrix @ activity.flatten())
    expected_gradient = (probe.flatten() @ matrix.flatten(0, 1)).reshape(geometry.image_shape)
    torch.testing.assert_close(scanner.adjoint(probe), expected_gradient)
    torch.testing.assert_close(torch.autograd.grad((projected * probe).sum(), activity)[0], expected_gradient)


def test_duplicate_pet_detector_positions_are_rejected():
    with pytest.raises(ValueError, match="distinct XY position"):
        RingGeometry.from_detector_positions((8, 8), ((2.0, 1.0), (2.0, 1.0)))


@pytest.mark.parametrize("blurred", (False, True))
def test_spect_per_view_detector_offsets_match_scalar_view_oracles(device, blurred):
    geometry = ParallelHoleGeometry(
        (7, 6), 10, 0.9, (0.0, 0.8, 2.9), detector_offset=(2.7, -3.6, 1e6),
        orbit_radius_mm=(8.0, 16.0, 9.0), dwell_time=(0.9, 2.0, 1.6), rays_per_bin=2,
    )
    options = {
        "layout": "HW",
        "attenuation": np.linspace(0.0, 0.2, num=42).reshape(7, 6),
        "collimator": ParallelHoleCollimator(1.6, 19.0) if blurred else None,
        "execution": ExecutionConfig(device=device, differentiable=True),
    }
    activity = torch.arange(42, device=device, dtype=torch.float32).reshape(7, 6).requires_grad_()
    scanner = ParallelHoleSPECT(geometry, **options)
    prediction = scanner(activity)
    reference = []
    for angle, offset, radius, dwell in zip(
        geometry.angles, geometry.detector_offsets_mm, geometry.orbit_radius_mm, geometry.dwell_time,
    ):
        view = replace(geometry, angles=(angle,), detector_offset=offset, orbit_radius_mm=radius, dwell_time=dwell)
        reference.append(ParallelHoleSPECT(view, **options)(activity)[0])
    torch.testing.assert_close(prediction, torch.stack(reference), atol=1e-5, rtol=3e-6)
    assert torch.count_nonzero(prediction[-1]) == 0
    probe = torch.linspace(0.3, 1.2, steps=prediction.numel(), device=device).reshape_as(prediction)
    adjoint = scanner.adjoint(probe)
    inner = (prediction * probe).sum()
    torch.testing.assert_close(inner, (activity * adjoint).sum())
    torch.testing.assert_close(torch.autograd.grad(inner, activity)[0], adjoint)


def test_detector_offset_requires_one_entry_per_spect_view():
    with pytest.raises(ValueError, match="detector_offset must contain exactly 2 values"):
        ParallelHoleGeometry((5, 5), 10, 1.0, (0.0, 1.0), detector_offset=(0.5,))
