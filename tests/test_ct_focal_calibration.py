import numpy as np
import pytest
import torch

from tactomo.ct.focal_calibration import fit_rectangular_focal_spot_mtf, fit_tilted_focal_spot


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))])
def test_recovers_known_focal_width_from_magnified_edge(device):
    frequency = np.r_[0.0, np.linspace(0.035, 1.2, 72)]
    magnification = 3.2
    width_mm = 0.92
    # Integrate a directly sampled source distribution and a Laplace-shaped
    # detector PSF, without using the calibration's analytic sinc.
    detector = (1 + (2 * np.pi * 0.086 * frequency) ** 2) ** -1
    source = np.linspace(-0.5, 0.5, 20001)[1::2] * width_mm
    phase = 2j * np.pi * frequency[:, None] * (magnification - 1) * source
    system = np.abs(np.exp(phase).mean(axis=1)) * detector
    fit = fit_rectangular_focal_spot_mtf(
        frequency, system, detector, magnification=magnification, max_width_mm=3, device=device,
    )
    assert fit.width_mm == pytest.approx(width_mm, abs=1e-7)
    assert fit.mtf_rmse < 1e-7
    spot = fit.focal_spot(samples_u=31)
    averaged = np.exp(2j * np.pi * frequency[:, None] * (magnification - 1)
                      * np.array(spot.offsets_mm)[:, 0]) @ np.array(spot.weights)
    np.testing.assert_allclose(abs(averaged) * detector, system, atol=1e-3)


def test_equal_contact_and_magnified_mtf_recovers_point_source():
    frequency = np.array([0.1, 0.2, 0.4])
    detector = np.array([0.98, 0.89, 0.66])
    fit = fit_rectangular_focal_spot_mtf(
        frequency, detector, detector, magnification=2, max_width_mm=4,
    )
    assert fit.width_mm == 0
    assert fit.mtf_rmse == 0


@pytest.mark.parametrize("angle_deg", [-15.0, 15.0, 90.0])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))])
def test_fits_inclined_source_to_apparent_widths_at_multiple_positions(angle_deg, device):
    offsets = np.array([-44.0, -12.0, 26.0, 52.0])
    distance = 400.0
    angle = np.deg2rad(angle_deg)
    length = 4.7
    widths = length * np.abs(np.sin(angle) + np.cos(angle) * offsets / distance)
    fit = fit_tilted_focal_spot(offsets, torch.as_tensor(widths, device=device), source_to_edge_mm=distance)
    assert fit.length_mm == pytest.approx(length)
    assert fit.anode_angle_deg == pytest.approx(angle_deg)
    assert fit.width_rmse_mm < 1e-12
    assert len(fit.focal_spot(samples_u=9).offsets_mm) == 9


def test_inclined_calibration_requires_distinct_positions_and_measured_side():
    with pytest.raises(ValueError, match="distinct edge offsets"):
        fit_tilted_focal_spot([2, 2], [0.3, 0.4], source_to_edge_mm=20)
    with pytest.raises(ValueError, match="central ray"):
        fit_tilted_focal_spot([4, 6], [0.1, 0.5], source_to_edge_mm=20)


@pytest.mark.parametrize(
    "frequency, system, detector, magnification, width_bound, match",
    [
        ([0, 1, 2], [1, 0.6, 0.2], [1, 0.8, 0.3], 1, 3, "greater than one"),
        ([0, 1, 2], [1, 0.6, 0.2], [1, 0.8, 0.3], 2, 0, "width bound"),
        ([0, 1, 2], [1, 0.6, 0.2], [1, 0, 0], 2, 3, "positive frequencies"),
        ([0, 1, 2], [1, 0.6], [1, 0.8, 0.3], 2, 3, "matching shapes"),
        ([0, 1, 2], [1, -0.6, 0.2], [1, 0.8, 0.3], 2, 3, "nonnegative"),
        ([0, 1, 2], [1, 0.6, 0.2], [1, 0.8, 0.3j], 2, 3, "real values"),
    ],
)
def test_rejects_unidentifiable_or_invalid_measurements(
    frequency, system, detector, magnification, width_bound, match,
):
    with pytest.raises(ValueError, match=match):
        fit_rectangular_focal_spot_mtf(
            frequency, system, detector, magnification=magnification, max_width_mm=width_bound,
        )
