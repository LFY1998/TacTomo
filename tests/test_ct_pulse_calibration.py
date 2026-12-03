import numpy as np
import pytest
import torch

from tactomo.ct.pulse_calibration import interpolate_pulse_height_response


def test_interpolation_moves_a_photopeak_between_calibration_energies():
    calibrated = np.array([30, 65])
    heights = np.array([10, 17, 22, 34, 45, 61])
    measured = np.array([[9, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 5]])
    requested = np.array([30, 47.5, 65])
    result = interpolate_pulse_height_response(calibrated, heights, measured, requested)
    middle_height = (10 + 61) / 2
    fraction_at_45 = (middle_height - 34) / (45 - 34)
    expected = torch.tensor([
        [1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1 - fraction_at_45, fraction_at_45, 0],
        [0, 0, 0, 0, 0, 1],
    ], dtype=torch.float64)
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_merged_quantiles_pair_unequal_masses_on_nonuniform_height_axis(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    calibrated = np.array([20, 40])
    heights = np.array([4, 10, 16, 31, 60])
    measured = torch.tensor([[1.0, 0, 0, 3, 0], [0, 0, 2, 0, 2]], device=device, requires_grad=True)
    result = interpolate_pulse_height_response(calibrated, heights, measured, np.array([20, 30, 40]))
    # At halfway energy, the three quantile intervals place masses 1/4,
    # 1/4 and 1/2 at pulse heights 10, 23.5 and 45.5, respectively.
    expected = torch.tensor([
        [0.25, 0, 0, 0.75, 0], [0, 0.25, 0.125, 0.375, 0.25], [0, 0, 0.5, 0, 0.5],
    ], dtype=torch.float64, device=device)
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-15)
    assert result.device == measured.device
    assert not result.requires_grad


def test_calibration_intervals_anchor_rows_and_chunked_mean_conservation():
    generator = torch.Generator().manual_seed(83)
    heights = torch.linspace(3, 140, 166, dtype=torch.float64).square() / 140
    calibrated = torch.tensor([22.0, 62, 93, 128], dtype=torch.float64)
    histograms = torch.randint(0, 200, (4, heights.numel()), generator=generator).double()
    histograms[:, 1::2] = 0
    requested = torch.cat((
        torch.linspace(25, 61, 539, dtype=torch.float64),
        calibrated[1:2],
        torch.linspace(65, 92, 512, dtype=torch.float64),
        calibrated[2:],
    ))
    result = interpolate_pulse_height_response(calibrated, heights, histograms, requested)
    expected_histograms = histograms / histograms.sum(-1, keepdim=True)
    anchor_rows = torch.searchsorted(requested, calibrated[1:])
    torch.testing.assert_close(result[anchor_rows], expected_histograms[1:], rtol=0, atol=1e-16)
    torch.testing.assert_close(result.sum(-1), torch.ones_like(requested), rtol=0, atol=5e-16)
    assert (result >= 0).all()
    expected_mean = np.interp(requested.numpy(), calibrated.numpy(), (expected_histograms @ heights).numpy())
    torch.testing.assert_close(result @ heights, torch.from_numpy(expected_mean), rtol=4e-15, atol=2e-14)


def test_normalization_remains_finite_when_raw_count_sums_overflow():
    axes = np.array([30.0, 50.0])
    measured = np.array([[1e308, 1e308], [1e308, 0.0]])
    result = interpolate_pulse_height_response(axes, axes, measured, np.array([30, 40, 50]))
    expected = torch.tensor([[0.5, 0.5], [0.75, 0.25], [1.0, 0.0]], dtype=torch.float64)
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-15)


def test_single_hardware_height_bin_is_preserved():
    result = interpolate_pulse_height_response(
        np.array([40, 60]), np.array([13]), np.array([[99], [1]]), np.array([44, 52]),
    )
    torch.testing.assert_close(result, torch.ones((2, 1), dtype=torch.float64))


@pytest.mark.parametrize(("position", "bad_values", "message"), [
    (0, np.array([30, 30]), "calibrated_energy_kev"),
    (0, np.array([30]), "at least two"),
    (1, np.array([1, 0, 2]), "pulse_height_kev"),
    (1, np.array([1, 5, 3]), "pulse_height_kev"),
    (1, np.array([1, 4, np.nan]), "pulse_height_kev"),
    (2, np.ones((2, 4)), "measured_histograms"),
    (2, np.ones(6), "measured_histograms"),
    (2, np.array([[1, 0, 0], [0, -1, 0]]), "measured_histograms"),
    (2, np.array([[1, 0, 0], [0, 0, 0]]), "positive mass"),
    (2, np.array([[1, 0, 0], [0, 0, np.inf]]), "measured_histograms"),
    (3, np.array([29, 45]), "calibrated range"),
    (3, np.array([45, 51]), "calibrated range"),
    (3, np.array([42, 40]), "source_energy_kev"),
    (3, np.array([42, 42]), "source_energy_kev"),
])
def test_calibration_rejects_invalid_tables_and_extrapolation(position, bad_values, message):
    values = [np.array([30, 50]), np.array([1, 4, 12]), np.ones((2, 3)), np.array([42])]
    values[position] = bad_values
    with pytest.raises(ValueError, match=message):
        interpolate_pulse_height_response(*values)
