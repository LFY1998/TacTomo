"""Check shared relative-dB display and ultrasound RF preprocessing."""

import math

import numpy as np
import pytest
import torch

from tactomo.tools import amplitude_to_db
from tactomo.ultrasound.tools import rf_to_bmode, rf_to_iq


_CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))


def test_amplitude_to_db_with_fixed_peak_and_zero_input():
    amplitude = np.asarray([0.0, 0.00001, 0.1, 0.2, 2.0, 3.0], dtype=np.float64)
    display = amplitude_to_db(amplitude, dynamic_range_db=40, reference=2.0)
    assert isinstance(display, np.ndarray) and display.dtype == amplitude.dtype
    np.testing.assert_allclose(display, [-40, -40, 20 * math.log10(0.05), -20.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_array_equal(amplitude_to_db(np.zeros((3, 4))), np.full((3, 4), -60.0))
    with pytest.raises(ValueError, match="nonnegative"):
        amplitude_to_db(np.array([-1.0]))


@pytest.mark.parametrize("device", ["cpu", _CUDA])
def test_rf_demodulation_has_an_absolute_time_origin_and_gradient(device):
    sample_rate, frequency = 16e6, 2e6
    time_origin, phases = 0.15e-6, torch.tensor([0.3, -0.72], device=device, dtype=torch.float64)
    amplitudes = torch.tensor([2.0, 0.3], device=device, dtype=torch.float64)
    times = time_origin + torch.arange(128, dtype=torch.float64, device=device) / sample_rate
    rf = (amplitudes * torch.cos(math.tau * frequency * times[:, None] + phases)).requires_grad_()
    iq = rf_to_iq(rf, sample_rate=sample_rate, center_frequency=frequency, time_origin=time_origin, axis=0)
    expected = torch.polar(amplitudes, phases).expand_as(iq)
    torch.testing.assert_close(iq, expected, rtol=1e-10, atol=1e-10)
    gradient, = torch.autograd.grad(iq.real.mean(), rf)
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    values = rf_to_bmode(rf, reference=2, axis=0)
    goal = 20 * torch.log10(amplitudes / 2)
    torch.testing.assert_close(values, goal.expand_as(values), atol=1e-10, rtol=1e-10)


def test_rf_to_iq_preserves_numpy_axes_and_checks_nyquist():
    data = np.arange(96, dtype=np.float32).reshape(2, 48)
    iq = rf_to_iq(data, sample_rate=10e6, center_frequency=0.0)
    assert isinstance(iq, np.ndarray) and iq.shape == data.shape and iq.dtype == np.complex64
    np.testing.assert_array_equal(iq.real, data)
    with pytest.raises(ValueError, match="center_frequency"):
        rf_to_iq(data, sample_rate=10e6, center_frequency=5e6)
