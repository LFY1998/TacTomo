import numpy as np
import pytest
import torch

from tactomo.ct import intensity_to_line_integrals


def test_flat_dark_calibration_recovers_known_integrals_and_layout():
    flat = np.array([[300, 450, 700], [500, 800, 420]])
    dark = np.array([4, 8, 16])
    expected = np.linspace(0, 3, 24).reshape(2, 2, 2, 3)
    intensity = (flat - dark) * np.exp(-expected) + dark
    actual = intensity_to_line_integrals(intensity[..., ::-1], flat=flat[..., ::-1], dark=dark[::-1])
    np.testing.assert_allclose(actual, expected[..., ::-1], atol=1e-14)


def test_flat_dark_calibration_preserves_torch_gradients():
    data = torch.tensor([10.0, 20.0], requires_grad=True)
    result = intensity_to_line_integrals(data, flat=100.0, dark=2.0)
    result.sum().backward()
    torch.testing.assert_close(data.grad, -1.0 / (data.detach() - 2.0))


def test_floor_and_integer_input():
    data = np.array([0, 2, 102, 112], dtype=np.uint16)
    result = intensity_to_line_integrals(data, flat=102, dark=2, minimum_transmission=0.01)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, -np.log([0.01, 0.01, 1, 1.1]), atol=1e-6)
    np.testing.assert_array_equal(data, [0, 2, 102, 112])


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"flat": 0}, "positive and finite"),
        ({"flat": float("inf")}, "positive and finite"),
        ({"flat": np.ones((1, 2, 3))}, "without adding"),
        ({"flat": np.ones(4)}, "broadcast"),
        ({"flat": 1, "minimum_transmission": 0}, "minimum_transmission"),
    ],
)
def test_invalid_calibration_is_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        intensity_to_line_integrals(np.ones((2, 3)), **kwargs)
