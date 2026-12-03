import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.oct import OCTCalibration, OCTFFTReconstructor
from tactomo.oct.tools import bscan_decibels, linearize_kspace


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


@pytest.mark.parametrize("grid", [(11, 12, 15, 17), (17, 15, 12, 11), (17, 15, 13, 11)])
def test_oct_linearization_matches_independent_weights_and_fft_input(device, grid):
    rng = np.random.default_rng(17)
    background = rng.normal(size=4)
    phase = 0.7 * np.sin(np.arange(4))
    source = rng.normal(size=(2, 3, 4))
    original = torch.from_numpy(source).to(device).requires_grad_()
    calibration = OCTCalibration(grid, background=background, dispersion_phase_rad=phase)
    fringe, wavenumbers = linearize_kspace(original, calibration, layout="BXK")
    order = np.argsort(grid)
    increasing = np.asarray(grid)[order]
    uniform = np.linspace(increasing[0], increasing[-1], len(grid))
    weights = np.stack([np.interp(uniform, increasing, row[order]) for row in np.eye(4)], axis=-1)
    torch.testing.assert_close(wavenumbers, original.new_tensor(uniform))
    torch.testing.assert_close(fringe, original.new_tensor((source - background) @ weights.T))
    inputs = original.new_tensor(rng.normal(size=fringe.shape))
    gradient, = torch.autograd.grad(fringe, original, inputs, retain_graph=True)
    torch.testing.assert_close(gradient, inputs @ original.new_tensor(weights))

    execution = ExecutionConfig(device=device, differentiable=True)
    resampling_reconstructor = OCTFFTReconstructor(calibration, layout="BXZ", execution=execution)
    uniform_reconstructor = OCTFFTReconstructor(
        OCTCalibration(uniform, dispersion_phase_rad=weights @ phase), layout="BXZ", execution=execution,
    )
    torch.testing.assert_close(resampling_reconstructor(original), uniform_reconstructor(fringe))


def test_oct_bscan_amplitude_db_has_a_shared_calibrated_display_range(device):
    profile = torch.tensor([[[10j, 1j], [0.0, 1e-4j]], [[0.1j, 100j], [1j, 0.0]]], device=device)
    expected = profile.real.new_tensor([[[-20, -40], [-60, -60]], [[-60, 0], [-40, -60]]])
    torch.testing.assert_close(bscan_decibels(profile, layout="BXZ"), expected)
    trainable = torch.tensor([[1.0, -2.0]], dtype=torch.float64, device=device, requires_grad=True)
    db = bscan_decibels(trainable, reference=10.0, dynamic_range_db=50.0)
    torch.testing.assert_close(db[0, 0], trainable.new_tensor(-20.0))
    gradient, = torch.autograd.grad(db[0, 0], trainable)
    torch.testing.assert_close(gradient, trainable.new_tensor([[20 / math.log(10), 0.0]]))
    blank = torch.zeros_like(trainable)
    torch.testing.assert_close(bscan_decibels(blank), torch.full_like(blank, -60))


def test_oct_tools_respect_input_layout_and_camera_precision():
    calibration = OCTCalibration((3, 2, 1), background=(3, 4, 5))
    fringe, grid = linearize_kspace(np.array([6, 8, 10], dtype=np.uint16), calibration, layout="K")
    torch.testing.assert_close(fringe, torch.tensor([5, 4, 3], dtype=torch.float32))
    torch.testing.assert_close(grid, torch.tensor([1, 2, 3], dtype=torch.float64))
    with pytest.raises(ValueError, match="K axis"):
        linearize_kspace(np.zeros(3), calibration, layout="XK")
    with pytest.raises(TypeError, match="real-valued"):
        linearize_kspace(np.zeros(3, dtype=np.complex128), calibration, layout="K")
    with pytest.raises(ValueError, match="axes"):
        bscan_decibels(np.zeros((2, 3, 4)), layout="XZ")
