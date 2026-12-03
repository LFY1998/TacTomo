"""Independent cell-overlap and finite-panel convolution references."""

import itertools
import math

import numpy as np
import pytest
import torch

from tactomo.ct.scatter_footprint import ScatterFootprint, _footprint_blur, _prepare_footprint


DEVICES = ("cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")))


def _reference_overlap(native, pitch, target, shape):
    native = native / native.sum()
    rebinned = np.zeros(shape)
    for destination in np.ndindex(shape):
        for source in np.ndindex(native.shape):
            area = 1
            for index, (src, dst, old, new) in enumerate(zip(source, destination, pitch, target)):
                source_center = (src - native.shape[index] // 2) * old
                target_center = (dst - shape[index] // 2) * new
                overlap = min(source_center + old / 2, target_center + new / 2) - max(
                    source_center - old / 2, target_center - new / 2
                )
                area *= max(overlap, 0) / old
            rebinned[destination] += area * native[source]
    return rebinned


@pytest.mark.parametrize("device", DEVICES)
def test_measured_anisotropic_grid_rebins_exact_cell_masses_without_renormalizing(device):
    raw = np.array([[0, 2, 1, 3, 2], [8, 0, 3, 2, 7], [0, 2, 5, 3, 0]], dtype=np.float64)
    source_pitch, pitch = (0.82, 2.2), (0.4, 1.1)
    source = torch.tensor(raw, device=device, requires_grad=True)
    footprint = ScatterFootprint(source, source_pitch)
    assert footprint.weights.device == source.device
    assert footprint.weights.dtype == source.dtype
    assert not footprint.weights.requires_grad
    assert footprint.pitch_mm == source_pitch
    assert footprint.weights.sum().item() == pytest.approx(1)
    with torch.no_grad():
        source.zero_()
    assert footprint.weights.sum().item() == pytest.approx(1)

    # The smaller panel retains only offsets [-2,2] x [-2,2].
    captured = _prepare_footprint(footprint, (3, 3), pitch)
    expected = _reference_overlap(raw, source_pitch, pitch, (5, 5))
    assert 0 < captured.sum() < 1
    torch.testing.assert_close(captured, torch.as_tensor(expected, device=device), atol=1e-14, rtol=1e-14)

    full = _prepare_footprint(footprint, (10, 10), pitch)
    expected = _reference_overlap(raw, source_pitch, pitch, full.shape)
    torch.testing.assert_close(full, torch.as_tensor(expected, device=device), atol=1e-14, rtol=1e-14)
    assert full.sum().item() == pytest.approx(1, abs=1e-14)


def test_equal_pitch_crop_and_one_cell_panel_keep_the_original_center():
    footprint = ScatterFootprint(np.array([3, 1, 2, 4, 0], dtype=np.float32), 1.5)
    captured = _prepare_footprint(footprint, (2,), (1.5,))
    torch.testing.assert_close(captured, torch.tensor([0.1, 0.2, 0.4]))
    center = _prepare_footprint(footprint, (1,), 1.5)
    torch.testing.assert_close(center, torch.tensor([0.2]))
    assert _footprint_blur(torch.tensor([2.0]), center).item() == pytest.approx(0.4)


def _scattering_matrix(kernel, panel):
    cells = tuple(np.ndindex(panel))
    matrix = np.zeros((len(cells), len(cells)))
    for (row, dst), (column, src) in itertools.product(enumerate(cells), repeat=2):
        indexing = tuple(j - i + support // 2 for i, j, support in zip(src, dst, kernel.shape))
        if all(0 <= i < k for i, k in zip(indexing, kernel.shape)):
            matrix[row, column] = kernel[indexing]
    return matrix


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("panel,support", [((6,), (9,)), ((4, 3), (7, 5))])
def test_asymmetric_forward_and_adjoint_match_dense_panel_matrix(device, dtype, panel, support):
    rng = np.random.default_rng(124)
    kernel = rng.uniform(0, 1, size=support)
    kernel /= kernel.sum()
    matrix = _scattering_matrix(kernel, panel)
    kernel = torch.tensor(kernel, dtype=dtype, device=device)
    # Use a noncontiguous collection of images on both sides.
    samples = torch.tensor(rng.normal(size=(2, 3, *panel)), dtype=dtype, device=device)
    images = samples.transpose(0, 1).requires_grad_()
    probe = torch.tensor(rng.normal(size=images.shape), dtype=dtype, device=device)
    steps = math.prod(panel)
    predicted = _footprint_blur(images, kernel)
    pulled = _footprint_blur(probe, kernel, adjoint=True)
    transferred = images.detach().cpu().numpy().reshape(-1, steps) @ matrix.T
    expected = torch.tensor(transferred, dtype=dtype, device=device).reshape_as(images)
    expected_adjoint = torch.tensor(
        probe.cpu().numpy().reshape(-1, steps) @ matrix, dtype=dtype, device=device
    ).reshape_as(images)
    tolerance = 3e-7 if dtype == torch.float32 else 1e-13
    torch.testing.assert_close(predicted, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(pulled, expected_adjoint, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close((predicted * probe).sum(), (images * pulled).sum(), atol=tolerance, rtol=tolerance)
    (gradient,) = torch.autograd.grad((predicted * probe).sum(), images)
    torch.testing.assert_close(gradient, expected_adjoint, atol=tolerance, rtol=tolerance)


def test_empty_batch_and_forward_ad_avoid_unnecessary_shape_changes():
    kernel = torch.tensor([0.4, 0.2, 0.1], dtype=torch.float64)
    empty = torch.empty((4, 0, 6), dtype=torch.float64, requires_grad=True)
    result = _footprint_blur(empty, kernel)
    assert result.shape == (4, 0, 6)
    assert torch.autograd.grad(result.sum(), empty)[0].shape == empty.shape

    signal = torch.arange(6, dtype=torch.float64).requires_grad_()
    direction = torch.tensor([0, 1, 4, 3, 1, 2], dtype=torch.float64)
    value, tangent = torch.func.jvp(lambda x: _footprint_blur(x, kernel), (signal,), (direction,))
    torch.testing.assert_close(value, _footprint_blur(signal, kernel))
    torch.testing.assert_close(tangent, _footprint_blur(direction, kernel))
    assert torch.autograd.gradgradcheck(lambda x: _footprint_blur(x, kernel), (signal,), fast_mode=True)


@pytest.mark.parametrize(("weights", "pitch", "error"), [
    (np.ones((2, 3)), 1.0, "odd"),
    (np.ones((3, 0)), 1.0, "nonempty"),
    (np.zeros(3), 1.0, "positive mass"),
    (np.array([0., -1., 2.]), 1.0, "nonnegative"),
    (np.array([1., np.nan, 2.]), 1.0, "finite"),
    (np.ones(3), False, "positive finite spacing"),
    (np.ones((3, 3)), (1.0, np.inf), "positive finite spacing"),
    (np.ones((3, 3)), (1.0,), "spacing per"),
])
def test_invalid_footprint_calibration_is_rejected(weights, pitch, error):
    with pytest.raises(ValueError, match=error):
        ScatterFootprint(weights, pitch)
