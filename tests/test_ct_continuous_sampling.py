import numpy as np
import pytest
import torch

from tactomo.ct._continuous_sampling import as_planar_ray_indices, sample_planar_rays


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


def test_repeated_masked_draws_replay_and_match_noncontiguous_measurements(device):
    measurements = np.arange(20, dtype=np.float64).reshape(4, 5)[:, ::-1]
    mask = np.zeros_like(measurements, dtype=np.bool_)
    mask[0, 4] = mask[2, 1] = mask[3, 0] = True
    measurements[~mask] = float("nan")

    def draw(seed):
        return sample_planar_rays(
            measurements, 64, projection_shape=(4, 5), device=device, valid_mask=mask,
            generator=torch.Generator(device=device).manual_seed(seed),
        )

    batch = draw(271)
    repeated = draw(271)
    torch.testing.assert_close(batch.ray_indices, repeated.ray_indices)
    torch.testing.assert_close(batch.measurements, repeated.measurements)
    assert batch.ray_indices.device.type == batch.measurements.device.type == device.type
    assert batch.ray_indices.dtype == torch.int64 and batch.measurements.dtype == torch.float64
    assert batch.ray_indices.unique().numel() < batch.ray_indices.numel()
    angles, detectors = np.unravel_index(batch.ray_indices.cpu().numpy(), measurements.shape)
    assert mask[angles, detectors].all()
    np.testing.assert_array_equal(batch.measurements.cpu().numpy(), measurements[angles, detectors])


def test_draw_without_replacement_has_every_available_ray_once(device):
    measurements = torch.arange(30, device=device).reshape(5, 6).T
    mask = measurements.remainder(3) == 0
    batch = sample_planar_rays(
        measurements, 10, projection_shape=(6, 5), device=device, valid_mask=mask, replacement=False,
        generator=torch.Generator(device=device).manual_seed(17),
    )
    expected_indices = torch.where(mask.ravel())[0]
    torch.testing.assert_close(batch.ray_indices.sort().values, expected_indices)
    selected = measurements[batch.ray_indices // 5, batch.ray_indices % 5]
    torch.testing.assert_close(batch.measurements, selected)


def test_empty_draw_and_explicit_indices_preserve_order_and_repeats(device):
    measurements = torch.full((4, 5), float("nan"), device=device)
    mask = torch.zeros_like(measurements, dtype=torch.bool)
    empty = sample_planar_rays(measurements, 0, projection_shape=(4, 5), device=device, valid_mask=mask)
    assert empty.ray_indices.shape == empty.measurements.shape == (0,)
    indices = as_planar_ray_indices(np.array([19, 2, 2, 0], dtype=np.int32), projection_shape=(4, 5), device=device)
    assert indices.device.type == device.type
    torch.testing.assert_close(indices.cpu(), torch.tensor([19, 2, 2, 0]))
    with pytest.raises(ValueError, match="acquisition grid"):
        as_planar_ray_indices(np.array([2**64 - 1], dtype=np.uint64), projection_shape=(4, 5), device=device)


def test_selection_preserves_unsigned_integer_measurements(device):
    measurements = np.array([[2**63 + 1, 2**60, 2**64 - 1]], dtype=np.uint64)
    result = sample_planar_rays(
        measurements, 3, projection_shape=(1, 3), device=device, replacement=False,
        generator=torch.Generator(device=device).manual_seed(314),
    )
    np.testing.assert_array_equal(result.measurements.cpu().numpy(), measurements[0, result.ray_indices.cpu().numpy()])


def test_sampling_rejects_invalid_layouts_counts_and_mask():
    settings = dict(projection_shape=(4, 5), device="cpu")
    data = torch.ones(4, 5)
    with pytest.raises(ValueError, match="shape"):
        sample_planar_rays(data.T, 1, **settings)
    with pytest.raises(ValueError, match="valid_mask"):
        sample_planar_rays(data, 1, valid_mask=torch.ones(4, 5), **settings)
    with pytest.raises(ValueError, match="ray_count"):
        sample_planar_rays(data, True, **settings)
    with pytest.raises(ValueError, match="without replacement"):
        sample_planar_rays(data, 21, replacement=False, **settings)
    with pytest.raises(ValueError, match="No rays"):
        sample_planar_rays(data, 1, valid_mask=torch.zeros(4, 5, dtype=torch.bool), **settings)
    with pytest.raises(TypeError, match="integer"):
        as_planar_ray_indices(np.array([1., 2.]), **settings)
    data[1, 1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        sample_planar_rays(data, 1, valid_mask=torch.ones(4, 5, dtype=torch.bool), **settings)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cpu_generator_cannot_sample_on_cuda():
    with pytest.raises(ValueError, match="compute device"):
        sample_planar_rays(torch.ones(1, 3), 1, projection_shape=(1, 3), device="cuda", generator=torch.Generator())
