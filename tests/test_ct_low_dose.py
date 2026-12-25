import numpy as np
import pytest
import torch

from tactomo.ct.tools import simulate_low_dose


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return torch.device(request.param)


def test_expected_counts_scale_poisson_mean_and_apply_electronics_after_sampling(device):
    counts = torch.tensor([120, 60], dtype=torch.float64, device=device).expand(64_000, 2)
    dose = torch.tensor([0.2, 0.5], device=device, dtype=counts.dtype)
    gain = torch.tensor([1.5, 2.0], device=device, dtype=counts.dtype)
    offset = torch.tensor([-3.0, 7.0], device=device, dtype=counts.dtype)
    std = torch.tensor([2.0, 3.0], device=device, dtype=counts.dtype)
    generator = torch.Generator(device=device).manual_seed(31)
    samples = simulate_low_dose(
        counts, dose, input_kind="expected_photons", gain=gain, dark_offset=offset,
        read_noise_std=std, generator=generator,
    )
    mean = counts[0] * dose
    assert samples.device == counts.device and samples.dtype == counts.dtype
    torch.testing.assert_close(samples.mean(dim=0), gain * mean + offset, atol=0.2, rtol=0)
    torch.testing.assert_close(samples.var(dim=0), gain.square() * mean + std.square(), atol=0, rtol=0.035)


def test_observed_counts_follow_conditional_binomial_statistics(device):
    counts = torch.tensor([70, 50, 19, 0], dtype=torch.int16, device=device).expand(30_000, 4)
    dose = torch.tensor([0.25, 0.6, 1.0, 0.7], device=device)
    generator = torch.Generator(device=device).manual_seed(72)
    samples = simulate_low_dose(counts, dose, input_kind="observed_counts", generator=generator)
    assert samples.device == counts.device and samples.dtype == counts.dtype
    assert bool(((samples >= 0) & (samples <= counts)).all())
    torch.testing.assert_close(samples[:, 2:], counts[:, 2:])
    mean = counts[0] * dose
    torch.testing.assert_close(samples.float().mean(dim=0), mean, atol=0.15, rtol=0)
    torch.testing.assert_close(samples.float().var(dim=0), mean * (1 - dose), atol=0, rtol=0.035)


@pytest.mark.parametrize("kind", ["expected_photons", "observed_counts"])
def test_repeated_calls_on_one_generator_use_independent_counting_draws(device, kind):
    counts = torch.full((30_000,), 60, dtype=torch.float64, device=device)
    generator = torch.Generator(device=device).manual_seed(72)
    first = simulate_low_dose(counts, 0.5, input_kind=kind, generator=generator)
    second = simulate_low_dose(counts, 0.5, input_kind=kind, generator=generator)
    centered_first = first - first.mean()
    centered_second = second - second.mean()
    correlation = (centered_first @ centered_second) / (centered_first.norm() * centered_second.norm())
    assert abs(correlation.item()) < 0.035


@pytest.mark.parametrize("kind", ["expected_photons", "observed_counts"])
def test_numpy_output_explicit_device_and_fixed_generator(device, kind):
    observed = np.array([[12, 16, 8, 24], [11, 18, 17, 11]], dtype=np.uint16)[:, ::-1]
    counts = observed.astype(np.float32) if kind == "expected_photons" else observed
    template = counts.copy()
    generator = torch.Generator(device=device)
    first = simulate_low_dose(counts, 0.5, input_kind=kind, device=device, generator=generator.manual_seed(73))
    again = simulate_low_dose(counts, 0.5, input_kind=kind, device=device, generator=generator.manual_seed(73))
    assert isinstance(first, np.ndarray) and first.dtype == counts.dtype and first.shape == counts.shape
    np.testing.assert_array_equal(first, again)
    np.testing.assert_array_equal(counts, template)
    if kind == "observed_counts":
        identity = simulate_low_dose(counts, 1.0, input_kind=kind, device=device, generator=generator)
        np.testing.assert_array_equal(identity, template)


def test_expected_dark_offset_on_zero_photon_rays_and_no_autograd(device):
    counts = torch.zeros(2, 3, device=device, dtype=torch.float16, requires_grad=True)
    dark = torch.tensor([8, 11, 12], dtype=torch.float32, device=device)
    result = simulate_low_dose(counts, 0.4, input_kind="expected_photons", dark_offset=dark)
    assert not result.requires_grad and result.dtype == torch.float32
    torch.testing.assert_close(result, dark.expand_as(result))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cpu_generator_cannot_sample_on_cuda():
    with pytest.raises(ValueError, match="compute device"):
        simulate_low_dose(np.array([15]), 0.2, input_kind="observed_counts", device="cuda", generator=torch.Generator())


@pytest.mark.parametrize("fraction", [0, 1.01, np.nan, np.array([0.7, 0.0]), torch.tensor(float("inf"))])
def test_invalid_dose_fraction_is_rejected(fraction):
    with pytest.raises(ValueError, match="dose_fraction"):
        simulate_low_dose(np.array([10, 12]), fraction, input_kind="expected_photons")


@pytest.mark.parametrize("input_kind", ["observed_counts", "expected_photons"])
def test_dose_cannot_add_projection_axes(input_kind):
    with pytest.raises(ValueError, match="broadcast"):
        simulate_low_dose(torch.tensor([4, 8]), torch.ones(1, 2), input_kind=input_kind)


@pytest.mark.parametrize("counts", [
    torch.tensor([1.5]), torch.tensor([-1]), torch.tensor([float("nan")]),
    torch.tensor([2**53 + 1]), torch.tensor([2**24 + 2], dtype=torch.float32),
    np.array([2**63], dtype=np.uint64),
])
def test_observed_mode_rejects_invalid_integer_values(counts):
    with pytest.raises(ValueError, match="integers"):
        simulate_low_dose(counts, 0.5, input_kind="observed_counts")


@pytest.mark.parametrize(("kind", "kwargs", "match"), [
    ("observed_counts", {"gain": 2.0}, "require input_kind"),
    ("expected_photons", {"gain": 0.0}, "gain"),
    ("expected_photons", {"dark_offset": float("inf")}, "dark_offset"),
    ("expected_photons", {"read_noise_std": -0.1}, "read_noise_std"),
])
def test_invalid_detector_electronics_are_rejected(kind, kwargs, match):
    with pytest.raises(ValueError, match=match):
        simulate_low_dose(torch.tensor([42]), 0.5, input_kind=kind, **kwargs)


@pytest.mark.parametrize("counts", [np.array([-1e-30], dtype=np.float32), torch.tensor([2**33])])
def test_expected_counts_outside_sampling_range_are_rejected(counts):
    with pytest.raises(ValueError, match="Expected photon counts"):
        simulate_low_dose(counts, 0.5, input_kind="expected_photons")
