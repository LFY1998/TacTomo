"""Energy redistribution through the spectral CT detector models."""

import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    AdaptiveScatter,
    CTSimulator,
    ConeBeamGeometry,
    EnergyIntegratingDetector,
    ParallelBeamGeometry,
    PhotonCountingDetector,
    PulsePileup,
    RedistributionScatter,
    ScatterFootprint,
    ScatterTransition,
    SpectralCT,
    XRaySpectrum,
)


def _spectrum():
    return XRaySpectrum(torch.tensor([30.0, 80.0]), torch.tensor([[0.0, 100.0], [0.0, 200.0]]))


def _scatter():
    return RedistributionScatter((ScatterTransition(1, 0, 0.25),), sigma_mm=0.001)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))])
@pytest.mark.parametrize("adaptive", [False, True])
def test_shifted_photons_reach_unilluminated_bin_per_exposure(device, adaptive):
    geometry = ParallelBeamGeometry((7, 8), 6, 10, pixel_size=0.8)
    execution = ExecutionConfig(device=device, differentiable=True)
    scatter = _scatter()
    if adaptive:
        scatter = AdaptiveScatter((0.0, 1.0), (scatter, RedistributionScatter((ScatterTransition(1, 0, 0.5),), 0.0)))
    scanner = SpectralCT(
        geometry,
        spectrum=_spectrum(),
        attenuation_mm_inv=torch.tensor([[0.7, 0.14]]),
        detector=PhotonCountingDetector(
            response=torch.tensor([[[0.5, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 0.8]]]),
            gain=2.0, dark_offset=3.0,
        ),
        scatter=scatter, execution=execution, ray_chunk_size=13,
    )
    image = torch.full((1, 1, 7, 8), 0.6, device=device, requires_grad=True)
    path = CTSimulator(geometry, execution=execution).project(image)[:, 0]
    survival = (-0.14 * path).exp()
    lost = 1 - survival
    redistributed = lost * (1 + lost) if adaptive else lost
    first = torch.stack((12.5 * redistributed, 100 * survival), dim=1)
    second = torch.stack((50 * redistributed, 160 * survival), dim=1)
    expected = 2 * torch.stack((first, second), dim=1) + 3
    torch.testing.assert_close(scanner.simulate(image), expected)
    marginal = redistributed[:, None, None] * torch.tensor([[25, 0], [100, 0]], device=device)[None, :, :, None, None]
    torch.testing.assert_close(scanner.scatter_signal(image), marginal)
    actual_gradient, = torch.autograd.grad(scanner.simulate(image)[:, :, 0].sum(), image)
    expected_gradient, = torch.autograd.grad(expected[:, :, 0].sum(), image)
    torch.testing.assert_close(actual_gradient, expected_gradient)


def test_whole_cone_panel_readout_uses_deposited_energy_before_gain():
    geometry = ConeBeamGeometry(
        volume_size=(4, 4, 3), n_angles=3, detector_size=(6, 5), source_distance=12.0,
        detector_distance=8.0, detector_spacing=(1.0, 1.0), voxel_size=(1.0, 1.0, 1.0),
    )
    execution = ExecutionConfig(device="cpu")
    image = torch.full((1, 1, 4, 4, 3), 0.3)
    detector = EnergyIntegratingDetector(efficiency=torch.tensor([0.5, 0.8]), gain=1.5, dark_offset=7)
    scanner = SpectralCT(
        geometry, spectrum=_spectrum(), attenuation_mm_inv=torch.tensor([[0.7, 0.14]]),
        detector=detector, scatter=_scatter(), layout="BCXYZ", execution=execution, ray_chunk_size=17,
    )
    path = CTSimulator(geometry, layout="BCXYZ", execution=execution).project(image)[:, 0]
    survival = (-0.14 * path).exp()
    source = torch.tensor([100, 200])[None, :, None, None, None, None]
    scatter = (1 - survival[:, None, None]) * source * (0.25 * 0.5 * 30 * 1.5)
    expected_primary = survival[:, None, None] * source * (0.8 * 80 * 1.5) + 7
    torch.testing.assert_close(scanner.simulate(image), expected_primary + scatter)
    torch.testing.assert_close(scanner.scatter_signal(image), scatter)
    sampled = scanner.sample(image, generator=torch.Generator().manual_seed(3461))
    assert sampled.shape == expected_primary.shape
    torch.testing.assert_close(((sampled - 7) / 15).round(), (sampled - 7) / 15)


def test_pileup_sees_total_post_scatter_incidence_before_nonlinearity():
    geometry = ParallelBeamGeometry((3, 3), 1, 1)
    execution = ExecutionConfig(device="cpu", differentiable=True)
    detector = PhotonCountingDetector(pileup=PulsePileup(
        dead_time_s=2e-3, exposure_time_s=(1.0, 2.0), energy_thresholds_kev=(20, 60),
        integration_time_s=0, efficiency=torch.tensor([0.5, 1]),
    ), dark_offset=3.0, gain=1.5)
    kwargs = dict(
        spectrum=_spectrum(), attenuation_mm_inv=torch.tensor([[0.7, 0.2]]),
        detector=detector, execution=execution,
    )
    scanner = SpectralCT(geometry, **kwargs, scatter=_scatter())
    primary_only = SpectralCT(geometry, **kwargs)
    scene = torch.ones((1, 1, 3, 3), requires_grad=True)
    survival = torch.exp(torch.tensor(-0.6))
    high = survival * torch.tensor([100, 200])
    low = 0.5 * 0.25 * (1 - survival) * torch.tensor([100, 200])
    live = 1 / (1 + (low + high) * torch.tensor([0.002, 0.001]))
    expected = torch.stack((low * live, high * live), dim=-1)[None, :, :, None, None] * 1.5 + 3
    torch.testing.assert_close(scanner.simulate(scene), expected)
    torch.testing.assert_close(scanner.scatter_signal(scene), expected - primary_only.simulate(scene))
    assert (scanner.scatter_signal(scene)[:, :, 1] < 0).all()
    assert torch.autograd.grad(scanner.simulate(scene).sum(), scene)[0].isfinite().all()


def test_detector_gain_rejects_unrepresentable_open_beam_readout():
    with pytest.raises(ValueError, match="readout exceeds the float32 range"):
        SpectralCT(
            ParallelBeamGeometry((3, 3), 1, 1),
            spectrum=_spectrum(), attenuation_mm_inv=torch.tensor([[0.7, 0.2]]),
            detector=PhotonCountingDetector(gain=1e38), execution=ExecutionConfig(device="cpu"),
        )


def test_tabulated_scatter_increase_and_sampling_respect_asymmetric_offsets():
    geometry = ParallelBeamGeometry(5, n_angles=2, n_detectors=19, detector_spacing=1.0)
    weights = torch.tensor([0, 0, 0, 0.2, 0.3, 0.5, 0, 0, 0], dtype=torch.float32)
    with torch.inference_mode():
        footprint = ScatterFootprint(weights, 1.0)
    transition = ScatterTransition(1, 0, 0.25, footprint=footprint)
    scatter = RedistributionScatter((transition,), 0.0)
    scanner = SpectralCT(
        geometry, spectrum=_spectrum(), attenuation_mm_inv=torch.tensor([[0.7, 0.14]]),
        detector=PhotonCountingDetector(response=torch.eye(2)), scatter=scatter,
        execution=ExecutionConfig(device="cpu", differentiable=True),
    )
    scene = torch.zeros((1, 1, 5, 5))
    scene[0, 0, 2, 2] = 1
    scene.requires_grad_()
    expected = (1 - torch.exp(torch.tensor(-0.14))) * 25 * weights[3:6]
    actual = scanner.scatter_signal(scene)[0, 0, 0, 0]
    torch.testing.assert_close(actual[8:11], expected)
    torch.testing.assert_close(actual[:8], torch.zeros_like(actual[:8]), rtol=0, atol=1e-6)
    assert scanner.sample(scene, generator=torch.Generator().manual_seed(175)).min() >= 0
    projector = CTSimulator(geometry, execution=ExecutionConfig(device="cpu", differentiable=True))
    loss = -torch.expm1(-0.14 * projector.project(scene)[0, 0, 0, 9:12])
    independent = 25 * (loss * weights[3:6].flip(0)).sum()
    torch.testing.assert_close(torch.autograd.grad(actual[10], scene)[0], torch.autograd.grad(independent, scene)[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_spectral_scatter_in_cuda_amp_training():
    scanner = SpectralCT(
        ParallelBeamGeometry(8, 8, 12),
        spectrum=XRaySpectrum(torch.tensor([40.0, 80.0]), torch.tensor([[100.0, 200.0], [200.0, 100.0]])),
        attenuation_mm_inv=torch.tensor([[0.02683, 0.01837]]),
        detector=PhotonCountingDetector(response=torch.eye(2)),
        scatter=RedistributionScatter((ScatterTransition(1, 0, 0.08),), sigma_mm=1.0),
        execution=ExecutionConfig(device="cuda", differentiable=True),
    )
    features = torch.linspace(-1, 1, 64, device="cuda").reshape(1, 1, 8, 8)
    target = scanner((0.85 * features + 0.55).sigmoid())
    network = torch.nn.Conv2d(1, 1, 1, device="cuda")
    with torch.no_grad():
        network.weight.zero_()
        network.bias.zero_()
    optimizer = torch.optim.Adam(network.parameters(), lr=0.03)
    losses = []
    for _ in range(50):
        optimizer.zero_grad()
        with torch.autocast("cuda", dtype=torch.float16):
            estimate = scanner(network(features).sigmoid())
            loss = ((target - estimate) / 200).square().mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    assert losses[-1] < losses[0] * 0.05
