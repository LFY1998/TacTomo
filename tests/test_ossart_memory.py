"""Gradient and memory regressions for OS-SART replay."""

import random

import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, OSSARTConfig
from tactomo.ct.reconstruction import iterative


def _make_simulator(config, device="cpu"):
    geometry = ConeBeamGeometry((5, 3, 3), 11, (7, 5), (0.9, 1.1), 18.0, 8.0)
    return CTSimulator(
        geometry, layout="BCXYZ", reconstruction=config,
        execution=ExecutionConfig(device=device, differentiable=True),
    )


def _unrolled_reference(projector, measured, config):
    """Differentiate ordinary Torch updates and store every normalization tensor."""
    views = torch.arange(measured.shape[2], device=measured.device)
    if config.subset_mode == "contiguous":
        subsets = list(views.tensor_split(config.n_subsets))
    else:
        subsets = [views[i::config.n_subsets] for i in range(config.n_subsets)]
    cosine, sine = projector._angle_tensors()
    image = measured.new_zeros((*measured.shape[:2], *projector.image_shape))
    ones = measured.new_ones((1, 1, *projector.image_shape))
    generator = random.Random(config.shuffle_seed)
    fidelity = []
    for iteration in range(config.max_iterations):
        weight = max(config.relaxation_min, config.relaxation * config.relaxation_decay**iteration)
        order = list(range(len(subsets)))
        if config.shuffle_subsets:
            generator.shuffle(order)
        for i in order:
            indices = subsets[i]
            angles = cosine[indices], sine[indices]
            rays = projector._project_norm(ones, angles)
            columns = projector._adjoint_norm(torch.ones_like(rays), angles)
            inverse_rows = torch.where(rays > 0, 1 / rays, 0)
            inverse_columns = torch.where(columns > 0, 1 / columns, 0)
            residual = measured.index_select(2, indices) - projector._project_norm(image, angles)
            update = projector._adjoint_norm(residual * inverse_rows, angles)
            image = image.add(update * inverse_columns, alpha=weight)
            if config.nonnegative:
                image = image.clamp_min(0)
        with torch.no_grad():
            fidelity.append((projector._project_norm(image) - measured).square().mean().item())
        if len(fidelity) > 1 and abs(fidelity[-1] - fidelity[-2]) < config.tolerance:
            break
    return image, fidelity


@pytest.mark.parametrize("nonnegative", [False, True])
@pytest.mark.parametrize("tolerance,cache_bytes,subset_mode", [(0.0, 0, "interleaved"), (10.0, 4096, "contiguous")])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_replayed_sart_matches_unrolled_forward_and_gradient(nonnegative, tolerance, cache_bytes, subset_mode, device):
    if device == "cuda":
        pytest.importorskip("cupy")
    config = OSSARTConfig(
        max_iterations=4, n_subsets=3, sensitivity_cache_bytes=cache_bytes,
        nonnegative=nonnegative, tolerance=tolerance, subset_mode=subset_mode,
        relaxation=0.8, relaxation_decay=0.7, relaxation_min=0.3, shuffle_seed=17,
    )
    simulator = _make_simulator(config, device)
    generator = torch.Generator(device=device).manual_seed(4)
    measured = torch.randn(
        (2, 2, *simulator.projection_shape), generator=generator, device=device
    ).requires_grad_()
    reference, history = _unrolled_reference(simulator.projector, measured, config)
    actual = simulator.reconstruct(measured)
    assert len(history) == (2 if tolerance else 4)
    assert simulator.reconstructor.convergence_history == pytest.approx(history)
    torch.testing.assert_close(actual, reference)

    # A subsequent reconstruction may use a different random order or relaxation.
    # Its state must not affect the backward pass of the realized earlier run.
    simulator.reconstructor.config.shuffle_seed = 58
    simulator.reconstructor.config.relaxation = 1.5
    with torch.no_grad():
        simulator.reconstruct(measured)
    probe = torch.randn(actual.shape, generator=generator, device=device)
    (expected_gradient,) = torch.autograd.grad(reference, measured, probe)
    (actual_gradient,) = torch.autograd.grad(actual, measured, probe)
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=4e-5, atol=3e-6)


def _capture_saved_tensors(simulator):
    measured = torch.ones((2, 2, *simulator.projection_shape), requires_grad=True)
    saved = []

    def pack(tensor):
        saved.append((tensor.shape, tensor.dtype, tensor.untyped_storage().nbytes()))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        reconstruction = simulator.reconstruct(measured)
    reconstruction.sum().backward()
    assert torch.isfinite(measured.grad).all()
    return saved


def test_replayed_sart_does_not_save_recomputed_sensitivities():
    def saved_for(iterations):
        return _capture_saved_tensors(
            _make_simulator(
                OSSARTConfig(max_iterations=iterations, n_subsets=3, tolerance=0.0, sensitivity_cache_bytes=0)
            )
        )

    saved_once = saved_for(1)
    assert saved_once == saved_for(5)
    assert not any(len(shape) == 5 and shape[-3:] == (5, 3, 3) for shape, _, _ in saved_once)


def test_replayed_sart_uses_a_partial_sensitivity_cache():
    shape = (1, 1, 5, 3, 3)
    simulator = _make_simulator(OSSARTConfig(
        max_iterations=2, n_subsets=3, tolerance=0,
        sensitivity_cache_bytes=2 * 5 * 3 * 3 * 4 - 1,
    ))
    saved = _capture_saved_tensors(simulator)
    assert sum(dims == shape for dims, _, _ in saved) == 1


def test_nonnegative_replay_packs_realized_activity_one_bit_per_voxel():
    simulator = _make_simulator(
        OSSARTConfig(
            max_iterations=2, n_subsets=3, tolerance=0.0,
            sensitivity_cache_bytes=0, nonnegative=True,
        )
    )
    saved = _capture_saved_tensors(simulator)
    mask_bytes = (2 * 2 * 5 * 3 * 3 + 7) // 8
    masks = [(shape, size) for shape, dtype, size in saved if dtype == torch.uint8]
    assert masks == [(torch.Size((mask_bytes,)), mask_bytes)] * 6


def test_nonnegative_replay_uses_clamp_derivative_at_zero():
    common = {"max_iterations": 2, "n_subsets": 3, "tolerance": 0.0}
    constrained = _make_simulator(OSSARTConfig(nonnegative=True, **common))
    unconstrained = _make_simulator(OSSARTConfig(**common))
    measured = torch.zeros(1, 1, *constrained.projection_shape, requires_grad=True)
    (actual,) = torch.autograd.grad(constrained.reconstruct(measured).sum(), measured)
    (expected,) = torch.autograd.grad(unconstrained.reconstruct(measured).sum(), measured)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("nonnegative", [False, True])
def test_replayed_sart_supports_reverse_mode_hessian_products(nonnegative):
    config = OSSARTConfig(
        max_iterations=3, n_subsets=3, tolerance=0,
        sensitivity_cache_bytes=0, nonnegative=nonnegative, shuffle_seed=17,
    )
    simulator = _make_simulator(config)
    generator = torch.Generator().manual_seed(21)
    measured = torch.randn((2, 2, *simulator.projection_shape), generator=generator).requires_grad_()
    direction = torch.randn(measured.shape, generator=generator)
    reference, _ = _unrolled_reference(simulator.projector, measured, config)
    actual = simulator.reconstruct(measured)

    def product(image):
        (gradient,) = torch.autograd.grad(image.square().mean(), measured, create_graph=True)
        return torch.autograd.grad((gradient * direction).sum(), measured)[0]

    torch.testing.assert_close(product(actual), product(reference), rtol=1e-5, atol=1e-7)


def test_higher_order_replay_does_not_save_one_float_tensor_per_update():
    def saved_for(iterations):
        simulator = _make_simulator(OSSARTConfig(
            max_iterations=iterations, n_subsets=3, tolerance=0,
            sensitivity_cache_bytes=0, nonnegative=True,
        ))
        measured = torch.ones((2, 2, *simulator.projection_shape), requires_grad=True)
        image = simulator.reconstruct(measured)
        loss = image.square().mean()
        saved = []

        def pack(tensor):
            if tensor.dtype != torch.uint8:
                saved.append((tensor.shape, tensor.dtype))
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            gradient, = torch.autograd.grad(loss, measured, create_graph=True)
        curvature, = torch.autograd.grad(gradient.square().sum(), measured)
        assert torch.isfinite(curvature).all()
        return saved

    assert saved_for(1) == saved_for(5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("pinned_budget", [0, 4096])
def test_cuda_activity_spill_preserves_saved_masks_and_gradient(pinned_budget, monkeypatch):
    pytest.importorskip("cupy")
    mask_bytes = (2 * 2 * 5 * 3 * 3 + 7) // 8
    monkeypatch.setattr(iterative, "_MAX_PINNED_ACTIVITY_BYTES", pinned_budget)
    options = dict(max_iterations=3, n_subsets=3, tolerance=0, nonnegative=True, shuffle_seed=19)
    model = _make_simulator(OSSARTConfig(**options, activity_cache_bytes=2 * mask_bytes), "cuda")
    resident = _make_simulator(OSSARTConfig(**options), "cuda")
    generator = torch.Generator(device="cuda").manual_seed(152)
    measured = torch.randn((2, 2, *model.projection_shape), generator=generator, device="cuda").requires_grad_()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    captured = []

    def pack(tensor):
        if tensor.dtype == torch.uint8:
            captured.append((tensor.device.type, tensor.cpu().clone(), tensor.is_pinned()))
        return tensor

    with torch.cuda.stream(side), torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        actual = model.reconstruct(measured)
    with torch.cuda.stream(side):
        expected = resident.reconstruct(measured)
        probe = torch.randn(actual.shape, generator=generator, device="cuda")
        actual_gradient, = torch.autograd.grad(actual, measured, probe)
        expected_gradient, = torch.autograd.grad(expected, measured, probe)
    side.synchronize()
    assert [device for device, _, _ in captured] == ["cuda"] * 2 + ["cpu"] * 7
    assert all(mask.numel() == mask_bytes for _, mask, _ in captured)
    assert any(bool((mask != 0).any()) for _, mask, _ in captured[2:])
    if pinned_budget == 0:
        assert not any(pinned for _, _, pinned in captured)
    torch.testing.assert_close(actual, expected, rtol=4e-5, atol=3e-6)
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=4e-5, atol=3e-6)
