"""Gradient and calibration checks for the continuous CT view override."""

from dataclasses import replace

import pytest
import torch

from tactomo.ct import ContinuousCTProjector, FanBeamGeometry, ParallelBeamGeometry


_CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))


def _geometry(beam):
    options = dict(
        image_size=(8, 10), n_angles=3, n_detectors=25, pixel_size=0.72, image_center=(4.25, -6.28),
        detector_spacing=1.18, detector_offset=0.23, angle_range=(0.21, 2.41), angle_endpoint=True,
    )
    if beam == "fan":
        return FanBeamGeometry(source_distance=16.5, detector_distance=10.9, **options)
    return ParallelBeamGeometry(**options)


def _field(points):
    x, y = points.unbind(dim=-1)
    return (0.27 * x - 0.44 * y).sin() + (0.12 * x + 0.41 * y).square()


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@pytest.mark.parametrize("beam", ["parallel", "fan"])
def test_pose_gradcheck_including_fov_clipping_and_repeated_indices(device, beam):
    geometry = _geometry(beam)
    projector = ContinuousCTProjector(geometry, device=device, dtype=torch.float64)
    vectors = torch.tensor(geometry.view_vectors, device=device, requires_grad=True)
    # All endpoints lie away from FOV corners, where the active face changes.
    rays = torch.tensor([10, 12, 36, 40, 36, 62, 64, 74], device=device)

    def project(poses):
        return projector.project(_field, rays, samples_per_ray=13, view_vectors=poses)

    assert torch.autograd.gradcheck(project, (vectors,), fast_mode=device == "cuda")
    actual = project(vectors)
    reference = projector.project(_field, samples_per_ray=13).flatten().index_select(0, rays)
    torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)
    assert actual[2] == actual[4]
    repeated, = torch.autograd.grad(actual[[2, 4]].sum(), vectors, retain_graph=True)
    single, = torch.autograd.grad(actual[2], vectors)
    torch.testing.assert_close(repeated, 2 * single)
    assert repeated[1].norm() > 0 and repeated[[0, 2]].count_nonzero() == 0


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@pytest.mark.parametrize("beam", ["parallel", "fan"])
def test_checkpoint_replays_noncontiguous_poses_and_joint_field_gradients(device, beam):
    geometry = _geometry(beam)
    projector = ContinuousCTProjector(geometry, device=device, coordinates="normalized", dtype=torch.float64)
    vectors = torch.tensor(geometry.view_vectors, device=device).T.contiguous().T.requires_grad_()
    assert not vectors.is_contiguous()
    field_scale = vectors.new_tensor(1.7, requires_grad=True)
    mask = torch.zeros(projector.projection_shape, device=device, dtype=torch.bool)
    mask[::2, 9:16] = True
    measurements = torch.ones(mask.shape, device=device).masked_fill(~mask, float("nan"))
    batch = projector.sample_rays(
        measurements, 23, valid_mask=mask, generator=torch.Generator(device=device).manual_seed(19),
    )

    def run(chunk, checkpoint):
        out = projector.project(
            lambda xy: field_scale * _field(xy), batch.ray_indices, view_vectors=vectors, jitter=True,
            samples_per_ray=19, ray_chunk_size=chunk, checkpoint=checkpoint,
            generator=torch.Generator(device=device).manual_seed(73),
        )
        gradients = torch.autograd.grad((out - batch.measurements).square().mean(), (vectors, field_scale))
        return out, *gradients

    result = run(4, True)
    for part, reference in zip(result, run(32, False)):
        torch.testing.assert_close(part, reference, rtol=1e-11, atol=1e-12)
    assert result[1][1].count_nonzero() == 0
    assert result[1][[0, 2]].norm() > 0 and result[2].abs() > 0


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@pytest.mark.parametrize("beam", ["parallel", "fan"])
def test_misses_unselected_and_empty_rays_have_zero_finite_gradients(device, beam):
    geometry = _geometry(beam)
    projector = ContinuousCTProjector(geometry, device=device)
    vectors = torch.tensor(geometry.view_vectors, dtype=torch.float32, device=device, requires_grad=True)
    for indices in ([], [0, 24, 25, 49, 74]):
        values = projector.project(
            _field, torch.tensor(indices, dtype=torch.long), view_vectors=vectors, checkpoint=True,
        )
        gradient, = torch.autograd.grad(values.sum(), vectors)
        assert not values.count_nonzero() and not gradient.count_nonzero()


@pytest.mark.parametrize("beam", ["parallel", "fan"])
def test_large_world_center_is_subtracted_before_field_cast(beam):
    geometry = replace(_geometry(beam), image_center=(1.1e9, -4.5e8))
    projector = ContinuousCTProjector(geometry, device="cpu", coordinates="normalized")
    poses = torch.tensor(geometry.view_vectors, requires_grad=True)
    expected = projector.project(_field)
    actual = projector.project(_field, view_vectors=poses)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(projector.project(_field), expected, rtol=0, atol=0)
    assert actual.dtype == torch.float32
    derivative, = torch.autograd.grad(actual.sum(), poses)
    assert derivative.dtype == torch.float64 and torch.isfinite(derivative).all()


@pytest.mark.parametrize("beam", ["parallel", "fan"])
def test_invalid_view_tables_are_rejected_before_sampling(beam):
    geometry = _geometry(beam)
    projector = ContinuousCTProjector(geometry, device="cpu")
    poses = torch.tensor(geometry.view_vectors)
    for invalid in (geometry.view_vectors, poses.int(), poses.to_sparse(), poses.to(torch.complex128)):
        with pytest.raises(TypeError, match="view_vectors"):
            projector.project(_field, view_vectors=invalid)
    for invalid in (poses[:-1], poses.T, poses[None]):
        with pytest.raises(ValueError, match="shape"):
            projector.project(_field, view_vectors=invalid)
    for reason in ("nonfinite", "step", "primary", "grazing"):
        invalid = poses.clone()
        if reason == "nonfinite":
            invalid[1, 3] = float("inf")
        elif reason == "step":
            invalid[1, 4:] = 0
        elif reason == "primary":
            invalid[1, :2] = invalid[1, 2:4] if beam == "fan" else 0
        else:
            invalid[1, 4:] = invalid[1, :2] - (invalid[1, 2:4] if beam == "fan" else 0)
        with pytest.raises(ValueError, match="view_vectors"):
            projector.project(_field, torch.tensor([0]), view_vectors=invalid)


@pytest.mark.parametrize("beam", ["parallel", "fan"])
def test_joint_geometry_optimization_recovers_a_physical_detector_offset(beam):
    geometry = _geometry(beam)
    projector = ContinuousCTProjector(geometry, device="cpu", coordinates="normalized", dtype=torch.float64)
    target = replace(geometry, detector_offset=0.39)
    reference = ContinuousCTProjector(target, device="cpu", coordinates="normalized", dtype=torch.float64)
    rays = torch.tensor([10, 11, 12, 13, 36, 37, 38, 39, 60, 61, 62, 63])
    measured = reference.project(_field, rays)
    base = torch.tensor(geometry.view_vectors)
    primary, panel, step = base.split(2, dim=1)
    shift = torch.nn.Parameter(base.new_zeros(()))
    optimizer = torch.optim.LBFGS([shift], max_iter=10, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        calibrated = torch.cat((primary, panel + shift * step / geometry.detector_spacing, step), dim=1)
        simulated = projector.project(_field, rays, view_vectors=calibrated)
        loss = (simulated - measured).square().mean()
        loss.backward()
        return loss

    before = optimizer.step(closure)
    assert closure() < 1e-6 * before
    assert shift.item() == pytest.approx(target.detector_offset - geometry.detector_offset, abs=2e-5)
