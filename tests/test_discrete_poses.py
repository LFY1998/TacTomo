"""Discrete CT with trainable poses, native reference and finite differences."""

import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    CTSimulator, ConeBeamGeometry, FanBeamGeometry, ParallelBeamGeometry, project_with_poses,
)

_CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))


def _scan(beam):
    if beam in ("cone", "helical"):
        params = dict(
            detector_spacing=(0.91, 0.82), source_distance=49, detector_distance=25, voxel_size=(0.8, 1, 0.45),
            detector_offset=(0.17, -0.23), angle_range=(0.13, 4.8), volume_center=(1.1, 2.3, 3.75),
        )
        shape, panel = (8, 10, 12), (17, 13)
        if beam == "helical":
            return ConeBeamGeometry.from_helix(shape, 12, panel, axial_travel_per_turn=-1.2, **params)
        return ConeBeamGeometry(shape, 12, panel, **params)
    options = dict(pixel_size=0.9, detector_offset=0.09, angle_range=(0.19, 3.1), image_center=(-3.1, 4.2))
    if beam == "parallel":
        return ParallelBeamGeometry((9, 13), 13, 23, **options)
    return FanBeamGeometry((9, 13), 13, 23, 49, 25, **options)


def _tilted(g):
    v = g.view_vectors.copy()
    if isinstance(g, ConeBeamGeometry):
        v[:, 8] += 0.018
        v[:, 3] += 0.3 * np.sin(np.arange(g.n_angles))
        return ConeBeamGeometry.from_vectors(
            g.volume_size, g.detector_size, v, voxel_size=g.voxel_size, volume_center=g.volume_center,
        )
    v[:, 4] += 0.017
    v[:, 2] += 0.13 * np.sin(np.arange(g.n_angles))
    if isinstance(g, ParallelBeamGeometry):
        v[:, :2] *= -3
    return type(g).from_vectors(g.img_size_2d, g.n_detectors, v, pixel_size=g.pixel_size, image_center=g.image_center)


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@pytest.mark.parametrize("beam", ["parallel", "fan", "cone", "helical"])
@pytest.mark.parametrize("calibrated", [False, True])
def test_native_output_and_image_transpose(device, beam, calibrated):
    template = _scan(beam)
    g = _tilted(template) if calibrated else template
    layout = "BCXYZ" if isinstance(g, ConeBeamGeometry) else "BCHW"
    scanner = CTSimulator(g, layout=layout, execution=ExecutionConfig(device=device))
    rng = torch.Generator(device=device).manual_seed(129)
    x = torch.randn(2, 1, *scanner.image_shape, 2, generator=rng, device=device)[..., 1].requires_grad_()
    poses = torch.tensor(g.view_vectors, device=device, dtype=torch.float64, requires_grad=True)
    # Only poses change. Keep the original grid and acquisition shape.
    y = project_with_poses(x, template, poses, layout=layout, ray_chunk_size=769)
    expected = scanner(x)
    assert y.shape == expected.shape and y.dtype == x.dtype and y.device == x.device
    probe = torch.randn(y.shape, generator=rng, device=device)
    dx, dp = torch.autograd.grad(y, (x, poses), probe)
    adjoint = scanner.adjoint(probe)
    forward_error = (y.detach() - expected).norm() / expected.norm()
    adjoint_error = (dx - adjoint).norm() / adjoint.norm()
    print(beam, device, calibrated, "projection", float(forward_error), "adjoint", float(adjoint_error))
    assert forward_error < 2e-5 and adjoint_error < 2e-5
    assert torch.isfinite(dp).all() and dp.norm() > 0


@pytest.mark.parametrize("g", [
    ParallelBeamGeometry((5, 7), 2, 8, pixel_size=0.75, detector_offset=0.17, angle_range=(0.22, 1.9)),
    FanBeamGeometry((5, 7), 2, 8, 12, 6, pixel_size=0.75, detector_offset=0.17, angle_range=(0.22, 1.9)),
    ConeBeamGeometry((5, 3, 4), 2, (6, 5), (0.83, 0.97), 15, 7, voxel_size=(0.78, 0.85, 0.38),
                     detector_offset=(0.18, -0.14), angle_range=(0.22, 1.9)),
])
def test_differentiable_poses_and_mixed_gradient(g):
    cone = isinstance(g, ConeBeamGeometry)
    shape = g.volume_size if cone else g.img_size_2d
    x = torch.randn(shape, dtype=torch.float64, generator=torch.Generator().manual_seed(56), requires_grad=True)
    poses = torch.tensor(g.view_vectors, dtype=torch.float64, requires_grad=True)
    ids = torch.tensor([17, 23, 42, 47] if cone else [2, 5, 9, 12])

    def project(image, poses):
        return project_with_poses(image, g, poses, layout="XYZ" if cone else "HW", ray_indices=ids)

    assert torch.autograd.gradcheck(project, (x, poses))
    assert torch.autograd.gradgradcheck(project, (x, poses), fast_mode=True)


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@pytest.mark.parametrize("beam", ["parallel", "fan", "helical"])
def test_sparse_repeated_checkpointed_rays(device, beam):
    g = _scan(beam)
    cone = isinstance(g, ConeBeamGeometry)
    shape, layout = (g.volume_size, "BXYZ") if cone else (g.img_size_2d, "BHW")
    ids = np.asarray([132, 47, 137, 47, 201, 0, 4], dtype=np.int32)
    x = torch.randn(2, *shape, device=device, dtype=torch.float64, requires_grad=True)
    poses = torch.tensor(g.view_vectors, dtype=torch.float64, device=device, requires_grad=True)
    dense = project_with_poses(x, g, poses, layout=layout).flatten(1)[:, ids.tolist()]
    selected = project_with_poses(x, g, poses, layout=layout, ray_indices=ids, ray_chunk_size=2, checkpoint=True)
    torch.testing.assert_close(selected, dense)
    probe = torch.randn_like(dense)
    actual = torch.autograd.grad(selected, (x, poses), probe)
    expected = torch.autograd.grad(dense, (x, poses), probe)
    for derivative, reference in zip(actual, expected):
        torch.testing.assert_close(derivative, reference, atol=1e-9, rtol=1e-9)


def test_cone_finite_segments_misses_and_dominant_z():
    # Three Z-directed rays. The first crosses the grid, one lies wholly
    # inside, and the last ends before reaching it.
    poses = torch.tensor([
        [0, 0, -8, 0, 0, 9, 8, 0, 0, 0, 8, 0],
        [0, 0, -1, 0, 0, 1.25, 8, 0, 0, 0, 8, 0],
        [0, 0, -9, 0, 0, -7, 8, 0, 0, 0, 8, 0],
    ], dtype=torch.float64, requires_grad=True)
    g = ConeBeamGeometry.from_vectors((3, 4, 5), (3, 3), poses.detach().numpy(), voxel_size=(1, 1, 0.8))
    x = torch.full(g.volume_size, 2.0, dtype=torch.float64, requires_grad=True)
    y = project_with_poses(x, g, poses, layout="XYZ")
    torch.testing.assert_close(y[:, 1, 1], x.new_tensor([8, 4.5, 0]))
    dx, dp = torch.autograd.grad(y[-1].sum(), (x, poses))
    torch.testing.assert_close(dx, torch.zeros_like(x))
    torch.testing.assert_close(dp, torch.zeros_like(poses))


def test_cone_world_center_and_one_voxel_dimension():
    g = ConeBeamGeometry((1, 7, 9), 5, (13, 11), (0.92, 1.07), 53, 28, angle_range=(0.13, 5.15))
    x = torch.randn(g.volume_size, dtype=torch.float64, generator=torch.Generator().manual_seed(64))
    poses = torch.tensor(g.view_vectors, dtype=torch.float64)
    ref = project_with_poses(x, g, poses, layout="XYZ")
    origin = (5e6, -1e6, 4e6)
    moved = ConeBeamGeometry(g.volume_size, 5, g.detector_size, g.detector_spacing, 53, 28,
                             angle_range=g.angle_range, volume_center=origin)
    shifted = torch.tensor(moved.view_vectors, dtype=torch.float64)
    torch.testing.assert_close(project_with_poses(x, moved, shifted, layout="XYZ"), ref, atol=1e-7, rtol=1e-7)


def test_reject_degenerate_poses_layout_and_indices():
    g = _scan("cone")
    x = torch.ones(g.volume_size)
    poses = torch.tensor(g.view_vectors)
    for changes in ("parallel", "zero", "coplanar", "nonfinite"):
        bad = poses.clone()
        if changes == "parallel":
            bad[0, 6:9] = bad[0, 9:]
        elif changes == "zero":
            bad[0, 6:9] = 0
        elif changes == "coplanar":
            bad[0, :3] = bad[0, 3:6] + bad[0, 6:9]
        else:
            bad[0, 3] = math.nan
        with pytest.raises(ValueError, match="view_vectors"):
            project_with_poses(x, g, bad, layout="XYZ", ray_indices=torch.tensor([299]))
    with pytest.raises(ValueError, match="layout"):
        project_with_poses(x, g, poses)
    with pytest.raises(ValueError, match="shape"):
        project_with_poses(x, g, poses[:-1], layout="XYZ")
    with pytest.raises(TypeError, match="view_vectors"):
        project_with_poses(x, g, poses.long(), layout="XYZ")
    with pytest.raises(TypeError, match="image"):
        project_with_poses(x.to(torch.complex64), g, poses, layout="XYZ")
    with pytest.raises(TypeError, match="checkpoint"):
        project_with_poses(x, g, poses, layout="XYZ", checkpoint=1)
    with pytest.raises(ValueError, match="ray_chunk_size"):
        project_with_poses(x, g, poses, layout="XYZ", ray_chunk_size=0)
    for invalid in [torch.tensor([-1]), torch.tensor([math.prod((g.n_angles, *g.detector_size))])]:
        with pytest.raises(ValueError, match="ray_indices"):
            project_with_poses(x, g, poses, layout="XYZ", ray_indices=invalid)


def test_empty_selection_and_batch_keep_grads():
    g = _scan("parallel")
    poses = torch.tensor(g.view_vectors, requires_grad=True)
    x = torch.zeros(2, 1, *g.img_size_2d, requires_grad=True)
    selected = project_with_poses(x, g, poses, ray_indices=torch.empty(0, dtype=torch.long))
    empty_batch = project_with_poses(x[:0], g, poses)
    assert selected.shape == (2, 1, 0) and empty_batch.shape == (0, 1, g.n_angles, g.n_detectors)
    dx, dp = torch.autograd.grad(selected.sum() + empty_batch.sum(), (x, poses))
    assert not dx.count_nonzero() and not dp.count_nonzero()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_checkpoint_peak_and_joint_gradients():
    geometry = ConeBeamGeometry((128,) * 3, 48, (200, 136), (1.2, 1.6), 500, 300, angle_range=(0.25, 5.2))
    rng = torch.Generator(device="cuda").manual_seed(557)
    image = torch.rand(geometry.volume_size, generator=rng, device="cuda", requires_grad=True)
    poses = torch.tensor(geometry.view_vectors, device="cuda", requires_grad=True)
    ids = torch.randint(48 * 200 * 136, (2048,), generator=rng, device="cuda")
    probe = torch.rand(ids.shape, device="cuda", generator=rng)

    def run(chunk, checkpoint):
        y = project_with_poses(
            image, geometry, poses, layout="XYZ", ray_indices=ids, ray_chunk_size=chunk, checkpoint=checkpoint,
        )
        return y.detach(), *torch.autograd.grad(y, (image, poses), probe)

    def measure(chunk, checkpoint):
        run(chunk, checkpoint)
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = run(chunk, checkpoint)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - before
        print("chunk", chunk, "recompute", checkpoint, "extra MiB", peak / 2**20)
        return out, peak

    reference, initial = measure(2048, False)
    for chunk, checkpoint in [(512, False), (512, True), (256, True)]:
        output, peak = measure(chunk, checkpoint)
        for value, expected in zip(output, reference):
            assert (value - expected).norm() < 2e-5 * expected.norm()
    assert peak < initial
