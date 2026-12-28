"""Compare tiled CUDA FDK with the scalar kernel on deliberately thin slabs."""

import math

import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import ConeBeamGeometry, ConeBeamProjector
from tactomo.ct.kernels.cone import launch_fdk_slab


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is required",
)


def _projector(shape, nv):
    geometry = ConeBeamGeometry(
        shape, 7, (155, nv), (0.91, 1.13), 400.0, 200.0, detector_offset=(1.21, -0.47),
        voxel_size=(0.82, 1.11, 0.93), angle_range=(0.43, 0.43 - math.tau), angle_endpoint=True,
    )
    return ConeBeamProjector(
        geometry, layout="BCXYZ", execution=ExecutionConfig(device="cuda", differentiable=True)
    )


def _launch(projector, data, volume, z, start=0, *, transpose=False, crop=None):
    views = data.shape[1]
    cosine, sine = projector._angle_tensors()
    launch_fdk_slab(
        data, volume, cosine[start:start + views], sine[start:start + views], projector._plan,
        start, projector.geometry.n_angles, z, transpose=transpose, detector_v_start=crop,
    )


@pytest.mark.parametrize("nz", [16, 17, 29, 33])
def test_fdk_tiles_preserve_truncated_edges_and_view_weights(nz):
    # The volume is just large enough to take the tiled path. Both lateral
    # dimensions are ragged, the Z tail can consist of a single element.
    projector = _projector((135, 127, nz), 27)
    rng = torch.Generator(device="cuda").manual_seed(825)
    data = torch.randn((2, *projector.projection_shape), generator=rng, device="cuda")
    actual = projector.filtered_backproject(data[:, None])[:, 0]
    slabs = []
    for z in range(0, nz, 7):
        slab = data.new_empty(2, 135, 127, min(7, nz - z))
        _launch(projector, data, slab, z)
        slabs.append(slab)
    torch.testing.assert_close(actual, torch.cat(slabs, dim=-1), rtol=0, atol=0)


def test_fdk_tiles_accumulate_cropped_view_blocks_at_nonzero_z():
    projector = _projector((135, 127, 57), 139)
    rng = torch.Generator(device="cuda").manual_seed(41)
    data = torch.randn((2, *projector.projection_shape), generator=rng, device="cuda")
    expected = projector.filtered_backproject(data[:, None])[:, 0, :, :, 13:42]
    actual = data.new_full((2, 135, 127, 29), float("nan"))
    # Detector crop is wider than the slab's support. Final chunk is one view.
    for start, stop in ((0, 2), (2, 6), (6, 7)):
        _launch(projector, data[:, start:stop, :, 25:114].contiguous(), actual, 13, start, crop=25)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fdk_tile_transpose_matches_scalar_scatter_with_tail_and_batch():
    projector = _projector((179, 183, 65), 91)
    rng = torch.Generator(device="cuda").manual_seed(92)
    data = torch.randn((2, 1, *projector.projection_shape), generator=rng, device="cuda", requires_grad=True)
    output = projector.filtered_backproject(data)
    test = torch.randn(output.shape, generator=rng, device="cuda")
    actual, = torch.autograd.grad(output, data, test)
    expected = torch.zeros_like(data[:, 0])
    for z in range(0, test.shape[-1], 11):
        _launch(projector, expected, test[:, 0, :, :, z:z + 11].contiguous(), z, transpose=True)
    # Different orders of the same floating-point atomic additions.
    assert (actual[:, 0] - expected).norm() < expected.norm() * 2e-6
