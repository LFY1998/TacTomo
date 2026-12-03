import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    ConeBeamGeometry,
    ConeBeamProjector,
    FDKReconstructor,
    ParallelBeamGeometry,
    ParallelBeamProjector,
    TensorLayout,
)


CPU = ExecutionConfig(device="cpu")


@pytest.mark.parametrize(
    ("image_layout", "projection_layout", "prefix"),
    [
        (TensorLayout.HW, "AU", ()),
        (TensorLayout.BHW, "BAU", (2,)),
        (TensorLayout.BCHW, "BCAU", (2, 3)),
        (TensorLayout.XYZ, "AUV", ()),
        (TensorLayout.BXYZ, "BAUV", (2,)),
        (TensorLayout.BCXYZ, "BCAUV", (2, 3)),
    ],
)
def test_explicit_image_and_projection_layouts(image_layout, projection_layout, prefix):
    if image_layout.spatial_rank == 2:
        geometry = ParallelBeamGeometry((4, 5), 6, 7)
        projector_type = ParallelBeamProjector
        single_layout, spatial_shape, ray_shape = TensorLayout.HW, (4, 5), (6, 7)
    else:
        geometry = ConeBeamGeometry((4, 5, 3), 6, (7, 5), (1.0, 1.0), 20.0, 15.0)
        projector_type = ConeBeamProjector
        single_layout, spatial_shape, ray_shape = TensorLayout.XYZ, (4, 5, 3), (6, 7, 5)

    projector = projector_type(geometry, layout=image_layout.value, execution=CPU)
    single = projector_type(geometry, layout=single_layout, execution=CPU)
    assert projector.layout is image_layout
    assert projector.projection_layout == projection_layout

    generator = torch.Generator().manual_seed(31)
    images = torch.randn((*prefix, *spatial_shape), generator=generator)
    rays = projector.project(images)
    backprojected = projector.adjoint(rays)
    expected_rays = torch.stack(
        [single.project(image) for image in images.reshape(-1, *spatial_shape)]
    ).reshape(*prefix, *ray_shape)
    expected_backprojection = torch.stack(
        [single.adjoint(ray) for ray in rays.reshape(-1, *ray_shape)]
    ).reshape(*prefix, *spatial_shape)
    torch.testing.assert_close(rays, expected_rays)
    torch.testing.assert_close(backprojected, expected_backprojection)
    torch.testing.assert_close(projector(images), rays)


def test_layout_default_and_rejection_of_implicit_shapes():
    geometry = ParallelBeamGeometry((4, 5), 6, 7)
    projector = ParallelBeamProjector(geometry, execution=CPU)
    assert projector.layout is TensorLayout.BCHW
    assert projector.projection_layout == "BCAU"
    with pytest.raises(ValueError, match="BCHW"):
        projector.project(torch.zeros(4, 5))
    with pytest.raises(ValueError, match="BCAU"):
        projector.adjoint(torch.zeros(6, 7))
    with pytest.raises(ValueError, match="HW, BHW, BCHW"):
        ParallelBeamProjector(geometry, execution=CPU, layout="BCXYZ")

    cone = ConeBeamGeometry((4, 5, 3), 6, (7, 5), (1.0, 1.0), 20.0, 15.0)
    with pytest.raises(ValueError, match="XYZ, BXYZ, BCXYZ"):
        ConeBeamProjector(cone, execution=CPU)


def test_multichannel_gradients_keep_layout_and_values():
    projector = ParallelBeamProjector(
        ParallelBeamGeometry((4, 5), 6, 7),
        execution=ExecutionConfig(device="cpu", differentiable=True),
    )
    image = torch.randn(2, 3, 5, 4).transpose(-2, -1).requires_grad_()
    rays = projector.project(image)
    gradient = torch.autograd.grad(rays.square().sum(), image)[0]
    torch.testing.assert_close(gradient, projector.adjoint(2 * rays))
    assert gradient.shape == image.shape


def test_layout_preserves_empty_channels_and_numpy_outputs():
    projector = ParallelBeamProjector(
        ParallelBeamGeometry((4, 5), 6, 7),
        execution=ExecutionConfig(device="cpu", output="numpy"),
    )
    rays = projector.project(np.empty((2, 0, 4, 5), dtype=np.float32))
    assert isinstance(rays, np.ndarray)
    assert rays.shape == (2, 0, 6, 7)
    assert projector.adjoint(rays).shape == (2, 0, 4, 5)


def test_projection_can_be_validated_without_eager_storage_preparation():
    projector = ConeBeamProjector(
        ConeBeamGeometry((4, 5, 3), 6, (7, 5), (1.0, 1.0), 20.0, 15.0),
        layout="BXYZ",
        execution=ExecutionConfig(device="cpu", differentiable=True),
    )
    source = torch.ones((2, 6, 5, 7), dtype=torch.float64).transpose(-2, -1).requires_grad_()
    view, _ = projector._prepare_sinogram_input(source, prepare_storage=False)
    assert view.shape == (2, 1, 6, 7, 5)
    assert view.data_ptr() == source.data_ptr()
    assert not view.is_contiguous()
    assert view.dtype == source.dtype
    assert view.requires_grad


def test_fdk_preserves_contiguous_projection_when_reusing_storage():
    geometry = ConeBeamGeometry((4, 5, 3), 6, (7, 5), (1.0, 1.0), 20.0, 15.0)
    projector = ConeBeamProjector(geometry, layout="XYZ", execution=CPU)
    projections = torch.arange(6 * 7 * 5, dtype=torch.float32).reshape(projector.projection_shape)
    original = projections.clone()

    prepared, _ = projector._prepare_sinogram_input(projections)
    assert prepared.data_ptr() == projections.data_ptr()
    with torch.inference_mode():
        FDKReconstructor(projector).reconstruct(projections)

    torch.testing.assert_close(projections, original, rtol=0, atol=0)
