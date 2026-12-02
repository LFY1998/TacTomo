import sys
from io import BytesIO

import numpy as np
import pytest
import torch

from tactomo.tools import plot_comparison, plot_images, plot_slices


@pytest.fixture
def pyplot(monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: pytest.fail("Plot functions must not call pyplot.show()."))
    yield plt
    plt.close("all")


def test_plot_images_shares_one_scale_and_colorbar(pyplot):
    first = torch.tensor([[0.0, 1.0], [2.0, 3.0]], requires_grad=True)
    second = np.array([[6.0, 4.0], [7.0, 8.0]], dtype=np.float64)
    figure = plot_images((first, second), titles=("Reference", "Trial"))
    left, right, _ = figure.axes
    assert left.get_title() == "Reference"
    assert right.get_title() == "Trial"
    assert left.images[0].norm is right.images[0].norm
    assert left.images[0].get_clim() == (0.0, 8.0)
    np.testing.assert_array_equal(left.images[0].get_array(), first.detach().numpy())
    np.testing.assert_array_equal(right.images[0].get_array(), second)
    output = BytesIO()
    figure.savefig(output, format="png")
    assert output.getvalue().startswith(b"\x89PNG")


@pytest.mark.parametrize(
    "component, transform",
    [
        ("magnitude", np.abs),
        ("phase", np.angle),
        ("log_magnitude", lambda image: np.log1p(np.abs(image))),
        ("real", np.real),
        ("imag", np.imag),
    ],
)
def test_complex_images_display_the_requested_component(pyplot, component, transform):
    image = torch.tensor([[1 + 2j, 2j], [-1j, 5 - 2j]]).conj().requires_grad_()
    figure = plot_images(image, component=component, colorbar=False)
    artist = figure.axes[0].images[0]
    np.testing.assert_allclose(artist.get_array(), transform(image.detach().resolve_conj().numpy()))
    if component == "phase":
        assert artist.get_clim() == (-np.pi, np.pi)


def test_slices_preserve_requested_order_and_report_the_axis_index(pyplot):
    volume = torch.arange(60, dtype=torch.float32).reshape(3, 4, 5)
    figure = plot_slices(volume, axes=(2, 0, 2), indices=(-1, 1, 0), colorbar=False)
    assert [axis.get_title() for axis in figure.axes] == [
        "Axis 2, index 4", "Axis 0, index 1", "Axis 2, index 0",
    ]
    for axis, desired in zip(figure.axes, (volume[:, :, 4], volume[1], volume[:, :, 0])):
        np.testing.assert_array_equal(axis.images[0].get_array(), desired.numpy())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_slices_can_be_displayed_from_cuda_without_gradients(pyplot):
    volume = torch.arange(24, dtype=torch.float32, device="cuda").reshape(2, 3, 4).requires_grad_()
    figure = plot_slices(volume, axes=(1,), indices=(2,), colorbar=False)
    np.testing.assert_array_equal(figure.axes[0].images[0].get_array(), np.arange(24).reshape(2, 3, 4)[:, 2])
    assert volume.grad is None


def test_comparison_uses_a_separate_scale_for_complex_absolute_error(pyplot):
    reference = np.array([[1 + 0j, 2j]])
    estimate = np.array([[-1 + 0j, 2j]])
    figure = plot_comparison(reference, estimate, component="magnitude", value_range=(0, 3))
    left, right, error = figure.axes[:3]
    assert left.images[0].norm is right.images[0].norm
    assert left.images[0].get_clim() == (0.0, 3.0)
    assert error.images[0].get_clim() == (0.0, 2.0)
    np.testing.assert_array_equal(error.images[0].get_array(), [[2.0, 0.0]])


def test_plot_images_requires_explicit_plane_and_complex_component():
    with pytest.raises(ValueError, match="Select batch and channel explicitly"):
        plot_images(torch.ones(1, 1, 2, 3))
    with pytest.raises(ValueError, match="explicit display component"):
        plot_images(torch.ones(2, 3, dtype=torch.complex64))
    with pytest.raises(ValueError, match="value_range"):
        plot_images(torch.ones(2, 3), value_range=(5.0, 1.0))


def test_plot_reports_how_to_install_matplotlib(monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(ImportError, match=r"tactomo\[viz\]"):
        plot_images(torch.ones(2, 3))
