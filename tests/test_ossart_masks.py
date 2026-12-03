"""Realized activity encoding and replay for nonnegative OS-SART."""

import numpy as np
import pytest
import torch

from tactomo.ct.reconstruction._sart_masks import apply_clamp_activity, pack_clamp_activity


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        pytest.importorskip("cupy")
    return request.param


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_activity_encoding_matches_little_endian_clip_derivative(device, dtype):
    for count in (0, 1, 7, 8, 9, 31, 32, 33, 257, 1041):
        image = torch.arange(count, device=device, dtype=dtype).sin()
        if count >= 7:
            image[:7] = image.new_tensor([0.0, -0.0, torch.nan, -torch.inf, torch.inf, -0.2, 0.2])
        grad = torch.arange(count, device=device, dtype=dtype).cos()
        if count >= 7:
            grad[:7] = grad.new_tensor([-0.0, torch.nan, torch.nan, torch.inf, torch.inf, -torch.inf, -0.0])

        oracle = np.packbits((image >= 0).cpu().numpy(), bitorder="little")
        actual_packed = pack_clamp_activity(image)
        assert actual_packed.dtype == torch.uint8 and actual_packed.device == image.device
        np.testing.assert_array_equal(actual_packed.cpu().numpy(), oracle)

        reference = image.detach().requires_grad_()
        gradient = torch.autograd.grad(reference.clamp_min(0), reference, grad)[0]
        actual = apply_clamp_activity(grad, actual_packed)
        torch.testing.assert_close(actual, gradient, atol=0, rtol=0, equal_nan=True)
        zeros = gradient == 0
        assert torch.equal(actual[zeros].signbit(), gradient[zeros].signbit())


def test_activity_uses_logical_order_for_negative_noncontiguous_views(device):
    data = torch.linspace(-0.2, 0.2, 30, device=device).reshape(5, 6)
    image = torch._neg_view(data.transpose(0, 1))
    gradient = torch._neg_view((data + 1).transpose(0, 1))
    # Also give the CUDA launcher a strided mask with nonzero storage offset.
    packed = pack_clamp_activity(image)
    storage = torch.zeros(packed.numel() * 2, dtype=packed.dtype, device=device)
    storage[1::2] = packed
    expected = torch.where(image >= 0, gradient, 0)
    actual = apply_clamp_activity(gradient, storage[1::2])
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_activity_validation_rejects_incompatible_packed_shape_and_dtype():
    gradient = torch.zeros(9)
    for packed in (torch.zeros(1, dtype=torch.uint8), torch.zeros((1, 2), dtype=torch.uint8), torch.zeros(2)):
        with pytest.raises(ValueError, match="one uint8"):
            apply_clamp_activity(gradient, packed)
