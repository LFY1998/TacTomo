# Cartesian MRI

`CartesianMRI(image_shape, *, layout="BCHW", sampling_mask=None, execution=None)` 提供理想单线圈二维 Cartesian 仿真。图像和 k 空间使用相同的 `HW` 或 `BCHW` 轴顺序，批次和通道独立计算。默认保留全部频点。可传入与 `(H, W)` 等大的二值 `sampling_mask`，它与图像相同地使用中心坐标约定，直流分量位于 `(H // 2, W // 2)`。[PyTorch FFT 坐标约定](https://docs.pytorch.org/docs/stable/generated/torch.fft.fftshift.html)

`simulate()` 进行正交归一化 FFT 并按掩膜采样。`adjoint()` 进行匹配的复数伴随。`reconstruct()` 提供零填充重建，欠采样时仍会保留相应的混叠。默认运算精度为 complex64，float64 或 complex128 输入使用 complex128。

```python
import torch
from tactomo import ExecutionConfig
from tactomo.mri import CartesianMRI
from tactomo.tools import plot_images

height, width = 64, 80
image = torch.zeros(height, width)
image[17:44, 26:54] = 1
mask = torch.zeros((height, width), dtype=torch.bool)
mask[::3] = True
mask[height // 2 - 4:height // 2 + 4] = True

mri = CartesianMRI(
    (height, width),
    layout="HW",
    sampling_mask=mask,
    execution=ExecutionConfig(device="cpu", differentiable=True),
)
kspace = mri.simulate(image)
reconstruction = mri.reconstruct(kspace)
fig = plot_images([image, reconstruction], component="magnitude", titles=["Image", "Zero-filled"])
fig.savefig("mri-reconstruction.png", dpi=150)
```

这是图像到理想采样 k 空间的模型。多线圈灵敏度、Bloch 序列物理、场不均匀和非 Cartesian 采样属于后续 MRI 扩展。
