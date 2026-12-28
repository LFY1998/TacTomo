# MRI

训练轨迹或线圈参数可使用 [`encode_with_trajectory`](MRI_DIFFERENTIABLE.md)。网络先验与 k 空间数据一致性的联合训练见 [`ridge`](IMPLICIT_RIDGE.md)。

## Cartesian MRI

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

## 多线圈编码

传入 `coil_sensitivities` 即可为每个接收线圈指定一张实数或复数灵敏度图。灵敏度数组固定为 `(K, H, W)`，`K` 为接收线圈数。模块保存这些校准图，并随模块迁移设备。批次和图像通道分别使用同一组灵敏度图。线圈灵敏度提供傅里叶采样之外的空间编码。 [Pruessmann 等人的 SENSE 论文](https://pubmed.ncbi.nlm.nih.gov/10542355/)

| 图像布局 | 单线圈 k 空间布局 | 传入灵敏度后的 k 空间布局 |
| --- | --- | --- |
| `HW` | `HW` | `KHW` |
| `BCHW` | `BCHW` | `BCKHW` |

多线圈采样掩膜可以用 `(H, W)` 在各线圈共享，或用 `(K, H, W)` 为各线圈分别指定。`simulate()` 先将图像乘以各线圈的灵敏度，再执行 FFT 和采样。`adjoint()` 对每个线圈做零填充逆 FFT，乘以灵敏度的共轭后沿线圈轴求和。

`reconstruct()` 在上述求和后再除以各像素处的灵敏度平方和。无线圈覆盖的像素返回零，有覆盖的像素在全采样时可恢复原始复数图像。欠采样时零填充重建仍保留相应混叠。图像、测量或校准图采用 float64 或 complex128 时运算使用 complex128。

接续上面的图像和采样掩膜。

```python
row = torch.linspace(-1, 1, height)[:, None]
col = torch.linspace(-1, 1, width)[None, :]
sensitivities = torch.stack([
    (1.0 + 0.3 * row).expand(height, width),
    (0.7 + 0.2 * col) * torch.exp(1j * (row - 2 * col)),
])
mri = CartesianMRI(
    (height, width),
    layout="HW",
    coil_sensitivities=sensitivities,
    sampling_mask=mask,
    execution=ExecutionConfig(device="cpu", differentiable=True),
)
coil_kspace = mri.simulate(image)  # KHW
reconstruction = mri.reconstruct(coil_kspace)  # HW
```

## 非笛卡尔 MRI

`NonCartesianMRI(image_shape, trajectory, ...)` 接受形状为 `(N, 2)` 的实数轨迹，列顺序为 `(ky, kx)`，单位为周期/像素。若扫描仪提供周期/mm，分别乘以 `(dy, dx)` 像素间距。像素在傅里叶相位中的坐标为 `(row - H // 2, col - W // 2)`。采样按轨迹原顺序返回，支持任意采样分布以及重复点。

| 图像布局 | 单线圈样本布局 | 多线圈样本布局 |
| --- | --- | --- |
| `HW` | `N` | `KN` |
| `BCHW` | `BCN` | `BCKN` |

传入 `coil_sensitivities` 设置 `(K, H, W)` 的固定复数灵敏度图。`simulate()` 先执行线圈空间编码，再按显式轨迹采样。`adjoint()` 执行匹配的 Hermitian 伴随。两种后端的傅里叶归一化为 `1 / sqrt(H * W)`。默认的 `backend="direct"` 使用精确的直接傅里叶变换，在完整笛卡尔网格上与 `CartesianMRI` 的 FFT 一致。`backend="nufft"` 使用快速近似。输入、轨迹或灵敏度图含双精度时使用 complex128，其他情况使用 complex64。

`reconstruct()` 从零初值开始，用共轭梯度求解加权最小二乘 `||sqrt(W) (A x - y)||² + λ ||x - x_prior||²`。`sample_weights` 是各线圈共享的 `(N,)` 非负拟合权重，`regularization` 控制 λ。省略 `prior_image` 时先验为零，也可以传入与输出布局相同的网络预测。`iterations` 控制最大迭代数，`tolerance` 指定相对于初始正规方程残差的收敛阈值。[任意轨迹上的迭代 SENSE](https://doi.org/10.1002/mrm.1241)

以下示例用多线圈径向采样重建复数图像。

```python
import math

import torch

from tactomo import ExecutionConfig
from tactomo.mri import NonCartesianMRI

height, width = 24, 24
image = torch.zeros((height, width), dtype=torch.complex64)
image[5:17, 7:15] = 1 + 0.25j
theta = torch.arange(30) * (math.pi / 30)
radius = torch.linspace(-0.5, 0.5, 25)
trajectory = torch.stack(
    (theta.sin()[:, None] * radius, theta.cos()[:, None] * radius), dim=-1,
).reshape(-1, 2)
row = torch.linspace(-1, 1, height)[:, None]
col = torch.linspace(-1, 1, width)[None, :]
coils = torch.stack([(1 + 0.3 * row).expand(height, width), torch.exp(1j * (row - col))])
mri = NonCartesianMRI(
    image.shape,
    trajectory,
    layout="HW",
    coil_sensitivities=coils,
    backend="nufft",
    execution=ExecutionConfig(device="cpu"),
)
measurements = mri.simulate(image)
reconstruction = mri.reconstruct(measurements, iterations=12, regularization=1e-3)
```

`direct` 适合精度基准和小型仿真，计算量随采样数和像素数的乘积增长。`workspace_bytes` 约束每个傅里叶块的相位、幅值和复数基底。正向和伴随的反传重新生成傅里叶块。

`nufft` 在两个空间轴上均使用两倍过采样 FFT、宽度为六的可分离 Kaiser–Bessel 插值和图像域去卷积因子。同一组插值权重用于前向采样和伴随扩散。`workspace_bytes` 约束插值分块的索引、权重和数据临时量。FFT 网格和 FFT 内部工作区单独占用内存。构造时设置 `coil_batch_size` 可限制同一批 FFT 的线圈数。迭代中的正规算子逐批完成前向和伴随，再累加图像域贡献。CPU 与 CUDA 的 FFT 均由 PyTorch 执行。[Kaiser–Bessel 网格化](https://doi.org/10.1109/TMI.2005.848376) · [非均匀 FFT](https://doi.org/10.1109/TSP.2002.807005)

两种后端都把轨迹和灵敏度图作为固定标定量。启用 `differentiable=True` 后可对输入图像、测量和 `prior_image` 求导。训练时可设置 `checkpoint_interval=4` 等选项，在反传时重新计算每组 CG 迭代，保存分段边界。该选项适用于普通 PyTorch eager 反传。省略时保留展开的迭代图。[实测留出与训练基准](MRI_VALIDATION.md)

在 CUDA 上，有可用的原生 CUDA 后端时，`nufft` 会自动融合中心化、去卷积因子与补零或裁剪，并在插值和扩散时直接访问每个采样点的 6×6 邻域。插值权重、FFT 和输出张量由 PyTorch 管理。缺少可用的原生后端时自动使用 PyTorch 运算。原生扩散使用原子加法，启用 `torch.use_deterministic_algorithms(True)` 时扩散改由 PyTorch 执行。[同一 GPU 的性能与梯度对比](MRI_VALIDATION.md#多线圈-nufft-的-cuda-对比)

### 非笛卡尔密度补偿

`estimate_density_compensation(trajectory, image_shape, iterations=10)` 使用现有 NUFFT 的 Kaiser–Bessel 插值与散射算子执行 Pipe–Menon 型迭代。输入与 `NonCartesianMRI` 相同，为 `(N,2)` 的 `(ky,kx)` cycles/pixel 坐标。输出为与样本一一对应的正权重张量，保留轨迹所在设备，权重和归一化为 `H * W`。固定轨迹的多次重建可复用权重。`workspace_bytes` 控制插值迭代的分块大小，固定插值表和网格另占内存。[Pipe 与 Menon](https://pubmed.ncbi.nlm.nih.gov/10025627/)

```python
from tactomo.mri.tools import estimate_density_compensation

weights = estimate_density_compensation(trajectory, image_shape, iterations=10)
preview = mri.adjoint(kspace * weights)
```

上例中的 `mri` 采用 `backend="nufft"`，`kspace` 的最后一轴按同一轨迹排序。也可把权重传给 `estimate_coil_sensitivities(..., sample_weights=weights)`。传给 `reconstruct(..., sample_weights=weights)` 时，权重进入 CG-SENSE 的数据拟合目标。独立采集之间比较时应记录所用轨迹、权重与正则化。[Bonn 实测对照](MRI_VALIDATION.md#bonn-螺旋的密度补偿)

### 从原始通道标定

- `estimate_noise_covariance(noise, coil_axis=0)` 从噪声专用采集估计复协方差。其余轴作为快照轴，估计前减去各线圈均值。
- `CoilTransform.fit(calibration, noise_covariance=covariance, n_coils=8)` 先做 Cholesky 预白化，再保留标定信号的主要线圈成分。省略 `noise_covariance` 时只做压缩。省略 `n_coils` 时输出全部线圈。对信号、标定数据和已有的灵敏度图使用同一变换。各线圈应具有共同的采样支撑。
- `estimate_coil_sensitivities(kspace, ...)` 在中心 k 空间使用 Hann 径向窗。支持 Cartesian `KHW`、指定 `image_shape` 的中心 ACS 区，以及给定 `trajectory` 和 `image_shape` 的非笛卡尔 `KN`。`calibration_radius` 以周期/像素表示。可传入相对标定权重补偿采样密度。所得 `KHW` 灵敏度图在有效支撑内的线圈能量和为 1，并吸收低频物体的公共相位。`support_threshold` 按低分辨率线圈合成幅度的峰值给出。

这些标定工具接受 NumPy 或 PyTorch 数组，生成的张量与标定输入在同一设备。`CoilTransform` 的调用可以对输入求导。标定和重建使用同一线圈顺序。[SENSE](https://pubmed.ncbi.nlm.nih.gov/10542355/) · [线圈压缩](https://pmc.ncbi.nlm.nih.gov/articles/PMC3396763/)

### 精度、耗时与显存基准

```bash
python benchmark_results/benchmark_mri_noncartesian.py --device cpu --workspace-mib 2 16
python benchmark_results/benchmark_mri_noncartesian.py --device cuda --workspace-mib 2 16 --repeats 7
```

默认体模为 64×64、双线圈、40 条径向线和每线 64 个复样本。基准用 24 个轨迹点的独立 NumPy 双精度直接变换比较前向、伴随及梯度。CPU 和 L40 的前向相对 L2 误差均低于 2.2×10⁻⁷，伴随和梯度均低于 1.9×10⁻⁶。

| L40 傅里叶工作区 | 前向 | 伴随 | 前向加反传 | 前向加反传额外分配显存峰值 |
| --- | ---: | ---: | ---: | ---: |
| 2 MiB | 4.86 ms | 4.57 ms | 39.99 ms | 2.215 MiB |
| 16 MiB | 3.47 ms | 2.66 ms | 7.34 ms | 16.215 MiB |

耗时为预热后 7 次同步测量的中位数。显存为 PyTorch 相对调用前的额外分配峰值。CPU 运行报告耗时和误差。完整复数基底为 80 MiB。

### 快速后端对照

```bash
python benchmark_results/benchmark_mri_noncartesian.py --device cpu --backend direct nufft --workspace-mib 16 --repeats 11
python benchmark_results/benchmark_mri_noncartesian.py --device cuda --backend direct nufft --size 128 --spokes 64 --readout 128 --workspace-mib 16 --repeats 11
```

两组均使用双线圈径向采样、complex64 和 16 MiB 的分块预算。CPU 测量 64×64 和 2560 个采样点，L40 测量 128×128 和 8192 个采样点。下表为预热后 11 次测量的中位数。

| 设备 | 后端 | 前向 | 伴随 | 前向加反传 | 前向加反传额外显存峰值 |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU，4 线程 | direct | 29.83 ms | 32.63 ms | 67.49 ms | — |
| CPU，4 线程 | nufft | 1.17 ms | 0.77 ms | 1.94 ms | — |
| L40 | direct | 7.27 ms | 7.28 ms | 59.54 ms | 16.81 MiB |
| L40 | nufft | 0.60 ms | 0.47 ms | 1.09 ms | 11.25 MiB |

相对独立 NumPy 双精度参考，NUFFT 所选轨迹点的前向相对 L2 误差低于 3.1×10⁻⁶，伴随与梯度均低于 7.0×10⁻⁶。额外显存是 PyTorch 调用期间的分配峰值，计时前已完成轨迹缓存构建。
