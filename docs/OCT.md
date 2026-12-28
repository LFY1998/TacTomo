# 频域 OCT

`SpectralDomainOCT` 在指定物理深度和波数上仿真复样品谱与干涉光强。`OCTFFTReconstructor` 从实测光谱或仿真干涉图重建正延迟剖面。两者均支持 CPU、CUDA 和对 PyTorch 数据输入求导。[实测验证](OCT_VALIDATION.md)

| 参数或数据 | 约定 |
| --- | --- |
| `wavenumbers` | 真空光学波数 \(k = 2\pi/\lambda\)，单位 rad/mm。严格升序或降序 |
| `refractive_index` | 样品的固定有效折射率 \(n\)。深度单位为 mm，零深度对应参考臂零延迟 |
| 图像布局 | `Z`、`XZ`（默认）或 `BXZ`。末轴为深度，前导轴为横向采样及可选批次 |
| 对应采集布局 | `K`、`XK` 或 `BXK`。末轴保持原始探测器波数顺序 |

## 光谱仿真与弱干涉反演

`SpectralGeometry.depths` 指定严格升序的正深度。深度 \(z_d\) 处的复振幅 \(a_d\) 经往返光程 \(2nz_d\) 后相干叠加，样品谱为 \(E(k)=T(k)\sum_d a_d\exp(i 2nkz_d)\)。`sample_transfer` 设定复样品通道响应 \(T(k)\)，可用标量或原始波数顺序中长度为 `K` 的向量表示固定光谱包络及相位，默认值为 1。`reference` 按相同约定定义参考臂复场 \(R(k)\)。[频域 OCT 信号模型](https://onlinelibrary.wiley.com/doi/10.1155/2017/9586067)

- `simulate()` 返回复样品谱。`adjoint()` 使用严格匹配的 Hermitian 伴随，`reconstruct()` 将伴随除以波数数目，得到归一化匹配滤波结果。单位样品响应和均匀匹配 Fourier 网格可恢复原始复振幅。
- `interferogram()` 在无样品背景上叠加样品功率 \(\lvert E\rvert^2\) 和交叉项 \(2\operatorname{Re}(\overline R E)\)。背景默认为参考功率 \(\lvert R\rvert^2\)，对应 \(\lvert R+E\rvert^2\)。`reconstruct_interferogram()` 扣除背景后，根据交叉项做实数最小二乘。每个指定深度需要至少两个光谱样本，且校准矩阵须能辨识两个反射率正交分量。一般采集在首帧计算双精度 SVD，后续同一标定复用分解。迁移设备后，在新设备上的首帧重新分解。
- 在较大的匹配网格上，模拟和伴随自动使用 FFT，弱干涉反演利用正交性直接提取深度系数。要求参考场和样品传递函数各自为非零常量，波数均匀，且每个深度 \(z_d=m_d\pi/(nK|\Delta k|)\) 对应不同的整数频率 \(0<m_d<K/2\)。允许逆序采集及跳过部分深度。非均匀波数、偏离频率格的深度与随波数变化的响应继续使用完整物理相位矩阵。
- 仿真假设均匀折射率、轴向传播和单次散射。弱干涉反演的误差会随样品自干涉项 \(\lvert E\rvert^2\) 增大。

## 带标定的 FFT 重建

`OCTCalibration(wavenumbers, background=..., dispersion_phase_rad=..., refractive_index=...)` 记录固定标定量。`background` 和 `dispersion_phase_rad` 可为标量或长度为 `K` 的向量，按原始探测器顺序输入。背景单位与干涉图相同。色散相位以弧度表示并展开，正延迟条纹中的相位为 \(2nkz+\phi_{\mathrm{disp}}(k)\)。已知真空波长时，`OCTCalibration.from_wavelengths_nm(...)` 从 nm 转换到 rad/mm 并保留采集顺序。

`SpectralDomainOCT.from_calibration(calibration, depths, ...)` 用同一份标定仿真光谱。波数、折射率和色散相位由标定给出，`interferogram()` 把样品自干涉及参考臂交叉项加到实测无样品背景。参考臂、样品臂振幅由 `reference_amplitude` 和 `sample_amplitude` 指定。相同的 `calibration` 可直接交给 `OCTFFTReconstructor` 扣除背景并补偿色散。

`OCTFFTReconstructor` 接受实数原始光强或有符号条纹。它先扣除背景，再把条纹和展开的色散相位线性插值到最小至最大波数之间的 `K` 个升序均匀节点。按 \(\exp(-i\phi_{\mathrm{disp}})\) 补偿相位后执行 FFT。默认应用对称 Hann 窗，`window="boxcar"` 使用均匀权重，自定义窗使用均匀波数顺序中的 `K` 个非负权重。`fft_size` 默认等于原始光谱长度，可设为更大的整数以零填充并细化深度采样。

`depths_mm` 是计算设备上的 `float64` 坐标，步距为 \(\pi/(n N_{\mathrm{FFT}}\Delta k)\)。输出从零深度开始，偶数 FFT 长度时舍去 Nyquist 格。窗权重和用于归一化幅值，载频相位换算到 \(k=0\) 参考。对于与深度网格匹配、共轭项分离的单反射条纹 \(2\operatorname{Re}(a e^{i2nkz})\)，矩形窗下恢复复振幅 \(a\)。实际幅值还受参考场、采样插值和光谱带宽影响。单幅实数干涉图存在正负延迟共轭歧义，输出选用标称正延迟分支。[全范围复数频域 OCT](https://pmc.ncbi.nlm.nih.gov/articles/PMC2978947/)

`line_chunk_size` 控制每块处理的 A 线数。FFT 由 PyTorch 执行。CUDA 原生后端可用时，使用融合重采样和确定性的聚集转置。其他环境使用 PyTorch 路径。`float64` 输入产生 `complex128`，常用低精度实数输入产生 `complex64`。通过 `ExecutionConfig(differentiable=True)` 启用对数据的反传。

```python
import numpy as np
import torch
from tactomo import ExecutionConfig
from tactomo.oct import OCTCalibration, OCTFFTReconstructor, SpectralDomainOCT

index = 1.4
sensor = np.linspace(0, 1, 256)
wavenumbers = 7300 + 600 * (sensor + 0.025 * np.sin(2 * np.pi * sensor))
phase = 6 * (2 * sensor - 1)**2
execution = ExecutionConfig(device="cpu", differentiable=True)

calibration = OCTCalibration(wavenumbers, background=1.0, dispersion_phase_rad=phase, refractive_index=index)
simulator = SpectralDomainOCT.from_calibration(calibration, depths=(0.085, 0.172), execution=execution)
sample = torch.zeros((16, 2), dtype=torch.complex64)
sample[:, 0] = 0.04 - 0.02j
raw = simulator.interferogram(sample)

reconstructor = OCTFFTReconstructor(calibration, fft_size=512, execution=execution)
profile = reconstructor(raw)  # (16, 256)
depths_mm = reconstructor.depths_mm
```

## 从镜面条纹拟合标定

`fit_mirror_calibration()` 接收 `(镜面位置, 光谱像素)` 的实数数组与首末像素的波数锚点 `wavenumber_bounds=(k_first, k_last)`。镜面提供两个或更多不同光学延迟，条纹载频须在使用波段内可分辨。`mirror_sides` 指定每条条纹对应的延迟符号 `+1` 或 `-1`，默认均为正。可同时传入按像素测得的 `background`。函数用亮度达阈值的内部像素拟合镜面间的相位变化，得到波数映射与共同的非线性色散相位。`wavenumber_degree`、`dispersion_degree` 和 `edge_fraction` 控制拟合阶数及边缘裁剪。[镜面光学校准方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC6992960/)

返回的 `OCTCalibration` 可直接传入重建器。拟合默认跟随输入张量的设备，NumPy 输入可通过 `device="cuda"` 在 GPU 上拟合。拟合移除色散中的常量和线性相位项，它们分别对应相位基准与零延迟平移。标定之外的独立延迟或相位参考可确定这些基准。[独立镜面留出验证](OCT_VALIDATION.md#多深度镜面留出验证)
