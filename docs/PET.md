# 二维环形 PET

带已知背景的原始计数可用 [Poisson 数据项和 TV 正则](POISSON_SOLVER.md) 进行非负重建。

`tactomo.pet.RingPET` 模拟单横断层上的符合探测。每对选定的环形探测器形成一条响应线（line of response，LOR）。模型按图像栅格计算两个探测器之间的物理交段，并可按飞行时间（TOF）分箱。`adjoint()` 是同一离散计数模型的转置。CPU 与 CUDA 运算由 PyTorch 完成。

## 坐标与参数

| 参数或数据 | 约定 |
| --- | --- |
| `layout="HW"` 或 `"BCHW"`（默认） | 图像轴为 Y、X，或批次、通道、Y、X |
| 对应测量 `L` 或 `BCL` | L 轴按 `geometry.detector_pairs` 排列，每对形成一个计数单元 |
| TOF 测量 `LT` 或 `BCLT` | T 轴按 `PETTimeOfFlight.bin_edges_ps` 的相邻边界分箱 |
| `image_shape=(H,W)`、`pixel_spacing=(dy,dx)` | 图像居中，间距单位为 mm |
| `n_detectors`、`detector_radius` | 均匀点探测器数量与环半径，半径单位为 mm |
| `angle_offset` | 第 0 个探测器相对 +X 的转角，单位为弧度，索引沿逆时针递增 |
| `detector_pairs` | 默认枚举所有不同探测器的无序对。传入自定义序列时保留计数单元顺序，每对的两端按索引规范化 |
| `dwell_time` | 正的采集时间，单位为秒。运行使用 float32 |
| `attenuation` | 非负固定衰减，单位为 mm⁻¹。可传标量或 `(H,W)` 图像 |
| `sensitivity` | 非负有效灵敏度。可传标量或按 L 轴排列的向量，默认为 1 |

实测探测器中心可用 `RingGeometry.from_detector_positions(image_shape, detector_positions_xy_mm, detector_pairs=...)` 导入。坐标表按探测器 ID 排列，每行为相对于重建图像中心的 `(X,Y)` 坐标，单位为 mm。`geometry.detector_positions_xy_mm` 可读取由理想环生成或直接导入的坐标。两种配置使用同一条符合线积分和 TOF 计数路径。

设 \(\ell_{ij}\) 是第 \(i\) 条 LOR 在像素 \(j\) 内的物理长度，\(s_i\) 为该对探测器的灵敏度，\(\tau\) 为采集时间。模型计算期望信号

\[
y_i = \tau s_i \exp\!\left(-\sum_j \mu_j \ell_{ij}\right) \sum_j \ell_{ij} x_j .
\]

两个光子路径合起来覆盖完整 LOR。衰减因子因此沿同一条 LOR 为常数。\(x_j\) 是单位灵敏度下的有效符合率密度，单位为 coincidence/(s·mm)。相同批次和通道中的每个图像独立使用这套标定系数。[Siddon，栅格交点](https://doi.org/10.1118/1.595715) · [PET 的 LOR 概率模型](https://pmc.ncbi.nlm.nih.gov/articles/PMC4506302/)

## 飞行时间

用 `tof=PETTimeOfFlight(bin_edges_ps, coincidence_fwhm_ps, timing_offset_ps=0.0)` 启用。时间差是**低索引探测器的到达时刻减去高索引探测器的到达时刻**。发射点越靠近高索引端，时间差越大。设 \(s\) 是从 LOR 中点沿该方向的距离，时间差期望为 \(2s/c+b_i\)，其中 \(b_i\) 是可选的 `timing_offset_ps`，可为一个标量或按 L 轴提供。`coincidence_fwhm_ps` 是两次到达时刻之差的高斯 FWHM。[TOF 计时和位置关系](https://doi.org/10.1038/s41566-021-00871-2)

每个时间箱的计数用高斯 CDF 在箱边界的差计算，并沿整个体素交段积分。有限首尾边界限定接收窗口，窗外计数丢弃。首尾边界可用 `-math.inf` 和 `math.inf` 收集两侧尾部，此时沿 T 求和可恢复非 TOF 的期望。`sensitivity` 仍按 LOR 提供。`background` 表示加到每个计数单元的期望计数，可提供完整的 `(L,T)` 数组或能广播到该形状的数组。若每条 LOR 的背景在所有时间箱内相同，可给出 `(L,1)`。

## 仿真与重建

- `simulate(activity)` 和 `system(activity)` 返回期望信号计数，`adjoint(measurements)` 返回匹配的离散伴随。设置 `ExecutionConfig(differentiable=True)` 可在 PyTorch 中求梯度。
- `observe(activity, background=0, generator=None)` 加入已知背景期望计数，再逐单元采样 Poisson 分布。输入活动须为非负值，输出采样无梯度。
- `reconstruct(counts, iterations=20, initial=None, background=0, valid_mask=None)` 使用非负 Poisson ML-EM。背景可传标量或可广播到计数形状的数组。初值默认为一，有观测计数的单元须有正初始预测。灵敏度为零的像素输出零。[Shepp 和 Vardi，发射断层最大似然重建](https://doi.org/10.1109/TMI.1982.4307558)

有探测器对或时间箱缺测时，用可广播到计数形状的布尔数组 `valid_mask` 标记有效单元。TOF 数据中，`(L,1)` 掩膜可一次屏蔽整条 LOR，`(L,T)` 掩膜可单独屏蔽某个时间箱。实际采集到零个事件的单元仍标为 `True`。`False` 位置的计数和背景可填 NaN，该位置的计数梯度为零。ML-EM 按剩余有效单元重新计算每个像素的灵敏度。[缺测与梯度检验](../tests/test_emission_mlem.py)

```python
import math
import torch
from tactomo import ExecutionConfig
from tactomo.pet import PETTimeOfFlight, RingGeometry, RingPET

geometry = RingGeometry(
    (32, 32), n_detectors=64, detector_radius=30.0,
    pixel_spacing=(1.0, 1.0), dwell_time=3.0,
)
attenuation = torch.zeros(geometry.image_shape)
attenuation[5:28, 5:28] = 0.010
activity = torch.zeros(geometry.image_shape)
activity[10:20, 12:22] = 3.0

system = RingPET(
    geometry, layout="HW", attenuation=attenuation, sensitivity=0.25,
    tof=PETTimeOfFlight((-math.inf, -100.0, -30.0, 30.0, 100.0, math.inf), 180.0),
    execution=ExecutionConfig(device="cpu"),
)
expected = system(activity)
counts = system.observe(activity, background=0.1, generator=torch.Generator().manual_seed(9))
estimate = system.reconstruct(counts, iterations=25, background=0.1)
print(expected.shape, estimate.shape)  # (2016, 5), (32, 32)
```

已知散射和随机符合可作为背景计数传入。交段和 TOF 权重在 `ExecutionConfig` 选择的设备上计算，并构造稀疏矩阵和伴随。矩阵开销随所选 LOR、交段数和有贡献的时间箱增加。可用 `detector_pairs` 指定实际使用的符合单元。当前几何对应单横断层上的点探测器，实测的轴向响应、可变计时分布和剂量条件需要相应标定。[实测点源与重建基准](PET_VALIDATION.md)

数值测试使用逐像素盒求交的独立参考矩阵，并验证了一个二像素绝对计数用例。两段各 1 mm，衰减分别为 \(\ln(2)\) 与 \(\ln(4)\) mm⁻¹，两个光子的共同生存概率为 \(1/8\)。灵敏度 0.8、采集 2.5 秒、两像素活动分别为 2 和 6 时，期望符合计数为 2。

非 TOF 路径把系统矩阵及转置压缩为 CSR。使用 PyTorch 2.9.1、L40、64² 图像和 2,016 条 LOR，和 `c9d256d` 的同一体模相比，模型的 GPU 常驻分配从 2.84 降到 1.17 MiB，前向加反传额外峰值从 0.354 降到 0.040 MiB。预热三次后同步测量 11 次，耗时中位数从 0.74 降到 0.54 ms。用 `python benchmark_results/benchmark_other_modalities.py --device both --modalities pet --warmup 3 --repeats 11` 复测。[基准脚本](../benchmark_results/benchmark_other_modalities.py)
