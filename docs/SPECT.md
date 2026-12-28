# 二维平行孔 SPECT

带已知背景的原始计数可用 [Poisson 数据项和 TV 正则](POISSON_SOLVER.md) 进行非负重建。

`tactomo.spect.ParallelHoleSPECT` 模拟单个横断层上的平行孔探测。前向算子把放射性光子发射率换算成探测器期望计数，`adjoint()` 使用同一离散算子的转置。可提供固定衰减图、深度相关的准直器响应、探测器响应和已知背景。前向和重建使用 PyTorch 的 CPU 或 CUDA 路径。

## 数据与坐标

| 参数或数据 | 约定 |
| --- | --- |
| 图像 `layout="HW"` / `"BCHW"`（默认） | Y、X，或批次、通道、Y、X |
| 对应投影 | `AU` / `BCAU`，其中 A 为采集视角，U 为探测器单元 |
| `image_shape=(H,W)`，`pixel_spacing=(dy,dx)` | 像素数量与间距，间距单位为 mm |
| `angles` | 每个采集位置的弧度值。角度零的探测器位于 +X 侧，U 沿 +Y 递增 |
| `detector_spacing`、`detector_offset` | U 轴的单元宽度和中心偏移，单位为 mm。偏移可为共用标量或逐视角序列，正值沿该视角的 +U |
| `orbit_radius_mm` | 原点到准直器前表面的法向距离，可给定一个半径或按视角给定。指定后，射线在该平面结束 |
| `dwell_time` | 一个标量或每个视角的采集秒数 |
| `detector_efficiency` | 整体探测效率系数，范围为 0 至 1 |
| 活动图像 | 每像素、每秒的光子发射数。每个批次、通道独立 |
| `attenuation` | 同图像对齐的固定非负线性衰减系数，单位为 mm⁻¹，可传标量给均匀介质 |
| `detector_response` | 可选的奇数长度非负矢量，程序将其归一化为单位总和。中心元素是零偏移，右侧元素将计数向 +U 移动。超出探测板的响应质量被丢弃 |

视角按传入顺序使用，可不等距。Python 和 NumPy 的标定序列可直接传入，Torch 张量可在构造前用 `.tolist()` 转成序列。`geometry.detector_offsets_mm` 按视角顺序返回每帧实际使用的 U 偏移。默认用每个探测单元两条中点射线近似其宽度上的积分，几何或计数对离散化敏感时可增加 `rays_per_bin`。运算使用 float32。栅格交段使用平面交点和像素内分段常数模型，衰减积分沿射线的探测器方向计算。[Siddon，射线栅格交点](https://doi.org/10.1118/1.595715) · [Hebert 和 Leahy，发射断层的固定衰减](https://neuroimage.usc.edu/paperspdf/hebert_NS_90.pdf)

构造系统时在 `ExecutionConfig` 选择的设备上计算稀疏积分权重和准直器深度响应。矩阵及其转置留在计算设备，内存随系统矩阵的非零元素数增长。重现实验时需保存几何、衰减图、准直器、探测器响应与重建设置。

## 期望、采样和重建

- `simulate(activity)` 或 `system(activity)` 返回期望信号计数。设置 `ExecutionConfig(differentiable=True)` 可在 PyTorch eager 与混合精度训练中对活动求梯度。线性前向也可处理包含负值的优化残差。
- `observe(activity, background=0, generator=None)` 接受非负活动，用总期望计数逐个采样 Poisson 分布，返回 float32 的整数值计数。生成器应位于计算设备，采样无梯度。
- `reconstruct(counts, iterations=20, initial=None, background=0, valid_mask=None)` 执行非负 Poisson ML-EM。背景是已知的期望计数，可传标量或可广播到投影形状的数组。初值默认为全一，设置自定义初值时需要让有观测计数的单元得到正的初始预测。所选布局与输出类型也适用于重建结果。[Shepp 和 Vardi，发射断层最大似然重建](https://doi.org/10.1109/TMI.1982.4307558)

用布尔数组 `valid_mask` 标记有效测量，形状可广播到 `AU` 或 `BCAU`。例如 `(A,1)` 标记整帧，`(U,)` 标记所有视角共用的探测单元。缺测位置设为 `False`，其计数和背景可填 NaN，计数梯度为零。实测零计数设为 `True`。ML-EM 只用有效单元计算像素灵敏度，灵敏度为零的像素输出零。对同一像素的两次单位曝光，读数 8 和 0 对应活动估计 4。第二次曝光缺失时，仅用第一次读数得到估计 8。[缺测与梯度检验](../tests/test_emission_mlem.py)

普通平行孔投影和深度响应均复用匹配伴随，支持 `torch.func.jvp`、`vmap` 和二阶梯度。使用 PyTorch 2.9.1、L40、64² 图像和 60×96 个采样，普通平行孔投影的前向加反传额外显存峰值从 `c9d256d` 的 26.12 降到 0.077 MiB。预热三次后同步测量 11 次，耗时中位数从 1.39 降到 0.84 ms。用 `python benchmark_results/benchmark_other_modalities.py --device both --modalities spect --warmup 3 --repeats 11` 复测。[基准脚本](../benchmark_results/benchmark_other_modalities.py)

## 深度相关的准直器响应

提供 `ParallelHoleCollimator` 后，每个射线交段的发射深度决定横向响应。设孔径为 \(d\)、孔长为 \(L\)、准直器背面到晶体成像平面的距离为 \(B\)，发射点到准直器前表面的距离为 \(z\)。几何 FWHM 为 \(d(L+B+z)/L\)，与探测器本征 FWHM 按平方和开根号合成。`fwhm_mm(z)` 返回该模型下的系统分辨率。探测效率通过 `detector_efficiency` 单独配置。[IAEA 平行孔几何分辨率](https://www-pub.iaea.org/MTCD/Publications/PDF/Pub1405_web.pdf#page=87)

算子先计算分段衰减和透射权重，再按交段中点对相邻深度的两组高斯核做线性插值。`depth_step_mm` 控制深度节点的最大间距，`rays_per_bin` 控制横向积分。高斯按真实探测单元边界积分，累计截断概率小于 10⁻¹⁰；探测器边缘只保留落在有效区域的质量。系统可计入理想射线落在板外、但响应尾部落入板内的发射。若同时给出 `detector_response`，该额外响应在准直器响应之后应用。

前向和转置共用紧凑的稀疏积分权重与分组卷积核。反传使用已构造的伴随，支持混合精度训练时保持算子计算的 float32 精度。此单层模型涵盖横向准直模糊和主光子衰减。轴向响应、散射、隔板穿透和能量窗需要单独的响应或背景标定。[实测分辨率和线响应对照](SPECT_VALIDATION.md)

```python
import numpy as np
import torch
from tactomo import ExecutionConfig
from tactomo.spect import ParallelHoleCollimator, ParallelHoleGeometry, ParallelHoleSPECT

angles = np.linspace(0.0, 2 * np.pi, 60, endpoint=False)
geometry = ParallelHoleGeometry(
    (24, 32), 46, 1.0,
    angles=angles,
    pixel_spacing=(1.0, 1.0),
    orbit_radius_mm=120.0 + 8.0 * np.cos(2 * angles),
    dwell_time=4.0,
    detector_efficiency=0.2,
)
attenuation = torch.zeros(geometry.image_shape)
attenuation[3:21, 4:28] = 0.012
activity = torch.zeros(geometry.image_shape)
activity[7:16, 8:18] = 4
activity[12:18, 20:25] = 2

system = ParallelHoleSPECT(
    geometry,
    layout="HW",
    attenuation=attenuation,
    collimator=ParallelHoleCollimator(2.5, 40.0, intrinsic_fwhm_mm=3.8),
    execution=ExecutionConfig(device="cpu"),
)
expected = system.simulate(activity)
observed = system.observe(activity, background=0.4, generator=torch.Generator().manual_seed(3))
estimate = system.reconstruct(observed, background=0.4, iterations=20)

print(expected.shape, estimate.shape)  # (60, 46), (24, 32)
```

## 一个绝对计数参考

取一行两个 1 mm 宽的像素、一个 2 mm 宽探测器单元，Y 间距为 2 mm。发射率分别为 2 和 4 光子每秒，均匀衰减系数为 ln(2) mm⁻¹，效率为 0.5。靠近探测器的 1 mm 路径积分为 0.5 / ln(2)，远像素贡献再乘 0.5。在角度 0 和 π 分别采集 2 秒和 3 秒时，两项期望计数分别为 2.5 / ln(2) 和 3 / ln(2)。测试同时用逐像素盒求交生成独立参考矩阵，验证非均匀衰减、探测器偏移、非对称响应、伴随与梯度。
