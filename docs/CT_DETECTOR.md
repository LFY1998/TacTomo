# 光子计数探测器与脉冲堆积

`PhotonCountingDetector(pileup=PulsePileup(...))` 在每个探测器像素上模拟死时间、光子损失和能窗迁移。`XRaySpectrum.photons` 表示单次曝光中每像素各能量的期望入射光子数。将吸收光子数除以曝光时间得到速率，因此仅缩短曝光时间也会加重堆积。使用同一曝光时间和同一组能窗采集匹配的空束参考。[死时间与堆积统计模型](https://doi.org/10.1118/1.4898102)

```python
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    ParallelBeamGeometry,
    PhotonCountingDetector,
    PulsePileup,
    SpectralCT,
    XRaySpectrum,
)

geometry = ParallelBeamGeometry((24, 24), 48, 40, pixel_size=1.0)
spectrum = XRaySpectrum(
    energy_kev=torch.tensor([40.0, 80.0]),
    photons=torch.tensor([[4_000.0, 2_000.0]]),
)
detector = PhotonCountingDetector(
    pileup=PulsePileup(
        dead_time_s=100e-9,
        exposure_time_s=1e-3,
        energy_thresholds_kev=(25.0, 65.0, 105.0),
        integration_time_s=50e-9,
        efficiency=torch.tensor([0.95, 0.85]),
    ),
    dark_offset=2.0,
    read_noise_std=1.0,
    gain=2.0,
)
scanner = SpectralCT(
    geometry,
    spectrum=spectrum,
    attenuation_mm_inv=torch.tensor([[0.02683, 0.01837]]),
    detector=detector,
    execution=ExecutionConfig(device="cpu", differentiable=True),
)
material = torch.full((1, 1, 24, 24), 0.5, requires_grad=True)
mean = scanner.simulate(material)
mean.mean().backward()
raw = scanner.sample(material.detach(), generator=torch.Generator().manual_seed(21))
air = scanner.air_scan()
```

示例中的时间和吸收效率用于展示参数配置。对于独立的多光谱曝光，`exposure_time_s` 可接收与曝光数相同的时间序列。`integration_time_s` 默认等于 `dead_time_s`，设为零时只保留死时间损失和单脉冲能窗响应。`efficiency` 为每个光源能量的吸收概率，默认全部为一。`PhotonCountingDetector.response` 和 `pileup` 是两个互斥选项。这里的三个互斥能窗为 `[25, 65)`、`[65, 105)` 和 `[105, +∞)`，单位为 keV。低于首个输出能窗的已吸收光子仍会占用死时间，并可贡献堆积脉冲。

## 单光子脉冲高度标定

用 `pulse_height_kev` 指定递增的脉冲高度中心，用 `pulse_height_response` 指定 `(E,H)` 条件概率。第 `e` 行对应 `XRaySpectrum.energy_kev[e]` 的吸收事件，行概率和为一。材料衰减与探测效率仍使用入射能量，脉冲高度分布在光子通过材料和进入探测器后应用。经标定的脉冲分布会改变能窗响应、堆积后的总高度和能窗噪声。[单脉冲响应和堆积组合模型](https://doi.org/10.1118/1.4866890)

```python
from tactomo.ct import PulsePileup, interpolate_pulse_height_response

response = interpolate_pulse_height_response(
    calibrated_energy_kev, pulse_height_kev, measured_histograms, source_energy_kev,
)
pileup = PulsePileup(
    dead_time_s=100e-9, exposure_time_s=1e-3,
    energy_thresholds_kev=(25.0, 65.0, 105.0), integration_time_s=50e-9,
    efficiency=absorption_probability,
    pulse_height_kev=pulse_height_kev, pulse_height_response=response,
)
```

插值先沿已有直方图的相同分位数配对概率，再沿能量移动对应的脉冲高度。`measured_histograms` 每行是一组低通量单能测量的逐格计数，返回表可直接用于所请求能量轴。低于硬件触发阈值的脉冲需要通过独立效率与触发率标定。K 吸收边附近应增加独立校准能量或留出验证。省略脉冲高度表时，用吸收光子的入射能量作脉冲高度。[独立单能实测验证](CT_PULSE_CALIBRATION.md)

## 时序与随机统计

`dead_time_model` 选择每个像素的触发规则。设 \(\tau_d\) 为死时间，\(\tau_i\) 为触发后的固定脉冲积分窗，\(T\) 为曝光时间，\(\lambda\) 为曝光内恒定的吸收速率。

- `"nonparalyzable"` 为默认模式，死时间从已接受的触发开始并持续固定时长。脉冲计数期望为 \(T\lambda/(1+\lambda\tau_d)\)。 `sample()` 先从平稳更新过程采样触发总数，再按能窗概率给各脉冲分类。
- `"paralyzable"` 为延长型模式，每个已吸收光子都重启死时间。只有前 \(\tau_d\) 内无光子到达的事件能触发，脉冲计数期望为 \(T\lambda e^{-\lambda\tau_d}\)，在 \(\lambda\tau_d=1\) 达峰。有积分窗时，同一次到达既可增加脉冲高度，也可推迟下一次触发。`sample()` 用同一到达过程生成两者，保留这种相关性。[延长型与非延长型计数公式](https://doi.org/10.1118/1.3429056) · [独立通量实测](CT_PCCT_JOINT_VALIDATION.md#独立绝对通量标定的计数回落)

两种模式的脉冲积分窗均从已接受的触发开始，时长固定。窗内附加光子数服从均值为 \(\lambda\tau_i\) 的 Poisson 分布。`simulate()` 根据各窗概率返回对输入材料图可微的期望读数。计算时按 `energy_step_kev` 将单光子脉冲高度舍入到最近的格点，再用离散卷积计算脉冲高度分布。若脉冲高度靠近窗界，减小步长后比较各窗期望以检查离散误差。`SpectralCT(ray_chunk_size=...)` 控制单批射线的计算规模。

两种采样都计入曝光开始时的平稳状态，按触发时刻确定所属曝光，并允许脉冲积分窗跨过曝光结束。高斯电子读出噪声和暗场偏置在分类计数之后叠加。模型适用于曝光内计数率近似恒定的独立像素，波形整形、基线恢复和跨像素电荷共享需要对应标定。[实测探测器模型](https://doi.org/10.1118/1.3429056)

`gain` 将脉冲计数换算为读出单位，默认值为 1。读数按 `gain * pulse_count + dark_offset + noise` 计算，`dark_offset` 和 `read_noise_std` 均用换算后的单位。计数方差乘以 `gain**2`，再加独立的电子读出方差。用实测的平场与暗场校正时，输入原始读出单位的标定帧。`EnergyIntegratingDetector` 也提供 `gain`，它将沉积能量的 keV 值换算为读出单位。

## 从通量扫描标定

`fit_photon_counting_rate()` 接受同一像素或一组均匀像素的有效吸收通量、对应单次曝光的平均读数和曝光时间。通量单位为光子/s，须在死时间之前独立测量或标定。参与拟合的总计数须覆盖所有触发脉冲。`gain=` 可固定已知的读出增益。传入重复的 `dark_frames` 可以同时估计暗场偏置和读噪声。返回值含死时间、时序模式、增益、加权残差、雅可比条件数和 `predict_mean()`，可用未参与拟合的曝光验证。延长型设备使用 `dead_time_model="paralyzable"`，拟合可包含峰前和峰后采集。可将返回的 `.dead_time_s` 和 `.dead_time_model` 直接传给 `PulsePileup`。[死时间与堆积统计模型](https://doi.org/10.1118/1.4898102)

```python
import torch

from tactomo.ct import fit_photon_counting_rate

# Example means for a total-trigger counter at 0.4 ms per exposure.
fit = fit_photon_counting_rate(
    torch.tensor([100_000., 500_000., 1_500_000.]),
    torch.tensor([39.6825, 192.3077, 535.7143]),
    exposure_time_s=0.0004,
    gain=1.0,
)
predicted = fit.predict_mean(torch.tensor([800_000.]), exposure_time_s=0.0003)
```

还可用 `fit_photon_counting_gain()`，结合重复暗场和低通量重复曝光的读数均值及时间方差，估计增益和读噪声。该接口使用暗场扣除后、死时间损失可忽略时的 Poisson 方差关系。积分时间和能窗迁移需要能量分辨的通量扫描。

## 从重复暗场和平场估计读数协方差

`fit_detector_noise(dark_frames, flat_frames)` 使用 `(重复帧, *面板, C)` 暗场和 `(照明档位, 重复帧, *面板, C)` 平场。同帧的 C 轴是同步读出的通道。暗场均值逐像素计算，去除各像素均值后的暗场残差给出通道读噪声协方差。每个能窗使用平场方差减去读噪声方差，拟合随扣暗均值增长的非负斜率。默认跨像素合并时间统计，设置 `pool_detector=False` 可逐像素拟合。[实测探测器的光子与电子噪声分离](https://pmc.ncbi.nlm.nih.gov/articles/PMC2902539/)

`DetectorNoiseCalibration.covariance(signal_above_dark, variance_floor=...)` 在原始读出单位下输出完整通道协方差。该模型把固定的电子协方差与随通道信号变化的独立方差相加。传入读数均值或先验预测时保留到达探测器的散射贡献，因为扣除平均散射后，散射的随机波动仍在测量中。`variance_floor` 可以按标定精度为每个通道增加同样的独立方差。跨脉冲、跨像素相关及谱形变化引起的能量积分噪声需要相应实验估计。[双能测量相关性与基材料噪声](https://doi.org/10.1118/1.2514058)

以下示例假设一次曝光的原始数据为 `B1KAU`，平场和暗场的末两轴为 `(U,K)`。`level` 选择与投影曝光匹配的平场档位。

```python
from tactomo.ct import FlatFieldCalibration, fit_detector_noise

noise = fit_detector_noise(dark_frames, flat_frames)
dark = noise.dark_mean.mT[None, :, None, :]
flat = flat_frames[level].mean(dim=0).mT[None, :, None, :]
calibration = FlatFieldCalibration(flat=flat, dark=dark)
readout = raw[:, 0].movedim(1, -1)  # (B, A, U, K)
covariance = noise.covariance(readout - noise.dark_mean, variance_floor=0.25)
maps = scanner.reconstruct_materials(
    raw, calibration=calibration, scatter=scatter_estimate, count_covariance=covariance,
)
```

`count_covariance` 也接收外部标定值。每个矩阵必须正定，单位为原始读出单位的平方。最后两轴由曝光优先、能窗其次的方式合并为 `(S*K,S*K)`。前缀可广播到 `(B,A,U)` 或 `(B,A,U,V)`，例如所有射线共享一张矩阵，也可每个面板像素各有一张。在传入 `count_covariance` 时，材料反演在读数域最小化白化残差，按固定的暗场、平场和散射参考换算模型预测。该固定协方差模型适用于已校准的读数权重。多个互斥能窗可共用原始模型，多次独立曝光通常使用分块对角协方差。[能谱模型和原始计数反演](CT_PHYSICS.md)

## 通量相关能窗响应

`PhotonCountingDetector(rate_response=RateDependentResponse(...))` 使用经验能窗表。`response` 的形状为 `(R,K,E)`，分别表示通量节点、互斥能窗和入射能量。每列给出一次已接受触发被分到各窗的概率，总和小于 1 的部分表示漏计。`efficiency` 可选，用于将入射光子换算为吸收光子。对于每条射线，按曝光时间把经过衰减和散射后的吸收光子数换算为光子/s，再在线性插值表中读取响应。端点外沿用最近的端点表。

```python
import torch
from tactomo.ct import PhotonCountingDetector, RateDependentResponse

response = RateDependentResponse(
    rate_knots_hz=(50_000.0, 500_000.0),
    response=torch.tensor([
        [[0.86, 0.10], [0.06, 0.83]],
        [[0.71, 0.21], [0.05, 0.61]],
    ]),
    exposure_time_s=0.002,
    dead_time_s=0.0,
)
detector = PhotonCountingDetector(rate_response=response)
```

示例表包括计数损失。若实际标定的概率以度过死时间的触发为分母，可另设 `dead_time_s`。启用固定死时间时，采样先用更新过程生成触发总数，再按插值后的条件概率分窗。只用经验表时，`sample()` 使用各能窗的 Poisson 计数近似，已有独立重复曝光数据时可以检验这个方差假设。`response`、`pileup` 和 `rate_response` 是三种互斥配置。[实测通量与分窗验证](CT_PCCT_JOINT_VALIDATION.md)

`fit_rate_dependent_response(rate_knots_hz, absorbed_spectra_hz, detected_window_rates_hz, exposure_time_s)` 以已知吸收能谱和独立采集的平均能窗计数率拟合响应表。输入分别为 `(N,E)` 和 `(N,K)`，使用校正了电子增益与暗场的**每像素每秒**计数。拟合在所有节点上约束响应概率，返回 `.configuration`、加权计数率 RMSE 和设计矩阵条件数。每个节点附近需要不同的谱形才能分辨各能量列。固定谱形的通量扫描只能约束其聚合响应。[高通量光子计数标定方法](https://doi.org/10.1002/mp.15942)

## 校正与重建

- `air_scan()` 使用相同的已配置通量和死时间。`line_integrals()` 与解析 `reconstruct()` 计算表观对数信号，堆积造成的能量迁移仍反映在结果中。
- `material_equivalent_paths()` 为已知的单一材料使用已配置探测器生成厚度查找表。每个曝光和能窗的响应均须在标定范围内单调下降。个别能窗的计数可随衰减先升后降，遇到这种情况会提示更换能窗或标定范围。
- `decompose_material_paths()` 和 `reconstruct_materials()` 支持线性探测器、`RateDependentResponse` 和 `PulsePileup`。非线性反演使用当前探测器模型的原始计数与材料路径导数，直接拟合非负材料路径。`SpectralCT(ray_chunk_size=...)` 控制前向与反传重算的分块。拟合需要绝对曝光通量和匹配平场，以及能区分所用材料的曝光或能窗。过强堆积、欠定能窗与焦点混合都可能产生等效路径歧义。
- 延长型材料分解从空束初始化，要求每个探测器像素和曝光的空束吸收速率满足 \(\lambda\tau_d < 1\)，从而把拟合限定在总计数曲线的上升支。仿真支持峰前和峰后。单材料的逐能窗查找表在给定厚度范围内检查该窗的单调性。
- `scatter_signal()` 在非线性计数模式下返回加入散射光子前后期望读数的差。部分能窗可能得到负值，因为新增散射光子会改变总通量、脉冲丢失概率和能窗响应。将此边际信号传给 `scatter=` 可在仿真中评估校正效果。

验证包括单能标记的解析分布与梯度、多色能量概率的独立卷积、独立到达事件仿真的均值和协方差，以及 CUDA 的计数采样与材料梯度。使用实测通量检验总计数曲线，并通过能量分辨通量实验校准积分窗和能窗迁移。[实测计数回落](CT_PCCT_JOINT_VALIDATION.md#独立绝对通量标定的计数回落) · [多色仿真与实测平场标定](CT_PHYSICS.md)
