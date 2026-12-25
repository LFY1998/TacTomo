# 多色 CT 仿真与校正

`SpectralCT` 接受空间材料分数和能量相关的线性衰减表。它先用 CT 几何计算每种材料的射线路径，再逐能量计算 Beer–Lambert 透射。每次曝光使用独立的光子能谱。可叠加源滤片，滤片用材料衰减系数和厚度描述。相同的透射模型可用于常规能量积分、双曝光和多能窗光子计数。[多能窗探测器响应模型](https://pmc.ncbi.nlm.nih.gov/articles/PMC4729113/)

逐视角标定的几何可用同一 `SpectralCT` 接口计算材料路径和多色读数。散射卷积及探测器展宽要求各帧共享像素间距，二维面板还要求像素轴正交。当前基于管球坐标的有限焦点、阳极跟效应和蝶形滤片模型使用参数化几何。已知的探测器相对谱场仍可通过 `XRaySpectrum.field` 输入。[扇束与平行束](API_REFERENCE.md#平行束与扇形束的逐视角标定) · [锥束](API_REFERENCE.md#同一锥束几何接入逐视角标定)

| 数据 | 布局与单位 |
| --- | --- |
| 材料图 | `BCHW` 或 `BCXYZ`。C 是材料轴，取值是对应材料的非负体积分数 |
| 线性衰减系数 | `(材料数, 能量数)`，mm⁻¹。几何支持 mm 或 cm |
| 光源 | `energy_kev` 为递增能量中心，`photons` 为 `(曝光数, 能量数)`，值为该桶中央射线的期望入射光子数。可选 `field` 描述各探测器位置的相对入射谱 |
| 计数响应 | `(能窗数, 能量数)` 或 `(曝光数, 能窗数, 能量数)`。每个能量处定义一个入射光子落入互斥能窗的概率，剩余概率对应损失 |
| 读数 | `BSKAU` 或 `BSKAUV`。S 是曝光，K 是读出能窗。能量积分时 K 为 1 |

`simulate()` 返回可微的期望读数。线性探测器的 `sample()` 使用 Poisson 光子统计生成随机读数。能量积分探测器先按能量采样光子，再对沉积能量求和，因此方差为各能量的光子期望乘能量平方后求和。两种探测器都可加固定暗场偏移与独立的高斯读出噪声。使用和仿真设备一致的 `torch.Generator` 可复现采样。[能量积分与光子计数的统计模型](https://pmc.ncbi.nlm.nih.gov/articles/PMC2826386/)

高通量光子计数可以显式启用 `PulsePileup`，模拟延长型或非延长型死时间、积分窗口内的脉冲叠加和由此产生的计数损失与能窗迁移。[模型假设与验证](CT_DETECTOR.md)

两种探测器都接受 `gain`，将计数或沉积能量换算为读出单位。增益之后再叠加暗场偏移和电子噪声，平场及散射校正也使用读出单位。[读出单位与噪声](CT_DETECTOR.md)

使用 `XRaySpectrum(field=AnodeHeelEffect(...))` 或实测能谱表可模拟视野内的通量和谱形变化。空束、散射、计数读出和材料反演均使用同一入射场。[模型、实测对照及场配置](CT_SOURCE_FIELD.md)

## 从材料图到图像

下面用同一几何模拟低、高能量占比不同的两次曝光。水的线性衰减系数由 40 和 80 keV 的质量衰减系数换算得到，密度取 1 g/cm³。[NIST 液态水质量衰减表](https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/water.html)

```python
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ParallelBeamGeometry, PhotonCountingDetector
from tactomo.ct import SpectralCT, XRaySpectrum

geometry = ParallelBeamGeometry((48, 48), 100, 72, pixel_size=1.0)
execution = ExecutionConfig(device="cpu")
spectrum = XRaySpectrum(
    energy_kev=torch.tensor([40.0, 80.0]),
    photons=torch.tensor([[8000.0, 2000.0], [2000.0, 8000.0]]),
)
scanner = SpectralCT(
    geometry,
    spectrum=spectrum,
    attenuation_mm_inv=torch.tensor([[0.02683, 0.01837]]),
    detector=PhotonCountingDetector(dark_offset=5),
    execution=execution,
)

axis = torch.arange(48) - 23.5
water = (axis[:, None].square() + axis[None, :].square() <= 15**2).float()
scene = water[None, None]
raw = scanner.sample(scene, generator=torch.Generator().manual_seed(7))
apparent = scanner.reconstruct(raw)

# Use the known water spectrum to correct beam hardening before backprojection.
water_mm = scanner.material_equivalent_paths(raw, material_index=0, max_path_mm=55.0)
water_fraction = CTSimulator(geometry, execution=execution).reconstruct(water_mm.flatten(1, 2))
```

`air_scan()` 返回含暗场偏移的空束参考。`line_integrals()` 做暗场与空束校正，得到表观线积分。`line_integrals()`、`reconstruct()` 和 `material_equivalent_paths()` 均可接收探测器读出单位下的散射估计，并在校正前扣除。

已知单一材料时，`material_equivalent_paths()` 逐曝光、逐探测器通道反查能谱响应，输出 mm 单位的等效路径。超出标定范围的读数限幅到零或 `max_path_mm`，范围内线性插值支持对读数求梯度。

多材料场景使用 `decompose_material_paths(raw)` 联合拟合各曝光及能窗的校准对数信号，输出按材料排列的 `BCAU` 或 `BCAUV` 路径长度，单位为 mm。`reconstruct_materials(raw)` 在此基础上重建材料分数图。独立的能谱或能窗须能区分全部材料，线性相关的响应会在拟合前报告。当前拟合使用带阻尼的逐射线非负最小二乘。已知散射估计时可传入 `scatter=`。

两个入口也接受 `count_covariance=`，用原始读出的通道协方差白化计数残差。逐射线拟合使用匹配的平场、暗场和散射参考。高读噪时可直接使用包含负噪声波动的扣暗读数。拟合保持材料路径非负，并可对输入读数反传梯度。协方差固定，表示参考场已给定时投影读数的噪声。[重复帧标定与协方差布局](CT_DETECTOR.md#从重复暗场和平场估计读数协方差)

[双曝光体模示例](../examples/spectral_ct_physics.py) 使用水和皮质骨衰减数据，从含散射、Poisson 噪声和电子读出噪声的原始计数重建材料分数。示例用仿真中已知的体模估计散射，便于量化散射校正对材料偏差的影响。[NIST 水衰减表](https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/water.html) · [NIST 皮质骨衰减表](https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/bone.html)

配对金属伪影及投影域低剂量噪声可使用 [CT 仿真工具](TOOLS.md#ct-金属伪影和低剂量噪声)。

```bash
python examples/spectral_ct_physics.py --device cuda --figure /tmp/tactomo-spectral-ct.png
```

在 128 × 128 网格、2 mm 像素和种子 11 的 CPU 示例中，扣除已知体模的散射期望后，水分数的 RMSE 从 0.3915 降到 0.0859，皮质骨从 0.1750 降到 0.0418。散射参数和曝光用于演示，实物校正仍需独立散射估计。

## 实测平场、暗场与光谱响应

将同一协议下采集的空束和平场暗帧分别平均，用 `FlatFieldCalibration(flat=flat, dark=dark)` 传入读数校正或重建。flat 含暗场偏置，两个标定数组按测量布局广播。例如 `BSKAUV` 中与视角无关的平场可采用 `(S,K,1,U,V)`。传入的散射估计保持原始探测器读出单位，在归一化前扣除。死像素或未曝光像素须预先修复或剔除，标定要求 `flat - dark` 为有限正值。[动态平场技术与实验](https://doi.org/10.1364/oe.23.027975)

```python
from tactomo.ct import FlatFieldCalibration

# In this reproducible example the open-beam field comes from the simulator.
# Replace it and the dark offset with the corresponding measured averages.
calibration = FlatFieldCalibration(flat=scanner.air_scan(), dark=5)
corrected = scanner.line_integrals(raw, calibration=calibration)
```

已知材料和厚度的透射标准可用 `fit_spectral_response(paths_mm, attenuation_mm_inv, transmissions)` 拟合非负且归一化的**探测有效能谱**。标准量和观测以第一轴对齐，后续轴可排列曝光和能窗。若候选谱已知，可通过 `candidate_spectra=` 拟合候选谱混合比例对应的有效能谱。透射标定同时反映源滤过和探测响应，应用时应比较未参与拟合的材料或厚度的预测透射。[阶梯楔透射标定实验](https://doi.org/10.1118/1.3547718)

两组公开实验的数字化透射数据分别用于 PMMA 留出厚度的标定检验和独立 PTFE 材料对照。DTU 光子计数原始帧用于验证空束噪声、实测校正、重建和留出视角重投影。[数据、误差及复现方法](CT_MEASURED_VALIDATION.md)

对于光子计数，取 `weights` 为 `(S,K,E)` 归一化有效能谱，`air_counts` 为 `(S,K)` 的暗场扣除后空束计数。将 `weights * air_counts[..., None]` 沿 K 求和作为 `XRaySpectrum.photons`。同一数组除以对应的能量总计数，可得到 `PhotonCountingDetector.response`。总计数为零的能量列使用零响应。累积阈值计数应先转换成互斥能窗计数。

## 面板空间响应与联合材料重建

能量积分探测器可使用 `EnergyIntegratingDetector(spread=DetectorSpread(weights, pitch_mm))`。权重是探测器坐标下点响应的单元质量，使用奇数长度的 `(U,)` 或 `(U,V)`。中心对应沉积像素，沿正轴偏移的权重表示进入相邻像素的比例。采样间距用 mm。当算子几何的像素间距改变时按单元重叠面积重采样。有限面板外的信号会丢失，模拟平场按同一模型计算。[面板模型与实测验证](CT_DETECTOR_SPREAD.md)

配置空间响应后，单条射线的测量包含邻居信息。对这类数据，用 `reconstruct_materials_joint(raw, iterations=..., calibration=..., weights=..., smoothness=...)` 直接拟合非负材料分数。前向预测使用设备已配置的光谱、有限焦点、散射、探测器和读出模型。求解器比较平场归一化的原始读数，保留扣暗后的负噪声波动，并可加相邻材料分数的二次平滑。也可对空间响应关闭的探测器使用联合拟合。

- `initial` 可传入与 `BCHW` 或 `BCXYZ` 一致的非负初值，默认全零。
- `weights` 是对归一化残差平方的非负对角权重，广播到测量形状。零权重可屏蔽留出视角和失效读数。原始读数的对角方差 `variance` 可换算为 `(flat - dark)**2 / variance`。
- 求解器在每步重算梯度并输出已分离计算图的材料图。训练可以通过 `simulate()` 计算读数域损失并反传至网络。对角权重适用于近似统计加权，面板采样模型仍可产生空间相关噪声。

```bash
python benchmark_results/benchmark_ct_joint_detector.py --device cuda --figure /tmp/tactomo-ct-joint.png
```

## 散射仿真

构造时传入 `scatter=GaussianScatter(fraction=..., sigma_mm=...)`，可启用探测器平面上的快速散射近似。模型按能量对从主射线移除的光子比例做高斯卷积，再将指定比例加回探测器信号。模型在相同能量桶内传播散射，使用固定的振幅和核宽度，探测器边界按零延拓。相关系数应从目标扫描仪或蒙特卡洛结果拟合。[散射核叠加实验](https://doi.org/10.1088/0031-9155/55/22/007)

`scatter_signal(scene)` 可单独计算散射对期望读数的影响，用于验证校正。采样时先将散射和主射线的光子期望相加，再生成随机读数。启用散射后，射线分块以完整探测器视角为单位。

`RedistributionScatter` 可为固定探测器几何设置稀疏的能量迁移。每条迁移以源能道移除的光子为输入，将指定比例经探测器平面的高斯卷积送入目标能道。能道索引从零开始，按 `spectrum.energy_kev` 排列。目标能量可等于或低于源能量，各源能道分配的总比例须不超过 1。目标能道可以只有散射光子。锥束面板可用 `(U, V)` 分别指定两个方向的宽度。散射后的光子再一起进入能量积分、能窗分类或脉冲堆积模型。

```python
from tactomo.ct import RedistributionScatter, ScatterTransition

# For spectrum.energy_kev = [40, 80], redistribute some removed 80 keV photons.
scatter = RedistributionScatter(
    transitions=(ScatterTransition(source_bin=1, destination_bin=0, fraction=0.08),),
    sigma_mm=3.0,
)
```

示例的比例和宽度用于演示接口。实际参数依赖能量、几何和材料厚度，需要按目标设备或实验标定。`tactomo.ct.scatter_reference` 和 `tactomo.ct.scatter_transport` 提供均匀材料中的独立数值积分和 Monte Carlo 参照，可用 `device="cuda"` 比较能窗计数、能量下移、几何接受度及不同碰撞阶数随厚度的变化。[Compton 散射验证](CT_SCATTER_VALIDATION.md)

`AdaptiveScatter(primary_loss=(...), kernels=(...))` 支持按局部衰减选择散射核。每个标定点配置一个 `RedistributionScatter`。对每条射线和源能量，按 `1 - transmission` 在相邻标定点间线性混合光子贡献，再在探测器面板上卷积。超出标定范围时使用最接近的端点核。用于拟合的厚度可按对应材料的主射线透射换算为 `primary_loss`。空气间距改变时应单独验证散射核。[厚度相关散射核的实验方法](https://doi.org/10.1088/0031-9155/55/22/007) · [留出厚度和几何验证](CT_SCATTER_VALIDATION.md)

每条 `ScatterTransition` 可用 `footprint=ScatterFootprint(weights, pitch_mm)` 输入实测或蒙特卡洛得到的探测器面板响应。`weights` 是奇数长度的 `(U,)` 或 `(U,V)` 像素概率，中心对应源射线。支持非对称响应和不同的 U/V 间距。改变像素间距时按单元面积交叠重采样，保留散射光子数的物理单位，落在探测器外的贡献舍弃。`fraction` 定义在提供的整张响应图上。傅里叶卷积采用零延拓，反传使用与非对称核匹配的离散转置。[散射响应基准](CT_SCATTER_VALIDATION.md)

## 有限焦点

扇束和锥束可用 `focal_spot=FocalSpot.rectangle(0.6)` 仿真切向宽度为 0.6 mm 的均匀焦点。`FocalSpot.tilted_rectangle(length_mm=5.4, anode_angle_deg=14)` 按倾斜阳极面采样，使有效宽度随探测器位置和物体深度变化。`height_mm` 可加入锥束轴向尺寸。焦点坐标随源转动，`FocalSpot(offsets_mm=..., radial_offsets_mm=..., weights=...)` 可传入已标定的任意子源分布。所有偏移量使用 mm，径向正值指向探测器。每个子源向固定的探测器像素发射射线，按相对入射通量加权合成逐能量透射，再生成散射与探测器读数。[焦点尺寸对 CT 前向模型的影响](https://pmc.ncbi.nlm.nih.gov/articles/PMC7725233/)

解析测试用独立的射线与盒体求交计算验证了固定面板上的计数和材料梯度，涵盖扇束、各向异性锥束及 mm/cm 换算。原生算子保留点源路径。启用有限焦点后，按视角分批计算以限制前向能量积分中间量。

用已知放大倍率、接触边缘和放大边缘的 MTF，可通过 `fit_rectangular_focal_spot_mtf()` 拟合局部有效横向焦点宽度。用 `fit_tilted_focal_spot()` 将多个位置的局部宽度换算成一组全场源面参数，再通过 `fit.focal_spot()` 生成 `FocalSpot`。CBCT 台架以四个场位置标定，在另外三个位置验证了固定面板上的前向投影。[实测标定与复现](CT_FOCAL_VALIDATION.md)

锥束训练示例将 `Conv3d` 输出的材料图投影为多能计数，并在每一步通过有限焦点模型反传梯度。[PyTorch 示例](../examples/ct_focal_training.py)
