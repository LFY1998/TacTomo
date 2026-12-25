# 成像系统架构

```mermaid
flowchart TD
    User["应用 / PyTorch 模型"]
    CT["tactomo.ct · 几何、多色仿真、FBP / FDK / OS-SART"]
    MRI["tactomo.mri · 多线圈与非笛卡尔编码"]
    SPECT["tactomo.spect · 衰减发射与 MLEM"]
    PET["tactomo.pet · 环形符合探测与 MLEM"]
    US["tactomo.ultrasound · 脉冲回波与波束形成"]
    OCT["tactomo.oct · 频域干涉与深度重建"]
    Tools["tactomo.tools · 图像、切片与指标"]
    Core["tactomo.core · 成像契约、执行配置、数组转换"]
    User --> CT
    User --> MRI
    User --> SPECT
    User --> PET
    User --> US
    User --> OCT
    User --> Tools
    CT --> Core
    MRI --> Core
    SPECT --> Core
    PET --> Core
    US --> Core
    OCT --> Core
    Tools --> Core
```

每种模态负责自己的物理参数、数据布局、噪声、数值精度、重建和设备能力。共用层保持独立，数组由 PyTorch 管理。Matplotlib 在绘图调用时加载。CT 和平面波超声的原生 CUDA 内核通过共用的指针启动层在当前 PyTorch 流上调用 CuPy。

## 共用契约

- `ImagingSystem[Scene, Measurements]` 是实现 `simulate(scene)` 的 PyTorch 模块。`system(scene)` 调用同一个入口。场景和观测量可以使用各模态的类型。
- `LinearImagingSystem` 额外定义匹配的 `adjoint(measurements)`。实数用转置，复数用 Hermitian 伴随。重建由模态决定，例如 CT 使用 FDK，而 MRI 的快速重建使用零填充逆 FFT。
- `ExecutionConfig` 统一设备选择、输出类型和梯度策略。具体系统声明支持的设备，负责形状和精度转换。共用张量转换保留各轴语义。
- `tactomo.tools` 消费选好的 NumPy 数组或 Torch 张量，无需访问扫描仪、内核或重建器。公共性能和精度测试分别验证形状、算子契约及物理结果。

## 计算设备

适合 GPU 的数值功能同时提供 CPU 和 CUDA 路径，沿用同一个公开入口。模态入口使用 `ExecutionConfig`，独立数值工具可跟随张量设备或接受显式 `device`。明确选择 CUDA 后，主要计算在 GPU 上执行。PyTorch CUDA 算子可直接满足这一约定，性能热点可依据基准选择定制内核。数值回归在 CPU 和 CUDA 上验证，随机仿真比较统计量及固定设备的重现性。

文件解析、轻量配置校验和可视化渲染使用主机。返回 NumPy 时，设备上的结果在 API 边界传回主机。

## 理想采集与实测标定

理想参数生成各模态所需的采集坐标和响应。实测采集把设备坐标、时钟或响应表传给同一模态接口。投影、编码、匹配伴随和重建使用该次采集的固定参数，`ExecutionConfig` 负责设备、输出和梯度。

| 模态 | 实测采集参数 | 接入与验证 |
| --- | --- | --- |
| CT | 逐帧源位置或射线方向、探测器位置与步长、平场和暗场 | [几何入口](API_REFERENCE.md) · [实测原始投影](CT_RAW_VALIDATION.md) |
| MRI | k 空间轨迹、采样掩膜、线圈灵敏度和噪声协方差 | [采集与标定](MRI.md) · [实测径向和螺旋采集](MRI_VALIDATION.md) |
| SPECT | 逐视角角度、准直器距离、U 偏移和采集时间，衰减与准直器响应 | [几何和响应](SPECT.md) · [实测体模](SPECT_VALIDATION.md) |
| PET | 探测器坐标、符合对顺序、每对灵敏度和飞行时间偏置 | [符合几何与计时](PET.md) · [飞行时间实测](PET_VALIDATION.md) |
| 超声 | 阵元坐标、发射角、采样时钟与逐通道接收时延 | [阵元与 RF](ULTRASOUND.md) · [实测平面波通道](ULTRASOUND_VALIDATION.md) |
| OCT | 光谱像素的波数映射、背景、色散相位与折射率 | [光谱标定](OCT.md) · [设备原始干涉图](OCT_VALIDATION.md) |

## 当前模态

**CT** 的平行束、扇形束与锥束几何可由理想扫描参数生成，也可从逐视角标定导入。各几何用物理坐标描述源或射线方向及探测器像素。理想螺旋生成与实测标定同格式的逐视角向量，共用 Joseph 前向、匹配伴随和 OS-SART。参数化几何保留用于 FBP、FDK 的解析权重和快速路径。投影、伴随、加权反投影和 FDK 滤波通过 PyTorch dispatcher 接入 CPU、CUDA、形状推导和梯度。FDK 完整模式对 FFT 工作区分块，流式模式进一步切分视角和重建体积。CT 原生算子注册在 `tactomo_ct` 命名空间。

**CT 物理仿真** 以材料图为输入。空间投影给出材料路径长度，能谱、滤过、衰减与探测器响应给出期望信号。用户可按用途选择期望信号、随机读数和校正算子。[多色 CT](CT_PHYSICS.md)

**MRI** 支持单线圈和多线圈 2D 编码。笛卡尔采样使用 PyTorch FFT 和固定掩膜。非笛卡尔采样提供分块直接傅里叶变换和配对 NUFFT，CG-SENSE 可按线圈分批计算正规算子，并在训练中按迭代段重算。固定标定可以从原始 k 空间及噪声采集估计。[MRI 接口](MRI.md)

**SPECT** 以活动分布和固定的衰减图为输入，采用平行孔二维采集模型。前向及伴随共用射线传输权重，读数采样使用 Poisson 统计，迭代重建使用 MLEM。[SPECT 接口](SPECT.md)

**PET** 以探测器对定义的响应线采集二维符合计数。灵敏度和衰减参与构建线性算子，已知随机符合和散射可以通过加性背景提供。[PET 接口](PET.md)

**超声** 对二维弱散射反射图计算发射和接收的双程延迟，根据探头和脉冲合成 RF。单阵元发射使用稀疏时延算子。平面波按像素分块计算发射和接收时间，复用插值系数实现前向、伴随和多角度波束形成。可微路径调用配对算子完成反传。[超声接口](ULTRASOUND.md)

**OCT** 在给定波数和深度网格上编码复样品场。频域仿真、镜面标定和干涉谱 FFT 重建可以独立使用。FFT 在 CPU 和 CUDA 上用同一波数与色散约定，复场损失可通过匹配转置传回原始干涉谱。[OCT 接口](OCT.md)

## 接入下一种模态

1. 在 `src/tactomo/<modality>/` 下建立包，定义入口、采集参数、数据单位、轴的顺序和设备支持范围。
2. 实现前向仿真。有可验证的线性条件时实现伴随，重建、噪声和高层图像生成在本模态内组合。新增原生算子采用本模态的注册命名空间和可选依赖。
3. 用解析用例或独立参考检查数值与物理意义。线性系统加内积与梯度测试，同时检查只导入该模态时的依赖、安装包和 PyTorch 集成。
