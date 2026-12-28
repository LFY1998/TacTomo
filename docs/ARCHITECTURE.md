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
    Tools["tactomo.tools · 图像、指标与算子验证"]
    Operators["tactomo.operators · 组合、采样与加权"]
    Solvers["tactomo.solvers · 通用迭代重建"]
    Acceleration["tactomo.acceleration · 执行计划与调优"]
    Core["tactomo.core · 成像契约、张量布局、执行配置与公共数值算法"]
    User --> CT
    User --> MRI
    User --> SPECT
    User --> PET
    User --> US
    User --> OCT
    User --> Tools
    User --> Operators
    User --> Solvers
    User --> Acceleration
    CT --> Core
    MRI --> Core
    SPECT --> Core
    PET --> Core
    US --> Core
    OCT --> Core
    Tools --> Core
    Operators --> Core
    Solvers --> Core
    Acceleration --> Core
```

每种模态负责自己的物理参数、数据布局、噪声、数值精度、专用重建和设备能力。应用把已构造的成像系统交给组合算子、通用求解器或验收工具。各包通过公共契约交互，导入其中一个包无需初始化其他模态。[隔离测试](../tests/test_modality_isolation.py) 同时检查可选依赖和 CT 算子注册。数组由 PyTorch 管理。Matplotlib 在绘图调用时加载。CT、MRI、OCT 和平面波超声共用一套 [CUDA 运行时](PACKAGING.md)。各模态声明内核入口、参数和线程布局。公共层用 NVRTC 即时编译并缓存，通过 CUDA Driver API 在 PyTorch 当前流上执行，保留 CuPy 兼容路径。

## 共用契约

- `ImagingSystem[Scene, Measurements]` 是实现 `simulate(scene)` 的 PyTorch 模块。`system(scene)` 调用同一个入口。场景和观测量可以使用各模态的类型。
- `LinearImagingSystem` 额外定义匹配的 `adjoint(measurements)`。实数用转置，复数用 Hermitian 伴随。重建由模态决定，例如 CT 使用 FDK，而 MRI 的快速重建使用零填充逆 FFT。
- `TensorLinearSystem` 为线性系统增加张量描述与精度约定。内置的 CT 线积分、两种 MRI、SPECT、PET、两种超声和 OCT 复场系统都实现了这一契约。多色 CT 计数和 OCT 干涉强度与图像之间存在非线性关系，不能直接代入线性求解器。
- `ExecutionConfig` 统一设备选择、输出类型和梯度策略。具体系统声明支持的设备，负责形状和精度转换。共用张量转换保留各轴语义。
- `tactomo.operators` [组合线性算子](OPERATORS.md)并对采集做一致的采样和加权。新算子只需满足同一契约，求解器无需按模态分支。
- `tactomo.solvers` 通过系统的公开前向和配对伴随实现[加权 CGLS](SOLVERS.md) 以及 [PDHG 和 FISTA](INVERSE_PROBLEMS.md)。算法、数据项、图像正则项各自配置。CT 的 `CGLSConfig` 入口保留布局转换和 NumPy 输出，与公共入口共用迭代实现。
- [`BlockSource`](STREAMING_DATA.md) 属于核心层，只负责固定数据的索引和校验。加速层决定测量的分块、设备分发和梯度归约。依赖圆轨道、探测器窗口及滤波顺序的[异步流水线](FDK_PIPELINE.md)和 FDK 转置属于 CT 层。
- 需要使用磁盘测量时，分块系统通过 `_least_squares_terms` 提供正规算子、加权观测的伴随和按样本计算数据项的回调。求解器不导入加速层。新模态只要提供固定线性系统与独立批次，即可按批次使用[磁盘迭代重建](STREAMING_DATA.md#从磁盘迭代重建)和[隐式求导](IMPLICIT_RIDGE.md)。按采集轴切块还需实现行选择与转置。
- 已知背景的 [Poisson 数据项](POISSON_SOLVER.md)复用 PDHG 的图像更新、空间正则和分段重算，计数对偶近端单独实现。只有将非负图像映射到非负期望计数的系统才能使用。
- `tactomo.acceleration` 为固定线性系统提供[可复用的执行计划](ACCELERATION.md)。准备阶段保存标定快照，支持的 CUDA 系统分别捕获前向与伴随，重放时通过配对算子反传。执行计划仍满足 `TensorLinearSystem` 契约。
- 共享的 `core._tuning` 负责当前流计时、选择与缓存，通过 [`autotune()`](ACCELERATION.md#显式调优) 公开。各模态定义合法候选、硬件默认值和私有试算缓冲区的复用规则。公共层只比较候选耗时，几何、标定和数值实现留在模态内。
- `tactomo.tools` 提供独立的可视化、指标和[线性系统检查](OPERATOR_VALIDATION.md)。代数检查和物理参考测试分别验证算子配对和建模约定。

## 显式张量契约

`TensorSpec(layout, shape, *, is_complex=False)` 是不可变的。每个轴使用一个不同的英文字母。完整布局的末尾与固定尺寸 `shape` 对应，其余轴由调用方提供长度，逐项独立应用同一算子。各轴的物理单位和坐标约定由成像系统定义。

| 系统 | 图像布局 | 测量布局 | 独立轴 | 单次测量 |
| --- | --- | --- | --- | --- |
| 三维 CT | BCXYZ | BCAUV | BC | 视角与二维探测器 |
| 多线圈非笛卡尔 MRI | BCHW | BCKN | BC | 全部线圈和轨迹点 |
| TOF PET | BCHW | BCLT | BC | 响应线与时间箱 |
| OCT 复场 | BXZ | BXK | BX | 一条扫描线的光谱 |

```python
from tactomo import TensorSpec

spec = TensorSpec("BCKN", (8, 512), is_complex=True)
assert spec.batch_axes == "BC" and spec.sample_axes == "KN"
assert spec.full_shape((3, 1)) == (3, 1, 8, 512)
```

从实例读取 `system.image_spec` 和 `system.measurement_spec`。两侧的独立轴必须完全相同。`spec.validate_shape(tensor)` 验证秩和固定尺寸，返回实际批次尺寸。每个独立样本在 CGLS 中单独归约、单独判定收敛。形状与轴名相同也可能对应不同设备坐标，组合之前仍需核对物理标定。

## 在库外实现新系统

[差分单像素相机](../examples/coded_camera.py) 是一个完整的库外示例。它通过互补图案的两次读数之差形成线性测量，并使用同一套采样、增益、伴随检查和迭代求解器。示例用独立的双精度正规方程求解作为参考，再通过反向传播学习探测器增益。小规模稠密图案适合讲解和验算。

```bash
python examples/coded_camera.py --device cpu
python examples/coded_camera.py --device cuda
```

1. 继承 `TensorLinearSystem`，用公开属性或实例字段声明 `layout`、`image_shape`、`measurement_layout` 和 `measurement_shape`。复线性系统设 `is_complex = True`。
2. 提供随模块迁移更新的 `device` 和 `execution`。通过 `register_buffer` 保存固定标定，把需要保持原始精度的缓冲区名称写入 `calibration_buffers` 元组。这样父模型调用 `.half()` 时标定仍保留精度。需要在推理模式下构造、随后参与训练的固定张量应在 `torch.inference_mode(False)` 下创建。
3. 实现 `simulate` 与 `adjoint`。调用 `prepare_input(data, measurement=...)` 校验输入，得到计算张量和输出设备。用 `tactomo.core.tensors.restore_tensor` 恢复执行配置约定的输出。默认计算精度为单精度，双精度输入使用双精度。若标定或后端约束了精度，重写 `compute_dtype(input_dtype)` 使其与实际输出一致。
4. 使用 `check_linear_system(...).assert_valid()` 检查线性、独立批次、伴随和双向梯度，再用物理或独立矩阵参考验算。此时可以直接调用 `cgls` 及组合工具。新增系统无需注册到全局列表。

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

随训练更新的标定参数通过 [`project_with_poses`](DIFFERENTIABLE_CT.md) 作为显式张量传入。固定标定的缓存和执行计划不会隐式追踪位姿变化。标定收敛后可以从结果创建固定几何，再创建适合重复投影的执行计划。

**CT 物理仿真** 以材料图为输入。空间投影给出材料路径长度，能谱、滤过、衰减与探测器响应给出期望信号。用户可按用途选择期望信号、随机读数和校正算子。[多色 CT](CT_PHYSICS.md)

**MRI** 支持单线圈和多线圈 2D 编码。笛卡尔采样使用 PyTorch FFT 和固定掩膜。非笛卡尔采样提供分块直接傅里叶变换和配对 NUFFT，CG-SENSE 可按线圈分批计算正规算子，并在训练中按迭代段重算。固定标定可以从原始 k 空间及噪声采集估计。[MRI 接口](MRI.md)

几何与轨迹在训练中变化时，使用 [CT 位姿拟合](CT_POSE_FIT.md)或[可微 MRI](MRI_DIFFERENTIABLE.md)。这些入口显式接收待优化张量，固定系统快照只在标定后创建。

**SPECT** 以活动分布和固定的衰减图为输入，采用平行孔二维采集模型。前向及伴随共用射线传输权重，读数采样使用 Poisson 统计，迭代重建使用 MLEM。[SPECT 接口](SPECT.md)

**PET** 以探测器对定义的响应线采集二维符合计数。灵敏度和衰减参与构建线性算子，已知随机符合和散射可以通过加性背景提供。[PET 接口](PET.md)

**超声** 对二维弱散射反射图计算发射和接收的双程延迟，根据探头和脉冲合成 RF。单阵元发射使用稀疏时延算子。平面波按像素分块计算发射和接收时间，复用插值系数实现前向、伴随和多角度波束形成。可微路径调用配对算子完成反传。[超声接口](ULTRASOUND.md)

**OCT** 在给定波数和深度网格上编码复样品场。频域仿真、镜面标定和干涉谱 FFT 重建可以独立使用。FFT 在 CPU 和 CUDA 上用同一波数与色散约定，复场损失可通过匹配转置传回原始干涉谱。[OCT 接口](OCT.md)

## 接入下一种模态

1. 在 `src/tactomo/<modality>/` 下建立包，定义入口、采集参数、数据单位、轴的顺序和设备支持范围。
2. 实现前向仿真。有可验证的线性条件时实现伴随，重建、噪声和高层图像生成在本模态内组合。新增原生算子采用本模态的注册命名空间和可选依赖。
3. 用解析用例或独立参考检查数值与物理意义。线性系统加内积与梯度测试，同时检查只导入该模态时的依赖、安装包和 PyTorch 集成。
