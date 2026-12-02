# 成像系统架构

```mermaid
flowchart TD
    User["应用 / PyTorch 模型"]
    CT["tactomo.ct · 几何、投影、FBP / FDK / OS-SART"]
    MRI["tactomo.mri · Cartesian 编码与零填充"]
    Tools["tactomo.tools · 图像、切片与指标"]
    Core["tactomo.core · 成像契约、执行配置、数组转换"]
    User --> CT
    User --> MRI
    User --> Tools
    CT --> Core
    MRI --> Core
    Tools --> Core
```

每种模态负责自己的物理参数、数据布局、噪声、数值精度、重建和设备能力。共用层保持独立。导入 `tactomo`、`tactomo.mri` 或 `tactomo.tools` 时无需加载 CT 内核。Matplotlib 在绘图调用时加载，CuPy 在 CT CUDA 内核首次使用时加载。

## 共用契约

- `ImagingSystem[Scene, Measurements]` 是实现 `simulate(scene)` 的 PyTorch 模块。`system(scene)` 调用同一个入口。场景和观测量可以使用各模态的类型。
- `LinearImagingSystem` 额外定义匹配的 `adjoint(measurements)`。实数用转置，复数用 Hermitian 伴随。重建由模态决定，例如 CT 使用 FDK，而 MRI 的快速重建使用零填充逆 FFT。
- `ExecutionConfig` 统一设备选择、输出类型、梯度和输入复制。具体系统声明支持的设备，负责形状和精度转换。共用张量转换保留各轴语义。
- `tactomo.tools` 消费选好的 NumPy 数组或 Torch 张量，无需访问扫描仪、内核或重建器。公共性能和精度测试分别验证形状、算子契约及物理结果。

## 当前模态

**CT** 的几何和布局生成投影参数。Joseph 前向与离散伴随共用射线采样。解析反投影通过自己的几何权重实现。投影、伴随、加权反投影和 FDK 滤波通过 PyTorch dispatcher 接入 CPU、CUDA、形状推导和梯度。FDK 完整模式对 FFT 工作区分块，流式模式进一步切分视角和重建体积。CT 原生算子注册在 `tactomo_ct` 命名空间。

**MRI** 的首个实现是理想单线圈 2D Cartesian 编码。以复数图像和中心化 k 空间为数据域，使用 PyTorch FFT 和固定的二值采样掩膜。幅值、相位和对数幅值的显示由公共工具选择。[MRI 接口](MRI.md)

## 接入下一种模态

1. 在 `src/tactomo/<modality>/` 下建立包，定义入口、采集参数、数据单位、轴的顺序和设备支持范围。
2. 实现前向仿真。有可验证的线性条件时实现伴随，重建、噪声和高层图像生成在本模态内组合。新增原生算子采用本模态的注册命名空间和可选依赖。
3. 用解析用例或独立参考检查数值与物理意义。线性系统加内积与梯度测试，同时检查只导入该模态时的依赖、安装包和 PyTorch 集成。

**SPECT 的设计起点**是活动分布到探测器期望计数的映射。固定衰减和探测器响应时可实现匹配的线性算子，再独立组合散射与 Poisson 计数采样。[SPECT 系统模型](https://pmc.ncbi.nlm.nih.gov/articles/PMC10593395/)

**US 的设计起点**是介质、换能器和发射波形到接收 RF 数据的映射。传播求解和波束形成可在超声模块内组织，非线性传播只需实现共用仿真契约。[非线性超声传播模型](https://www.k-wave.org/papers/2012-Treeby-JASA.pdf)
