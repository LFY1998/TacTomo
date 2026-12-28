# TacTomo

TacTomo 是面向 PyTorch 的成像仿真与重建库，涵盖 CT、MRI、SPECT、PET、超声和光学相干断层扫描（OCT）。同一套成像模型既可接收理想采集参数，也可使用实测的设备几何和探测器标定。

[English](README.md) · [中文文档](docs/README.md) · [最新发布](https://github.com/LFY1998/TacTomo/releases/latest) · [验证结果](docs/RELEASE_VALIDATION.md)

## 安装

使用 Python 3.10+，先安装与设备匹配的 PyTorch 2.4+，再用以下命令安装 [v0.3.0](https://github.com/LFY1998/TacTomo/releases/tag/v0.3.0)。

```bash
python -m pip install https://github.com/LFY1998/TacTomo/releases/download/v0.3.0/tactomo-0.3.0-py3-none-any.whl
```

**CUDA 内核默认在首次使用时即时编译。** TacTomo 自动查找 CUDA 版 PyTorch 环境中的 NVRTC，针对本机显卡编译并缓存。此路径无需另装 CUDA Toolkit、C++ 编译器或 CuPy。理想平行束和扇束训练前可用 `python -m tactomo.acceleration --warmup ct/planar_regular` 预热投影和匹配伴随。需要滤波反投影时可追加 `ct/fbp`。参见[首次调用与稀疏角实测](benchmark_results/startup_and_sparse.md)。

CT 会根据工作量和 GPU 资源选择内核。反复处理同一尺寸的扫描时，可以在训练前用代表性数据[调优启动参数](docs/ACCELERATION.md#显式调优)。[L40 实测报告](benchmark_results/adaptive_runtime.md)列出了耗时、显存、精度和大体积 FDK 的适用边界。

Linux 和 macOS 的原生 CPU CT 首次使用需要 C++17 编译器，也可加载兼容的预构建 CPU 库。参见[源码安装、缓存与离线部署](docs/PACKAGING.md)。

## 从扇束投影到重建

下面仿真一张图像的二维扇束投影，用滤波反投影（FBP）重建，再把重建损失反传到输入图像。`HW` 显式声明单张二维图像。安装 CUDA 依赖后，可将 `device` 设为 `"cuda"`。

```python
import torch
from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FBPConfig, FanBeamGeometry

geometry = FanBeamGeometry(
    image_size=64, n_angles=120, n_detectors=128,
    source_distance=120.0, detector_distance=80.0,
    detector_spacing=1.0, pixel_size=0.75,
)
scanner = CTSimulator(
    geometry,
    layout="HW",
    reconstruction=FBPConfig(),
    execution=ExecutionConfig(device="cpu", differentiable=True),
)

axis = torch.linspace(-1, 1, 64, device=scanner.device)
image = (axis[:, None].square() + axis[None, :].square() < 0.4**2).float()
image.requires_grad_()

sinogram = scanner.project(image)
reconstruction = scanner.reconstruct(sinogram)
(reconstruction - image.detach()).square().mean().backward()

print(tuple(sinogram.shape), tuple(reconstruction.shape))  # (120, 128) (64, 64)
```

## 从部分实测数据重建

可以将[线性算子组合](docs/OPERATORS.md)后交给[加权 CGLS 求解器](docs/SOLVERS.md)重建，并用[算子验收工具](docs/OPERATOR_VALIDATION.md)检查伴随和梯度。

接着上例，从 120 个视角中选出 30 个进行重建。预测和实测投影共用同一套选取规则。重复索引保留原顺序，伴随计算时累加各次贡献。

```python
from tactomo.operators import select_measurements
from tactomo.solvers import cgls

views = select_measurements(scanner, range(0, 120, 4), axis="A")
measured = views.transform_measurements(sinogram.detach())
estimate, info = cgls(views, measured, regularization=0.01, max_iterations=10, return_info=True)
print(views.measurement_spec, info.relative_normal_residual)
```

每个线性系统都明确声明了样本尺寸、独立批次轴和实数或复数类型。[单像素相机示例](examples/coded_camera.py) 演示如何在库外通过公开接口扩展成像模型。

固定几何和采样时，可在训练循环外调用一次 [`prepare(views)`](docs/ACCELERATION.md)。支持的 GPU 通过 CUDA Graph 重放前向和伴随，CPU 使用常规执行。反向传播完成后再关闭计划。[稀疏 CT 训练示例](examples/prepared_training.py) · [耗时和显存实测](benchmark_results/prepared_performance.md)

[分块、多 GPU 和重复重建](docs/SCALING.md)覆盖按批次、CT 视角或 MRI 采样点分发任务。用 `iter_fdk` 逐层写出大体积，用 `prepare_cgls` 复用固定采集的求解计划。[L40 上的 2048³ 压力测试与训练对照](benchmark_results/scale_runtime.md)

用 [PDHG 和 FISTA](docs/INVERSE_PROBLEMS.md) 做 TV 或 L1 正则重建。固定观测保存在磁盘上时，可以通过 [BlockSource 分块计算损失和图像梯度](docs/STREAMING_DATA.md)。需要标定源或探测器位置时，使用[可微 CT 位姿投影](docs/DIFFERENTIABLE_CT.md)。[实测 2DeteCT 与双卡 FDK 对照](benchmark_results/inverse_platform.md)

TacTomo 还支持[从磁盘按块迭代重建](docs/STREAMING_DATA.md#从磁盘迭代重建)、[Poisson 计数模型](docs/POISSON_SOLVER.md)和[隐式微分的数据一致性训练](docs/IMPLICIT_RIDGE.md)。[实测 CT 与 MRI 标定结果](benchmark_results/streamed_training.md)

## 模态与实测标定

| 模态 | 仿真与重建 | 可接入的实测参数 |
| --- | --- | --- |
| [CT](docs/QUICKSTART.md) | 二维平行束、扇束和三维锥束，FBP、FDK、OS-SART | 逐视角几何、平场和暗场、能谱和探测器响应 |
| [MRI](docs/MRI.md) | 二维多线圈笛卡尔和非笛卡尔编码，NUFFT、CG-SENSE | 采样掩膜或 k 空间轨迹、线圈灵敏度、噪声协方差 |
| [SPECT](docs/SPECT.md) | 单横断层平行孔采集、衰减和准直器响应、ML-EM | 视角、探测器偏移和距离、采集时间、衰减 |
| [PET](docs/PET.md) | 单横断层符合探测、飞行时间建模、ML-EM | 探测器位置、符合对、灵敏度、计时偏置 |
| [超声](docs/ULTRASOUND.md) | 固定声速下的二维脉冲回波、平面波 RF 仿真和波束形成 | 阵元位置、发射角、接收通道时序 |
| [OCT](docs/OCT.md) | 频域干涉谱仿真、镜面标定、FFT 深度重建 | 波数映射、背景、色散、折射率 |

![TacTomo 六模态合成体模的参考图与重建图](docs/assets/tactomo-gallery.png)

图中是合成体模的参考图与重建图，RMSE 使用各体模自身的单位。在仓库根目录运行 `python examples/multimodal_phantoms.py --device cpu --verify` 可复现数值检查。[示例源码](examples/multimodal_phantoms.py)

实测验证涵盖 2DeteCT 原始 CT 读数、Bonn 螺旋 MRI 和 PICMUS 平面波 RF 等数据。[验证指南](docs/RELEASE_VALIDATION.md) · [CUDA 与 Taichi 基准](benchmark_results/native_cuda.md)

## CT 设备几何与物理

- 三种 CT 几何都能导入**逐视角射线向量**，扇束和锥束也可导入投影矩阵。OS-SART 使用标定后的投影与匹配伴随。符合规则轨迹的标定表也可显式选择 [FBP 或 FDK](docs/CT_ANALYTIC_CALIBRATION.md)。二维连续场支持[用梯度拟合探测器偏移](examples/refine_ct_geometry.py)。[几何与坐标约定](docs/API_REFERENCE.md)
- **多圈螺旋 CT** 的三维 OS-SART 可直接使用理想螺旋轨迹或实测逐视角几何。[螺旋重建示例](docs/QUICKSTART.md#螺旋-ct-重建)
- 可模拟**多色透射**、滤过、有限焦点、散射、光子计数或能量积分探测器响应及噪声。支持校正原始读数后分解材料，也支持直接拟合原始读数进行联合材料重建。[多色 CT 指南](docs/CT_PHYSICS.md)
- 大体积锥束 FDK 可按**视角和体积切片**分块计算，并可将重建输出放在 CPU 以降低 GPU 显存占用。[FDK 显存与设备配置](docs/API_REFERENCE.md#大体积-fdk) · [精度与性能](docs/DEVELOPMENT_GUIDE.md)

`ExecutionConfig` 为支持的算子选择设备、输出类型和梯度模式。各模态的测量预处理位于 `tactomo.<modality>.tools`，公共可视化与指标位于 `tactomo.tools`。[架构](docs/ARCHITECTURE.md) · [成像实用工具](docs/TOOLS.md)

## 开发与迁移

在仓库根目录运行 `python -m pip install -e '.[test,viz]'`，再执行 `python -m pytest`。[开发指南](docs/DEVELOPMENT_GUIDE.md) 包含基准和安装验证。旧 Taichi 版的调用方式见 [API 迁移表](docs/API_REFERENCE.md#从旧版迁移)。

TacTomo 使用 [MIT 许可证](LICENSE)。
