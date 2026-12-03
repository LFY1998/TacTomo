# TacTomo

TacTomo 是面向 PyTorch 的成像仿真与重建框架。每种模态通过独立模块提供物理模型，共享执行配置和 `simulate()` 入口。仿真模块可以作为 `torch.nn.Module` 嵌入训练，也可以处理 NumPy 数组。

## CT

| 几何 | 投影及离散伴随 | 解析重建 | 迭代重建 |
| --- | --- | --- | --- |
| 平行束 2D | Joseph | FBP | OS-SART |
| 扇形束 2D | Joseph | FBP | OS-SART |
| 锥束 3D | Joseph | 圆轨迹 FDK | OS-SART |

CT 的 CPU 和原生 CUDA 投影复用相同的数值实现。设置 `ExecutionConfig(differentiable=True)` 后，Torch 投影、伴随和解析重建支持自动微分。2D 默认使用 `BCHW`，锥束需要显式声明布局。Torch 投影及完整 FBP/FDK 路径支持 `torch.compile(fullgraph=True)`。

平行束、扇形束和锥束都支持理想参数与逐视角射线几何。三种几何均可从射线向量导入，扇形束与锥束还支持各自维度的投影矩阵。各几何共用 `CTSimulator`，可按标定的视角做匹配伴随与 OS-SART 重建。[逐视角标定示例](docs/QUICKSTART.md#使用逐视角标定)

`SpectralCT` 从材料图、X 射线能谱和探测器响应生成读数，支持多色透射、滤过、有限焦点、厚度相关的散射能量迁移、光子计数与脉冲堆积、能量积分及噪声采样。实测平场与暗场可用于线积分校正、等效材料厚度和联合材料分解。[多色 CT 仿真](docs/CT_PHYSICS.md) · [全场有限焦点标定](docs/CT_FOCAL_VALIDATION.md) · [同台设备散射与通量验证](docs/CT_PCCT_JOINT_VALIDATION.md)

## 安装

在 Python 3.10+ 环境中安装匹配设备的 PyTorch，再安装 [GitHub Release 的 wheel](https://github.com/LFY1998/TacTomo/releases)。从源码开发时可使用以下命令，并选择与 CUDA 环境匹配的 extra。

```bash
pip install -e '.[cuda12]'   # CUDA 12
pip install -e '.[cuda13]'   # CUDA 13
pip install -e .              # CPU CT 和 PyTorch 模态
pip install -e '.[viz]'       # 公共可视化工具
```

CT 首次运行时会编译本地算子。CPU CT 需要 Linux 或 macOS 和 C++17 编译器，CUDA CT 需要对应的运行库、头文件和 NVRTC。MRI 使用 PyTorch FFT。详见[安装与打包](docs/PACKAGING.md)。

## 投影与训练

```python
import torch
from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FBPConfig, ParallelBeamGeometry

geometry = ParallelBeamGeometry(
    image_size=(128, 192), n_angles=180, n_detectors=256, detector_spacing=1.0,
)
sim = CTSimulator(
    geometry,
    reconstruction=FBPConfig(filter_type="hann"),
    execution=ExecutionConfig(device="cuda", differentiable=True),
)

image = torch.rand(2, 1, 128, 192, device=sim.device, requires_grad=True)
projection = sim.project(image)                  # [2, 1, 180, 256]
reconstruction = sim.reconstruct(projection)     # FBP
reconstruction.square().mean().backward()
```

CT 入口为 `project(x)`、`adjoint(y)` 和 `reconstruct(y)`。共用入口 `simulate(x)` 与 `sim(x)` 也会生成相同投影。

## 锥束 FDK

```python
import torch
from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, FDKConfig

geometry = ConeBeamGeometry(
    volume_size=(96, 96, 64),
    voxel_size=(0.6, 0.6, 0.8),
    n_angles=240,
    detector_size=(192, 160),
    detector_spacing=(0.6, 0.6),
    detector_offset=(0.0, 0.0),
    source_distance=300.0,
    detector_distance=150.0,
)
sim = CTSimulator(
    geometry,
    layout="XYZ",
    reconstruction=FDKConfig(),
    execution=ExecutionConfig(device="cuda"),
)
volume = torch.zeros(geometry.volume_size, device=sim.device)
volume[30:66, 30:66, 20:44] = 1
reconstruction = sim.reconstruct(sim.project(volume))
```

大体积可用 `FDKConfig(memory_mode="stream", offload_output=True)` 将投影和重建放在 CPU，按块在 GPU 上滤波和反投影。如果后续在 GPU 上使用重建体积，可改用 `FDKConfig(output_device="compute")`。

锥束体数据按 `(X, Y, Z)` 排列，投影按 `(角度, U, V)` 排列。几何距离、体素间距和探测器间距使用同一单位。FDK 支持平板探测器圆轨迹全扫及满足横向覆盖条件的短扫。对于圆轨迹，离中心平面越远、锥角越大，FDK 近似误差通常越明显。

能量积分 CT 支持面板空间响应和相关光子噪声。联合材料重建可用完整的采集模型直接拟合多色原始读数。[面板与联合重建验证](docs/CT_DETECTOR_SPREAD.md)

## 其他成像模态与公共工具

`tactomo.mri.CartesianMRI` 提供 2D Cartesian 编码、欠采样和零填充重建。`NonCartesianMRI` 支持显式 k 空间轨迹、分块直接傅里叶变换、Kaiser–Bessel NUFFT 和可微 CG-SENSE。两种系统共用多线圈标定、预白化与压缩工具。[MRI 示例](docs/MRI.md) · [实测验证](docs/MRI_VALIDATION.md)

`tactomo.spect.ParallelHoleSPECT` 提供二维平行孔发射模型、固定衰减、非圆轨道上的深度相关准直器响应、Poisson 读数和 ML-EM 重建。[SPECT 示例](docs/SPECT.md)

`tactomo.pet.RingPET` 提供二维探测器环、可选符合对、飞行时间（TOF）分箱、LOR 衰减、Poisson 读数和 ML-EM 重建。[PET 示例](docs/PET.md)

`tactomo.ultrasound` 提供二维单阵元和多角度平面波发射、RF 仿真、匹配伴随和相干复合波束形成。[超声示例](docs/ULTRASOUND.md) · [PICMUS 实测验证](docs/ULTRASOUND_VALIDATION.md)

`tactomo.oct` 提供频域干涉仿真、镜面标定和可微 FFT 重建。用探测器标定波数重采样并补偿色散，即可从实测干涉谱生成复深度剖面。[OCT 示例](docs/OCT.md) · [实测验证](docs/OCT_VALIDATION.md)

`tactomo.tools` 提供并排图像、体数据切片、误差图，以及支持复数数组的 RMSE 和 PSNR。[公共工具](docs/TOOLS.md)

六种模态可共用一个体模演示入口。使用 `--device cuda` 可在匹配的 CUDA 环境中运行。

```bash
pip install -e '.[viz]'
python examples/multimodal_phantoms.py --device cpu --verify --figure multimodal-phantoms.png
```

- [快速上手及数据格式](docs/QUICKSTART.md)
- [API 与版本迁移](docs/API_REFERENCE.md)
- [开发与验证](docs/DEVELOPMENT_GUIDE.md)
- [发布候选验收](docs/RELEASE_VALIDATION.md)
- [原生算子与 Taichi 基线](benchmark_results/native_cuda.md)
- [架构与新增模态](docs/ARCHITECTURE.md)
