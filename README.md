# TacTomo

TacTomo 是面向 PyTorch 的成像仿真与重建框架。CT 和 MRI 通过独立模块提供各自的物理模型，共享执行配置和 `simulate()` 入口。仿真模块可以作为 `torch.nn.Module` 嵌入训练，也可以处理 NumPy 数组。

## CT

| 几何 | 投影及离散伴随 | 解析重建 | 迭代重建 |
| --- | --- | --- | --- |
| 平行束 2D | Joseph | FBP | OS-SART |
| 扇形束 2D | Joseph | FBP | OS-SART |
| 锥束 3D | Joseph | FDK | OS-SART |

CT 的 CPU 和原生 CUDA 投影复用相同的数值实现。设置 `ExecutionConfig(differentiable=True)` 后，Torch 投影、伴随和解析重建支持自动微分。2D 默认使用 `BCHW`，锥束需要显式声明布局。Torch 投影及完整 FBP/FDK 路径支持 `torch.compile(fullgraph=True)`。

## 安装

在 Python 3.10+ 环境中安装匹配设备的 PyTorch，再从仓库安装 TacTomo。选择与 CUDA 环境匹配的 extra。

```bash
pip install -e '.[cuda12]'   # CUDA 12
pip install -e '.[cuda13]'   # CUDA 13
pip install -e .              # MRI 或 CPU CT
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

大体积用 `FDKConfig(memory_mode="stream", offload_output=True)` 可将投影和重建放在 CPU，按块在 GPU 上滤波和反投影。

锥束体数据按 `(X, Y, Z)` 排列，投影按 `(角度, U, V)` 排列。几何距离、体素间距和探测器间距使用同一单位。FDK 支持平板探测器圆轨迹全扫及满足横向覆盖条件的短扫。对于圆轨迹，离中心平面越远、锥角越大，FDK 近似误差通常越明显。

## MRI 与公共工具

`tactomo.mri.CartesianMRI` 提供理想 2D Cartesian 编码、二值 k 空间采样、Hermitian 伴随和零填充重建。[MRI 示例](docs/MRI.md)

`tactomo.tools` 提供并排图像、体数据切片、误差图，以及支持复数数组的 RMSE 和 PSNR。[公共工具](docs/TOOLS.md)

- [快速上手及数据格式](docs/QUICKSTART.md)
- [API 与版本迁移](docs/API_REFERENCE.md)
- [开发与验证](docs/DEVELOPMENT_GUIDE.md)
- [原生算子与 Taichi 基线](benchmark_results/native_cuda.md)
- [架构与新增模态](docs/ARCHITECTURE.md)
