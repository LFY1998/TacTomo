# TacTomo

TacTomo 是面向 PyTorch 的成像仿真与重建库，涵盖 CT、MRI、SPECT、PET、超声和光学相干断层扫描（OCT）。同一套成像模型既可接收理想采集参数，也可使用实测的设备几何和探测器标定。

[English](README.md) · [中文文档](docs/README.md) · [最新发布](https://github.com/LFY1998/TacTomo/releases/latest) · [验证结果](docs/RELEASE_VALIDATION.md)

## 安装

使用 Python 3.10 或更新版本，先安装与设备匹配的 PyTorch 2.4 或更新版本，再从 GitHub 安装发布的 wheel。

```bash
python -m pip install https://github.com/LFY1998/TacTomo/releases/download/v0.1.0/tactomo-0.1.0-py3-none-any.whl
```

CUDA 12 环境安装时选择 `cuda12`。CUDA 13 环境使用 `cuda13`。

```bash
python -m pip install 'tactomo[cuda12] @ https://github.com/LFY1998/TacTomo/releases/download/v0.1.0/tactomo-0.1.0-py3-none-any.whl'
```

原生 CT 算子在首次使用时编译。Linux 和 macOS 上的 CPU CT 需要 C++17 编译器。CUDA CT 需要 NVRTC 以及匹配的 CUDA 运行库和头文件。[安装与构建说明](docs/PACKAGING.md)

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

- 三种 CT 几何都能导入**逐视角射线向量**，扇束和锥束也可导入投影矩阵。OS-SART 使用标定后的投影与匹配伴随。FBP 和 FDK 使用相应的参数化扫描几何。[几何与坐标约定](docs/API_REFERENCE.md)
- 开发版支持**多圈螺旋 CT**。三维 OS-SART 可直接使用理想螺旋轨迹或实测逐视角几何。[螺旋重建示例](docs/QUICKSTART.md#螺旋-ct-重建)
- 可模拟**多色透射**、滤过、有限焦点、散射、光子计数或能量积分探测器响应及噪声。支持校正原始读数后分解材料，也支持直接拟合原始读数进行联合材料重建。[多色 CT 指南](docs/CT_PHYSICS.md)
- 大体积锥束 FDK 可按**视角和体积切片**分块计算，并可将重建输出放在 CPU 以降低 GPU 显存占用。[FDK 显存与设备配置](docs/API_REFERENCE.md#大体积-fdk) · [精度与性能](docs/DEVELOPMENT_GUIDE.md)

`ExecutionConfig` 为支持的算子选择设备、输出类型和梯度模式。开发版将各模态的测量预处理放在 `tactomo.<modality>.tools`，公共可视化与指标放在 `tactomo.tools`。[架构](docs/ARCHITECTURE.md) · [成像实用工具](docs/TOOLS.md)

## 开发与迁移

在仓库根目录运行 `python -m pip install -e '.[test,viz]'`，再执行 `python -m pytest`。[开发指南](docs/DEVELOPMENT_GUIDE.md) 包含基准和安装验证。旧 Taichi 版的调用方式见 [API 迁移表](docs/API_REFERENCE.md#从旧版迁移)。

TacTomo 使用 [MIT 许可证](LICENSE)。
