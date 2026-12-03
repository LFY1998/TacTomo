# CT 快速上手

根据运行设备完成[安装](PACKAGING.md)。[中文 README](../README.zh-CN.md#从扇束投影到重建)提供单张二维图像的扇束投影、FBP 重建和反传示例。

## 明确输入与输出

2D 的默认布局为 `BCHW`，对应投影 `BCAU`。单张 2D 图像使用 `layout="HW"`，单个锥束体使用 `layout="XYZ"`。其他布局及每一轴的含义见 [API 文档](API_REFERENCE.md)。Torch 模型的常规 5D 输入可通过 `layout="BCXYZ"` 接入锥束，各通道独立重建。

## 在 CPU 和 GPU 之间切换

CT 的图像、投影和计算缓冲区使用 PyTorch 张量，CPU 和 CUDA 路径都以 `float32` 计算。NumPy 输入会在入口转换。CUDA 的 CuPy 依赖负责内核编译和启动，算子在 PyTorch 当前 CUDA 流上读取和写入张量。

```python
from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator

sim = CTSimulator(geometry, layout="BCHW", execution=ExecutionConfig(device="cpu"))
y_cpu = sim.project(x_cpu)
sim.to("cuda:0")
y_gpu = sim.project(x_cpu.to(sim.device))
sim.to("cpu")
```

`.to(...)` 移动算子，调用方单独移动张量。Torch 输出通常随输入张量的设备。训练时将模型和观测数据放在同一设备可减少传输。使用 `ExecutionConfig(output="numpy", device="cuda")` 可在 GPU 上计算并返回 NumPy。大体积 FDK 可用 `FDKConfig(offload_output=True)` 把结果留在 CPU。也可用 `FDKConfig(output_device="compute")`，从 CPU 分块读入投影并直接在 CUDA 上接收 Torch 体积。

## 圆轨道锥束 FDK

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

锥束体数据为 `(X, Y, Z)`，投影为 `(视角, U, V)`。FDK 支持圆轨道全扫，以及满足横向覆盖要求的短扫。大体积可启用流式分块。[显存与设备配置](API_REFERENCE.md#大体积-fdk)

## 螺旋 CT 重建

用开发版源码安装后，可通过 `ConeBeamGeometry.from_helix()` 定义理想平板螺旋轨迹。下例以每圈 7 mm 的轴向进给采集四圈。投影布局是 `(视角, U, V)`，单体积布局是 `XYZ`。重建采用三维 OS-SART。

```python
import math
import torch
from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, OSSARTConfig

geometry = ConeBeamGeometry.from_helix(
    (18, 18, 24), 120, (32, 18),
    detector_spacing=(1.15, 1.15),
    source_distance=60.0, detector_distance=40.0,
    axial_travel_per_turn=7.0, angle_range=(0.0, 4 * math.tau),
)
scanner = CTSimulator(
    geometry, layout="XYZ", execution=ExecutionConfig(device="cpu"),
    reconstruction=OSSARTConfig(max_iterations=10, n_subsets=6, tolerance=0, nonnegative=True),
)
volume = torch.zeros(geometry.volume_size, device=scanner.device)
volume[4:9, 5:11, 4:10] = 0.02
volume[9:14, 8:13, 14:21] = 0.03
line_integrals = scanner.project(volume)
reconstruction = scanner.reconstruct(line_integrals)
```

已有设备标定时，可用 `ConeBeamGeometry.from_vectors()` 或 `from_projection_matrices()` 构造扫描仪，并将相同采集顺序的线积分交给 `reconstruct()`。采集长度、轴向进给及探测器高度共同决定体积各层的覆盖范围，两端尤其依赖完整的视角覆盖。圆轨道 FDK 需要其对应的扫描几何。[螺旋锥束重建参考](https://doi.org/10.1088/0031-9155/48/23/001) · [轴向进给和坐标约定](API_REFERENCE.md#理想螺旋的采集参数)

从仓库根目录运行 `python examples/helical_ct.py --device cpu --verify`，可用两个不同 Z 高度的球体及其解析射线积分验证完整重建。CUDA 用户可将设备改为 `cuda`。[独立解析体模示例](../examples/helical_ct.py)

## 扇形束与 OS-SART

```python
import numpy as np
from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FanBeamGeometry, OSSARTConfig

geo = FanBeamGeometry(
    image_size=(96, 128), n_angles=240, n_detectors=256,
    source_distance=240.0, detector_distance=120.0,
    detector_spacing=0.8, pixel_size=0.6,
    angle_range=(0.0, 1.3 * np.pi),
)
sim = CTSimulator(
    geo,
    layout="HW",
    reconstruction=OSSARTConfig(max_iterations=8, n_subsets=8, nonnegative=True),
    execution=ExecutionConfig(output="numpy", device="cuda"),
)
image = np.zeros(geo.img_size_2d, dtype=np.float32)
image[20:70, 32:96] = 1
projection = sim.project(image)
reconstruction = sim.reconstruct(projection)
```

## 从原始强度重建

平板探测器数据可先用平场及暗场校正为线积分。校正图按现有投影维度广播，例如未加批次的锥束数据为 `AUV`，校正图常为 `UV`。校正后的透过率使用 `minimum_transmission` 作为下限。按投影几何和布局创建 `simulator`。如果输入已经是线积分，可以直接调用重建。

```python
from tactomo.ct import intensity_to_line_integrals

line_integrals = intensity_to_line_integrals(raw_counts, flat=flat_counts, dark=dark_counts)
reconstruction = simulator.reconstruct(line_integrals)
```

按真实采集顺序设置角度范围、探测器间距及偏移。全扫默认排除重复的末端角，采集包含终点时显式指定 `angle_endpoint=True`。

## 使用逐视角标定

下例用每帧的世界坐标到探测器像素的 (P) 矩阵重建。文件中的矩阵和线积分须按相同顺序排列。设备导出 `(A,V,U)` 时，先把探测器两轴转成 `(A,U,V)`。探测器像素间距、体素尺寸和体积中心取自同一台设备及重建协议。

```python
import numpy as np

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, OSSARTConfig

matrices = np.load("projection_matrices.npy")
line_integrals = np.load("line_integrals_auv.npy")
geometry = ConeBeamGeometry.from_projection_matrices(
    (128, 128, 96), line_integrals.shape[1:], matrices,
    detector_u_spacing=0.308, voxel_size=(0.6, 0.6, 0.8),
)
scanner = CTSimulator(
    geometry, layout="XYZ", execution=ExecutionConfig(device="cuda"),
    reconstruction=OSSARTConfig(max_iterations=12, n_subsets=8, nonnegative=True),
)
volume = scanner.reconstruct(line_integrals)
```

同一 `scanner.project(volume)` 可用标定几何生成匹配的仿真投影。已知内参 `K` 和外参 `[R|t]` 时可改用 `from_intrinsics()`，有逐帧源和面板向量时用 `from_vectors()`。[坐标、单位与算法约定](API_REFERENCE.md#同一锥束几何接入逐视角标定)

### 扇形束与平行束标定

二维扫描的投影布局为 `AU`。给定每帧的源位置、探测器中心和 U 步长，可以直接接入扇束数据。

```python
import numpy as np

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FanBeamGeometry, OSSARTConfig

vectors = np.load("fan_views_a6.npy")
line_integrals = np.load("line_integrals_au.npy")
geometry = FanBeamGeometry.from_vectors(
    (256, 256), line_integrals.shape[1], vectors, pixel_size=0.2,
)
scanner = CTSimulator(
    geometry, layout="HW", execution=ExecutionConfig(device="cuda"),
    reconstruction=OSSARTConfig(max_iterations=8, n_subsets=8, nonnegative=True),
)
image = scanner.reconstruct(line_integrals)
```

已有扇束的逐视角 `2×3` 投影矩阵时，使用 `FanBeamGeometry.from_projection_matrices()`。平行束用 `ParallelBeamGeometry.from_vectors()`，把每行开头的源位置换成平行射线方向。[二维坐标约定](API_REFERENCE.md#平行束与扇形束的逐视角标定)

## 投影转换

开发版的 `tactomo.ct.tools` 提供扇束与平行束线积分重排、共面锥束的扇束切片提取，以及基于三维重建的圆轨道、螺旋和指定轴向切片再投影。[转换条件、覆盖掩膜与示例](TOOLS.md#ct-投影转换)
