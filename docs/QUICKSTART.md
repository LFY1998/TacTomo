# CT 快速上手

根据运行设备完成[安装](PACKAGING.md)。[项目主页](../README.md)提供平行束训练和锥束 FDK 示例。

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

`.to(...)` 移动算子，调用方单独移动张量。Torch 输出通常随输入张量的设备。把 CPU 张量交给 CUDA 算子会触发数据往返，训练时将模型和观测数据放在同一设备。使用 `ExecutionConfig(output="numpy", device="cuda")` 可在 GPU 上计算并返回 NumPy。大体积 FDK 可用 `offload_output=True` 强制把输出留在 CPU，每次仅传输当前块。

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
