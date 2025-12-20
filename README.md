# TacTomo

TacTomo（`import tactomo`）是一个基于 **Taichi** 的 CT 仿真与重建框架，采用分层架构（geometry/kernels/ops/components/reconstruction/simulator），便于扩展与维护。

## 安装

```bash
pip install tactomo
```

说明：
- TacTomo 不在依赖中固定 `torch`（因为不同平台/CUDA 版本安装方式不同），如需使用投影/重建与 autograd，请自行安装匹配版本的 PyTorch。
- Taichi 与 NumPy 会随 TacTomo 一起安装（见 `pyproject.toml` 的依赖声明）。

## 功能矩阵（按几何）

| 功能 | Parallel-beam | Fan-beam | Cone-beam |
|---|---:|---:|---:|
| 前向投影 | ✅ | ✅ | ✅ |
| 解析重建 | ✅ FBP | ✅ FBP（含短扫冗余加权） | ✅ FDK（含冗余加权 + 自适应分块/显存回退） |
| 迭代重建 | ✅ OS-SART | ✅ OS-SART | ❌（暂不支持） |
| 自动微分（`grad_enabled=True`） | ✅ | ✅ | ❌（暂不支持） |
| 短扫自适应冗余加权（Parker/Adaptive） | — | ✅ | ✅ |
| 自适应分块/显存回退（大体积） | — | — | ✅ |
| 纯 Taichi kernels（不依赖 torch） | ✅ | ✅ | ✅ |

> 备注：Cone-beam 的前向投影与 FDK 都是大规模算子，运行时间与显存占用会显著更高；建议先从小尺寸验证正确性，再逐步放大规模。

## 使用指南（最小示例）

以下示例默认你已安装合适版本的 PyTorch（CUDA/CPU），并已 `pip install tactomo`（或在仓库中 `pip install -e .`）。

### 1) Parallel-beam：投影 + FBP

```python
import torch
from tactomo import CTSimulator, ParallelBeamGeometry, FBPConfig

geo = ParallelBeamGeometry(
    image_size=256,
    n_angles=360,
    n_detectors=256,
    detector_spacing=1.0,
)

sim = CTSimulator(geometry=geo, config=FBPConfig(), backend="torch", grad_enabled=False)

phantom = torch.rand(256, 256, device=sim.device)
sino = sim.forward(phantom)
recon = sim.reconstruct(sino)
```

### 2) Fan-beam：投影 + FBP（短扫也可用）

```python
import numpy as np
import torch
from tactomo import CTSimulator, FanBeamGeometry, FBPConfig

geo = FanBeamGeometry(
    image_size=256,
    n_angles=480,
    n_detectors=512,
    detector_spacing=0.2,
    pixel_size=0.2,
    source_distance=600.0,
    detector_distance=400.0,
    angle_range=(0.0, 3 * np.pi / 2),  # 示例：短扫
    detector_offset=0.0,
)
sim = CTSimulator(geo, config=FBPConfig(), backend="torch", grad_enabled=False)

x = torch.rand(256, 256, device=sim.device)
recon = sim.reconstruct(sim.forward(x))
```

### 3) Iterative（OS-SART）：Parallel/Fan

```python
import torch
from tactomo import CTSimulator, ParallelBeamGeometry, OSSARTConfig

geo = ParallelBeamGeometry(image_size=128, n_angles=180, n_detectors=192, detector_spacing=1.0)
cfg = OSSARTConfig(max_iterations=20, n_subsets=10, adaptive_subset_size=True)
sim = CTSimulator(geo, config=cfg, backend="torch", grad_enabled=False)

phantom = torch.rand(128, 128, device=sim.device)
sino = sim.forward(phantom)
recon = sim.reconstruct(sino)
```

### 4) Cone-beam：FDK（不支持自动微分/迭代）

```python
import numpy as np
import torch
from tactomo import CTSimulator, ConeBeamGeometry, FDKConfig

geo = ConeBeamGeometry(
    volume_size=(256, 256, 256),
    n_angles=360,
    detector_size=(512, 512),
    detector_spacing=(0.5, 0.5),
    detector_offset=(0.0, 0.0),
    source_distance=600.0,
    detector_distance=400.0,
    angle_range=(0.0, 2 * np.pi),
    voxel_size=(0.5, 0.5, 0.5),
)
sim = CTSimulator(geo, config=FDKConfig(), backend="torch", grad_enabled=False)

vol = torch.rand(256, 256, 256, device=sim.device)
proj = sim.forward(vol)
recon = sim.reconstruct(proj)
```

## Benchmark（速度 & PSNR）

基准脚本：`unit_test/benchmark.py`（使用 `unit_test/test_phantom.npy`，结果输出到 `benchmark_results/`）。

对比项（按脚本实际输出）：
- `Tactomo`（本项目）
- `ASTRA_CUDA`
- `ODL+ASTRA`
- `ASTRA_CPU`（通过 ODL 的 `astra_cpu` 后端作为 CPU 参考；仅 2D）

运行（示例，生成 `benchmark_results/benchmark_report.md` 与三张图）：

```powershell
conda run -n <你的环境名> python -m pip install -e .
conda run -n <你的环境名> python unit_test\\benchmark.py
```

说明：
- Benchmark 依赖 `torch`，且对比需要额外安装 `astra-toolbox`、`odl`、`pandas`、`scikit-image`、`matplotlib`（它们不属于 TacTomo 核心依赖）。

结果摘要（来自 `benchmark_results/benchmark_report.md`）：

| Geometry | Library | Proj Time (ms) | Recon Time (ms) | Total Time (ms) | PSNR (dB) | Note |
|:--|:--|--:|--:|--:|--:|:--|
| Parallel | Tactomo | 2.00 | 1.20 | 3.20 | 43.87 |  |
| Parallel | ASTRA_CUDA | 5.20 | 15.44 | 20.64 | 43.96 |  |
| Parallel | ODL+ASTRA | 2.40 | 93.07 | 95.47 | 43.42 |  |
| Parallel | ASTRA_CPU | 809.27 | 804.82 | 1614.09 | 42.36 | Reference |
| FanBeam | Tactomo | 2.20 | 1.51 | 3.71 | 43.93 |  |
| FanBeam | ASTRA_CUDA | 6.23 | 21.94 | 28.17 | 43.27 |  |
| FanBeam | ODL+ASTRA | 3.00 | 175.91 | 178.91 | 43.23 |  |
| FanBeam | ASTRA_CPU | 1326.32 | 1453.23 | 2779.55 | 42.26 | Reference |
| ConeBeam | Tactomo | 1890.23 | 1544.58 | 3434.81 | 42.56 |  |
| ConeBeam | ASTRA_CUDA | 4572.15 | 8897.32 | 13469.47 | 43.56 |  |

图表（来自 `benchmark_results/`）：

![Parallel Beam Benchmark](benchmark_results/benchmark_parallel_beam.png)

![Fan Beam Benchmark](benchmark_results/benchmark_fan_beam.png)

![Cone Beam Benchmark](benchmark_results/benchmark_cone_beam.png)

更多文档请见：`docs/README.md`（仓库内）。
