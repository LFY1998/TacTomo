# TacTomo

TacTomo（`import tactomo`）是一个基于 **Taichi** 的 CT 仿真与重建框架，采用分层架构（geometry/kernels/ops/components/reconstruction/simulator），便于扩展与维护。

## 安装

```bash
pip install tactomo
```

说明：
- TacTomo 不在依赖中固定 `torch`（因为不同平台/CUDA 版本安装方式不同），如需使用投影/重建与 autograd，请自行安装匹配版本的 PyTorch。
- Taichi 与 NumPy 会随 TacTomo 一起安装（见 `pyproject.toml` 的依赖声明）。

## 快速示例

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

更多文档请见：`docs/README.md`（仓库内）。
