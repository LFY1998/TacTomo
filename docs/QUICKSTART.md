# 快速上手（tactomo）

## 1. 环境准备

### 1.1 推荐版本（开发验证组合）

- Windows 10/11
- Python 3.10
- PyTorch（CUDA 版本，与本机 CUDA 驱动匹配）
- Taichi 1.7.x（本仓库验证过 1.7.4）
- numpy

> 说明：`tactomo` 运行时依赖 Taichi；由于不同平台/CUDA 的 PyTorch 安装方式不同，本项目不会在依赖中固定 `torch`，请在你的环境中自行安装匹配版本的 PyTorch（CUDA/CPU）。

### 1.2 最小自检

在仓库根目录执行（PowerShell）：

```powershell
conda run -n <你的环境名> python -c "import torch, taichi as ti; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('taichi', ti.__version__)"
```

## 2. 最小示例：平行束 FBP

```python
import numpy as np
import torch

from tactomo import CTSimulator, ParallelBeamGeometry, FBPConfig

geo = ParallelBeamGeometry(
    image_size=256,
    n_angles=360,
    n_detectors=384,
    detector_spacing=1.0,
    pixel_size=1.0,
    detector_offset=0.0,
    auto_validate_sampling=False,
)

sim = CTSimulator(
    geometry=geo,
    config=FBPConfig(),      # 解析重建：FBP
    backend="torch",         # I/O 语义：torch / numpy
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    grad_enabled=False,      # 是否启用 autograd（仅 parallel/fan 支持）
)

img = torch.zeros((1, 1, 256, 256), device=sim.device, dtype=torch.float32)
img[:, :, 128, 128] = 1.0

sino = sim.forward(img)          # [B,1,A,U]
recon = sim.reconstruct(sino)    # [B,1,H,W]
print(sino.shape, recon.shape)
```

## 3. 扇形束 FBP（FanBeam）

扇形束通常需要满足短扫角度条件（代码会打印扫描模式提示）。

```python
import numpy as np
import torch

from tactomo import CTSimulator, FanBeamGeometry, FBPConfig

geo = FanBeamGeometry(
    image_size=256,
    n_angles=640,
    n_detectors=512,
    source_distance=600.0,
    detector_distance=400.0,
    detector_spacing=1.0,
    pixel_size=1.0,
    detector_offset=0.0,
    angle_range=(0.0, 2 * np.pi),
    auto_validate_sampling=False,
)

sim = CTSimulator(geometry=geo, config=FBPConfig(), backend="torch", grad_enabled=False)
img = torch.zeros((1, 1, 256, 256), device=sim.device, dtype=torch.float32)
img[:, :, 128, 128] = 1.0
recon = sim.reconstruct(sim.forward(img))
print(recon.shape)
```

## 4. 锥束 FDK（ConeBeam）

注意：锥束目前不支持可微投影（`grad_enabled=True` 会抛异常）。

```python
import numpy as np
import torch

from tactomo import CTSimulator, ConeBeamGeometry, FDKConfig

vol = 128
geo = ConeBeamGeometry(
    volume_size=(vol, vol, vol),
    n_angles=360,
    detector_size=(256, 192),
    detector_spacing=(1.0, 1.0),
    source_distance=800.0,
    detector_distance=400.0,
    detector_offset=(0.0, 0.0),
    voxel_size=(1.0, 1.0, 1.0),
    angle_range=(0.0, 2 * np.pi),
    auto_validate_sampling=False,
)

sim = CTSimulator(geometry=geo, config=FDKConfig(), backend="torch", grad_enabled=False)
vol_t = torch.zeros((1, 1, vol, vol, vol), device=sim.device, dtype=torch.float32)
vol_t[:, :, vol // 2, vol // 2, vol // 2] = 1.0
recon = sim.reconstruct(sim.forward(vol_t))
print(recon.shape)
```

## 5. I/O 形状约定（重要）

为减少歧义，建议尽量使用带 batch 与 channel 的格式 `[B,1,...]`。

### 5.1 Parallel/Fan（2D）

- 图像输入：`[H,W]` / `[B,H,W]` / `[B,1,H,W]`
- Sinogram 输入：`[A,U]` / `[B,A,U]` / `[B,1,A,U]`

### 5.2 Cone（3D）

- 体数据输入：`[H,W,L]` / `[B,H,W,L]` / `[B,1,H,W,L]`
- Projection 输入：`[A,U,V]` / `[B,A,U,V]` / `[B,1,A,U,V]`

## 6. Autograd（仅 Parallel/Fan）

```python
import torch
from tactomo import CTSimulator, ParallelBeamGeometry, FBPConfig

geo = ParallelBeamGeometry(image_size=64, n_angles=90, n_detectors=96, detector_spacing=1.0, pixel_size=1.0)
sim = CTSimulator(geo, config=FBPConfig(), backend="torch", grad_enabled=True)

x = torch.rand((1, 1, 64, 64), device=sim.device, dtype=torch.float32, requires_grad=True)
y = sim.forward(x)
loss = (y ** 2).mean()
loss.backward()
print(x.grad is not None)
```

## 7. 运行现有脚本

- 脚本集中在：`unit_test/`
- 推荐从仓库根目录执行，并先安装为 editable（src 布局下更稳）：

```powershell
conda run -n <你的环境名> python -m pip install -e .
conda run -n <你的环境名> python unit_test\test_offset.py
```
如果你不想安装，也可以显式设置 `PYTHONPATH` 指向 `src/`（Windows PowerShell 示例）：

```powershell
$env:PYTHONPATH = (Resolve-Path .\\src)
conda run -n <你的环境名> python unit_test\test_offset.py
```
