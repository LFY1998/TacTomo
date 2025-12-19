# API 参考

本页面聚焦于“用户最常用的稳定接口”。更底层的算子/内核接口属于开发者 API，请参考 `docs/DEVELOPMENT_GUIDE.md` 与源码。

## 1. 推荐导入方式

```python
from ct_sim import (
    CTSimulator,
    ParallelBeamGeometry, FanBeamGeometry, ConeBeamGeometry,
    FBPConfig, FDKConfig, OSSARTConfig,
    FilterType,
)
```

兼容导入（历史脚本）：

```python
from Simulator import CTSimulator, ParallelBeamGeometry, FBPConfig
```

## 2. CTSimulator（外观/Facade）

位置：`ct_sim/simulator.py`

### 2.1 构造

```python
CTSimulator(
    geometry: CTGeometry,
    config: ReconstructionConfig | None = None,
    backend: Literal["numpy", "torch"] = "torch",
    device: torch.device | None = None,
    grad_enabled: bool = False,
    inplace: bool = True,
)
```

- `geometry`：几何对象（Parallel/Fan/Cone）。
- `config`：重建配置（`FBPConfig`/`FDKConfig`/`OSSARTConfig`）。
  - 若为 `None`：Cone 默认 `FDKConfig()`，其余默认 `FBPConfig()`。
- `backend`：I/O 语义（返回 numpy 或 torch；内部仍以 torch 张量为主进行计算）。
- `device`：torch 设备；默认自动选择 CUDA/CPU。
- `grad_enabled`：是否启用可微投影（仅 Parallel/Fan 支持，Cone 不支持）。
- `inplace`：对 numpy 输入的拷贝策略（尽量减少额外拷贝；高级用法）。

### 2.2 常用方法

- `forward(image)` / `forward_project(image)`：前向投影。
- `backward_project(sinogram)`：后向投影。
- `reconstruct(sinogram)`：重建（根据 `config` 选择算法）。
- `full_pipeline(phantom)`：返回 `{"sinogram": ..., "reconstruction": ..., "timing": ...}`。
- `print_timing()`：打印最近一次调用的耗时统计。

## 3. 几何（Geometry）

位置：`ct_sim/geometry/*`

几何层只负责“参数 + 派生量 + 一致性验证”，不包含投影/重建实现。

### 3.1 ParallelBeamGeometry

关键参数：

- `image_size`：`int` 或 `(H,W)`
- `n_angles`：角度数
- `n_detectors`：探测器单元数
- `detector_spacing`：探测器间距（与 `pixel_size` 同单位）
- `pixel_size`：像素大小
- `detector_offset`：探测器切向偏移（物理单位）
- `angle_range`：默认 `(0, π)`

### 3.2 FanBeamGeometry

关键参数（在 Parallel 基础上新增）：

- `source_distance` / `detector_distance`
- `angle_range`：扇束常用 `2π` 或短扫范围

### 3.3 ConeBeamGeometry

关键参数：

- `volume_size=(Nx,Ny,Nz)`
- `detector_size=(Nu,Nv)`
- `detector_spacing=(du,dv)`
- `voxel_size=(sx,sy,sz)`
- `detector_offset=(offset_u,offset_v)`

## 4. 重建配置（Config）

位置：`ct_sim/config/reconstruction.py`

- `FBPConfig(filter_type=FilterType.RAMP)`
- `FDKConfig(filter_type=FilterType.RAMP)`
- `OSSARTConfig(...)`：迭代重建参数（迭代次数、子集策略、松弛因子衰减等）

> 重要：`CTSimulator` 构造时不再接收 `ReconstructionMethod`/`FilterType` 作为“散乱参数”，必须通过 `config=...` 传入。

## 5. 高级组件（可选）

如果你希望绕过 `CTSimulator`，直接组装投影/重建流水线：

- Projector：`ct_sim/components/projectors.py`
  - `ParallelBeamProjector` / `FanBeamProjector` / `ConeBeamProjector`
  - API：`.forward(image)`、`.backward_project(sino)`
- Reconstructor：`ct_sim/reconstruction/*`
  - `FBPReconstructor` / `FDKReconstructor` / `ParallelBeamSARTReconstructor` / `FanBeamSARTReconstructor`
- Filter：`ct_sim/components/filters.py`
  - `ParallelBeamFilter` / `FanBeamFilter` / `FDKFilter`（以及 `RedundancyWeighter`）

