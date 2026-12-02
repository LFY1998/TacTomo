# CT API 与迁移

## 构造与执行

从 `tactomo.ct` 导入 `CTSimulator`。

`CTSimulator(geometry, *, layout=None, reconstruction=None, execution=None)` 是公开入口。平行束和扇形束默认使用 FBP，锥束默认使用 FDK。三种几何均可配置 OS-SART。

| 参数 | 职责 |
| --- | --- |
| `geometry` | 扫描几何，包含体素、探测器、距离和角度 |
| `layout` | 固定图像和投影的轴顺序。2D 默认 `"BCHW"`，3D 必须指定 |
| `reconstruction` | `FBPConfig`、`FDKConfig` 或 `OSSARTConfig` |
| `execution` | `ExecutionConfig`，管理设备、输出、梯度和输入复制 |

| 方法 | 用途 |
| --- | --- |
| `sim.project(x)`、`sim.simulate(x)` 或 `sim(x)` | Joseph 线积分投影 |
| `sim.adjoint(y)` | 离散投影矩阵的转置 |
| `sim.reconstruct(y)` | 使用配置的算法恢复图像或体数据 |

`sim.layout` 和 `sim.projection_layout` 给出相应的轴顺序，`sim.image_shape` 和 `sim.projection_shape` 给出不含批次和通道的形状。输入轴与声明不一致时会报错。批次和通道大小可变，每个通道独立计算。固定布局也适用于直接构造的投影模块。自行做预加权和滤波时，可以调用 `sim.projector.filtered_backproject(y)`。

| 几何 | 图像布局 | 投影布局 |
| --- | --- | --- |
| 平行束、扇形束 | `HW` / `BHW` / **`BCHW`（默认）** | `AU` / `BAU` / `BCAU` |
| 锥束 | `XYZ` / `BXYZ` / `BCXYZ` | `AUV` / `BAUV` / `BCAUV` |

`B` 为批次，`C` 为通道，`A` 为视角，`U/V` 为探测器坐标。2D 图像列与行分别对应 X 和 Y，锥束体数据最后三轴按 X、Y、Z 排列。

### ExecutionConfig

| 字段 | 默认值 | 行为 |
| --- | --- | --- |
| `device` | `None` | CUDA 可用时选 CUDA，否则选 CPU。也可显式指定 `"cpu"`、`"cuda"` 或 `"cuda:0"` |
| `output` | `"torch"` | `"torch"` 返回张量，`"numpy"` 返回主机 NumPy 数组 |
| `differentiable` | `False` | 启用对图像、体数据或投影值的一阶自动微分，需要 Torch 输出 |
| `copy_input` | `False` | 指定是否为输入创建独立工作副本，各算子均读取输入 |

`CTSimulator` 是 `torch.nn.Module`，可随模型 `.to(device)`。Torch 输出通常回到输入设备，FDK 的 `offload_output=True` 强制返回 CPU 数据。几何、布局、重建和执行设置应随实验配置保存。模型的 `state_dict` 保存模型状态。

开启梯度后，投影、伴随、FBP 和完整 FDK 支持 eager `torch.func.jvp`、`vjp` 和 `vmap`。需要编译 JVP 时，把 `torch.func.jvp` 写在传给 `torch.compile` 的函数内部，该用法已在 PyTorch 2.9 验证。PyTorch 2.4 支持 eager JVP 和常规反向编译。

### 几何与算法

- `ParallelBeamGeometry` 和 `FanBeamGeometry` 的 `image_size` 接受边长或 `(H, W)`。`pixel_size` 是物理像素边长。
- `ConeBeamGeometry` 接受 `volume_size=(X, Y, Z)`、`voxel_size=(dx, dy, dz)`、`detector_size=(U, V)` 和 `detector_spacing=(du, dv)`。
- 扇束、锥束的 `source_distance` 和 `detector_distance` 分别是源到旋转中心、旋转中心到探测器平面的距离。两者之和是源到探测器平面的距离。
- `angle_range` 使用弧度。`angle_endpoint` 指定数据是否包含末端角。用 `angles`、`angular_weights` 和 `scan_mode` 查看采样设置。短扫 FDK 的角范围需要覆盖探测器扇角。
- `SamplingValidator` 的 `checks["detector_coverage"]` 按实际采集角和探测器边界判断整个重建区域是否可见。`status` 为 `full`、`partial` 或 `off_panel`，`view_status` 给出各视角的状态。`full_views`、`partial_views` 和 `off_panel_views` 可用于检查覆盖范围和探测器偏移。
- `FBPConfig` 和 `FDKConfig` 的 `filter_type` 接受 `"ramp"`、`"shepp-logan"`、`"cosine"`、`"hamming"`、`"hann"` 或相应的 `FilterType`。
- `OSSARTConfig` 控制迭代次数、子集、松弛系数和灵敏度缓存。`tolerance=0` 使用固定迭代次数，`nonnegative=True` 每次子集更新后将衰减系数投影到非负范围。

## 大体积 FDK

| 字段 | 行为 |
| --- | --- |
| `memory_mode="auto"` | 估算当前设备内存，选择完整路径或分块路径 |
| `memory_mode="full"` | 使用完整中间投影和输出体积，FFT 工作区仍可按视角分块 |
| `memory_mode="stream"` | 按视角和体积薄层调度，CPU 上的输入按块传到 GPU |
| `offload_output=True` | 使用分块路径，把完成的体积薄层保存到 CPU |
| `workspace_bytes` | 分块工作区目标，默认 128 MiB。调用方持有的张量、最终输出和运行库开销单独占用内存 |

设备内存有限时，可将投影留在 CPU 并打开 `offload_output`，使完整投影和完整重建体积都留在主机。投影端 `project()` 使用常规原生投影路径。完整 FDK 路径支持 `torch.compile(fullgraph=True)`，编译时 `auto` 也走完整路径。需要分块时使用 eager，流式 FDK 和 OS-SART 均支持 eager 一阶梯度。工作区至少需要容纳一个探测器视角、一行 FFT 和一个 XY 切片。几何参数固定。CUDA 离散伴随和解析反投影的转置包含浮点原子累加，PyTorch 严格确定性模式下会报错，`warn_only=True` 时提示后执行。

## 从旧版迁移

CT 的几何、投影器、重建配置和校正工具从 `tactomo.ct` 导入。共用的 `ExecutionConfig` 继续从 `tactomo` 导入。包内的 CT 模块路径迁到 `tactomo.ct.*`。

| 旧用法 | 新用法 |
| --- | --- |
| `CTSimulator(geometry, config=cfg)` 或把配置作为位置参数传入 | `CTSimulator(geometry, reconstruction=cfg)` |
| 构造时传 `device`、`backend`、`grad_enabled`、`inplace` | `execution=ExecutionConfig(device=..., output=..., differentiable=..., copy_input=...)`。旧 `inplace=False` 对应 `copy_input=True` |
| 根据输入的秩判断批次和通道 | 构造时指定 `layout`。旧单张 2D 图像用 `"HW"`，旧单个 3D 体数据用 `"XYZ"` |
| `forward_project(x)` | `project(x)` |
| `backward_project(y)` | 离散伴随用 `adjoint(y)`，完整解析重建用 `reconstruct(y)` |
| `fbp(y)` | `reconstruct(y)` |
| `full_pipeline(x)`、`print_timing()` | 分别调用 `y = sim.project(x)` 与 `sim.reconstruct(y)`。CUDA 计时可使用当前流上的 CUDA event |

- 旧版默认包含 180° 终点的平行束数据使用 `angle_endpoint=True`。
- OS-SART 默认松弛系数为 1.0。复现旧实验可显式设置 `relaxation=2.0`。
- 移除手动 `ti.init()`、`TaichiFieldManager` 和历史 Taichi 算子调用。
