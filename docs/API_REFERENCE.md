# CT API 与迁移

## 构造与执行

从 `tactomo.ct` 导入 `CTSimulator`。

`CTSimulator(geometry, *, layout=None, reconstruction=None, execution=None)` 是公开入口。参数化平行束和扇形束默认使用 FBP，参数化圆轨迹锥束默认使用 FDK。三种几何都可使用 OS-SART，理想螺旋和逐视角标定默认选择它。

| 参数 | 职责 |
| --- | --- |
| `geometry` | 扫描几何，定义体素、探测器和每帧采集时的射线 |
| `layout` | 固定图像和投影的轴顺序。2D 默认 `"BCHW"`，3D 必须指定 |
| `reconstruction` | `FBPConfig`、`FDKConfig`、`OSSARTConfig` 或 `CGLSConfig` |
| `execution` | `ExecutionConfig`，管理设备、输出和梯度 |

| 方法 | 用途 |
| --- | --- |
| `sim.project(x)`、`sim.simulate(x)` 或 `sim(x)` | Joseph 线积分投影 |
| `sim.adjoint(y)` | 离散投影矩阵的转置 |
| `sim.reconstruct(y)` | 使用配置的算法恢复图像或体数据。CGLS 可传入 `weights` |

带正则或非负约束的重建可将 `sim` 传给 [`tactomo.solvers.solve`](INVERSE_PROBLEMS.md)。优化源或探测器时调用 [`tactomo.ct.project_with_poses`](DIFFERENTIABLE_CT.md)，用张量传入当前位姿，几何对象提供固定网格和标称扫描尺寸。

使用固定参考图像拟合少量标定参数时，见 [`fit_ct_poses` 与 Huber 损失](CT_POSE_FIT.md)。读取大型测量时，见[磁盘迭代重建](STREAMING_DATA.md#从磁盘迭代重建)。

`sim.layout` 和 `sim.projection_layout` 给出相应的轴顺序，`sim.image_shape` 和 `sim.projection_shape` 给出不含批次和通道的形状。输入轴与声明不一致时会报错。批次和通道大小可变，每个通道独立计算。固定布局也适用于直接构造的投影模块。自行做预加权和滤波时，可以调用 `sim.projector.filtered_backproject(y)`。

CT 的 `measurement_layout` 和 `measurement_shape` 与投影属性一致。跨模态代码可直接读取 `image_spec`、`measurement_spec`，或用 `select_measurements(sim, indices, axis="A")` 生成只计算指定视角的线性算子。[张量契约](ARCHITECTURE.md#显式张量契约) · [重复采样与加权示例](OPERATORS.md)

| 几何 | 图像布局 | 投影布局 |
| --- | --- | --- |
| 平行束、扇形束 | `HW` / `BHW` / **`BCHW`（默认）** | `AU` / `BAU` / `BCAU` |
| 锥束 | `XYZ` / `BXYZ` / `BCXYZ` | `AUV` / `BAUV` / `BCAUV` |

`B` 为批次，`C` 为通道，`A` 为采集帧，`U/V` 为探测器坐标。`A` 轴按几何定义的顺序排列。2D 图像列与行分别对应 X 和 Y，锥束体数据最后三轴按 X、Y、Z 排列。

外部 PyTorch 连续场可使用 `ContinuousCTProjector`，直接对二维平行束或扇束的实测射线积分，也可在参考视野上求值生成图像。向 `project` 传入 `view_vectors` 可对世界坐标下的逐视角位姿求导。[二维连续场 CT](CT_CONTINUOUS.md)

### ExecutionConfig

训练时重复使用相同几何、采样和批次尺寸，可用 [`tactomo.acceleration.prepare`](ACCELERATION.md) 准备线性投影及其伴随。计划的设备和精度在准备时确定。

可选的 [`tactomo.acceleration.autotune(*, refresh=False)`](ACCELERATION.md#显式调优) 在给定的 CUDA 工作负载上比较启动参数，返回 `TuningResult` 记录列表。用代表性的非零数据运行一次，之后直接调用原算子或创建执行计划。

| 字段 | 默认值 | 行为 |
| --- | --- | --- |
| `device` | `None` | CUDA 可用时选 CUDA，否则选 CPU。也可显式指定 `"cpu"`、`"cuda"` 或 `"cuda:0"` |
| `output` | `"torch"` | `"torch"` 返回张量，`"numpy"` 返回主机 NumPy 数组 |
| `differentiable` | `False` | 启用对图像、体数据或投影值的一阶自动微分，需要 Torch 输出 |

`CTSimulator` 是 `torch.nn.Module`，可随模型 `.to(device)`。Torch 输出通常回到输入设备。FDK 可用 `output_device="compute"` 直接保留计算设备上的 Torch 结果，或用 `offload_output=True` 返回 CPU 数据。几何、布局、重建和执行设置应随实验配置保存。模型的 `state_dict` 保存模型状态。

投影、伴随和重建将调用方的输入当作只读数据，关闭梯度时也遵守这一约定。设备、数据类型和内存布局匹配时直接读取已有张量，转换时按需分配工作存储。滤波和反投影可以原地更新库内部的加权块、FFT 频谱和体积累加缓冲区。完整 FDK 会分配滤波后的投影张量，流式 FDK 只保留当前视角块。

开启梯度后，投影、伴随、FBP 和完整 FDK 支持 eager `torch.func.jvp`、`vjp` 和 `vmap`。需要编译 JVP 时，把 `torch.func.jvp` 写在传给 `torch.compile` 的函数内部，该用法已在 PyTorch 2.9 验证。PyTorch 2.4 支持 eager JVP 和常规反向编译。

### 几何与算法

- `ParallelBeamGeometry` 和 `FanBeamGeometry` 的 `image_size` 接受边长或 `(H, W)`。`pixel_size` 是物理像素边长。
- `ConeBeamGeometry` 接受 `volume_size=(X, Y, Z)`、`voxel_size=(dx, dy, dz)`、`detector_size=(U, V)` 和 `detector_spacing=(du, dv)`。
- 扇束、锥束的 `source_distance` 和 `detector_distance` 分别是源到旋转中心、旋转中心到探测器平面的距离。两者之和是源到探测器平面的距离。
- `angle_range` 使用弧度。`angle_endpoint` 指定数据是否包含末端角。用 `angles`、`angular_weights` 和 `scan_mode` 查看采样设置。短扫 FDK 的角范围需要覆盖探测器扇角。
- `SamplingValidator` 对上述参数化几何给出采样及探测器覆盖诊断。`checks["detector_coverage"]` 的 `status` 为 `full`、`partial` 或 `off_panel`，`view_status` 给出各视角的状态。
- `FBPConfig` 和 `FDKConfig` 的 `filter_type` 接受 `"ramp"`、`"shepp-logan"`、`"cosine"`、`"hamming"`、`"hann"` 或相应的 `FilterType`。
- `OSSARTConfig` 控制迭代次数、子集、松弛系数和灵敏度缓存。`tolerance=0` 使用固定迭代次数，`nonnegative=True` 每次子集更新后将衰减系数投影到非负范围。

### 带缺测掩膜的迭代重建

`CGLSConfig(max_iterations=..., tolerance=..., regularization=...)` 从零初值求解加权最小二乘 `||sqrt(W)(A x - y)||² + λ ||x||²`。`regularization` 对应 λ。CGLS 可用于平行束、扇束、锥束及逐视角几何，使用同一离散投影及匹配伴随。[CGLS 算法](https://web.stanford.edu/group/SOL/software/cgls/)

调用 `scanner.reconstruct(line_integrals, weights=weights)` 可传入可广播至投影布局的布尔掩膜或非负实数权重。权重为零的射线不参与数据拟合，缺测位置可用 `NaN` 标识。正权重位置须提供有限线积分。启用可微执行后可对有效投影数据反传，权重作为固定的测量配置。[缺测 CT 示例](../examples/masked_ct_rebin.py)

`tolerance` 是正规方程残差相对于初始值的阈值。训练时可设置 `checkpoint_interval`，按指定迭代间隔保存边界，并在普通 PyTorch eager 反传中重算对应迭代。

### 平行束与扇形束的逐视角标定

两种几何都可调用 `from_vectors(image_size, n_detectors, vectors, *, pixel_size=1.0, image_center=(0, 0), unit="mm")`。`vectors` 为 `(A,6)`，每一对数值是世界坐标 `(X,Y)`，X 和 Y 分别随图像列和行增加。

| 几何 | 每个采集帧的向量 |
| --- | --- |
| `ParallelBeamGeometry` | 平行射线方向、探测器中心、沿 U 增加一个探测单元的步长 |
| `FanBeamGeometry` | 点源位置、探测器中心、沿 U 增加一个探测单元的步长 |

两者都沿用 ASTRA 的 2D 向量格式。物理坐标、`pixel_size` 和 `image_center` 使用同一单位。`geometry.view_vectors` 可导出理想或标定几何，导入时按投影 `A` 轴的顺序排列。支持逐帧源或方向变化、探测器偏移与倾斜，以及不等间隔采样。标定轨迹可用匹配伴随做 OS-SART 或 CGLS。规则采样的平行束半圈或整圈、扇束整圈可经 [`as_parametric()` 验证](CT_ANALYTIC_CALIBRATION.md)后显式使用 FBP。[ASTRA 平面几何格式](https://astra-toolbox.com/docs/geom2d.html) · [实测接入](QUICKSTART.md#扇形束与平行束标定)

`FanBeamGeometry.from_projection_matrices(image_size, n_detectors, projection_matrices, ...)` 还接受 `(A,2,3)` 矩阵，把齐次世界 XY 映射到零基探测器像素坐标。提供 `source_to_detector` 或 `detector_u_spacing` 其中一项确定物理尺度，均可为共用标量或逐视角量。`image_center` 用来确定矩阵的采集方向。

### 同一锥束几何接入逐视角标定

| 构造方式 | 几何输入 |
| --- | --- |
| `ConeBeamGeometry(...)` | 设置圆轨迹距离、角范围、探测器间距及偏移。扫描等中心在 `volume_center` |
| `ConeBeamGeometry.from_helix(...)` | 从未折回的弧度范围及每圈轴向进给生成理想螺旋。旋转轴平行于世界 Z 轴，并经过 `volume_center` 的 XY 位置 |
| `ConeBeamGeometry.from_intrinsics(...)` | `intrinsics` 为共用的 `(3,3)` 或逐帧 `(A,3,3)` 内参。`world_to_source` 为从世界坐标到源坐标的 `[R\|t]`，支持 `(A,3,4)` 和齐次 `(A,4,4)`。源坐标正 Z 指向探测器 |
| `ConeBeamGeometry.from_projection_matrices(...)` | 逐帧 `(A,3,4)` 投影矩阵 `P`，将世界 XYZ 映射到探测器像素。以 `volume_center` 决定投影矩阵的朝向 |
| `ConeBeamGeometry.from_vectors(...)` | `(A,12)` 世界坐标表，顺序为源位置、面板中心、沿 U 前进一像素的向量、沿 V 前进一像素的向量 |

以上构造都返回 `ConeBeamGeometry`，都可通过 `geometry.view_vectors` 读取同一格式的向量表。内参和 `P` 以零基像素中心为单位，裁剪、合并或翻转探测器数据时需对几何使用相同坐标变换。矩阵导入提供 `source_to_detector` 或 `detector_u_spacing` 其中一项来确定面板的物理尺度。二者均可为共用标量或逐视角向量。`source_to_detector` 沿面板法向，`volume_center`、`voxel_size` 和物理探测器尺寸使用相同单位。向量表格式与 ASTRA `cone_vec` 相同。TacTomo 的 `(U,V)` 分别对应探测器列和行。[投影矩阵约定](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) · [ASTRA 向量格式](https://astra-toolbox.com/docs/geom3d.html#cone-vec)

逐视角几何用于投影、伴随、OS-SART、CGLS 和固定几何下的图像或投影梯度，支持非均匀采样、平板倾斜及源位置变化。通过[整圈圆轨迹验证](CT_ANALYTIC_CALIBRATION.md)的标定表可显式选择 FDK，原始投影与匹配伴随保留逐视角标定。螺旋轨迹可使用三维 OS-SART 或 CGLS。[实测数据接入示例](QUICKSTART.md#使用逐视角标定)

### 理想螺旋的采集参数

`from_helix(volume_size, n_angles, detector_size, *, detector_spacing, source_distance, detector_distance, axial_travel_per_turn, ...)` 按采集顺序生成平板锥束视角。`angle_range` 使用连续弧度，可跨多圈或递减。`angle_endpoint` 默认 `False`，仅在数据包含结束角时用 `True`。

`axial_travel_per_turn` 是源相对于物体每转一圈的有符号轴向位移，单位与 `voxel_size` 相同。以世界坐标为准，正值沿 +Z，对两种旋转方向均相同。`start_z` 可指定首帧源的绝对 Z 坐标。省略时，首末实际采样的 Z 坐标关于 `volume_center[2]` 居中。源和探测器在轴向同步平移，面板 `detector_offset` 仍按 `(U,V)` 给定。[螺旋 CT 示例](QUICKSTART.md#螺旋-ct-重建)

## 大体积 FDK

需要分层交付或分配到多卡时，使用 `tactomo.ct.iter_fdk(scanner, projections, *, devices=None, slab_depth=None, workspace_bytes=None, output_device="cpu")`，依次得到 Z 轴切片和相应张量。[逐层写盘与预算](SCALING.md#fdk-逐层输出) · [测量与反传对照](../benchmark_results/fdk_streamed_fusion.md)

`iter_fdk` 接受 [`tactomo.BlockSource`](STREAMING_DATA.md) 文件输入，固定 CPU 输入可用[异步预取](FDK_PIPELINE.md)。给定上游体积梯度，`tactomo.ct.iter_fdk_adjoint(scanner, volume, *, devices=None, view_chunk_size=None, slab_depth=None, workspace_bytes=None, output_device="cpu")` 逐组返回视角切片及对应输入梯度。

| 字段 | 行为 |
| --- | --- |
| `memory_mode="auto"` | 结合当前设备内存和数据位置选择完整路径或分块路径。大型 CPU 投影在合适的工作区内可直接走流式 |
| `memory_mode="full"` | 使用完整中间投影和输出体积，FFT 工作区仍可按视角分块 |
| `memory_mode="stream"` | 按视角和体积薄层调度，CPU 上的输入按块传到 GPU |
| `offload_output=True` | 使用分块路径，把完成的体积薄层保存到 CPU |
| `output_device="compute"` | 返回计算设备上的 Torch 体积。默认 `"input"` 沿用输入放置规则 |
| `workspace_bytes` | 分块工作区目标，默认 128 MiB。调用方持有的张量、最终输出和运行库开销单独占用内存 |

设备内存有限时，可将投影留在 CPU 并打开 `offload_output`，使完整投影和完整重建体积都留在主机。输出需要交给 CUDA 网络时，可改用 `output_device="compute"`。此时流式 FDK 可直接向最终体积累加，工作区无需再为输出体积薄层准备设备缓冲。工作区仍需容纳一个探测器视角和一行 FFT。使用异地输出或流式反传时还需容纳一个 XY 切片。NumPy 输出留在主机，不能与 `output_device="compute"` 同时设置。

投影端 `project()` 使用常规原生投影路径。完整 FDK 路径支持 `torch.compile(fullgraph=True)`，编译时 `auto` 也走完整路径。需要分块时使用 eager，流式 FDK 和 OS-SART 均支持 eager 一阶梯度。几何参数固定。CUDA 离散伴随和解析反投影的转置包含浮点原子累加，PyTorch 严格确定性模式下会报错，`warn_only=True` 时提示后执行。

非负 OS-SART 可通过 `OSSARTConfig(activity_cache_bytes=...)` 限制保存截断状态的 CUDA 内存，默认 32 MiB。设为 0 时，所有已打包的截断状态保存到主机。该设置控制用来反传的掩码，峰值还包括投影、灵敏度和当前迭代的设备工作区。`sensitivity_cache_bytes` 单独控制缓存的子集列归一化。OS-SART 的二阶反传使用本次前向的局部雅可比及其转置，只保留当前更新的浮点中间量。[训练与显存基准](DEVELOPMENT_GUIDE.md#os-sart-训练内存)

CUDA 计算、CPU 输出时，FDK 按预计传输量选择循环顺序。适合的扫描让每个 Z 薄层在 GPU 上完成所有视角的累加，并按几何只上传该层所需的探测器 V 列。完成的薄层一次写回 CPU，无需额外保存完整的滤波投影。[大体积重建基准](DEVELOPMENT_GUIDE.md#c-臂短扫规模基准)

## 从旧版迁移

CT 的几何、投影器、重建配置和校正工具从 `tactomo.ct` 导入。共用的 `ExecutionConfig` 继续从 `tactomo` 导入。包内的 CT 模块路径迁到 `tactomo.ct.*`。

| 旧用法 | 新用法 |
| --- | --- |
| `CTSimulator(geometry, config=cfg)` 或把配置作为位置参数传入 | `CTSimulator(geometry, reconstruction=cfg)` |
| 构造时传 `device`、`backend`、`grad_enabled`、`inplace` | 使用 `execution=ExecutionConfig(device=..., output=..., differentiable=...)`。输入只读，省略旧的 `inplace` |
| `ExecutionConfig(copy_input=...)` | 移除该参数。需要独立存储时，传入 `tensor.clone()` 或 `array.copy()` |
| 根据输入的秩判断批次和通道 | 构造时指定 `layout`。旧单张 2D 图像用 `"HW"`，旧单个 3D 体数据用 `"XYZ"` |
| `forward_project(x)` | `project(x)` |
| `backward_project(y)` | 离散伴随用 `adjoint(y)`，完整解析重建用 `reconstruct(y)` |
| `fbp(y)` | `reconstruct(y)` |
| `full_pipeline(x)`、`print_timing()` | 分别调用 `y = sim.project(x)` 与 `sim.reconstruct(y)`。CUDA 计时可使用当前流上的 CUDA event |

- 旧版默认包含 180° 终点的平行束数据使用 `angle_endpoint=True`。
- OS-SART 默认松弛系数为 1.0。复现旧实验可显式设置 `relaxation=2.0`。
- 移除手动 `ti.init()`、`TaichiFieldManager` 和历史 Taichi 算子调用。
