# 分块、多 GPU 和重复重建

| 使用场景 | 接口 | 主要占用 |
| --- | --- | --- |
| 已有完整图像，需要分批生成测量 | `partition(...).iter_forward(x)` | 输入和当前一轮的测量块 |
| 需要完整测量、匹配伴随或 CGLS | `partition(...)` 作为线性系统 | 输入、输出及各卡工作张量 |
| FDK 输入或输出过大 | [`iter_fdk(scanner, source)`](FDK_PIPELINE.md) | 每卡当前 Z 块、预取与滤波缓冲 |
| 需要从体积梯度求 FDK 输入梯度 | [`iter_fdk_adjoint(scanner, g)`](STREAMING_DATA.md#大体积-fdk-的转置) | 按视角组返回，每组遍历所有 Z 块 |
| 固定观测无法常驻内存 | [`partition(...).data_loss(x, source)`](STREAMING_DATA.md) | 图像和每卡的局部梯度及测量块 |
| 从磁盘测量反复迭代 | [`solve`、`cgls` 和 `ridge`](STREAMING_DATA.md#从磁盘迭代重建) | 每卡图像及临时测量块，原系统设备上的迭代状态 |
| 固定采集、固定权重，多次解不同数据 | `prepare_cgls(system, ...)` | 采集快照、静态输入输出和可复用的图内存池 |

## 选择轴和设备

```python
import torch
from tactomo import ExecutionConfig
from tactomo.acceleration import partition
from tactomo.ct import CTSimulator, FanBeamGeometry

scanner = CTSimulator(
    FanBeamGeometry(128, 180, 256, 300, 200), layout="BHW",
    execution=ExecutionConfig(device="cpu", differentiable=True),
)
devices = [f"cuda:{i}" for i in range(min(2, torch.cuda.device_count()))] or ["cpu"]
op = partition(scanner, axis="A", devices=devices, chunk_size=45, workspace_bytes=128 << 20)
x = torch.randn(3, 128, 128, requires_grad=True)
print(op.plan((3,)))
y = op(x)
gradient, = torch.autograd.grad(y.square().sum() / 2, x)
torch.testing.assert_close(gradient, op.adjoint(y.detach()), rtol=1e-4, atol=1e-4)

with torch.no_grad():
    for views, block in op.iter_forward(x):
        print(views, block.shape)
```

- `axis` 对应 `measurement_spec.layout` 中的一个字母。所有固定线性系统都可沿声明的独立轴分块，例如 `B` 或 `C`。CT 还可按视角 `A`，非笛卡尔 MRI 可按采样点 `N`。后两者只算当前测量行，转置按原顺序把各块图像相加。线圈轴属于采集模型，不能代替独立通道。
- 读取固定文件时可指定 `prefetch=True`。它会在一个后台线程提前读取一块。请先测量完整训练耗时，参见[文件吞吐量和缓存对照](../benchmark_results/streamed_training.md)。
- 显式指定一台 CPU 或同一进程可见的一组不同 CUDA 卡。省略时只用系统当前设备。每台设备持有固定标定的副本。更换设备或标定后重建计划。保存原系统及配置，不序列化计划。一次调用按设备顺序轮流分配连续块，每轮至多每卡一个块，保持采集顺序。不同设备的数据传输、主机同步和最后的求和会影响速度。
- 输入张量可以留在 CPU，输出跟随输入设备。NumPy 输入的输出在源系统设备上。若希望连续消费测量，使用 `iter_forward`，不要把所有块放进列表。组装后的 `op(x)` 和 `op.adjoint(y)` 支持匹配的反向、JVP 和高阶梯度。源系统须启用 `differentiable=True`。一般的浮点归约顺序变化会带来微小差异。
- `plan(batch_shape, dtype=...)` 只传独立轴的尺寸，返回 `PartitionPlan`。遍历它可查看预期分配的设备和切片。`chunk_size` 是上限。每次调用还会按输入形状和即时可用量重新计算块大小。
- 新模态支持按采集轴直接计算时，在具体类声明 `partition_axes` 并实现 `_apply_selection` 的两个方向。未声明的轴会报错，避免退化为先算全部再截取。参见[分块与梯度测试](../tests/test_partitioned.py)。

## 显存预算

多卡沿用最小的每卡预算。CUDA 估算采用驱动空闲量加上当前 PyTorch 缓存中未被活跃张量使用的部分。PyTorch 提供进程分配比例查询时，再按该进程剩余额度取小值，留出 25% 余量。用户显式的 `workspace_bytes` 只能收紧这个估算。CPU 没有显式预算时按块数和大小设置执行。

`partition` 估算每卡当前输入和输出张量的字节数。按采集轴切分时，每卡要能容纳整张图像。调用者保留的张量、组装结果、标定表、内核暂存、梯度和分配器碎片另计。预算放不下最小块会报错。其他进程随时可能申请内存，计划无法保证不会发生 OOM。使用 CGLS 时，迭代向量驻留在源系统设备，按需将源系统放到 CPU。

## FDK 逐层输出

```python
from tactomo.ct import iter_fdk

# scanner 使用 XYZ 布局，output 可为 np.lib.format.open_memmap 创建的数组。
with torch.no_grad():
    for z, slab in iter_fdk(scanner, projections, devices=devices,
                            slab_depth=16, workspace_bytes=256 << 20):
        output[..., z] = slab.numpy()
```

直接运行 [stream_fdk.py](../examples/stream_fdk.py) 可生成并校验小体积。传入的扫描器需要使用 `FDKConfig` 和 Torch 输出。通过[规则圆轨迹验证](CT_ANALYTIC_CALIBRATION.md)的标定表也可使用。返回 `(slice, tensor)`，最后一维是 Z，保留声明的批次及通道。默认结果在 CPU，指定 `output_device="cuda:0"` 可直接在 GPU 上处理。消费后及时释放，后续计算不会覆写已返回的块。

`iter_fdk` 始终按 Z 遍历，默认继承 FDK 工作区大小。自动深度以每卡预算和设备数为界，显存充足时单块可覆盖整个体积。预算包含该卡当前薄层、权重和分组滤波临时张量，另需存放原始测量、角度表和调用者保留的结果。较小的 `slab_depth` 能给多视角滤波留出更多空间，但重叠的探测器窗口需要重复处理。分层梯度采用一阶转置，每次反传仍需完整投影梯度。需要完整输出时，优先使用[普通 FDK 的自动调度](API_REFERENCE.md#大体积-fdk)。

固定 CPU 输入和 CPU 输出的大任务可自动启用[异步传输和双卡预取](FDK_PIPELINE.md)。原始测量也可通过 `BlockSource` 按窗口读取，避免完整输入常驻内存。显式调用 `iter_fdk_adjoint` 可逐块交付投影梯度。

## 重复运行 CGLS

```python
from tactomo.acceleration import prepare_cgls

with prepare_cgls(scanner, batch_shape=(3,), max_iterations=4, regularization=0.25) as solve:
    print(solve.backend, solve.reason)
    image = solve(y.detach())
    next_image = solve(0.5 * y.detach())
```

此例沿用首段的二维 `BHW` 扫描器。CPU 自动走常规求解。希望在 GPU 上重放时，先把源系统移到对应 GPU，再创建计划。不要在迭代中反复创建计划。传入的 `weights` 在创建时复制，零权重允许缺失观测。批次、权重、精度、容差、正则项和迭代次数上限均固定。动态权重或每图诊断可用 [cgls](SOLVERS.md)。

CUDA Graph 重放全部迭代，收敛的样本停止更新。一次同步读取输入有效性、量级和结果状态。极端量级重新执行带缩放保护的求解。需要梯度的测量或前向自动微分走同一套常规迭代，支持 `checkpoint_interval`。不支持捕获或图缓冲不足时 `backend="auto"` 可退回常规执行，`backend="cuda_graph"` 则显式报错。图内存池可能使预留显存增加，退出上下文后由 PyTorch 分配器管理。

对固定实测值的图像域优化，还可参考 [CUDA Graph 训练示例](../examples/graph_ct_training.py)。示例捕获投影、均方误差和图像梯度，固定单流、几何、数据和形状，Adam 在图外更新。更换测量需重新捕获。需要高阶梯度或每轮随机抽取新射线时，使用[常规训练](../examples/prepared_training.py)或[连续场投影](CT_CONTINUOUS.md)。

[同卡性能、内存和数值对照](../benchmark_results/scale_runtime.md)
