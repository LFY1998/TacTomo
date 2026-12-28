# 从磁盘按块读取测量和梯度

当完整测量放不进内存，先确定需要保留什么结果。以下接口都支持 CPU 和 CUDA。多卡时用同一进程可见的设备列表。

| 需要的结果 | 入口 | 仍需保留 |
| --- | --- | --- |
| 迭代正则重建 | [`solve`、`cgls`、`ridge`](#从磁盘迭代重建) | 图像、图像域迭代状态和当前测量块 |
| 匹配伴随得到的整张图像 | `partition(...).adjoint(source)` | 原系统设备上的图像 |
| 固定测量的数据一致性损失及图像梯度 | `partition(...).data_loss(x, source, weights=mask)` | 输入图像、各卡局部累加量和最终图像梯度 |
| 圆轨迹 FDK 重建的逐层结果 | `iter_fdk(scanner, source)` | 每卡当前 Z 块、滤波缓冲和预取 |
| 给定体积梯度后，求 FDK 输入梯度 | `iter_fdk_adjoint(scanner, volume_gradient)` | 每卡当前视角块、Z 块和滤波缓冲 |

## 文件和布局

`BlockSource.from_array(array)` 接受 CPU 固定张量、NumPy 数组、内存映射及具有 `shape`、`dtype`、切片功能的数据集。创建时只读元数据。原始计数应先校准为算子所需的测量量，例如 CT 线积分。按需校准可以放入读回调。

```python
import numpy as np
import torch
from tactomo import BlockSource

data = np.load("line_integrals.npy", mmap_mode="r")
source = BlockSource.from_array(data)
# 自定义读法。key 是与原数组同秩的索引元组。
source = BlockSource(data.shape, lambda key: data[key], dtype=torch.float32)
```

回调接收非负整数和步长为 1 的切片，返回对应形状、同一轴序的密集 CPU 张量或 NumPy 数组。整数索引会消去该轴。每个数据源串行调用回调，返回的存储在消费者使用期间必须保持有效。不要复用仍在传输的读缓冲。只读数组、非本机字节序或负步长会在当前块转换。文件需保持打开，内容和标定应保持不变，直至迭代关闭和所有梯度计算完成。重复读取必须返回相同值。

布局由扫描器声明，例如 `HW` 对应 `AU`，`BCXYZ` 对应 `BCAUV`。源的形状必须包含声明的所有轴。选择文件分块和压缩方式时，应考虑实际读取的轴。沿 A 顺序访问与在每帧中截取 V 窗口，对磁盘布局的要求不同。

## 用固定测量训练外部模型

下例读取形状为 `(180, 256)` 的线积分及同形状的有效掩码，按视角计算一次梯度。可以把 `x` 换成网络的输出。只有一台 GPU 时只使用一台，没有 CUDA 时使用 CPU。

```python
import numpy as np
import torch
from tactomo import BlockSource, ExecutionConfig
from tactomo.acceleration import partition
from tactomo.ct import CTSimulator, FanBeamGeometry

devices = [f"cuda:{i}" for i in range(min(2, torch.cuda.device_count()))] or ["cpu"]
scanner = CTSimulator(
    FanBeamGeometry(128, 180, 256, 300, 200), layout="HW",
    execution=ExecutionConfig(device="cpu", differentiable=True),
)
op = partition(scanner, axis="A", devices=devices, chunk_size=15, workspace_bytes=128 << 20)
source = BlockSource.from_array(np.load("line_integrals.npy", mmap_mode="r"))
mask = BlockSource.from_array(np.load("valid.npy", mmap_mode="r"))
x = torch.zeros(scanner.image_shape, device=devices[0], requires_grad=True)
loss = op.data_loss(x, source, weights=mask)
loss.backward()
print(loss.item(), x.grad.norm().item())
```

`data_loss` 返回实标量 $\tfrac12\sum_j w_j |(Ax)_j-y_j|^2$，包括所有独立样本。观测值形状要与预测完全一致。可广播的实权重必须有限且非负，零权重屏蔽缺测位置的 NaN。观测与权重可为固定张量、数组或 `BlockSource`，省略权重等价于全 1。需要对测量本身求导时，使用完整张量上的损失或[展开求解](INVERSE_PROBLEMS.md)。

- 在需要图像梯度时，逐块完成预测、残差和匹配伴随。每块观测只读一次，普通反传复用已累加的梯度。每次调用末尾有一次有效性检查。使用 `torch.no_grad()` 且没有前向导数时，省去伴随计算。
- 图像梯度为 $A^*W(Ax-y)$。Hessian 作用在方向 $v$ 上得到 $A^*WAv$，只会重新使用权重和系统。支持实数和复数系统。用 `torch.func.jvp(torch.func.grad(fn), (x,), (v,))` 可避免组装 Hessian。对同一份固定观测使用 `vmap` 映射不同图像时逐项求值。大量独立采集应使用声明的批次轴。
- CT 可按 A 分块，非笛卡尔 MRI 可按 N 分块，其他固定线性系统可按独立批次分块。按采集轴分块时，每张计算卡仍要能容纳完整图像。数据项单独估算预测、残差、权重及伴随缓冲，实际分块可能小于 `op.plan()` 的普通前向估计。调用者的张量、最终结果、标定、算子内部临时量及缓存另计。
- 用 `iter_forward` 生成测量时，可逐块写入另一文件。

## 从磁盘迭代重建

沿用前面的扫描器、设备列表、观测和掩码。将 `BlockSource` 作为测量传给分块系统后，固定观测不需要常驻内存。普通张量仍走原来的迭代路径。

```python
from tactomo.solvers import PDHG, TV, WeightedLeastSquares, cgls, solve

op = partition(scanner, axis="A", devices=devices, chunk_size=15,
               workspace_bytes=128 << 20, prefetch=True)
image, report = solve(
    op, source, algorithm=PDHG(iterations=40, nonnegative=True),
    regularizer=TV(weight=0.5), fidelity=WeightedLeastSquares(mask),
    return_info=True,
)
baseline = cgls(op, source, weights=mask, max_iterations=8, regularization=0.1)
print(report.objective, image.shape, baseline.shape)
```

| 路径 | 观测读取次数 | 可求导的输入 |
| --- | ---: | --- |
| `solve` 的 TV-PDHG、L1-PDHG、FISTA 或无正则加权最小二乘 | 1，返回诊断时再读 1 次 | 初始图像 |
| `cgls` 与固定二次正则 | 1 | 文件和算子均固定，无可训练输入 |
| [`ridge` 隐式求解](IMPLICIT_RIDGE.md) | 1 | 图像先验和正则系数 |

测量按块归约为 $b=A^*Wy$。后续通过分块前向和匹配伴随计算 $H v=A^*WAv$，不构造正规矩阵。FISTA 使用 $Hx-b$。PDHG 的二次数据项对偶更新是标量加权和，可直接维护经 $A^*\sqrt W$ 投影到图像空间的对偶变量。TV 对偶变量仍按空间方向保存。返回最终目标值时直接在测量域再累加一次残差平方，以免两个大数相减损失精度。幂迭代、自动调整步长、分段重算和反向传播均不再次访问观测。非线性的 [Poisson 对偶更新](POISSON_SOLVER.md)仍需常驻观测。

文件版 CGLS 使用图像空间共轭梯度，报告重新计算的相对正规残差。不同的有限精度递推会在病态问题中产生差异。算子增益和权重相乘后必须能以系统精度表示，极端量纲应先缩放。各路径都要容纳完整图像及若干图像大小的状态。它们随原系统的 `device` 放置，结果也返回这个设备。跨设备交换的是图像或批次块。保留选择 CPU 作为原系统设备的能力，减少 GPU 状态占用时会增加传输。

### 预取、掩码与生命周期

- `partition(..., prefetch=True)` 对按块伴随、`data_loss` 和上述求解器的文件输入启用一个后台读取线程，按计划顺序提前读一块。CPU 和单卡、多卡均可使用。要求读回调能在后台线程访问同一文件。只有一个块时在主线程读取。回调异常会传给调用者，未结束的读取在退出前收尾。
- CUDA 路径对不超过 64 MiB 的单个输入块尝试页锁定暂存。在匹配类型的 NumPy 数据上，直接将只读窗口复制到暂存区，随后异步上传。无法锁页或块过大时走普通复制。前一轮传输完成后才继续提交同卡传输。主机占用还包括预取块、读取器内部缓冲和文件缓存。小块、快存储或主机带宽紧张时，预取可能更慢，默认关闭。
- 文件权重按其实际形状保存，支持广播。首次求解读入时，如果转换后不超过 8 MiB、且有预算时不超过每卡工作区的 1/16 并能与计划块共存，会将权重暂存到第一台计算设备。在同一求解和对应求导中复用。否则按需重读权重，包括反传和幂迭代。此优化仅作用于迭代求解。每次独立求解都会重新加载权重，避免跨采集复用。
- 图像、原始数据、读回调的文件、设备标定和权重在求解及反传结束前均须保持有效和不变。保存求解结果时，保留扫描配置和数据来源，重新创建执行计划。

[实测 2DeteCT 的读块次数、梯度、耗时及显存报告](../benchmark_results/streamed_training.md)

## 大体积 FDK 的转置

记圆轨迹 FDK 为 $F$，重建 $x=Fy$。从上游得到体积梯度 $g=\partial L/\partial x$ 后，利用 $F^*g$ 计算线积分梯度。其权重和滤波与 FDK 配对。物理线积分使用 `scanner.project`，其匹配伴随是 `scanner.adjoint`。

```python
import numpy as np
from tactomo import BlockSource
from tactomo.ct import iter_fdk_adjoint

# scanner 为采用 XYZ 布局、Torch 输出的 FDK 扫描器
g = BlockSource.from_array(np.load("volume_gradient.npy", mmap_mode="r"))
out = np.lib.format.open_memmap(
    "projection_gradient.npy", mode="w+", dtype=np.float32, shape=scanner.projection_shape,
)
for views, block in iter_fdk_adjoint(
    scanner, g, devices=devices, view_chunk_size=16, slab_depth=32,
    workspace_bytes=256 << 20,
):
    out[views] = block.numpy()
    del block
out.flush()
```

每组视角会访问所有相关 Z 块，最后做一次转置滤波，按采集顺序返回 `(slice, tensor)`。输出保留批次和通道，最后三轴为 AUV。带前导轴的文件用 `out[..., views, :, :]` 写入。默认输出在 CPU，指定 `output_device` 可在 GPU 消费。减小视角组会增加体积重读次数。组大小和深度都是上限，实际分块还受预算及设备可用量限制。至少需要容纳一个视角及最小工作区。

文件数据源为只读常量。这种显式转置适合上游梯度也分块保存的场景。若传入需要梯度的张量，`iter_fdk` 的单个输出块反传仍会分配完整的投影梯度，`iter_fdk_adjoint` 的单块反传则要分配完整的体积梯度。两者均限一阶。CUDA 散射涉及浮点原子累加，结果可能有舍入差异。

[分块与多 GPU](SCALING.md) · [异步 FDK 的缓冲和生命周期](FDK_PIPELINE.md) · [18.75 GiB 投影测试及实测数据](../benchmark_results/inverse_platform.md)
