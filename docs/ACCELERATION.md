# CUDA 调优与固定采集执行计划

默认调用直接执行。二维 CT 根据图像大小、射线数和显卡资源选择实现，FDK 可自动启用融合滤波。首次使用 CUDA 模块时会[即时编译](PACKAGING.md)，后续可复用编译结果。可按任务选择以下工具。

- `autotune()` 在代表性输入上计时，保存合适的内核启动参数。适合重复使用同一批次和尺寸时评估不同 GPU 的配置。
- `prepare(system)` 为固定线性系统保存标定快照，适合减少训练或迭代中的重复调度开销。计划支持 CPU 和 CUDA。
- [`prepare_cgls(system)`](SCALING.md#重复运行-cgls) 为固定几何和权重复用整个求解过程。
- [`partition(system, axis=...)`](SCALING.md#选择轴和设备) 按独立样本或指定采集轴分块，可分发给多台 GPU。

二维投影、逐视角标定、偏移焦点和 FBP 可分别预热。FDK 融合滤波也按实际需要的 FFT 长度编译。只训练常规二维投影时，使用 `python -m tactomo.acceleration --warmup ct/planar_regular` 即可。[可选模块及预热命令](PACKAGING.md#在新机器上运行) · [首次调用与稀疏角实测](../benchmark_results/startup_and_sparse.md)

## 显式调优

先在即将使用的 GPU 上准备一份有代表性的输入和伴随探针。下面的 `scanner`、`image`、`probe` 见[完整示例](../examples/autotune_ct.py)。

```python
from tactomo.acceleration import autotune, prepare

with autotune() as results:
    projection = scanner(image)
    gradient = scanner.adjoint(probe)

for item in results:
    print(item.kernel, item.shape, item.device, item.configuration, item.source)
    print(item.timings_ms)

with prepare(scanner) as plan:
    prediction = plan(image)
```

`autotune(*, refresh=False)` 返回上下文管理器。进入后得到 `list[TuningResult]`，每种算子、设备、形状和候选集合只记录一次。后续调用原算子也会沿用选择。无需保持上下文打开。全零的伴随输入会跳过部分计算，建议使用真实数据或随机探针。避免与其他任务争用同一 GPU。

| 字段 | 含义 |
| --- | --- |
| `kernel`、`shape`、`device` | 启动的算子和方向、内部批次和维度、实际计算设备 |
| `configuration` | 选中的启动参数。二维 CT 的 `threads` 为线程数，`rows`、`views` 为每块处理的条带厚度和视角数，0 表示不分条带。 |
| `source` | `measured` 表示完成实测并写盘，`memory` 表示只保留在进程中，`cache` 表示复用内存或磁盘选择。 |
| `timings_ms` | 实测时为若干对配置与毫秒中位数，复用时为空。计时区间只覆盖候选操作，包括需要的清零，不代表一次完整 API 调用。 |

目前会比较满足条件的二维 CT 正投影和匹配伴随、完整 FDK 的反投影、OCT 标定 FFT 的重采样和转置。小输入、CPU、只有一种实现的路径以及捕获期间跳过计时，记录可以为空。FDK 可在上下文内调用 `scanner.reconstruct(data)`，流式重建沿用显存预算和分块策略。

**调优只需在训练前运行。** 每种候选先预热，再轮换顺序测量五轮，最后同步当前流。最快候选的中位耗时须比硬件默认方案低超过 8% 才会改选。测量只重用算子内部的私有输出。作用域内临时关闭 PyTorch 反向传播的多线程调度，让 `backward()` 也能参与调优，退出时恢复原设置。请将训练循环、优化器和图捕获放在作用域外。CUDA Graph 记录启动参数，重新调优后需重新创建计划才能改变已捕获的执行方式。

正常调用不会主动试跑候选。进程内保留最近 256 种选择或未命中记录。磁盘缓存位于 `$TACTOMO_CACHE_DIR/tuning`，默认 `~/.cache/tactomo/tuning`，也遵循 `XDG_CACHE_HOME`。缓存按 GPU 型号、计算能力、SM 数、PyTorch 与其 CUDA 版本、后端设置、源码、编译选项、算子、形状和候选配置区分。每个文件只写一个候选序号。缓存损坏或序号越界时忽略。标定数值和测量内容不参与键计算，数据分布或运行环境明显变化时可用 `autotune(refresh=True)` 重新测量。

```bash
python examples/autotune_ct.py --device cuda --refresh
python examples/autotune_ct.py --device cuda
python examples/prepared_training.py --device cuda --dense --backend cuda_graph
```

[同卡性能与精度报告](../benchmark_results/adaptive_runtime.md)区分即时编译、稳态、训练和峰值显存，包含稀疏采集和大体积的实测边界。

## 使用固定采集计划

当几何、标定、采样索引和批次尺寸保持不变，图像或测量每次变化时，可以在循环外调用一次 `tactomo.acceleration.prepare`。计划提供线性前向和匹配伴随，也能直接传给 [CGLS](SOLVERS.md)。已有系统的调用方式保持不变。

适合反复调用小算子的任务，例如稀疏 CT 数据一致性训练和径向 MRI 迭代重建。每步重新抽取不同射线、改变几何或只计算一两次时，通常直接调用原系统更合适。[L40 对照结果](../benchmark_results/prepared_performance.md)给出了准备时间、调用次数和显存测量。

## 固定视角训练

```python
import torch
from tactomo import ExecutionConfig
from tactomo.acceleration import prepare
from tactomo.ct import CTSimulator, FanBeamGeometry
from tactomo.operators import select_measurements
from tactomo.solvers import cgls

device = "cuda" if torch.cuda.is_available() else "cpu"
scanner = CTSimulator(
    FanBeamGeometry(64, 120, 128, 120.0, 80.0, detector_spacing=1.2),
    layout="HW", execution=ExecutionConfig(device=device, differentiable=True),
)
views = select_measurements(scanner, range(0, 120, 4), axis="A")
target = torch.zeros(64, 64, device=device)
target[12:35, 17:52] = 1
measured = views.transform_measurements(scanner(target))

with prepare(views) as plan:
    print(plan.backend, plan.reason, plan.dtype)
    image = torch.nn.Parameter(torch.zeros_like(target))
    optimizer = torch.optim.Adam([image], lr=0.025)
    for _ in range(10):
        optimizer.zero_grad(set_to_none=True)
        loss = (plan(image) - measured).square().mean()
        loss.backward()
        optimizer.step()
    gradient = plan.adjoint(plan(image.detach()) - measured)
    estimate = cgls(plan, measured, regularization=0.01, max_iterations=4)
    assert gradient.shape == estimate.shape == image.shape
```

[卷积网络示例](../examples/prepared_training.py)将预测图像交给计划，保留损失到网络权重的梯度。计划只捕获线性算子及其伴随。网络、损失、优化器和求解器的控制逻辑在计划外执行。启用 CGLS 分段重算时，计划应保持打开直至反传完成。

## API

`prepare(system, *, batch_shape=None, dtype=None, backend="auto") -> PreparedSystem`

| 参数 | 约定 |
| --- | --- |
| `system` | 已经放在计算设备上的固定 `TensorLinearSystem`，`output="torch"`。先组合采样、增益和其他线性阶段，再准备最终系统。 |
| `batch_shape` | 每个独立批次轴对应一个正整数。默认每轴长度为 1。`HW` 对应 `()`，`BCHW` 可用 `(4, 1)`。MRI 的线圈维和 CT 的视角维属于单个样本。 |
| `dtype` | 用于选择计算精度的输入类型，默认 `torch.float32`。支持 float32、float64、complex64、complex128。最终类型由系统的 `compute_dtype` 决定，例如 CT 固定 float32，MRI 可由双精度标定提升到 complex128。所有后续输入都转成 `plan.dtype`，需要双精度时应在准备阶段指定。 |
| `backend="auto"` | 对已声明支持的 CUDA 系统尝试捕获。CPU、未声明支持的系统、启用确定性算法、图缓冲区显存不足或捕获受限时使用常规执行。不会根据任务大小预测加速比。 |
| `backend="cuda_graph"` | 强制捕获，无法满足条件时抛出异常。可用来检查训练环境。 |
| `backend="eager"` | 使用同样的固定批次、精度和标定快照，每次调用普通算子。 |

- `plan(image)` 和 `plan.simulate(image)` 执行前向，`plan.adjoint(data)` 执行实数转置或复数 Hermitian 伴随。张量结果回到输入设备，NumPy 输入返回计算设备上的张量。建议输入常驻计算设备。每次重放返回独立结果。
- `plan.backend` 给出实际执行方式，`plan.reason` 记录选用常规执行的原因，使用 CUDA Graph 时为 `None`。还可查看 `batch_shape`、`device`、`dtype`、`image_spec`、`measurement_spec` 和 `closed`。
- `plan.close()` 等待本计划已经提交的工作，释放快照和重放缓冲区。允许重复关闭。优先使用 `with`。计划关闭后不能继续调用，未完成的图反传也不能重放。
- 计划持有原系统的独立副本。修改原系统的掩膜、轨迹、线圈、标定或设备不会影响已经准备的计划。需要更新时用修改后的原系统重新准备。检查点保存原系统和外部网络，计划属于当前进程，不可序列化或直接迁移。请在每个训练进程选好设备后再准备。

## 资源与使用边界

CUDA 上复用每张卡的预热流，串行准备两张独立的图。前向和伴随可以交替或连续执行。重放使用调用方当前流，同一计划的多线程和多流访问由锁及 CUDA 事件排序，保护固定地址。调用方仍需保证输入写入和消费之间的流依赖。多个计划各自保留缓冲区，显存开销会相加。

关闭计划会释放活跃分配，PyTorch 仍可能保留已空闲的图内存池。反复创建计划会使 `memory_reserved()` 增长。库不主动调用全局 `empty_cache()`。准备时还要容纳标定副本，例如 PET 和 SPECT 的稀疏矩阵。若连快照都无法分配，请直接使用原系统。首次 CUDA 编译和 FFT 初始化应与稳定运行分开计时。

保持确定性设置不变。在 `torch.compile` 或已有的外层 CUDA Graph 中使用原算子。计划面向常规 PyTorch 训练，输入梯度须在原系统上开启 `differentiable=True`。固定系统不能包含需梯度的参数或缓冲区。将需要学习的模块放在计划外，模块钩子应注册到准备后的计划上。非线性计数模型、FBP、FDK 和专用重建仍通过原系统调用。

## 自定义系统与验证

自定义线性系统默认走常规路径。确定前向和匹配伴随仅依赖固定标定与当前输入、能够深拷贝并满足 CUDA 捕获条件时，可在具体类上显式声明 `supports_cuda_graph = True`。每个子类需重新声明。避免在捕获范围内读取设备标量、使用数据相关的 Python 分支或修改内部状态。所有组合阶段都需要支持捕获。

可用 [`check_linear_system(plan, batch_shape=plan.batch_shape)`](OPERATOR_VALIDATION.md) 检查线性、批次、伴随和梯度。以下脚本对比六种模态上的预测、伴随、缺测重建与反向传播。

```bash
python benchmark_results/validate_prepared_systems.py --device cpu
python benchmark_results/validate_prepared_systems.py --device cuda --backend cuda_graph
python examples/prepared_training.py --device cuda --backend cuda_graph
```
