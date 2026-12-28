# 跨模态加权最小二乘重建

从固定文件求解时可直接使用 [`cgls(partition(...), source)`](STREAMING_DATA.md#从磁盘迭代重建)。以神经网络输出作为二次先验中心并求导时，使用 [`ridge`](IMPLICIT_RIDGE.md)。

需要非负约束、热启动、TV 或 L1 正则时，参见 [PDHG 和 FISTA](INVERSE_PROBLEMS.md)。仅需对固定观测求图像梯度时，可以[按块从磁盘读取测量](STREAMING_DATA.md)。

重复求解相同采集且权重固定时，可用 [`prepare_cgls`](SCALING.md#重复运行-cgls) 复用求解计划。需要梯度的输入会走常规迭代。

`tactomo.solvers.cgls` 对任意符合 `TensorLinearSystem` 契约的线性系统调用前向与匹配伴随，不需要显式系统矩阵。它从零图像开始，用共轭梯度最小二乘法求解

\[
  \min_x\ \sum_i w_i\, |(Ax)_i-y_i|^2 + \lambda\|x\|_2^2 .
\]

实数用转置，复数用 Hermitian 伴随。CT 的 `CGLSConfig` 入口和通用函数共用迭代与反传实现。通用函数直接使用系统的线性采集模型，不受该系统默认重建算法影响。

## 带缺测的多线圈 MRI

下面的示例将某些 k 空间列标为缺测，并通过 16 步迭代对有效观测求梯度。把 `device` 改为 `"cpu"` 即可在 CPU 上运行。

```python
import torch
from tactomo import ExecutionConfig
from tactomo.mri import CartesianMRI
from tactomo.solvers import cgls

device = "cuda" if torch.cuda.is_available() else "cpu"
execution = ExecutionConfig(device=device, differentiable=True)
rng = torch.Generator(device=device).manual_seed(19)
coils = torch.randn(4, 128, 128, dtype=torch.complex64, generator=rng, device=device)
scanner = CartesianMRI((128, 128), coil_sensitivities=coils, execution=execution)
y = torch.randn(2, 1, 4, 128, 128, dtype=torch.complex64, generator=rng, device=device)
valid = torch.arange(128, device=device) % 5 != 0
y = y.masked_fill(~valid, torch.nan).requires_grad_()
image, info = cgls(
    scanner, y, weights=valid, max_iterations=16, regularization=0.1,
    checkpoint_interval=4, return_info=True,
)
gradient, = torch.autograd.grad(image.abs().square().mean(), y)
assert image.shape == (2, 1, 128, 128)
assert info.iterations.shape == (2, 1)
assert torch.isfinite(gradient).all() and (gradient[..., ~valid] == 0).all()
```

## 参数与结果

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `system` | 必填 | 线性系统，`execution.output` 需为 `"torch"` |
| `measurements` | 必填 | NumPy 数组或张量，符合 `system.measurement_spec` |
| `weights` | `None` | 默认单位权重。可广播到测量布局的布尔掩膜或非负有限实数数组，作为固定系数 |
| `max_iterations` | `20` | 最大迭代数，正整数 |
| `tolerance` | `1e-5` | 相对正规方程残差阈值。有效下限为计算精度机器 epsilon 的八倍 |
| `regularization` | `0.0` | 非负的 \(\lambda\)，直接乘以图像平方范数 |
| `checkpoint_interval` | `None` | 反向传播时重算的每段迭代数，默认保留迭代图 |
| `return_info` | `False` | 开启后返回 `(image, info)` |

- 零权重位置完全排除，可包含 NaN 或无穷值。实际测得的零信号应保留正权重。各样本从零初始化，整组缺测时返回零和零梯度。
- 返回图像为 Torch 张量。张量输入时结果回到输入设备，NumPy 输入时结果留在系统设备。求解在系统设备上以 `system.compute_dtype` 声明的精度执行。训练时启用 `ExecutionConfig(differentiable=True)`。
- `CGLSInfo` 的三个字段均为脱离计算图的张量，位于结果设备上，形状等于独立样本轴。`BCKHW` 的线圈轴参与联合求解，诊断形状为 `(B,C)`。`XZ` 的 OCT 深度编码按横向位置独立求解，诊断形状为 `(X,)`。无前导轴时得到标量。
- `info.iterations` 统计每个样本实际更新次数。`info.relative_normal_residual` 报告由迭代递推的 \(\|A^*W(y-Ax)-\lambda x\|_2 / \|A^*Wy\|_2\)，初始已达驻点时定义为零。`info.converged` 记录是否达到阈值。为避免每轮等待 GPU 同步，达到阈值的样本在设备上冻结，批量算子仍按设定的迭代上限调用。

## 适用范围与资源开销

求解器要求在迭代期间保持线性系统和标定不变。光谱 CT 的多色强度和 OCT 的实值干涉强度具有非线性，需要单独的物理模型。SPECT、PET 若目标是 Poisson 似然及非负活动量，可用各自的 `reconstruct` 执行 ML-EM。CGLS 使用平方误差，允许负值。收敛标志衡量的是正规方程残差，不能代替图像质量评估。

梯度沿实际执行的迭代传播。收敛掩膜和固定权重不参与求导。分段重算适用于 PyTorch eager 训练，重算区间越短需保存的分段边界越多。以下在 L40 和 PyTorch 2.9.1 上沿用上例的线圈和随机观测，保留原始 `y`，将布尔掩膜替换为同一随机数生成器继续生成的 `torch.rand((4, 128, 128), generator=rng, device=device)`。关闭诊断，预热后同步计时 7 次。额外峰值以操作前的 PyTorch 显存分配量为基准。各设置的结果和观测梯度逐项一致。

| 每段迭代数 | 重建与反传耗时中位数 | 额外显存峰值 |
| --- | ---: | ---: |
| 不重算 | 76.73 ms | 32.63 MiB |
| 4 | 119.73 ms | 18.58 MiB |
| 2 | 123.06 ms | 21.58 MiB |
| 1 | 126.86 ms | 32.58 MiB |

[独立矩阵、梯度和布局测试](../tests/test_shared_cgls.py) · [CT 标定与分块重算测试](../tests/test_cgls.py) · [自定义算子验收](OPERATOR_VALIDATION.md)
