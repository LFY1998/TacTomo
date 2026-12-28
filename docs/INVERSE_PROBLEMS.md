# 带正则项的逆问题求解

[在 2DeteCT 实测投影上比较不同正则系数](../benchmark_results/inverse_platform.md) · [观测无法常驻内存时按块计算损失](STREAMING_DATA.md)

`tactomo.solvers.solve` 使用任意满足 `TensorLinearSystem` 契约的前向和匹配伴随，按声明的独立轴分别重建。支持 CPU 和 CUDA、实数与复数、按测量加权、初始图像、非负约束和展开迭代的反向传播。算法只依赖 PyTorch 与系统本身，沿用算子的原生精度及即时编译路径。

| 需求 | 选择 |
|---|---|
| 稀疏角 CT、分段光滑体积、复数 MRI 的空间正则 | `PDHG(...)` 和 `TV(weight=...)` |
| 图像或体素本身稀疏 | `FISTA(...)` 或 `PDHG(...)` 和 `L1(weight=...)` |
| 加权最小二乘、非负图像约束 | `PDHG(nonnegative=True)` 或 `FISTA(nonnegative=True)` |
| 加权最小二乘、二次正则、按残差停止 | [cgls](SOLVERS.md) |
| 背景已知的 PET、SPECT 计数 | [Poisson 和非负 PDHG](POISSON_SOLVER.md) |
| 网络先验与可学习的正则强度 | [ridge 隐式求导](IMPLICIT_RIDGE.md) |
| 固定线积分或 k 空间数据超出内存 | [分块系统与 BlockSource](STREAMING_DATA.md#从磁盘迭代重建) |

## 一个可直接运行的重建

```python
import torch
from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ParallelBeamGeometry
from tactomo.solvers import PDHG, TV, WeightedLeastSquares, solve

device = "cuda" if torch.cuda.is_available() else "cpu"
scanner = CTSimulator(
    ParallelBeamGeometry((64, 80), 27, 104), layout="HW",
    execution=ExecutionConfig(device=device, differentiable=True),
)
truth = torch.zeros(64, 80, device=device)
truth[8:32, 27:43] = 1.0
valid = torch.arange(104, device=device) % 13 != 0
y = scanner(truth).masked_fill(~valid, torch.nan).requires_grad_()
start = scanner.reconstruct(y.detach().nan_to_num()).clamp_min(0)
image, info = solve(
    scanner, y,
    algorithm=PDHG(iterations=60, nonnegative=True),
    fidelity=WeightedLeastSquares(valid),
    regularizer=TV(weight=10.0),
    initial=start,
    checkpoint_interval=10,
    return_info=True,
)
gradient, = torch.autograd.grad((image - truth).square().mean(), y)
print(info.objective, gradient[..., ~valid].abs().max())
```

## 数学约定

每个独立样本最小化

$$
\frac12 \sum_j w_j |(A x)_j-y_j|^2 + R(x).
$$

- `WeightedLeastSquares(weights=None)` 默认为单位权重。权重是固定的非负实数组或布尔掩码，可广播至完整测量布局。权重为零的位置允许 NaN 等缺测值，此处观测的梯度严格为零。若已知标准差，独立高斯观测可用方差倒数作为权重。目标使用求和，改变采样密度、数据单位或整体权重时要重新评估正则系数。
- `TV(weight, spacing=None)` 表示各向同性总变分。每个位置将所有空间轴的前向差分按间距缩放，取联合二范数后对位置求和，再乘 `weight`。最后一个采样点沿对应轴的差分为零。复数差分取模，保留相位耦合。间距默认为各轴 1。二维按 `(H, W)`，三维按 `(X, Y, Z)` 给出。无额外体素体积因子。
- `L1(weight)` 对图像元素的绝对值求和后乘 `weight`。复数模式沿幅度方向收缩。使用实数非负约束时，先减阈值再截断到非负区间。两种算法均允许 `regularizer=None`。FISTA 配合 TV 会报错，TV 由 PDHG 直接处理。
- `initial` 默认为零，可用 FBP、网络输出或前一次重建初始化。初值必须包含全部独立轴，形状与图像一致。每次调用会重新初始化对偶变量和加速状态。输入、权重和初值均不会原地改写。
- `return_info=True` 返回 `(image, SolveInfo)`。其中 `data_fidelity`、`regularization`、`objective` 给出最终数据项、正则项及两者之和，使用原始目标的单位。`operator_norm` 是本次迭代使用的尺度。诊断不参与反传，每个字段的形状为独立轴尺寸。固定轮数并不保证收敛。

## 步长、数值与设备

`PDHG(iterations=50, operator_norm=None, power_iterations=10, nonnegative=False)` 与 `FISTA` 接受相同设置。可传入加权算子 $\sqrt W A$ 的可靠二范数上界。这里应传入范数本身。使用测量增益、变更权重或算子后，必须重新核对上界。

未指定时，对每个独立样本做幂迭代，取最后估计的 1.05 倍作为尺度 $s$。相同设备使用固定的局部随机种子，批次中的样本共享起始探针。零增益使用尺度 1。目标整体除以 $s^2$，数据算子和测量除以 $s$，正则系数除以 $s^2$。FISTA 对归一化数据项使用单位步长。PDHG 的原始步长为 1，数据对偶步长为 0.75，差分对偶步长为 $0.05 / \sum_d h_d^{-2}$。结合 $\|D\|^2 \le 4 \sum_d h_d^{-2}$，当给定尺度是有效上界时，组合算子的步长条件至多为 0.95。

幂迭代提供数值估计，无法严格证明全空间上界。迭代中复用相邻测量残差的差值，检查实际运动方向的增益，保留舍入余量。只在整轮结束时读取检查结果。检测到低估时，自动模式对受影响样本上调尺度并从原始初值重试，最多三次。显式尺度过小或迭代出现非有限值时会报错。此时可提供更可靠的上界并检查数据单位。幂迭代和尺度选择不参与求导。

使用 `ExecutionConfig(output="torch", differentiable=True)` 时，观测及初始图像都可来自外部可训练模型。非光滑点遵循 PyTorch 对相应运算的求导规则。`checkpoint_interval=k` 让训练时的反向传播按每 k 轮重算中间状态，以时间换取显存。常驻测量路径需容纳完整图像、测量和迭代状态。固定测量可以[切换到磁盘按块求解](STREAMING_DATA.md#从磁盘迭代重建)，在图像空间维护迭代状态。每轮使用一次前向、一次匹配伴随，非零初值额外需要一次前向。直接提供可信上界可免去幂迭代开销。张量输入的结果返回原测量设备，NumPy 输入的结果保留在系统设备。

## 可复现实验

[稀疏平行束示例](../examples/regularized_reconstruction.py)使用 64×80 非对称合成体模、27 个视角、104 个探测器，叠加标准差 1.5 的合成噪声，每 13 个通道缺测一个。两组 PDHG 共用补零 FBP 初值和非负约束，各执行 60 轮。TV 系数 30 针对这个体模选择。下列数值用于复现实现行为，不能外推到实测数据。

| 执行设备 | 补零 FBP 的 RMSE | 无正则 PDHG | TV-PDHG | 对观测的梯度范数 | 对初值的梯度范数 |
|---|---:|---:|---:|---:|---:|
| CPU | 0.782153 | 0.413422 | 0.087140 | 0.000141 | 0.000355 |
| NVIDIA L40 | 0.782153 | 0.413422 | 0.087140 | 0.000141 | 0.000355 |

[独立验证用例](../tests/test_regularized_inverse.py)通过 L1 软阈值闭式解、TV 最优性条件构造的已知解、复数有限差分伴随、梯度数值检验和多线圈 MRI 检查数值行为。

```bash
python examples/regularized_reconstruction.py --device cpu --verify
python examples/regularized_reconstruction.py --device cuda --verify
python -m pytest -q tests/test_regularized_inverse.py
```
