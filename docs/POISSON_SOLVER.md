# 带已知背景的 Poisson 计数重建

适用于 PET、飞行时间 PET 和 SPECT 的原始计数，也可传入其他把非负图像映射为非负预期计数的实线性系统。求解器使用系统公开的前向和匹配伴随，支持 CPU 和 CUDA。系统矩阵应已包含采集时间、效率和衰减等影响信号的因素。背景是同一采集时长下额外产生的期望计数，例如估计的随机符合与散射。预先扣除背景会改变统计模型。

```python
import torch
from tactomo import ExecutionConfig
from tactomo.pet import RingGeometry, RingPET
from tactomo.solvers import PDHG, Poisson, TV, solve

device = "cuda" if torch.cuda.is_available() else "cpu"
scanner = RingPET(
    RingGeometry((32, 40), 64, 33.0, dwell_time=5.0), layout="HW",
    sensitivity=0.7, execution=ExecutionConfig(device=device, differentiable=True),
)
truth = torch.zeros(32, 40, device=device)
truth[8:22, 14:27] = 0.3
background = 0.5 + torch.linspace(0, 1, scanner.measurement_shape[0], device=device)
counts = scanner.observe(truth, background=background, generator=torch.Generator(device=device).manual_seed(33))
valid = torch.arange(counts.numel(), device=device) % 13 != 0
y = counts.masked_fill(~valid, torch.nan).requires_grad_()

image, info = solve(
    scanner, y, algorithm=PDHG(iterations=60, nonnegative=True),
    fidelity=Poisson(background=background, weights=valid),
    regularizer=TV(weight=4.0), checkpoint_interval=10, return_info=True,
)
dy, = torch.autograd.grad((image - truth).square().mean(), y)
print(info.data_fidelity, info.regularization, dy[~valid].abs().max())
```

## 模型和参数

给定观测 $y$、已知背景 $b$、非负权重 $w$ 和预期计数 $r=Ax+b$，求解

$$
\min_{x\ge0}\sum_{j:w_j>0} w_j\left(r_j-y_j+y_j\log\frac{y_j}{r_j}\right)+R(x).
$$

- `Poisson(background=0.0, weights=None)` 默认背景为零、权重为一。背景可以是标量或密集数组。权重接受布尔掩码或非负实数组。两者均固定，按测量布局广播。例如对 `BCLT` 布局的飞行时间 PET，给每条响应线的背景应为 `(L, 1)`，所有时间箱将共享该值。若已知的是响应线总背景，还需按时间箱分布拆分。
- 有效观测和背景必须有限且非负，允许非整数值。真零计数的贡献是 $w_j r_j$。权重为零才表示缺测，该处计数和背景可为 NaN，观测梯度为零。只用 0 或 1 掩码时，数据项等价于独立 Poisson 负对数似然减去与图像无关的常量。其他权重对应重加权目标。
- 使用 `PDHG(nonnegative=True)`。可选择 `TV`、`L1` 或省略正则项。步长保护、显式范数、初始图像和分段反传沿用[通用逆问题接口](INVERSE_PROBLEMS.md)。`SolveInfo.data_fidelity` 是每个独立样本的加权 KL 散度。各样本使用原计数单位，诊断不参与求导。
- 正计数要求最终预测严格为正。如果出现零响应且无背景的正计数通道，检查系统灵敏度、背景和坏道掩码。正则很强或迭代次数过少时，也可能暂时出现零预测。实现对无效结果报错，不会自动补一个正数来改变目标。
- 固定权重和背景可来自标定，梯度经展开迭代传播到观测与初值。对测量求导时将其视为连续变量。Poisson 随机采样本身没有使用可微重参数化。零计数、非负投影及正则近端的折点可能没有唯一导数。训练时需让观测和对偶状态常驻，本接口不支持将它们保存为磁盘块。
- 透射 CT 的原始光子数通常服从含指数衰减的非线性均值模型。该目标仅覆盖线性信号加已知背景的情况。对转换后的 CT 线积分，可使用[加权最小二乘](INVERSE_PROBLEMS.md)。

## 数值约定

逐样本取有效计数的平均值与 1 中较大的值作为单位 $m$，同时将观测、背景和初值除以 $m$，结束后把图像乘回 $m$。Poisson 散度、图像 TV 和 L1 对这种共同缩放都是一次齐次的，正则系数无需改变。尺度参与梯度计算。无有效值的样本使用单位 1。

令 $s$ 为 $\sqrt W A$ 的范数尺度，迭代使用 $\sqrt W A/s$，目标整体除以 $s^2$。对每个有效位置，将数据对偶变量除以 $\sqrt{w_j}/s$ 后记作 $p$。令 $v=p+\sigma(A\bar x+b/m)$，其中 $\bar x$ 为归一化图像的外推点，$\sigma=0.75$。数据对偶步为

$$
p^+=\frac{1+v-\sqrt{(v-1)^2+4\sigma y/m}}2.
$$

实现通过 `hypot` 和有理化表达式计算较小根，减少大数平方与相消误差。零计数分支精确退化为 $\min(v,1)$。反向传播避开零点开方，对 $y=0,v\ne1$ 的局部计数导数使用右导数。在 $y=0,v=1$ 处选取有限的零计数导数。恢复权重后使用匹配伴随，原始步与 TV 对偶步共用现有 PDHG 实现。

## 验收与复测

[示例](../examples/poisson_reconstruction.py)在主机固定随机种子生成同一份合成计数，随后分别在 CPU 和 L40 上重建。32 × 40 非对称体模，已知背景 0.5 至 1.5 个计数，每 13 个位置缺一个。PET 有 64 个探测器，SPECT 有 36 个视角和 52 个通道。对照使用同一组观测、相同非负约束、零初值和 60 步 PDHG。

| 设备 | 模态 | 有效总计数 | 无正则 RMSE | TV 权重 4 的 RMSE | 图像 MSE 对观测的梯度范数 |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU | PET | 13,868 | 0.089436 | 0.060491 | 8.28 × 10⁻⁵ |
| L40 | PET | 13,868 | 0.089445 | 0.060487 | 8.28 × 10⁻⁵ |
| CPU | SPECT | 32,655 | 0.070593 | 0.046986 | 4.79 × 10⁻⁵ |
| L40 | SPECT | 32,655 | 0.070629 | 0.046977 | 4.79 × 10⁻⁵ |

这里的正则强度依据该合成体模的试算选择。真实重建应使用独立数据评估。CPU 与 CUDA 的幂迭代探针有差异。需要固定步长时可以显式传入可靠范数上界。

[专项测试](../tests/test_poisson_solver.py)另用带背景的 L1 闭式解、从 TV 驻点条件反推的观测、PET 和飞行时间 PET 及 SPECT 的单像素解析解检查精度，覆盖一阶和二阶有限差分、分段重算、缺测梯度、计数量级变化与极端算子增益。另在单像素 PET 上用 SGD 训练上游观测校正系数，每次前向展开 6 步 PDHG。CPU 和 L40 上，首轮训练的图像 MSE 为 1.556，第 8 轮为 1.27 × 10⁻⁶。该实验检验梯度能否驱动优化，未使用真实设备计数。

```bash
python examples/poisson_reconstruction.py --device cpu --verify
python examples/poisson_reconstruction.py --device cuda --verify
python -m pytest -q tests/test_poisson_solver.py tests/test_regularized_inverse.py
```
