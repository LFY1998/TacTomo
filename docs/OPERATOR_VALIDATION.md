# 线性成像算子验收

接入新模态、替换内核或把多个算子串联后，用 `tactomo.tools.check_linear_system` 检查线性、独立批次、伴随和 PyTorch 反传。工具只依赖 [TensorLinearSystem 契约](ARCHITECTURE.md)。内置模态和项目外实现可以使用同一个入口。

## 在测试里使用

以下示例检查带有两个独立批次和三个独立图像通道的复值编码。需要验证 GPU 时将设备改为 `"cuda"`。

```python
import torch
from tactomo import ExecutionConfig
from tactomo.mri import CartesianMRI
from tactomo.tools import check_linear_system

system = CartesianMRI(
    (16, 24), layout="BCHW",
    execution=ExecutionConfig(device="cpu", differentiable=True),
)
report = check_linear_system(
    system, batch_shape=(2, 3), dtype=torch.complex128, seed=73, tolerance=1e-10,
)
report.assert_valid()
print(report.max_error)
```

已有一组输入时，可用 `batch_shape=system.image_spec.validate_shape(image)` 提取前导轴长度。工具使用独立的随机图像和测量做检查。省略 `batch_shape` 时，每个前导轴长度为 1。要检查不同批次或通道是否互相影响，应在相应轴上至少设置两个样本。线圈、角度和探测器等单次采集的内部轴由系统声明。

## 如何解读报告

`LinearSystemReport` 保存每个指标在独立样本上的最大误差。设前向为 \(A\)，声明的伴随为 \(B\)，随机图像和测量分别为 \(x\) 和 \(y\)。

| 字段 | 检查内容 |
| --- | --- |
| `linearity_error` | 比较 \(A(x+c x')\) 与 \(Ax+c A x'\)，各样本的系数 \(c\) 不同，复值系统使用复系数 |
| `adjoint_linearity_error` | 以同样的方法检查 \(B\) |
| `adjoint_error` | 检查 \(\langle Ax,y\rangle=\langle x,By\rangle\)，复内积对第一个参数取共轭 |
| `gradient_error` | 比较以 \(y\) 为输出梯度时的前向输入梯度与 \(By\) |
| `adjoint_gradient_error` | 比较以 \(x\) 为输出梯度时的伴随输入梯度与 \(Ax\) |

向量比较使用差值的 L2 范数除以两侧 L2 范数的最大值。内积差的绝对值除以 \(\max(\|Ax\|\|y\|,\|x\|\|By\|)\)。两侧都为零时误差为零。检查按样本缩放数值，使用双精度累加。默认容差为 `1e-4`。所有已执行指标都在容差内时 `report.passed` 为真。形状、设备、精度错误、非有限输出或断开的梯度会直接引发异常。

## 执行条件与边界

- 系统应配置 `output="torch"`。省略 `dtype` 时按 `system.compute_dtype(torch.float32)` 选择精度。显式传入时需匹配系统实际支持的实数或复数精度。
- `check_gradients=None` 跟随 `ExecutionConfig.differentiable`。使用 `check_gradients=False` 可跳过两项反传，此时报告对应字段为 `None`。显式要求检查梯度时，系统需启用可微模式。检查不会累加参数梯度。
- 工具在系统所在设备上用局部随机生成器生成探针，默认 `seed=0`。同一设备上可通过种子复现探针。CPU 与 CUDA 的随机序列可能不同，GPU 原子累加也可能带来微小数值差异。
- 一次检查包含三次前向、三次伴随和可选的两次反传。检查需要完整探针和双精度临时空间。大型三维系统可先缩小几何规模，保留非对称尺寸、偏移与采样模式。
- 建议再用其他种子以及独立的解析或矩阵参考验证。自洽但方向错误的算子对、全零算子对都可能满足代数恒等式。使用真实标定时还应核对坐标、单位及有效采样范围。

[异常算子与数值回归](../tests/test_linear_validation.py)
