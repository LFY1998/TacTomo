# 用隐式微分训练图像先验

对于固定的实数或复数线性系统，`tactomo.solvers.ridge` 将神经网络输出的先验图像 $z$ 与测量 $y$ 结合。正则系数 $\lambda$ 必须为正，可以是可训练的零维实张量。先验决定最终目标，和只用作迭代起点的 `solve(initial=...)` 含义不同。

$$
x=\arg\min_x \|\sqrt W(Ax-y)\|_2^2+\lambda\|x-z\|_2^2 .
$$

## 可直接运行的梯度检查

```python
import torch
from tactomo import ExecutionConfig
from tactomo.mri import CartesianMRI
from tactomo.solvers import ridge

device = "cuda" if torch.cuda.is_available() else "cpu"
mask = torch.zeros(32, 40, dtype=torch.bool)
mask[::2] = True
scanner = CartesianMRI(
    (32, 40), layout="HW", sampling_mask=mask,
    execution=ExecutionConfig(device=device, differentiable=True),
)
truth = torch.zeros(32, 40, dtype=torch.complex64, device=device)
truth[8:16, 12:27] = 1 + 0.2j
y = scanner(truth).requires_grad_()
prior = torch.nn.Parameter(torch.zeros_like(truth))
raw = torch.nn.Parameter(torch.tensor(-1.0, device=device))
image = ridge(scanner, y, prior=prior, regularization=torch.nn.functional.softplus(raw))
loss = (image - truth).abs().square().mean()
loss.backward()
print(prior.grad.norm(), raw.grad, y.grad.norm())
```

[双线圈训练示例](../examples/implicit_training.py)用真实的 PyTorch 优化器联合更新卷积网络和正则强度。两幅合成复数图像，32 行采样 15 行，加入复数噪声。L40 上 20 步 Adam 后，训练图像 MSE 从 0.03646 降至 0.00685，零填充伴随的 MSE 为 0.00756。正则强度从 0.574 变到 0.488。只测了训练样本，未评估泛化。

## 参数与求导

`ridge(system, measurements, *, regularization, prior=None, weights=None, max_iterations=64, tolerance=1e-5)`

- `system` 需要 Torch 输出和匹配伴随。标定、算子参数以及可广播的非负实权重固定。零权重排除无效测量，允许对应值为 NaN。省略先验时以零为中心。先验包含与图像一致的全部独立轴。
- 常驻测量可对观测、先验及正则强度求导。用[分块系统和 BlockSource](STREAMING_DATA.md#从磁盘迭代重建)时，先读一遍固定观测，再通过图像域正规算子迭代，保留对先验和强度的梯度。文件及校准表必须保持不变，直至求导结束。使用张量测量时返回其原设备，固定数据源或 NumPy 观测时返回系统设备。
- 记 $B=A^*WA+\lambda I$。正向求解 $Bx=A^*Wy+\lambda z$。反向给定上游梯度 $g$，求解 $Bu=g$，对 $y$、$z$ 和 $\lambda$ 的梯度分别为 $WAu$、$\lambda u$ 和 $\operatorname{Re}\langle u,z-x\rangle$。正则系数全批共享，梯度对所有独立样本求和。反传只需保留最终解、系数和固定算子相关数据。反向及更高阶微分会触发额外的线性求解。
- 每个样本独立进行共轭梯度迭代，解出后重新应用正规算子，检查相对正规残差。实际容差下限是计算精度机器 epsilon 的八倍。正向、反向或方向导数求解未达到容差都会报错。过弱的正则、量纲差异或病态系统可能需要更多迭代或重新缩放。小残差也不能保证病态问题的解误差小。
- 需要固定迭代次数对应的梯度时使用 [CGLS](SOLVERS.md) 或[展开 PDHG 和 FISTA](INVERSE_PROBLEMS.md)。`ridge` 的导数对应收敛后的解，有限步提前停止时这两种梯度可能相差很大。

[小矩阵实复数闭式解和二阶梯度验收](../tests/test_implicit_ridge.py) · [同一扇束 CT 上的耗时、显存和梯度](../benchmark_results/streamed_training.md)
