# 用固定参考图像拟合 CT 标定参数

`tactomo.ct.fit_ct_poses` 适合有参考体模、只需拟合少量未知参数的情况。它调用[可微位姿投影](DIFFERENTIABLE_CT.md)计算残差和雅可比，支持平行束、扇束、圆轨道和螺旋锥束，计算跟随图像所在的 CPU 或 CUDA 设备。拟合结果已脱离计算图。联合优化图像和设备参数时，可直接将 `project_with_poses` 放进训练循环。

## 从一个通道偏移开始

```python
import torch
from tactomo.ct import FanBeamGeometry, fit_ct_poses, project_with_poses

device = "cuda" if torch.cuda.is_available() else "cpu"
g = FanBeamGeometry((32, 40), 24, 72, 150, 85)
y, x = torch.meshgrid(torch.arange(32, device=device), torch.arange(40, device=device), indexing="ij")
image = torch.exp(-((x - 23).square() + (y - 12).square()) / 50)
base = torch.tensor(g.view_vectors, dtype=torch.float64, device=device)
source, panel, u = base.split(2, dim=1)

def poses(p):
    return torch.cat((source, panel + p[0] * u, u), dim=1)

# 合成已知偏移。实测时换为校准后的 AU 线积分。
data = project_with_poses(image, g, poses(base.new_tensor([0.25])), layout="HW")
fit = fit_ct_poses(image, g, data, base.new_zeros(1), poses, layout="HW")
print(fit.status, fit.parameters, fit.loss_history)
```

这里的 U 向量包含探测器间距，参数单位为通道。若参数用毫米表示，应乘 U 单位方向。验证通过后可将 `fit.view_vectors.cpu().numpy()` 传给相应几何类的 `from_vectors`，沿用原来的图像网格与物理尺寸。

- `initial` 为一维 float32 或 float64 数组。拟合时参数使用 float64。回调 `poses(p)` 须支持 `torch.func.jacfwd`，返回采集顺序的逐帧向量。应保持确定性，避免原地改写或脱离梯度。用合理参数化保证各次试探都得到合法几何，例如对正间距使用指数参数化。
- 图像使用实数 float32 或 float64 张量。默认布局 BCHW，三维需声明 XYZ、BXYZ 或 BCXYZ。测量为相同前导轴的 AU 或 AUV 完整数组。各批次共享一组标定参数。
- `ray_indices` 取一维展平索引，顺序和重复次数均保留。工具自动从完整测量中取出对应射线。布尔或浮点 `weights` 可广播至完整测量布局，须非负且有限。零权重允许 NaN 缺测。拟合只使用被选中的观测和权重。
- `ray_chunk_size` 约束每块射线数。雅可比按块累加，设备仍需容纳图像、选中观测和权重。参数数目为 P 时，每个样本会产生 P 个方向导数，正规矩阵为 P × P。大型采集应先选少量有辨识力的射线，并保留独立验证帧。

## 目标和诊断

目标为加权平均损失。残差为预测减实测线积分，默认损失为残差平方的一半。指定 `huber_delta` 后，小残差仍用平方损失，超过该阈值的绝对残差改用连续的线性增长。阈值单位与线积分相同。每步按 Huber 影响函数更新局部权重，累加双精度正规方程。使用雅可比列范数归一化后求解阻尼 Gauss–Newton 步，初始 `damping=1e-3`。仅接受严格降低训练损失的更新。成功后阻尼除以 3，失败则乘 10，每步最多尝试 8 次。

`PoseFit` 返回参数 `parameters`、最终向量 `view_vectors`、包含初值的训练损失序列 `loss_history`、局部数值秩 `jacobian_rank` 以及 `status`。归一化正规矩阵中，大于最大特征值 10⁻¹² 倍的特征值用于计秩。

| 状态 | 含义 |
| --- | --- |
| `converged` | 首次试探的步长范数不超过 `tolerance * (1 + ||p||)`，默认容差 10⁻⁶ |
| `max_iterations` | 达到接受步数上限，默认 12 |
| `stalled` | 增加阻尼后更新过小或未找到下降步 |
| `rank_deficient` | 当前雅可比无法区分全部参数，应减少冗余自由度或改变采样 |

满秩只能说明局部线性关系。物体位置和设备平移可能相互抵消，截断、散射、网格误差和参考图像偏差也会进入参数。Joseph 投影在部分几何边界的导数不连续。建议比较多个初值，并单独验证从未参与拟合的角度。

## 合成含离群点对照

[扇束示例](../examples/robust_ct_calibration.py)用原生标定内核生成 24 帧数据，真实 U 偏移为 `0.31 − 0.24 sin(θ)` 个通道。18 帧训练共 1,584 条射线，加入标准差 0.002 的高斯噪声，再给相邻三个通道的 54 条射线叠加 5 个线积分单位。其余 6 帧为干净留出数据。CPU 与 L40 结果按表中精度一致。

| 损失 | 最大系数绝对误差（通道） | 留出投影相对 L₂ |
| --- | ---: | ---: |
| 平方损失 | 0.4090 | 2.608% |
| Huber，阈值 0.03 | 0.002795 | 0.01774% |

## 2DeteCT 实测对照

[验证脚本](../benchmark_results/validate_2detect_calibration.py)沿用[切片 4531 标定流程](CT_RAW_VALIDATION.md#2detect-实测低剂量扇束数据)。将发布的高剂量图像对齐到 384² 网格作为固定参考。只在低剂量帧 0、60、120 等 60 帧中取通道 3、11、19 等共 7,200 条射线训练。低剂量帧 30、90、150 等 60 帧的 57,360 条射线仅作留出检验。Huber 阈值固定为 0.05，参数顺序为常量、正弦、余弦项，均沿 U 轴，以合并后的通道计，每个通道 0.1496 mm。扰动只施加于模型初值，原始测量不变。

| L40 初值 | 估计参数 | 状态 | 留出线积分 NRMSE | 留出原始读数归一化 RMSE |
| --- | --- | --- | ---: | ---: |
| (0, 0, 0) | (0.590, −0.022, 0.029) | stalled | 18.0111% → 17.9995% | 12.1621% → 12.1506% |
| (1.5, −0.8, 0.6) | (0.614, −0.023, 0.083) | max_iterations | 18.0911% → 17.9999% | 12.2115% → 12.1506% |

两组最终局部秩均为 3，系数最大差仍达 0.054 个通道。CPU 两组均达到步数上限，留出线积分误差分别为 17.9995% 和 17.9999%。使用标称初值时改善仅约 0.012 个百分点。参考图像来自同一物体的另一剂量采集，与低剂量测量共享设备及几何误差。当前结果反映给定图像与投影之间的对齐程度，无法验证设备真实位移，也不足以确认跨切片泛化。

```bash
python examples/robust_ct_calibration.py --device cpu --verify
python examples/robust_ct_calibration.py --device cuda --verify
python benchmark_results/validate_2detect_calibration.py "$ARCHIVE" --device cuda
python -m pytest -q tests/test_ct_pose_fit.py
```
