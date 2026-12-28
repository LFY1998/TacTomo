# 可微 MRI 轨迹与线圈标定

需要联合估计二维图像、非笛卡尔采样位置或接收灵敏度时，用 `tactomo.mri.encode_with_trajectory` 将待标定参数作为 PyTorch 张量传入。标定固定后可用 [NonCartesianMRI](MRI.md#非笛卡尔-mri) 缓存插值表，并复用原生 CUDA 内核和 CG-SENSE。

## 用已知体模估计径向延迟

```python
import torch
from tactomo.mri import encode_with_trajectory

device = "cuda" if torch.cuda.is_available() else "cpu"
image = torch.zeros((32, 40), device=device)
image[7:28, 12:17] = 1
theta = torch.arange(20, device=device) * (torch.pi / 20)
direction = torch.stack((theta.sin(), theta.cos()), dim=1)
readout = torch.arange(48, device=device) - 24

def predict(delay):
    points = direction[:, None] * (readout[:, None] - delay) / 48
    return encode_with_trajectory(image, points.reshape(-1, 2), layout="HW")

measured = predict(image.new_tensor([0.23, -0.17]))
delay = torch.nn.Parameter(image.new_zeros(2))
optimizer = torch.optim.Adam([delay], lr=0.03)
for _ in range(80):
    optimizer.zero_grad(set_to_none=True)
    loss = (predict(delay) - measured).abs().square().mean()
    loss.backward()
    optimizer.step()
print(delay.detach())
```

上例以 ADC 采样间隔为时间单位，匀速径向读出中正延迟表示沿梯度方向较早的采样位置。任意轨迹需要按实际读出时刻、梯度波形及位置相位建立误差模型。保持实测样本与轨迹的顺序一致。按臂分开计算差分，避免跨读出边界估计速度。

- 默认 `layout="BCHW"`。显式传入 `HW` 对应单幅图像。复数或实数灵敏度图 `coil_sensitivities` 为 `KHW`。无灵敏度时输出 `BCN` 或 `N`，有灵敏度时输出 `BCKN` 或 `KN`。轨迹和灵敏度图由所有批次与通道共享。
- 轨迹是 `(N, 2)` 的实数张量，列为 `(ky, kx)`，单位为周期/像素。中心在 `(H // 2, W // 2)`，归一化为 $1/\sqrt{HW}$。重复点和原始顺序保留。使用 `trajectory_to_cycles_per_pixel` 可转换其他单位。
- 输入张量支持 float32、float64、complex64、complex128。任意输入为双精度时输出 complex128，其他情况输出 complex64。运算在图像所在设备上进行。轨迹和线圈图的有限性检查会在 CUDA 上同步一次。
- 同时估计物体、复线圈图和轨迹时，尺度或相位误差可能相互抵消。建议固定体模、参考线圈或独立标定区，并只估计少量受约束的设备参数。

## 精度与资源

`backend="direct"` 为默认，逐块计算精确傅里叶变换。设像素中心化坐标为 $r_j$，编码为 $A$，线圈加权图像为 $u$，沿第 $j$ 个坐标的导数为 $-2\pi i A(r_j u)$。反传重算所需的傅里叶块，不保存完整矩阵。

`backend="nufft"` 沿用两倍过采样 FFT 和 6×6 Kaiser–Bessel 邻域。在 CPU 和 GPU 上通过 PyTorch 对当前邻域的权重求导。邻域切换时梯度可能不连续。支持边缘处通过级数展开避免平方根导数产生非有限值。验证精确的轨迹梯度时，可对较少的采样使用 direct。

`workspace_bytes` 默认 16 MiB，控制直接变换基底或单次 NUFFT 插值工作量。可设置 `coil_batch_size` 限制同步编码的线圈数。默认 `checkpoint=True` 在反传时重新生成各组中间结果和插值块。使用 `torch.func` 的方向微分等变换时设为 `False`。图像、输出、轨迹表、FFT 网格及其他自动微分开销另计。220²、8 线圈、97,440 点合成 NUFFT 同时求图像、灵敏度和轨迹梯度，在 L40 上额外活跃分配峰值从不重算的 369.56 MiB 降至重算的 142.06 MiB，按每组 2 线圈重算时为 128.22 MiB。代价是反传重复执行部分运算。

## 验证

[合成示例](../examples/refine_mri_trajectory.py)使用已知的非对称复数体模、两线圈和 20 条径向线。由固定几何生成无噪声测量，取 16 条线拟合两个采样延迟、第二线圈的对数幅度和相位。CPU 和 L40 上剩余 4 条线的相对 L₂ 从 0.208 降至约 1.28 × 10⁻⁸。此结果只适用于匹配的无噪声模型。

[实测实验](../benchmark_results/validate_mri_bonn_calibration.py)复用 [Bonn 7 T 数据和标定](MRI_VALIDATION.md)，先在 12 条螺旋臂上用 15 步 CG-SENSE 得到固定图像。训练臂每 8 点选 1 点，使用局部速度近似和视野偏移相位修正，拟合沿两个逻辑轴的小延迟，限制在 ±2 个采样间隔内。用修正后的 12 臂重新重建，再预测完整留出的第 4、9、14 臂，索引从 0 开始。下表是 L40 上复数测量的相对 L₂。

| 轨迹 | 训练前 | 训练后 | 留出前 | 留出后 |
| --- | ---: | ---: | ---: | ---: |
| 标称 | 0.275573 | 0.275400 | 0.296916 | 0.296553 |
| 已含梯度脉冲响应校正（GIRF） | 0.272322 | 0.272317 | 0.293679 | 0.293688 |

首轮 CPU 上变化方向相同。标称轨迹的留出误差略降。已有 GIRF 时首轮留出误差略升，[五次重复测量](../benchmark_results/streamed_training.md)有升有降，不能据此认定额外延迟校正有效。单次采集缺少独立的真实延迟标签，拟合结果可能受图像模型误差影响。

```bash
python -m pytest -q tests/test_mri_calibration_grad.py
python examples/refine_mri_trajectory.py --device cpu --verify
python examples/refine_mri_trajectory.py --device cuda --verify
# 准备好 MRI_VALIDATION.md 指定的 Bonn 数据目录及 h5py 后执行
python benchmark_results/validate_mri_bonn_calibration.py "$BONN_DIR" --device cuda
```
