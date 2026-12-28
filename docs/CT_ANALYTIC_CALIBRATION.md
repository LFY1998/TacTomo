# 从逐视角标定做解析重建

导入设备标定后，`CTSimulator` 默认使用 OS-SART。若已知扫描为规则圆轨迹，可以显式选择二维 `FBPConfig` 或三维 `FDKConfig`。构造时会在 CPU 上验证几何，结果缓存在该几何实例中。无法验证时抛出 `ValueError`，可用原始几何和 `OSSARTConfig` 或 `CGLSConfig` 继续重建。

```python
import torch
from tactomo.ct import CTSimulator, FanBeamGeometry, FBPConfig

# 这里用理想扫描生成示例标定表。使用设备数据时换成采集顺序的 (A, 6) 世界坐标。
ideal = FanBeamGeometry(64, 180, 144, 600., 400., detector_spacing=0.9, detector_offset=-0.25)
measured = FanBeamGeometry.from_vectors(64, 144, ideal.view_vectors)
fit = measured.as_parametric()
print(fit.angle_range, fit.includes_endpoint, fit.detector_offset)

scanner = CTSimulator(measured, layout="HW", reconstruction=FBPConfig())
phantom = torch.zeros(64, 64, device=scanner.device)
phantom[15:27, 32:47] = 1.
line_integrals = scanner.project(phantom)
image = scanner.reconstruct(line_integrals)
```

`geometry.get_compatible_methods()` 列出适用方法。`as_parametric()` 可单独检查标定，返回同一几何类型的新实例，已参数化的几何则直接返回自身。可从向量、扇束或锥束投影矩阵、锥束内外参进入同一条验证路径。设备标定需按 [CT 标定约定](API_REFERENCE.md#同一锥束几何接入逐视角标定) 提供世界坐标、参考中心及物理尺度。输入重建的数据为线积分。

`scanner.geometry`、`project()`、`adjoint()` 保留原始标定。只有解析重建使用通过验证的参数和角权重，支持 CPU、CUDA、测量梯度、完整和流式 FDK。标定值在此路径上固定。拟合时不排序、插值或翻转测量，稀疏采样或探测器截断仍会影响图像质量。

## 识别范围

- 平行束支持半圈、整圈。射线方向可缩放或反向，探测器中心沿平行射线的平移不改变积分线。U 轴正向由递增的探测器索引确定。
- 扇形束和锥束支持整圈。源绕图像或体积中心旋转，源距及探测器距离固定。U 轴沿切向，锥束 V 轴沿世界 +Z。两轴均允许固定的非零偏移和独立间距。
- 两种旋向、跨越零度、末点包含或不包含均可。至少需要三个视角，含末点的整圈至少需要四个视角。相位以弧度表示，可相差整圈。
- 非等角采样、乱序、螺旋进给、源漂移、面板倾斜或可变间距超出容差时无法通过。标定表本身通常不能唯一确定短扫端点和积分权重，本接口不推断短扫。已知短扫参数时可直接构造参数化几何。

验证先从射线或源位置推导角度，检查展开后是否单调且与均匀网格的偏差在 `1e-6` 弧度内。源距、面板距离、偏移和间距按各自的逐帧中位数求得。再由实际使用的 float32 角度生成物理向量，逐帧检查源点、探测器两端或四角，平行束检查方向变化在视野半对角线处的位移。误差上限为像素或体素间距和探测器间距中最小值的千分之一。很大的世界坐标或很细的像素可能导致输入精度不足，建议保留双精度标定表。

## 可复现验证

```bash
python -m pytest -q -s tests/test_ct_analytic_calibration.py
```

37 视角合成非对称体模使用偏移探测器、非零世界中心、逆向含末点采样。将单精度标定向量导入后，用同一非连续存储的投影与参数化参考比较重建及其对投影的向量雅可比积。下表为一次 CPU 和 NVIDIA L40 测试的相对 L₂ 误差，CUDA 归约次序可能造成微小差异。

| 方法 | CPU 图像 | CPU 梯度 | L40 图像 | L40 梯度 |
| --- | ---: | ---: | ---: | ---: |
| 平行束 FBP | 0 | 0 | 0 | 8.93e-8 |
| 扇束 FBP | 2.21e-9 | 0 | 2.21e-9 | 2.22e-7 |
| 完整 FDK | 0 | 0 | 0 | 1.85e-7 |
| 流式 FDK | 0 | 0 | 0 | 2.18e-7 |

测试还独立生成不同齐次尺度的世界到探测器矩阵，并检验不规则标定的拒绝行为。表中数值衡量同一轨迹用两种格式表达时的一致性，实际扫描精度还取决于设备标定和数据质量。
