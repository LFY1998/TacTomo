# 二维脉冲回波超声

`tactomo.ultrasound` 模拟均匀介质中的一次散射 RF。`PulseEchoUltrasound` 使用单阵元发射。`PlaneWaveUltrasound` 使用多个平面波发射角，可对模拟或实测 RF 做相干复合。每个像素给出其中心的有符号相对反射系数，采集保留发射、接收和时间轴。[Jensen，线性超声场与点散射回波](https://field-ii.dk/documents/reprint_jaj_ictca_1999.pdf) · [Montaldo 等，平面波相干复合](https://doi.org/10.1109/TUFFC.2009.1067)

## 坐标和数据

| 字段 | 约定 |
| --- | --- |
| 图像 `layout="HW"` / `"BCHW"`（默认） | 深度 Z、横向 X，或批次、通道、Z、X |
| 对应 RF | `TRS` / `BCTRS`，T 是单阵元或平面波发射次数，R 是接收阵元，S 是时间样本 |
| `image_shape=(H,W)`，`pixel_spacing=(dz,dx)` | 采样网格与像素间距，间距单位为 m |
| `image_origin=(x,z)` | 像素 `[0,0]` 的中心坐标，单位为 m。默认让 X 居中，Z 从 0 开始 |
| `transmit_positions`、`receive_positions` | 有序的 `(x,z)` 阵元坐标，单位为 m。省略接收坐标时使用相同阵元 |
| `sound_speed` | 固定声速，单位为 m/s，默认 1540 |
| `sample_rate`、`n_samples` | 采样频率 Hz 和每道记录的样本数 |
| `time_origin`、`pulse_start` | 首个记录样本和有效脉冲首个样本相对于发射触发时刻的时间，单位为秒 |
| `pulse` | 按 `sample_rate` 采样的实数一维有效 RF 脉冲，包含希望建模的固定发射与接收波形 |

`PulseEchoGeometry` 和 `PlaneWaveGeometry` 都可用 `receive_delay` 接收按接收阵元顺序排列的实测时延，单位为秒。正值使该通道的回波出现在更晚的采样位置。该时延进入 RF 仿真、匹配伴随和波束形成，既有的 `time_origin` 仍定义首样本的采集时刻。

## 单阵元发射

从发射阵元到像素，再从像素到接收阵元的传播时间为两段欧氏距离之和除以声速。每对阵元的 RF 是所有像素对应的延迟脉冲的加权和。脉冲按分数采样延迟线性插值，在脉冲有效范围外补零。记录窗口可以截去早期或晚期回波。

- `simulate(reflectivity)` 和 `system(reflectivity)` 产生相对幅度 RF。设置 `ExecutionConfig(differentiable=True)` 可在 PyTorch eager 和混合精度训练中对反射系数求梯度。
- `adjoint(rf)` 用有效脉冲做匹配滤波，再按传播时间回采样并累加，与离散前向组成严格的实数转置对。
- `reconstruct(rf)` 用每像素在有效记录窗口内的单位反射 RF 能量归一化该伴随。孤立网格点反射的峰值幅度可由此还原。多个反射点的旁瓣可以叠加。

传播采用固定的直线路径和单位相对增益。当前输出用于二维合成 RF 与波束形成研究，其中阵元孔径、传播幅度衰减、介质折射及多次散射需要更完整的物理模型。构造时在所选的 CPU 或 CUDA 设备上生成稀疏时延表和归一化系数。时延表与其转置均以 CSR 存储，反向传播直接复用对应方向的时延表。内存随像素数及发射、接收阵元对数量增长。

```python
import numpy as np
import torch
from tactomo import ExecutionConfig
from tactomo.ultrasound import PulseEchoGeometry, PulseEchoUltrasound

sample_rate = 24e6
elements = [(float(x), 0.0) for x in np.linspace(-0.008, 0.008, 7)]
geometry = PulseEchoGeometry(
    image_shape=(32, 48),
    pixel_spacing=(0.00025, 0.00025),
    image_origin=(-0.005875, 0.005),
    transmit_positions=elements,
    sample_rate=sample_rate,
    n_samples=800,
)
offsets = np.arange(-8, 9)
pulse = np.cos(2 * np.pi * 4e6 * offsets / sample_rate) * np.exp(-0.5 * (offsets / 3.0)**2)
system = PulseEchoUltrasound(
    geometry, pulse, pulse_start=-8 / sample_rate,
    layout="HW", execution=ExecutionConfig(device="cpu"),
)
reflectivity = torch.zeros(geometry.image_shape)
reflectivity[12, 14] = 1.0
reflectivity[22, 32] = -0.7
rf = system.simulate(reflectivity)
estimate = system.reconstruct(rf)

print(rf.shape, estimate.shape)  # (7, 7, 800), (32, 48)
```

## 解析点靶参考

若发射阵元位于原点，点靶深度为 4 mm，声速为 1000 m/s，则同阵元接收的两段路径总长为 8 mm，回波时间为 8 µs。若接收阵元横向移动到 3 mm 且深度仍为 0，返回路径为 5 mm，回波时间变为 9 µs。以 1 MHz 从触发时刻采样时，二者分别落在第 8 和第 9 个零基样本。自动测试同时用独立的逐时刻脉冲插值参考验证一般非对称阵列、记录窗口、伴随、梯度和孤立反射幅值。

在 L40、PyTorch 2.9.1 和同一组 40×48 图像、11×11×640 RF 数据上，与 `c9d256d` 的 COO 时延表相比，常驻显存从 18.24 降至 7.41 MiB，前向加反传的额外分配峰值从 29.47 降至 0.90 MiB。构建时仍需 44.97 MiB 峰值。三次预热后同步测量 11 次，前向加反传的中位耗时从 1.34 降至 0.79 ms，四线程 CPU 从 27.67 降至 2.98 ms。种子 401 的输入在同一设备上逐项复现原来的前向、伴随、重建与输入梯度。

```bash
PYTHONPATH=src python benchmark_results/benchmark_other_modalities.py --device both --modalities ultrasound --warmup 3 --repeats 11
```

## 平面波发射与相干复合

`PlaneWaveGeometry.transmit_angles` 按采集顺序提供相对于 +Z、朝 +X 转动的弧度角。时间零为该波前通过 `(0, 0)` 的时刻。`time_origin` 可为所有发射共用的首样本时间，或按 T 轴逐角设置。对坐标 \((x,z)\) 和接收阵元 \((x_r,z_r)\)，传播时间为 \((x\sin\theta+z\cos\theta+\sqrt{(x-x_r)^2+(z-z_r)^2})/c\)。正角度下，横向 X 增大使发射项增大。

- `simulate()` 将有效脉冲的分数延迟模板叠加到 RF。`pulse_start` 是脉冲首样本相对传播时间的偏移。默认脉冲为单个单位样本。
- `adjoint()` 应用同一脉冲和采集窗口的转置。`reconstruct()` 用每个像素的可见模板能量归一化结果。
- `beamform(rf)` 直接在物理到达时间插值实数 RF。`receive_f_number` 将接收孔径的半宽设为像素相对阵元的深度除以 `2 * F#`。`receive_window` 支持 `boxcar`、`hann` 和边缘占 25% 的 `tukey25`。`normalize=True` 按落入记录窗内的插值与孔径权重之和归一化。设为 `False` 得到相干求和。
- `beamform(rf, envelope=True)` 沿每道 RF 的时间轴求 Hilbert 正交分量，对实部和正交分量相干求和，再取幅值。`rf_envelope(image)` 可沿已波束形成图像的深度轴求包络，适用于深度间距能够采样振荡 RF 的网格。

```python
import numpy as np
import torch
from tactomo import ExecutionConfig
from tactomo.ultrasound import PlaneWaveGeometry, PlaneWaveUltrasound

fs = 20e6
pulse_samples = np.arange(-8, 9)
pulse = np.cos(2 * np.pi * 4e6 * pulse_samples / fs) * np.exp(-0.5 * (pulse_samples / 3)**2)
geometry = PlaneWaveGeometry(
    image_shape=(64, 96), pixel_spacing=(0.00015, 0.00015),
    image_origin=(-0.007125, 0.006),
    transmit_angles=np.deg2rad([-12, -6, 0, 6, 12]),
    receive_positions=[(x, 0.0) for x in np.linspace(-0.009, 0.009, 32)],
    sample_rate=fs, n_samples=512,
)
system = PlaneWaveUltrasound(
    geometry, pulse, pulse_start=-8 / fs, layout="HW",
    execution=ExecutionConfig(device="cpu", differentiable=True),
)
reflectivity = torch.zeros(geometry.image_shape)
reflectivity[26, 37] = 1.0
rf = system(reflectivity)
bmode_envelope = system.beamform(rf, receive_f_number=1.75, receive_window="tukey25", envelope=True)
print(rf.shape, bmode_envelope.shape)  # (5, 32, 512), (64, 96)
```

平面波算子按块生成可分离的传播时间，固定配置的常驻内存随像素数和阵元数增长。CUDA 优先使用按需编译的原生内核。CPU 或无法使用原生内核时采用 PyTorch 分块实现。在 PyTorch 确定性模式下，需散射累加的 CUDA 路径使用 PyTorch 实现。实测导入和定量对照见 [PICMUS 与 Field II 验证](ULTRASOUND_VALIDATION.md)。

仿真振幅采用固定的近似弱散射模型。探头有限孔径的发射声场、深度相关接收灵敏度、介质折射与多次散射仍需独立物理模型。动态接收孔径是波束形成配置。
