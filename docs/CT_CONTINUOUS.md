# 二维连续场 CT

`ContinuousCTProjector` 将外部 PyTorch 场模型映射到二维 CT 射线积分，也能在指定分辨率下生成图像。平行束和扇形束使用既有几何类，支持理想轨迹和逐视角标定。源位置、探测器单元中心、角度顺序、图像中心和长度单位沿用对应几何。视野边界为参考像素网格的外边缘。[二维 CT 接口](API_REFERENCE.md) · [射线与体素边界求交](https://doi.org/10.1118/1.595715)

## 用实测射线训练

`measured` 是与几何采集顺序一致的 `(A, U)` 线积分。稀疏视角可直接定义在几何中，也可用同形状的布尔 `valid_mask` 从较大的采集网格标记有效射线。`sample_rays()` 均匀抽取有效射线，默认有放回。返回的 `ray_indices` 和 `measurements` 顺序一致，重复抽到同一条射线时会重复对应值。平坦索引按 `view * n_detectors + detector` 编码，也可自行提供一维索引数组。

```python
import torch

from tactomo.ct import ContinuousCTProjector

projector = ContinuousCTProjector(geometry, device="cuda", coordinates="normalized")
measured = measured.to(projector.device)
field = torch.nn.Sequential(
    torch.nn.Linear(2, 64),
    torch.nn.SiLU(),
    torch.nn.Linear(64, 1),
    torch.nn.Softplus(),
).to(projector.device)
optimizer = torch.optim.Adam(field.parameters(), lr=1e-3)
generator = torch.Generator(device=projector.device).manual_seed(7)

for _ in range(100):
    optimizer.zero_grad()
    batch = projector.sample_rays(measured, 1024, generator=generator)
    prediction = projector.project(
        field, batch.ray_indices, samples_per_ray=64, jitter=True,
        generator=generator, ray_chunk_size=256, checkpoint=True,
    )
    loss = (prediction - batch.measurements).square().mean()
    loss.backward()
    optimizer.step()
```

场接收 `(N, 2)` 的 `(x, y)`，返回 `(N,)` 或 `(N, 1)` 的实浮点值。`coordinates="physical"` 给出世界坐标，单位由几何决定。`coordinates="normalized"` 把视野两轴的边界各自映射为 `[-1, 1]`。两种模式都以几何的物理长度加权积分。例如，毫米几何下的线性衰减系数应使用 `mm⁻¹`。

投影先裁剪射线到矩形视野，再把视野内线段等分为 `samples_per_ray` 个区间。扇束只计算源到探测器之间的线段。默认在区间中点求值，未穿过视野的射线返回零。`jitter=True` 为每次抽到的射线独立生成一个区间内随机偏移，并在该射线各区间复用。相同设备、随机种子和射线顺序下，改变 `ray_chunk_size` 也能复现这些积分采样点。

不传 `ray_indices` 时，`project()` 返回完整的 `(A, U)` 投影。`sample_rays()` 接受 NumPy 与 Torch 测量，结果始终是计算设备上的 Torch 张量。训练时可先将测量和有效掩膜放到该设备上。

## 通过投影误差优化几何

`project(field, view_vectors=poses)` 接受形状为 `(A, 6)` 的 float32 或 float64 稠密 Torch 张量。每行依次包含平行射线方向或扇束源位置、探测器中心和 U 轴像素步长，均按 XY 排列，约定与 `geometry.view_vectors` 相同。方向无量纲，位置和步长使用世界坐标下的几何单位。即使本次只选部分射线，也应传入全部视角。重复射线的梯度累加到相应视角，未选中和未穿过视野的射线对几何梯度贡献为零。

下面用一个共享标量修正探测器沿 U 轴的物理偏移。`field` 表示已知标定体模，`measured` 为对应实测线积分。

```python
base = torch.tensor(geometry.view_vectors, dtype=torch.float64, device=projector.device)
primary, center, step = base.split(2, dim=1)
u = step / torch.linalg.vector_norm(step, dim=1, keepdim=True)
shift = torch.nn.Parameter(base.new_zeros(()))
optimizer = torch.optim.Adam([shift], lr=0.03)

for _ in range(80):
    optimizer.zero_grad(set_to_none=True)
    poses = torch.cat((primary, center + shift * u, step), dim=1)
    batch = projector.sample_rays(measured, 512)
    prediction = projector.project(
        field, batch.ray_indices, view_vectors=poses, ray_chunk_size=128, checkpoint=True,
    )
    loss = (prediction - batch.measurements).square().mean()
    loss.backward()
    optimizer.step()
```

每次调用都保留坐标变换的计算图，视野和参考图像中心固定，原始几何不变。可从可训练的角度、平移、间距参数用 Torch 运算构造各行。转换到投影器设备后以 float64 减去参考中心，再用投影器配置的精度求场值。大世界坐标建议从源头保留双精度。训练期间须确保参数有限、射线方向和探测器步长非零，且射线能横穿探测器线。传入动态位姿时每次投影检查一次完整视角表，在 CUDA 上包含一次标量同步。省略时直接复用固定几何。

射线裁剪在可见性改变、命中视野角点或触发近平行阈值时可能不可微。联合优化物体和几何时，物体平移与设备偏移可能难以区分。建议先用已知体模或固定参考位姿约束问题，再逐步放开参数。离散 CT 的重建与 [标定表解析识别](CT_ANALYTIC_CALIBRATION.md) 使用固定几何。

[偏移反演示例](../examples/refine_ct_geometry.py) 用 20 个视角生成合成数据，其中 15 帧训练、5 帧留出。探测器沿 U 轴的偏移为 `0.54 − 0.23 sin(2θ)` mm。固定几何用每条射线 192 个采样点生成测量，优化用 48 个点，留出评估用 96 个点。CPU 和 L40 运行时，两种束形的两个系数误差均小于 `5e-7` mm。扇束留出投影相对 L₂ 从 0.131 降至 `7.33e-8`，平行束从 0.243 降至 `2.03e-7`。该例使用已知体模、无噪声数据和匹配的偏移模型，实测数据还受噪声和模型误差影响。

```bash
python examples/refine_ct_geometry.py --beam fan --device cpu --checkpoint --verify
python examples/refine_ct_geometry.py --beam parallel --device cuda --checkpoint --verify
```

## 整图求值与显存

`render(field, image_shape=(512, 512))` 在同一物理视野的像素中心上求值，返回 `(H, W)`。省略分辨率时使用几何的参考尺寸。图像列随 X 增大，行随 Y 增大，可与同一几何的离散 CT 图像对齐。显示时可用 `origin="lower"` 使 Y 轴朝上。

```python
training_image = projector.render(field, image_shape=(128, 128), point_chunk_size=8192, checkpoint=True)
dx = training_image[:, 1:] - training_image[:, :-1]
dy = training_image[1:, :] - training_image[:-1, :]
image_prior = dx.abs().mean() + dy.abs().mean()

with torch.no_grad():
    image = projector.render(field, image_shape=(512, 512), point_chunk_size=32_768)
```

图像域损失可随投影域损失一起反传至场模型。`ray_chunk_size` 控制每次积分的射线数，`point_chunk_size` 控制每次整图求值的像素数。默认每次场求值以约 65,536 个点为目标。开启 `checkpoint=True` 时，反传按块重算坐标和场激活，以增加计算量换取较低峰值内存。输出张量、模型参数与调用方启用的其他计算图仍会占用内存。场应按点独立求值，使分块方式不改变场的定义。

在 L40 的一次预热后测量中，使用两层宽度为 64 的 MLP 同时计算 4,096 条射线和 `512 × 512` 图像。每条射线取 64 个积分点，块大小分别为 128 条射线和 8,192 个像素。开启重算后，前向及反传的 PyTorch 额外分配峰值从约 521 MiB 降为 12 MiB，耗时从约 114 ms 增为 246 ms，损失及参数梯度在数值容差内一致。

可运行示例从稀疏角二维投影优化一个可训练场，并在不同分辨率上生成图像。扇束示例使用 12 个训练视角，在 L40 上把 3 个留出视角的相对 L₂ 从 0.659 降至 0.091，输出 `96 × 112` 图像。[稀疏角训练示例](../examples/ct_continuous_field.py)

```bash
python examples/ct_continuous_field.py --device cuda --beam fan --checkpoint --verify
```

另用 2DeteCT 切片 4531 的高剂量扇束读数检验实测数据接入。沿用已有基准的暗场、平场和几何换算，从 3,600 视角中每 60 帧取一帧，再取 15 个视角训练、15 个独立视角评估。MLP 使用归一化 XY 与四个傅里叶频率，Adam 更新 220 步，每步抽取 512 条射线。L40 上留出线积分相对 L₂ 从 1.332 降至 0.149，并在同一视野生成 `256 × 256` 图像。该指标基于单切片的留出投影。[2DeteCT 数据论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10477177/) · [原始读数和几何换算](../benchmark_results/validate_2detect_raw.py)
