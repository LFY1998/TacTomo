# 成像实用工具

| 模块 | 工具 | 用途 |
| --- | --- | --- |
| `tactomo.ct.tools` | `fan_to_parallel`、`parallel_to_fan`、`PlanarRebinPlan`、`cone_to_fan_slice`、`helical_to_fan_slice`、`helical_to_parallel_slice`、`HelicalRebinPlan`、`reproject` | 重排二维和螺旋投影、复用重排计划、提取共面探测器行、在另一采集几何上生成投影 |
| `tactomo.ct.tools` | `simulate_metal_artifacts`、`simulate_low_dose` | 生成配对的金属伪影数据、在投影域仿真低剂量噪声 |
| `tactomo.mri.tools` | `trajectory_to_cycles_per_pixel`、`extract_cartesian_acs`、`estimate_density_compensation` | 转换设备轨迹的坐标顺序和单位，截取中心 ACS，估计非笛卡尔密度权重 |
| `tactomo.spect.tools` | `triple_energy_window_scatter` | 用两侧能窗估计光峰窗散射计数及泊松方差 |
| `tactomo.pet.tools` | `histogram_coincidences` | 将列表模式事件分箱为符合计数和 TOF 直方图 |
| `tactomo.ultrasound.tools` | `rf_to_iq`、`rf_envelope`、`rf_to_bmode` | RF 复解调、包络提取和 B 模式对数压缩 |
| `tactomo.oct.tools` | `linearize_kspace`、`bscan_decibels` | 扣除光谱背景、重采样到均匀波数、显示 B 扫描 |

各模块接受 NumPy 和 PyTorch 数组。MRI 与 OCT 工具返回 PyTorch 张量。CT 重排和切片提取、PET 分箱、超声及公用显示工具保留输入数组类型。SPECT 在两个输入均为 NumPy 时返回 NumPy。直接变换保留 PyTorch 张量的设备。`reproject()` 继承两个扫描仪的执行配置，同时启用可微 Torch 路径时可反传。PET 分箱提供整数计数。

## CT 投影转换

| 输入和目标 | 入口 | 条件 |
| --- | --- | --- |
| 平板扇束 → 平行束 | `fan_to_parallel(data, fan, parallel)` | 参数化二维几何，同一世界坐标系与长度单位，输入为 `(..., A, U)` 线积分 |
| 平行束 → 平板扇束 | `parallel_to_fan(data, parallel, fan)` | 同上 |
| 共面锥束 → 单层扇束 | `cone_to_fan_slice(data, cone)` | `(..., A, U, V)` 线积分。所有源共处一个 XY 平面，U 方向平行于该面，X/Y 体素间距相等 |
| 螺旋锥束 → 单层扇束 | `helical_to_fan_slice(data, cone, fan, z=z_mm)` | 在投影域重排 `(..., A, U, V)` 线积分，输出目标扇束的 `(..., A, U)` |
| 螺旋锥束 → 单层平行束 | `helical_to_parallel_slice(data, cone, parallel, z=z_mm)` | 直接重排到目标平行束射线，输出 `(..., A, U)` |
| 圆轨道锥束 ↔ 螺旋锥束 | `reproject(data, source_scanner, target_scanner)` | 两个 `CTSimulator` 使用相同体积网格、物理单位和布局。先按源配置重建，再对目标几何投影 |
| 锥束或螺旋 → 单层扇束或平行束 | `reproject(data, source_scanner, target_scanner, axial_slice=z)` | 先完成三维重建，再取零基 Z 索引上的切片投影。二维目标与切片的物理网格及批次、通道布局一致 |

二维重排用等价射线的角度与横向偏移做双线性插值。扇束的源到面板射线段需覆盖成像物体。覆盖不足默认报错。`fill_value` 指定缺测值，`return_mask=True` 返回目标 `AU` 网格的几何覆盖掩膜。应在重建前处理这些缺测射线。掩膜反映几何与插值邻域，设备坏道和丢帧由数据质量标记表示。原始读数可先使用暗场与平场转换成线积分。[扇束射线重排参考](https://www5.informatik.uni-erlangen.de/fileadmin/persons/MaierAndreas/maier/Hornegger16-CRB.pdf#page=5) · [CT 原始读数校正](QUICKSTART.md#从原始强度重建)

```python
from tactomo.ct.tools import fan_to_parallel

parallel_data, covered = fan_to_parallel(
    fan_line_integrals, fan_geometry, parallel_geometry,
    fill_value=float("nan"), return_mask=True,
)
```

反复处理同一对参数化几何时，可构造一次 `PlanarRebinPlan(source_geometry, target_geometry)`，再调用 `plan(sinogram, fill_value=..., return_mask=True)`。计划复用固定几何的插值索引和权重，也接受不同的前导批次维度。构造时默认用 CPU 准备几何，可用 `device="cuda"` 加速这一过程。应用时按输入设备执行，并缓存最近使用的设备和计算精度对应的索引与权重。返回的 `covered` 可作为采用 `CGLSConfig` 的扫描仪的重建权重。[重排与缺测重建示例](../examples/masked_ct_rebin.py)

共面提取返回 `(fan_data, fan_geometry)`。默认读取实际落在源平面的探测器行。偶数行探测器的源平面可能在两行之间，可显式选 `interpolation="linear"` 近似该虚拟行。二维重建的 `(H,W)` 对应锥束体积中的 `(Y,X)`。跨三维轨迹时，`reproject()` 先逆解源数据，再用目标几何生成线积分。结果受源数据覆盖和重建误差影响。[螺旋 CT 重建](QUICKSTART.md#螺旋-ct-重建)

```python
from tactomo.ct.tools import cone_to_fan_slice, reproject

fan_data, fan_geometry = cone_to_fan_slice(circular_data, circular_scanner.geometry)
synthetic_helix = reproject(circular_data, circular_scanner, helical_scanner)
synthetic_circular = reproject(helical_data, helical_scanner, circular_scanner)
synthetic_parallel_slice = reproject(helical_data, helical_scanner, parallel_scanner, axial_slice=8)
```

### 螺旋投影域重排

`z` 是扫描世界坐标中的物理高度，单位取自几何。输入使用校正后的线积分。源支持 `ConeBeamGeometry.from_helix()`，也支持满足同一几何条件的 `from_vectors()` 标定结果。源位置的 XY 投影须落在同一圆上，旋转和 Z 位移按采集顺序单调推进，相邻视角的间隔须小于 180°，面板 U 水平、V 竖直。支持探测器偏移、反向采集以及非均匀视角。二维目标使用其世界坐标中的实际射线，源与目标几何使用同一坐标系及长度单位。

默认 `method="180li"` 同时使用同向和共轭射线，`method="360li"` 使用同向射线。多排面板还利用探测器行来夹住目标 Z。重排在射线与旋转轴最近的横向位置计算有效高度，并用锥角余弦换算横向路径长度。平行束入口直接匹配目标平行射线，避免再经过一次扇束插值。精度受锥角、每圈轴向进给、视角采样及物体轴向变化影响。源与目标扇束的源到面板线段应覆盖成像物体。 [多排 CT 螺旋插值](https://pubmed.ncbi.nlm.nih.gov/15833981/)

`method="cone-linear"` 先把候选射线移到目标 Z，再在零有符号锥斜率两侧做线性插值，抵消一阶倾斜误差。两侧覆盖不足时，该射线使用 `180li`。

`method="cone-consistency"` 进一步处理只有单侧锥斜率的射线。它用邻近两个轴位的辅助正弦图估计一阶锥角误差。校正依赖完整的积分路径和至少一侧近空气边界，截断或缺测导致条件不足时保留 `cone-linear` 的结果。相邻轴位的差分会受噪声和物体沿 Z 的急剧变化影响。两种方法都返回原始的几何覆盖掩膜。 [投影一致性原理](https://pmc.ncbi.nlm.nih.gov/articles/PMC2886312/)

```python
from tactomo.ct.tools import helical_to_fan_slice, helical_to_parallel_slice

z_mm = 12.5  # 仅当几何的 unit="mm" 时用毫米
fan_sinogram, fan_covered = helical_to_fan_slice(
    line_integrals, helical_geometry, fan_geometry,
    z=z_mm, method="cone-linear", fill_value=float("nan"), return_mask=True,
)
parallel_sinogram, parallel_covered = helical_to_parallel_slice(
    line_integrals, helical_geometry, parallel_geometry,
    z=z_mm, method="cone-consistency", fill_value=float("nan"),
    return_mask=True, ray_chunk_size=32768,
)
```

覆盖不足的射线默认报错，提供 `fill_value` 时可用 `return_mask=True` 识别缺测位置。掩膜表示几何覆盖。NumPy 输入走 CPU，Torch 张量按其设备执行，在 CUDA 上执行重排计算并保留对输入线积分的梯度。`ray_chunk_size` 控制单批目标射线数，可降低临时显存占用。 [可复现的速度和精度对比](../benchmark_results/helical_rebin_report.md)

在同一个 Z 层、同一对几何上反复训练时，可以用 `HelicalRebinPlan` 一次计算插值索引与权重。构造时指定输入所在设备，默认 CPU。计划保留插值表，显存随目标射线数增长。`ray_chunk_size` 限制单次求值的射线数。每次传入新投影时，`cone-consistency` 会根据当前测量检查边界条件。改变 Z、几何或设备时需重新构造计划。

```python
from tactomo.ct.tools import HelicalRebinPlan

plan = HelicalRebinPlan(
    helical_geometry, fan_geometry, z=12.5, method="cone-linear",
    device=line_integrals.device, ray_chunk_size=8192,
)
prediction, covered = plan(line_integrals, fill_value=0, return_mask=True)
loss = (prediction[..., covered] - measured_fan[..., covered]).square().mean()
```

## CT 金属伪影和低剂量噪声

`simulate_metal_artifacts()` 接受配置好的 `SpectralCT` 和含金属的材料分数图。用 `metal_material_indices` 标记金属材料轴上的索引，再给出同网格的无金属 `reference_scene`，或指定接收金属分数的 `replacement_material_index`。扫描仪的能谱、探测器、散射和重建配置共同决定结果。[能谱与探测器配置](CT_PHYSICS.md)

```python
import torch

from tactomo.ct.tools import simulate_metal_artifacts

generator = torch.Generator(device=scanner.device).manual_seed(7)
pair = simulate_metal_artifacts(
    scanner, scene, metal_material_indices=(1,), replacement_material_index=0,
    generator=generator,
)
training_input = pair.noisy_reconstruction
training_target = pair.reference_reconstruction
```

返回值包括三组读数 `expected_readout`、`sampled_readout`、`reference_readout`，以及对应的 `noiseless_reconstruction`、`noisy_reconstruction`、`reference_reconstruction`。`metal_trace` 是名义射线是否穿过金属的布尔掩膜，布局为 `BAU` 或 `BAUV`，不含曝光和能窗轴。有限焦点、散射及面板展宽可影响掩膜以外的读数。参考重建沿用同一多色协议，保留背景材料的束硬化。`minimum_transmission` 默认 `1e-6`，控制极低读数在取对数前的限幅。

`simulate_low_dose(counts, dose_fraction, input_kind=...)` 在投影域模拟固定谱形下的相对光通量变化。`dose_fraction` 可以是 `(0, 1]` 内的标量，也可按视角或探测单元广播到读数形状。

| `input_kind` | 输入数据 | 噪声模型 |
| --- | --- | --- |
| `"expected_photons"` | 原曝光的期望光子计数 | 均值乘剂量比例后重新做泊松采样。可在采样后施加 `gain`、`dark_offset` 和独立的 `read_noise_std` |
| `"observed_counts"` | 线性光子计数探测器的原始整数计数，能窗互斥 | 对已有光子做二项抽稀。配对的高低剂量数据共享部分噪声 |

```python
from tactomo.ct import FlatFieldCalibration
from tactomo.ct.tools import simulate_low_dose

dose = 0.25
low = simulate_low_dose(high_raw_counts, dose, input_kind="observed_counts", generator=generator)
image = scanner.reconstruct(low, calibration=FlatFieldCalibration(flat=high_air_counts * dose))
```

上例使用零偏置、单位增益的线性光子计数设置。重建须配对相同曝光下的空束。增益和暗场开启时，期望读数模式对应 `gain * dose * high_air_photons + dark_offset`。线积分、能量积分 ADU 和发生脉冲堆积的计数无法直接作为抽稀输入。从材料图仿真能量积分或堆积时，直接缩放原 `XRaySpectrum.photons`，以同一探测器构造低通量 `SpectralCT`，并用这个扫描仪的 `sample()` 和 `air_scan()`。如果改变曝光时长，通量相关的探测器配置也应使用对应曝光时间。[探测器采样与标定](CT_DETECTOR.md) · [投影域抽稀实验](https://pubmed.ncbi.nlm.nih.gov/32294635/)

金属工具使用扫描仪配置的 CPU 或 CUDA 设备；低剂量工具默认跟随张量设备，并支持 NumPy 输入显式指定 `device="cuda"`。随机采样使用计算设备上的 `torch.Generator`。示例使用按 1 keV 积分的有滤过钨靶谱，可选生成两种工具的对照图。[示例](../examples/ct_artifact_simulation.py) · [管谱生成方法](https://doi.org/10.1002/mp.14945)

```bash
python examples/ct_artifact_simulation.py --device cuda --verify --figure /tmp/ct-artifacts.png
```

## MRI 轨迹、ACS 与密度补偿

`trajectory_to_cycles_per_pixel()` 将设备坐标转换到 `NonCartesianMRI` 使用的 `(ky,kx)` cycles/pixel。显式声明 `xy` 或 `yx` 顺序。物理单位 `cycles/mm`、`rad/mm` 需要传入 `(dy,dx)`，`cycles/fov` 需要目标 `(H,W)`。它保留样本顺序和前导轴。接入算子前应将坐标和 k 空间数据按相同样本顺序整理。`extract_cartesian_acs(kspace, (h,w))` 从 DC 居中的末两轴取中心窗口，保留线圈轴，并返回切片视图。[MRI 采集与标定](MRI.md) · [MRD 原始采集格式](https://ismrmrd.readthedocs.io/en/stable/mrd_raw_data.html)

```python
from tactomo.mri.tools import extract_cartesian_acs, trajectory_to_cycles_per_pixel

trajectory_kykx = trajectory_to_cycles_per_pixel(
    scanner_trajectory, units="rad/mm", order="xy", pixel_spacing_mm=(0.8, 0.8),
)
acs = extract_cartesian_acs(centered_kspace, (24, 24))
```

`estimate_density_compensation(trajectory, image_shape)` 为非笛卡尔二维轨迹估计密度补偿权重。输入是与测量顺序一致的 `(N,2)`、单位为 cycles/pixel 的 `(ky,kx)` 坐标。权重可用于带密度补偿的 gridding 伴随或灵敏度标定。[MRI 密度补偿用法](MRI.md#非笛卡尔密度补偿)

## PET 列表模式与 SPECT 散射

`histogram_coincidences(geometry, detector_pairs)` 接收 `(N,2)` 的整数探测器 ID。输出 `L` 轴按 `RingGeometry.detector_pairs` 排列。同时传入 `tof` 和 `time_difference_ps` 可获得 `(L,T)`。时差按输入顺序取第一个探测器的到达时刻减第二个，单位为 ps。交换探测器时会自动调整符号。时间箱左闭右开，只统计窗内且符合配置的事件。大数据可分块处理后累加计数。[PET 探测器与 TOF 约定](PET.md#飞行时间)

`triple_energy_window_scatter()` 要求三个能窗同步采集，输入为两侧窗计数和三个窗宽（keV）。结果可作为原始光峰计数做 ML-EM 的加性 `background`。`return_variance=True` 返回 `(scatter, variance)`，方差按两侧窗计数为独立泊松变量计算。[Ogawa 等，三能窗散射估计](https://doi.org/10.1109/42.97591) · [SPECT 重建](SPECT.md#期望采样和重建)

```python
from tactomo.pet.tools import histogram_coincidences
from tactomo.spect.tools import triple_energy_window_scatter

counts = histogram_coincidences(pet_geometry, detector_ids, tof=tof, time_difference_ps=arrival_delta_ps)
background = triple_energy_window_scatter(
    low_counts, high_counts, lower_width_kev=6, photopeak_width_kev=24, upper_width_kev=6,
)
activity = spect_scanner.reconstruct(photopeak_counts, background=background)
```

## 超声 RF 和 OCT 光谱

`rf_to_iq(rf, sample_rate=..., center_frequency=...)` 沿默认末轴将 RF 转成同采样率的复基带。频率单位为 Hz，首样本时间 `time_origin` 以秒表示。解调保留原采样长度，低通滤波和抽取可接在输出之后。`rf_to_bmode()` 对波束形成后的实 RF 做包络与 dB 显示，默认深度轴为 `-2`。[超声 RF 与波束形成](ULTRASOUND.md)

`linearize_kspace(raw, calibration, layout="XK")` 返回 `(fringe, k_rad_mm)`，在探测器原始顺序扣除背景并插值到升序均匀波数。输出用于检查标定或接入自定义频域处理。`OCTFFTReconstructor` 可直接处理原始光谱，并使用同一重采样映射。`bscan_decibels()` 对 `XZ` 或 `BXZ` 深度剖面取幅值后做 dB 显示。超声与 OCT 的显示默认用整个输入的峰值，比较不同采集时可指定相同的线性幅度 `reference`。[OCT 光谱标定](OCT.md#带标定的-fft-重建)

```python
from tactomo.oct.tools import bscan_decibels, linearize_kspace
from tactomo.ultrasound.tools import rf_to_bmode, rf_to_iq

iq = rf_to_iq(channel_rf, sample_rate=20e6, center_frequency=5e6, axis=-1)
bmode = rf_to_bmode(beamformed_rf, dynamic_range_db=60)
fringe, k_rad_mm = linearize_kspace(raw_spectra, oct_calibration, layout="XK")
bscan = bscan_decibels(depth_profile, layout="XZ", dynamic_range_db=60)
```

## 公共可视化与指标

安装绘图依赖后即可在脚本、Notebook 和无界面环境里使用相同接口。

```bash
pip install -e '.[viz]'
```

| 工具 | 输入与结果 |
| --- | --- |
| `plot_images(images)` | 选好的单张或多张 2D 图像，对比图像使用共享显示范围 |
| `plot_slices(volume, axes=(0, 1, 2), indices=None)` | 一个 3D 体，按指定轴取切片，默认每轴取中心 |
| `plot_comparison(reference, estimate)` | 同形 2D 图像，显示参考、估计与绝对误差 |
| `amplitude_to_db(amplitude, dynamic_range_db=60, reference=None)` | 对非负幅度做 `20 log10` 变换，截到 `[-dynamic_range_db, 0]` |
| `rmse(reference, estimate)` | 同形数组的均方根误差，复数使用复值差的幅度。完全一致时反传的梯度为零 |
| `psnr(reference, estimate, data_range=...)` | 使用显式强度范围的 PSNR |

调用绘图前自行选择批次和通道。MRI 的复数输入须显式选 `component="magnitude"`、`"phase"`、`"log_magnitude"`、`"real"` 或 `"imag"`。`plot_comparison` 的误差为原始数值差的幅度，显示组件只控制左侧两张图。绘图函数返回 Matplotlib Figure，由调用者展示或保存。

```python
from tactomo.tools import plot_comparison, plot_slices, psnr, rmse

# 对 BCHW 数据显式取出第一个样本和通道
fig = plot_comparison(reference[0, 0], prediction[0, 0])
fig.savefig("comparison.png", dpi=150)

# 从 (X,Y,Z) 体数据选择三个中心切片
volume_fig = plot_slices(volume)
error = rmse(reference, prediction)
score = psnr(reference, prediction, data_range=1.0)
```
