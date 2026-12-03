# 能谱 CT 实测验证

PMMA 梯级厚度检验拟合出的能量响应能否预测同一探测器像素的留出厚度。PTFE 平板检验从其他材料标定得到的响应能否预测独立材料的绝对透射。DTU 的光子计数体模数据用于验证实测校正、图像重建、留出视角重投影和空束噪声。Zhou 等人的实测组合板用于检验双材料透射预测和厚度分解。

完整的实测低剂量校正、材料体模重建和原始读数协方差基准记录在 [CT 原始读数与重建验证](CT_RAW_VALIDATION.md)。

```bash
python benchmark_results/validate_measured_spectral.py --device cpu
python benchmark_results/validate_measured_spectral.py --device cuda
```

脚本使用随源码包提供的 [图表数据](../benchmark_results/data/measured_spectral_transmission.json)，无需运行时联网。每个物理样本映射到一个独立批次，在图像中心射线上使用有已知等效路径长度的均匀体素。前向结果还与独立 Beer–Lambert 积分核对。质量衰减系数在 NIST 表格的能量节点之间作对数插值，按参考密度换算为 mm⁻¹。[PMMA 衰减表](https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/pmma.html) · [PTFE 衰减表](https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/teflon.html) · [NIST 参考密度](https://physics.nist.gov/PhysRefData/XrayMassCoef/tab2.html)

## PMMA 梯级留出验证

Rodriguez Luna 和 Das 的图 3 显示了 26–32 keV 能窗中 100 个像素的 PMMA 标定。脚本采用图中与其他曲线分离的最高计数轨迹，提取其 15 个实测圆点位置。用图轴换算为 0–70 mm 和每秒计数。原始曝光为 1 s，0 mm 样本用作空束计数。按厚度从小到大排列后，取隔点的 8 个样本拟合探测响应，其余 7 个样本仅用于验证。第一组拟合用 20–60 keV 候选能量，覆盖论文成像时采用的五个能窗。第二组用 20–100 keV，检查将候选范围扩至实际管电压上限时的结果。[论文 §2.2–2.3 与图 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC11676343/#f3)

| 响应 | 留出透射 RMSE | 留出厚度 MAE | 拟合响应平均能量 |
| --- | ---: | ---: | ---: |
| 名义能窗中点 | 0.1453 | 11.66 mm | 29 keV |
| 20–60 keV 拟合 | 0.0104 | 0.64 mm | 60.0 keV |
| 20–100 keV 拟合 | 0.0174 | 1.71 mm | 85.4 keV |

留出结果表明，单像素经验标定明显改善该组厚度的预测。两种候选范围得到的平均能量不同，且 20–60 keV 拟合落在上界。单一材料的这些透射测量对真实谱形的可辨识度有限。

## 独立 PTFE 平板与通量敏感性

Sidky 等人以 PMMA 和铝梯级体模标定各能窗，继而独立测量名义厚度 38.1 mm 的 PTFE 平板。脚本取图 5 中 9% 通量的四条能窗响应曲线，以颜色分离曲线、遮蔽图例，并在虚线短间隙内做线性插值，按横轴汇总到 1 keV 能量桶后分别归一化。图 6–9 提供每个能窗在不同通量下的实测透射。从 9% 和 54% 两栏各取探测器像素 3、7、…、59 的灰色加号。以 9% 时的响应不变，给出高通量的对照。各个能窗的空束归一化为 1，PTFE 材料采用 2.25 g/cm³ 的 NIST 参考密度。[论文 §II.E、§III.D、图 5–9](https://pmc.ncbi.nlm.nih.gov/articles/PMC9588681/)

| 光通量占探测器最大计数率 | 四个窗口的实测透射中位数 | 计算值低于实测的范围 | 路径反演中位数范围 |
| --- | --- | --- | --- |
| 9% | 0.110、0.180、0.238、0.274 | 2.22–4.47 个百分点 | 32.21–35.37 mm |
| 54% | 0.122、0.275、0.506、0.345 | 4.49–30.99 个百分点 | 15.92–30.51 mm |

这里的前向模型用固定能窗响应及材料衰减。论文使用额外的非线性通量校准；高通量读数与固定响应的差异说明定量测量需要探测器通量标定。9% 读数中的残差仍需用原始标定数据及实际 PTFE 密度核查。

后续基准从论文的矢量曲线恢复五个通量设置的平均标定，将多色透射与逐窗非线性响应串联，在全部 1,280 个独立 PTFE 读数上验证了厚度反演。[高通量跨材料验证](CT_PCCT_JOINT_VALIDATION.md#高通量跨材料透射与厚度反演)

图像坐标与换算锚点保存在数据文件里。按标记中心定位 ±2 像素计算，PMMA 分辨率约为 ±0.27 mm 和 ±12 counts/s，PTFE 透射约为 ±0.02–0.20 个百分点。能窗曲线的压缩、虚线插值和像素平均另有不确定性。上述透射数字是对发表图表的近似读取。

## DTU 光子计数体模

原始数据包含 128 个能道，每个能道有 3700 帧体模投影、100 帧空束和 640 个实测探测器像素。从中选取 HDF5 能道 32、44、56 和 70。能道编号沿用发布者的索引。按公布的扇束标定，源到旋转轴和探测器的距离为 81.66 mm 和 114.19 mm，像素间距为 0.08025 mm。根据 ASTRA 与 TacTomo 的坐标定义反转探测器轴，并将起始角设为 π/2，横向偏心量为 `+4.41 × 0.08025 mm`。[数据及发布者预处理代码](https://doi.org/10.5281/zenodo.4482071) · [实验论文](https://doi.org/10.1098/rsta.2020.0191)

空束使用 100 帧的均值。每个视角使用发布者窗口正中的 9 帧，保持窗口中心且避免训练和验证共用曝光帧。模块间 16 个插值像素用于重建，但从误差统计中排除。校正在读数域插值之后进行，保留归一化读数大于 1 时的有符号线积分。偶数索引的 180 视角用于重建，奇数索引的 180 视角仅用于重投影检验。

下载数据集的两个 HDF5 文件到同一目录后可复现。数据存放在项目外。提取脚本单独需要 `h5py`。

```bash
python -m pip install h5py
python benchmark_results/extract_dtu_pcct.py /path/to/dtu /tmp/dtu-channels.npz --channels 32 44 56 70
python benchmark_results/validate_dtu_pcct.py /tmp/dtu-channels.npz \
  --device cuda --methods fbp ossart --image-size 384 --filter hann --iterations 20 \
  --output /tmp/dtu-reprojection.json --save-arrays /tmp/dtu-reconstruction.npz
python benchmark_results/validate_dtu_detector_noise.py /tmp/dtu-channels.npz \
  --output /tmp/dtu-flat-noise.json
```

在 NVIDIA L40 上使用 384 × 384 像素、37.647 mm 视野和 6 个 OS-SART 子集得到下表。每个能道有 115,200 条有效实测留出射线。RMSE 在无量纲线积分上计算。

| HDF5 能道 | Hann-FBP 留出 RMSE | OS-SART 留出 RMSE | OS-SART 相对 L2 |
| ---: | ---: | ---: | ---: |
| 32 | 0.07894 | 0.07457 | 14.86% |
| 44 | 0.05989 | 0.05167 | 13.90% |
| 56 | 0.05440 | 0.04780 | 16.04% |
| 70 | 0.05381 | 0.04761 | 19.85% |

留出重投影检验了平场校正、几何换算和重建链在真实投影上的一致程度。这里使用每个能道的表观衰减。绝对材料浓度需要同一设备的能量响应和独立材料标定。[实验论文的碘浓度参考](https://doi.org/10.1098/rsta.2020.0191)

同一批图像另用 ASTRA 2.5.0 的 CPU `line_fanflat` 重投影。它积分每个分段常值像素内的射线路径，TacTomo 使用 Joseph 插值。两个投影算子在实测留出射线上的相对 L2 差异为 Hann-FBP 图像 2.26%–3.03%、OS-SART 图像 0.65%–0.69%。用 ASTRA 比较实测时，OS-SART 图像在四个能道上的留出 RMSE 也均小于 Hann-FBP 图像。[ASTRA 投影器](https://astra-toolbox.com/docs/proj2d.html)

```bash
python -m pip install astra-toolbox==2.5.0
python benchmark_results/compare_dtu_astra.py /tmp/dtu-reconstruction.npz
```

### 空束噪声

在前 50 个空束帧上，用各像素样本方差之和除以均值之和，得到比例系数 19.04。后 50 帧上，四个能道的方差/均值比分别为 18.71、18.39、19.03 和 19.55。使用留出集各像素的均值和这一个比例预测方差，各能道的合计误差在 3.6% 以内。去除各像素的均值并标准化后，能道间的相关系数绝对值最大为 0.014。原始 HDF5 提供的是浮点读数，该比例描述这次曝光协议的实测噪声尺度。独立的暗场和通量阶梯才能进一步区分增益、电子噪声和计数堆积。

## 实测 PMMA/铝组合板

Zhou 等人的光子计数扫描提供 80 kVp、0.5 mm 铝滤片和 15/30 keV 两个累积阈值下的组合板原始读数。同批次 `(0, 0)` mm 样本用作空束。低能窗按发布者的方法从总计数减去高阈值计数得到，本次校正采用零暗场。对束轴附近同一组 65 × 65 像素求平均。六个单材料标准用于拟合，三组同时含 PMMA 和铝的样本仅用于验证。[数据版本](https://zenodo.org/records/17328375) · [采集与标定论文](https://doi.org/10.1038/s41597-025-06246-4)

```bash
# Fetch selected files in verified byte ranges, about 29 MB total.
python benchmark_results/validate_walnut_transmission.py --output /tmp/walnut-transmission.json

# Reuse a local archive when available.
python benchmark_results/validate_walnut_transmission.py /path/to/CalibrationPhantomData.zip
```

衰减系数在 NIST 能量节点之间作对数插值。单能模型和名义能窗多色模型按 30 keV 分隔响应区间。有效多色模型允许两个计数能窗在 15–80 keV 内拟合独立能量响应。下表是三个留出样本上的透射 RMSE，单位为百分点，以及材料厚度 MAE。总计数由两个互斥能窗相加得到。[NIST PMMA 衰减](https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/pmma.html) · [NIST 铝衰减](https://physics.nist.gov/PhysRefData/XrayMassCoef/ElemTab/z13.html)

| 探测响应模型 | 低能窗 RMSE | 高能窗 RMSE | 总计数 RMSE | PMMA MAE | 铝 MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 拟合单能 | 3.12 | 2.14 | 2.52 | 2.60 mm | 0.91 mm |
| 名义能窗多色 | 2.27 | 0.95 | 1.38 | 3.50 mm | 0.88 mm |
| 有效多色 | 0.62 | 0.95 | 0.73 | 1.30 mm | 0.26 mm |

有效多色模型对 `(10, 1)`、`(20, 3)`、`(30, 4)` mm 的估计分别为 `(8.54, 1.15)`、`(19.22, 2.96)`、`(31.66, 3.41)` mm。透射对双材料厚度的雅可比条件数为 20.4–26.7，透射的小误差会放大为材料厚度偏差。有效响应描述此设备和采集条件下的测量，真实源谱和散射贡献需要独立标定。
