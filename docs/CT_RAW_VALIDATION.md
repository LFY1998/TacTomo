# CT 原始读数、材料与重建验证

## 逐视角扇束与平行束实测

两组都用逐视角向量导入，每四帧取两帧做 OS-SART，其余两帧保留作重投影评分。这样，参与重建的视角间隔随采集序列变化。所有迭代使用同一套几何和强度校正。

扇束使用 Zhou HAP 体模的实测高能窗。源距离、探测器距离和 U 中心取自采集表，旋转使用每帧实际编码器读数。64 帧的实测角度与拟合均匀序列最大相差 0.151°。平行束使用 HTTomo 的 ESRF 体模数据，零基探测器行索引为 64。用 20 帧平场和 20 帧暗场校正，从 NeXus 读取角度，仅在 90 个重建视角上按投影一阶矩拟合旋转轴。拟合轴为零基探测器像素 79.516。[Zhou 采集与数据](https://doi.org/10.5281/zenodo.17328375) · [HTTomo 数据说明](https://diamondlightsource.github.io/httomo/getting_started/quickstart.html)

| 采集 | 重建 / 留出视角数 | 留出射线数 | 留出透射 RMSE，1 轮 → 8 轮 |
| --- | ---: | ---: | ---: |
| 扇束 | 32 / 32 | 10,400 | 3.99 → 2.40 个百分点 |
| 平行束 | 90 / 90 | 14,400 | 7.63 → 3.37 个百分点 |

扇束仅按物体射线范围评分，平行束用有效读数评分。该对照检验实测数据导入和重建，两个迭代点共用逐视角几何。扇束面板的固定参数沿用采集表。平行束按像素单位重建。[复现脚本](../benchmark_results/validate_calibrated_planar.py)

```bash
curl -fL https://raw.githubusercontent.com/DiamondLightSource/httomo/affb6bf8101dcdb647aa2c16436d4e93f4922987/tests/test_data/tomo_standard.nxs -o tomo_standard.nxs
python benchmark_results/validate_calibrated_planar.py --parallel-nexus tomo_standard.nxs --device cpu
python benchmark_results/validate_calibrated_planar.py --fan-cache /tmp/tactomo-hap --device cuda
```

平行束读取需要 `h5py`。扇束复用下文 HAP 示例的缓存与数据依赖。

## 逐视角锥束标定

CONRAD 公开了真实 C 臂的 133 个投影矩阵，源点世界 Z 坐标跨度为 17.71 mm。用发布方的 0.308 mm 探测器间距确定物理尺度，在中央区域按 16 像素间隔选取射线。投影均匀长方体并与直接由投影矩阵计算的解析交长比较。CPU 和 L40 上的交长 RMSE 均为 **1.93×10⁻⁵ mm**，相对 L2 误差约为 1.12×10⁻⁶。这个对照使用实测几何与解析体模。[CONRAD 数据说明](https://www5.cs.fau.de/conrad/data/heart/index.html)

同一脚本另读取公开圆柱样品的实测 PNG 投影。它按原采集角度把 72 个不等间隔视角的几何与数据对齐，做 5×5 合并及空气条带归一化。另留出 36 帧，1 轮和 6 轮 OS-SART 的重投影相对 L2 误差分别为 86.61% 和 86.51%。该扫描公布的是圆轨迹设备距离及帧角度，原始数据使用首帧边缘作为平场代理。这个结果验证了实测数据、缺采样视角和重建接口的连接，误差反映了这组近似几何和归一化下的定量局限。[圆柱样品和采集参数](https://github.com/thmspllgr/CBCT-Reconstruction/tree/530e74944a28c030ebfc10ea18983dca8609af6f) · [复现脚本](../benchmark_results/validate_calibrated_cone.py)

```bash
curl -fL https://www5.cs.fau.de/fileadmin/research/Projekte/Conrad/projtable_133.txt -o projtable_133.txt
python benchmark_results/validate_calibrated_cone.py --conrad-matrices projtable_133.txt --device cpu
python benchmark_results/validate_calibrated_cone.py --cbct-data CBCT-Reconstruction/data/360 --device cuda
```

## 2DeteCT 实测低剂量扇束数据

使用 CWI FleX-ray 的 2DeteCT 切片 4531。低剂量和高剂量模式各有 3600 个独立采集角度，以及暗场、扫描前平场和扫描后平场。相邻探测器列按发布方流程求和。高剂量空束扣暗中位读数为低剂量的 32.31 倍。低剂量两次平场的扣暗净信号中位变化为 −2.03%。发布的每张参考场已平均 100 个原始帧。[实验与采集说明](https://doi.org/10.1038/s41597-023-02484-6) · [经校验的切片存档](https://huggingface.co/datasets/deepinv/images/resolve/64648680cd59d28f35d14aa0fe7b1addeaf3f718/2DeteCT_slices_4001-5000_slice04531.zip)

用两次平场的均值与暗场校正投影。未扣暗和扣暗时，配对低、高剂量线积分 RMSE 分别为 0.494 和 0.142。脚本另用独立 NumPy 公式逐元素核对校正。重建使用均匀选择的 360 个拟合视角，在位于相邻拟合角中间的 360 个采集视角上评估，留出集每种剂量含 344,160 条射线。高剂量图像参考由发布方从 3600 视角重建，按公布坐标和像素尺寸换算为 mm⁻¹。[实测重建脚本](../benchmark_results/validate_2detect_raw.py)

| 512² 重建 | 低剂量图像的留出高剂量线积分 RMSE | 低剂量图像相对高剂量发布图的 NRMSE | 高剂量同协议留出 RMSE |
| --- | ---: | ---: | ---: |
| Hann FBP | 0.07815 | 132.34% | 0.03525 |
| OS-SART，12 轮 | 0.04687 | 30.04% | 0.03741 |

在同一低剂量跨协议比较中，预测扣暗强度的相对 RMS 差从 6.49% 降至 4.63%。发布的高剂量图在同一留出角上的线积分 RMSE 为 0.03139。图像和投影比较均使用发布坐标与物理单位。该切片的参考场是平均帧，用于偏置和增益校正。重复帧时间方差及独立散射量没有由该采集分离。

```bash
python benchmark_results/validate_2detect_raw.py 2DeteCT_slices_4001-5000_slice04531.zip \
    --device cuda --figure /tmp/2detect.png
```

### 实测低剂量投影的缺测掩膜

沿用切片 4531 和 360/360 视角切分，在低剂量输入上移除索引 `360:464` 的探测器列。两组都在 192² 网格上做 32 次 CGLS，`regularization=0.05`。保留的低剂量射线占 89.12%。在 L40 的一次运行中，留出高剂量线积分相对 L2 从约 **30.7% 降至 10.3%**。相对发布的全视角图像，ROI 误差从约 126% 降至 113%。该设置下图像误差仍高，数据来自单个切片，探测器缺口在实验中加入。[复现脚本](../benchmark_results/validate_2detect_masked_cgls.py)

```bash
python benchmark_results/validate_2detect_masked_cgls.py 2DeteCT_slices_4001-5000_slice04531.zip --device cuda
```

### 实测低剂量 OS-SART 训练

同一切片按采集角度划出三组，每组 60 个视角。低剂量第 0 组输入重建，高剂量第 20 组监督透射，最后在高剂量第 40 组评估。每组在 3600 个采集角度中以 60 为步长。一个有 10 个参数的 `Conv2d` 从零初始化并学习低剂量净读数的乘性校正。暗场和平场校正后求对数，进入 96² 非负 OS-SART，每次执行两轮和四个固定子集。重投影的透射与高剂量数据形成损失。

| 单切片，12 步 Adam | 初始 | 训练后 |
| --- | ---: | ---: |
| 监督视角透射 MSE | 0.004100 | 0.003690 |
| 留出视角透射 RMSE | 6.398 个百分点 | 6.066 个百分点 |
| 留出原始读数 RMSE | 2297.73 | 2182.69 |
| 留出对数投影 RMSE | 0.12346 | 0.12951 |

留出集共有 57,360 条射线，原始读数误差以探测器合并后的读数为单位。CPU 与 L40 的结果在表内精度下一致。L40 训练的额外 CUDA 分配峰值约 3.05 MiB，12 次更新后的已分配字节数保持稳定。透射损失降低，同时留出对数误差有上升。该实验验证了实测数据接入、正反传和留出预测，在单个切片上估计的校正需要其他切片上的独立检验。[训练脚本](../benchmark_results/train_ossart_2detect.py)

```bash
python benchmark_results/train_ossart_2detect.py 2DeteCT_slices_4001-5000_slice04531.zip \
    --device cuda --torch-threads 4 --output /tmp/ossart-2detect.json --figure /tmp/ossart-2detect.png
```

可选的 `--astra-reference` 通过 ASTRA 2.5.0 的 `line_fanflat` 导出稀疏系统矩阵，并以独立的行和列求和实施同序更新。该参考在训练前的图像与 TacTomo 的相对 L2 差为 1.73%，其中包括射线离散差异。再用 ASTRA 独立投影 TacTomo 训练前后的图像，得到留出原始读数 RMSE 2292.58 → 2177.54，对数投影 RMSE 0.12323 → 0.12929。训练和超参数保持原设置。[ASTRA 二维投影器接口](https://astra-toolbox.com/docs/proj2d.html)

数据加载需要 Pillow，作图需要 Matplotlib。安装可选的 `astra-toolbox==2.5.0` 后，加 `--astra-reference` 即可复跑独立对照。

### 2DeteCT 未加滤片采集的束硬化

同一切片另有 60 kV、60 W、无附加滤片的模式 3。模式 2 使用 90 kV、90 W 和 0.1 mm 锡、0.2 mm 铜及 0.5 mm 铝。两种模式分别使用对应批次的暗场及扫描前后平场均值。使用三个互斥的视角组，每组 60 个视角，分别拟合模式间透射关系、重建模式 3、评估留出视角。用标定组检验角度和探测器列配准，两种模式沿用发布几何和零附加位移。[采集论文](https://doi.org/10.1038/s41597-023-02484-6) · [复现脚本](../benchmark_results/validate_2detect_beam_hardening.py)

以模式 2 的投影为有效厚度参照，分别拟合单能比例和带有 20、50 keV 水衰减节点的两能量透射曲线。在 51,434 条留出穿物体射线上，模式 3 的透射 RMSE 从 5.32 降至 3.13 个百分点。在以标定集高分位确定的厚射线中，从 2.85 降至 0.58 个百分点。用 `SpectralCT.material_equivalent_paths()` 在重建组反查等效路径，对照独立 NumPy 插值，再在相同 256² 网格上做 Hann FBP。[液态水衰减数据](https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/water.html)

| 输入与校正 | 模式 2 留出线积分 RMSE | 模式 2 留出原始读数 RMSE | 模式 2 发布图像 NRMSE |
| --- | ---: | ---: | ---: |
| 模式 3，单能比例 | 0.14389 | 2566.64 | 46.63% |
| 模式 3，两个能量节点 | 0.09295 | 2094.49 | 52.33% |

模式 2 留出评分使用 57,360 条射线。两能量校正改善了跨模式重投影误差。相对发布的全视角图像，重建 NRMSE 增大。同模式 3 的留出重投影原始读数 RMSE 也从 8147 增到 9588。有效响应包含同切片的材料混合与设备影响。绝对物理能谱、材料组成和散射需独立标定。

```bash
python benchmark_results/validate_2detect_beam_hardening.py 2DeteCT_slices_4001-5000_slice04531.zip \
    --device cpu --torch-threads 4 --output /tmp/2detect-beam-hardening.json \
    --figure /tmp/2detect-beam-hardening.png
```

读入原始图像和拟合需要 Pillow 与 SciPy。作图需要 Matplotlib。

## Zhou 光子计数 HAP 插棒定量

从公开扫描提取 64 对 Total 和 High 投影，管电压 80 kV。用已知 PMMA 和铝平板拟合各窗的有效多色色谱，实体 HAP 插棒未参与标定。每对投影用测得的平场和物体外射线校正通量变化，取中央五个有效探测器行和每四列相邻像素的聚合读数。用 `Total - High` 得到互斥的低能窗，在中心平面上做扇束材料反演和 Hann-FBP。HAP 衰减使用发布方材料表，基体用 PMMA 等效近似。该采集未提供独立暗场、散射场或每根插棒的空间标签。[实验与数据](https://doi.org/10.5281/zenodo.17328375) · [数据论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12714755/)

| 重建 | 按浓度排序的 ROI 均值（标称 50 / 100 / 200 mg/cm³） | 留出透射 RMSE，低窗 / 高窗 |
| --- | ---: | ---: |
| 单能 | 30.83 / 66.05 / 137.13 mg/cm³ | 4.60 / 2.70 个百分点 |
| 有效多色 | 25.65 / 72.96 / 167.23 mg/cm³ | 5.55 / 3.07 个百分点 |
| 有效多色，Poisson 方差加权 | 26.40 / 73.71 / 167.96 mg/cm³ | 5.27 / 2.90 个百分点 |

留出评分用交错选择的 32 个视角拟合，在另外 32 个视角上重投影，每个能窗有 10,400 条实测射线。上表 ROI 来自全部 64 角。窗间加权假定聚合后的互斥读数近似独立 Poisson，方差由测量的计数估计。标称最高浓度插棒的偏差从约 −63 mg/cm³ 缩小到约 −32 mg/cm³。多色重投影在这组留出视角上的透射误差高于单能模型。这个基准的绝对浓度同时受树脂等效、散射和稀疏角重建影响。[实测材料脚本](../benchmark_results/validate_walnut_hap.py)

```bash
python benchmark_results/validate_walnut_hap.py /tmp/tactomo-hap --download --device cuda \
    --output /tmp/hap.json --save-arrays /tmp/hap-reconstructions.npz
```

脚本按 ZIP 字节范围下载并校验选中的采集，公开数据传输约 230 MB。也可用 `--phantom-archive`、`--table-archive` 和 `--slab-source` 读取本地数据。

### 从原始计数直接重建材料图

同一采集对比单能逐射线 FBP、多色逐射线 FBP 和 `reconstruct_materials_joint()`。探测谱仍只用独立的 PMMA 与铝标准采集标定。把 64 对投影拆为交错两半，用偶数位的 16 个角度拟合候选并用另外 16 个偶数位选平滑系数。最终以 32 个偶数位角度重建，仅用 32 个奇数位角度评分。联合拟合使用平场归一化原始计数，在目标中屏蔽内插读数和用于测量通量漂移的两侧空气区。三个输出共用非负截断和 15.5 mm 半径圆形后处理。[实测联合重建脚本](../benchmark_results/validate_zhou_joint.py)

| 重建 | 留出透射 RMSE，低窗 / 高窗（百分点） | 留出原始读数 RMSE，低窗 / 高窗（计数） |
| --- | ---: | ---: |
| 单能逐射线 + FBP | 4.62 / 2.71 | 1266 / 879 |
| 多色逐射线 + FBP | 5.57 / 3.08 | 1527 / 1001 |
| 多色联合拟合 | 2.84 / 2.24 | 775 / 725 |

表中为 L40 上每窗 10,336 条物体区留出射线的结果。CPU 与 CUDA 的透射 RMSE 最大差为 0.012 个百分点。插棒以 16 视角初步重建的 HAP 浓度排序固定匹配标称 50、100、200 mg/cm³。该匹配下，多色逐射线与联合重建的三个插棒浓度平均绝对偏差分别为 21.91 和 24.41 mg/cm³。基体 ROI 的表观 HAP 均值从 16.86 降至 5.54 mg/cm³。原始计数拟合改善了留出预测，插棒绝对浓度仍受基体等效、散射和位置标签约束。

```bash
python benchmark_results/validate_zhou_joint.py /tmp/tactomo-hap --download --device cuda \
    --output /tmp/hap-joint.json --figure /tmp/hap-joint.png
```

复用上节的本地体模缓存和板材时可省略 `--download`，用 `--slab-source` 指定本地板材数据。

## 读数协方差的数值验证

独立 NumPy Beer–Lambert 模型产生四个能窗的期望，再采样带读出增益的 Poisson 光子数和相关高斯电子噪声。阈值差分模型从累积阈值通道的电子噪声得到相邻互斥能窗的负相关。五档平场各用 384 个重复帧，与暗场一起标定电子协方差和有效光子噪声斜率。三种反演共用同一批散射、暗场、平场和材料路径。每档有 18,432 条模拟射线，迭代 10 次。[标定与复现脚本](../benchmark_results/benchmark_ct_count_covariance.py)

| 相对曝光 | 对数反演 RMSE，两材料 | 原始读数，保留方差 | 原始读数，完整协方差 |
| ---: | ---: | ---: | ---: |
| 0.45 | 43.96 / 47.37 mm | 14.04 / 2.31 mm | 13.70 / 2.24 mm |
| 1.30 | 10.81 / 2.82 mm | 8.88 / 1.43 mm | 8.79 / 1.41 mm |

在低档中，扣除已知散射均值和偏置后约 1.53% 的读数为非正值。原始读数拟合允许这些噪声波动，并用固定协方差白化残差。协方差按扣暗但仍含散射的观测值估计。它的校准误差相对 L2 为电子项 9.32%、光子噪声斜率 5.65%。闭式广义最小二乘另用于检验两能量过定约束的路径估计和输入梯度。[闭式参考测试](../tests/test_ct_count_decomposition.py)

L40 低档测试中，对数拟合的前向加反传耗时为 31.50 ms、额外分配峰值为 57.58 MiB。完整协方差拟合通过分块重算反传，耗时为 106.51 ms、额外分配峰值为 32.05 MiB。输入协方差另占 1.125 MiB。数值结果随电子相关结构和曝光变化。

```bash
python benchmark_results/benchmark_ct_count_covariance.py --device cuda
python benchmark_results/benchmark_ct_count_covariance.py --device cpu --electronics common_mode
```

## Zhou 光子计数水体模的留出读数

从与 HAP 插棒分开的水体模采集中提取 32 对 Total 和 High 投影。管电压 80 kV，管电流 200 μA，每帧 70 ms，探测器像素间距 0.1 mm。取中央五个有效行并对每四列相邻读数求和，从 Total 减去 High 得到互斥低能窗。平场使用发布方测量，逐视角通量变化用体模外射线估计。预测值以相同的平场比例返回聚合计数单位。[采集论文](https://doi.org/10.1038/s41597-025-06246-4) · [归档数据](https://doi.org/10.5281/zenodo.17328375)

有效探测谱来自独立的六种纯 PMMA 或铝平板厚度。一个模型在中心探测器区域拟合共用谱，另一个模型在横向 11 个位置拟合并插值。保持水的标称密度 1 g/cm³，使用发布方水质量衰减表。只用交错选出的 16 个训练视角的高能窗轮廓拟合圆柱几何，得到有效外半径 30.08 mm。另一个版本在同一训练集的边缘射线上估计假设的 PMMA 壁厚。剩下 16 个视角用于测试，每个能窗含 5,598 条体模内实测射线。[复现脚本](../benchmark_results/validate_walnut_water.py)

| 有效谱与容器模型 | 训练透射 RMSE，低窗 / 高窗（百分点） | 留出透射 RMSE，低窗 / 高窗（百分点） | 留出原始读数 RMSE，低窗 / 高窗（聚合计数） |
| --- | ---: | ---: | ---: |
| 共用谱，纯水 | 1.38 / 1.13 | 1.38 / 1.12 | 375 / 352 |
| 位置相关谱，纯水 | 1.62 / 1.23 | 1.62 / 1.22 | 439 / 384 |
| 共用谱，拟合 PMMA 壁厚 0.95 mm | 1.31 / 1.19 | 1.31 / 1.18 | 355 / 371 |
| 位置相关谱，拟合 PMMA 壁厚 1.69 mm | 1.40 / 1.36 | 1.40 / 1.36 | 380 / 428 |

在独立的三组 PMMA/铝混合平板、11 个探测器位置上，共用谱与位置相关谱的低窗误差分别为 0.75 和 0.57 个百分点，高窗分别为 0.79 和 0.90 个百分点。位置相关谱在这组水体模数据上的透射误差更大。共用谱纯水模型用训练视角做 Hann FBP，半径 20 mm 圆形 ROI 的表观密度均值为 0.938 g/cm³，ROI 内空间标准差为 0.242 g/cm³。圆柱半径、偏心和可选壁厚从训练投影估计。发布数据未给出独立尺寸测量、壁材、暗场、吸收通量和散射场。HAP 插棒数据未参与本节标定。[复现脚本](../benchmark_results/validate_walnut_water.py)

```bash
python -m pip install scipy h5py matplotlib
python benchmark_results/validate_walnut_water.py /tmp/tactomo-water --download --device cpu \
    --output /tmp/water.json --save-arrays /tmp/water.npz --figure /tmp/water.png
```

脚本按 ZIP 字节范围下载并校验，水体模和平场等参考约 105 MB，未缓存的板材投影另需约 29 MB。也可使用本地 `--phantom-archive`、`--table-archive` 和 `--slab-source`。只有使用 `--figure` 时需要 Matplotlib。
