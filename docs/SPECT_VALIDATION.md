# SPECT 独立数据验证

## 平行孔线源分辨率

Cecchin 等人使用 IRIX 三探头相机和超高分辨率平行孔准直器，测量 Tc-99m 线源。基准使用厂商提供的 1.78 mm 孔径、58.4 mm 孔长、4.1 mm 本征 FWHM 与论文分辨率公式中的 19 mm 晶体距离项。这里的孔长取标称几何值。六个空气测距均用于验证，从 134 到 284 mm。每条实测线响应使用原始平面读数的第 100–130 行，按线源质心对齐横向坐标，并在同一 31 像素窗口归一化。[原始论文、表 1–2 和图 5](https://doi.org/10.7717/peerj.722) · [数字化数据与作者归档校验值](../benchmark_results/data/cecchin_spect_line_response.json)

| 实测对照 | 数值 |
| --- | ---: |
| 空气 FWHM RMSE | 0.310 mm |
| 空气 FWHM 最大绝对偏差 | 0.396 mm |
| 空气归一化线响应平均总变差 | 4.00% |
| 水中线响应平均总变差 | 15.28% |
| 含放射性背景的水中线响应平均总变差 | 39.87% |

最短距离 134 mm 时，距中心至少 10 mm 的计数实测占 2.34%，模型预测为 0.15%。水和放射性背景的比较保留实测背景读数，量化主光子高斯模型在散射和背景条件下的偏差。线源测试约束横向分辨率，绝对灵敏度独立于此表。[验证脚本](../benchmark_results/validate_spect_collimator_cecchin.py)

```bash
python benchmark_results/validate_spect_collimator_cecchin.py --device cpu
python benchmark_results/validate_spect_collimator_cecchin.py --device cuda --figure /tmp/spect-line-response.png
# Optional, with SciPy installed and the authors' original ZIP on disk.
python benchmark_results/validate_spect_collimator_cecchin.py --source-archive /path/to/Resolution_Calculator_0_1.zip
```

## 独立 GATE 投影与重建

PerSPECT 的 JSIC 体模使用 I-123、159 keV 以及理想平行孔方向采样，包含直径 200 mm 的水柱、均匀本底、热圆盘和冷区。宏文件给出活动和水的空间分布。数据共有 128×182 个采样，累计约 1.48 亿计数。基准用宏文件直接栅格化活动图，以 26 个视角选定投影索引和方向、拟合单一计数增益及均匀本底。其余 102 个视角留出。水的线性衰减用 NIST 的质量衰减表及水密度计算。[投影、宏文件与几何说明](https://leontiou.github.io/PERSPECT/database2D/) · [NIST 水衰减表](https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/water.html)

| 对照 | 省略水衰减 | 含水衰减 |
| --- | ---: | ---: |
| 留出投影相对 L2 | 23.14% | 1.98% |
| 20 步 ML-EM 活动图相对 L2 | 25.04% | 14.82% |
| 对独立圆盘解析积分的数值 L2 | 0.71% | 0.80% |

图像重建使用完整采集，参照为独立定义的活动体模。GATE 计数含散射和晶体相互作用，本底项来自训练视角的板外部分。含衰减重建的冷区与背景平均活动比仍约为 0.49，体模给定值为零。脚本校验本地原始文件，再运行 CPU 或 CUDA。 [基准脚本](../benchmark_results/validate_perspect_spect.py)

```bash
git clone https://github.com/leontiou/PERSPECT.git
git -C PERSPECT checkout --detach 29e64364f3c6aa8ad85e41d56de50a34024843a5
python benchmark_results/validate_perspect_spect.py --dataset PERSPECT --device cuda
```

## Lu-177 实测体模留出计数

MRTDosimetry 提供在 GE Discovery 670 相机测得的均匀 Jaszczak 体模和带六个热球的 NEMA IEC 体模。基准使用原始 208 keV 光峰数据、上下散射窗和 CT；每组从 120 个视角抽取 30 个留出视角。角度、逐视角半径、像素尺寸和时间来自采集元数据。横断层活动支持区域来自 CT 和体模尺寸，透射采用水衰减近似。每种模型用其余 90 个视角拟合一个计数增益。三能窗散射估计作为共同的加性背景进入期望计数。[MRTDosimetry 数据与采集协议](https://osf.io/9qr8x/) · [项目论文](https://eprintspublications.npl.co.uk/9742/)

| 体模 | 指标 | 理想发射 | 含衰减 | 含衰减和深度响应 |
| --- | --- | ---: | ---: | ---: |
| Jaszczak | 留出计数相对 L2 | 23.41% | 22.88% | 22.65% |
| Jaszczak | 留出每格 Poisson 偏差 | 4.264 | 4.204 | 3.520 |
| NEMA IEC | 留出计数相对 L2 | 35.81% | 19.53% | 15.93% |
| NEMA IEC | 留出每格 Poisson 偏差 | 8.180 | 6.970 | 3.902 |

深度响应的改善主要体现在探测器上的计数分布，部分视角的总计数误差仍上升。NEMA 的三维热球会通过轴向响应把计数混入相邻探测行。该测试衡量单横断层的预测误差，绝对活度恢复还需要三维响应和灵敏度标定。[实测数据基准及校验值](../benchmark_results/validate_measured_spect.py)

可用 `--iterations 20` 对 NEMA 的 90 个训练视角重建，使用同一三能窗背景。球位置由 CT 填充管定位，球区活度相对 37 mm 球的均值计算。含衰减模型加入深度响应后，六球均值相对 37 mm 球的 RMS 差从 0.478 降至 0.457，冷水区与 37 mm 球的均值比从 0.00777 降至 0.00488。10 mm 球的比值从 0.182 降至 0.145，留出投影 L2 从 13.78% 升至 13.99%。体模的热球具有相同填充浓度，这些差异包含部分容积和轴向响应的影响。

```bash
python -m pip install pydicom scipy
python benchmark_results/validate_measured_spect.py /tmp/tactomo-mrt-spect --download --device cuda --iterations 20
```
