# 同台光子计数 CT 的散射与通量验证

Sabounchi 等人用同一套锥束台架、120 kV 光源和启用电荷共享校正的 CdTe 光子计数探测器，测量了不同厚度的亚克力板。板后空气间距为 450 mm。图 2 用束阻法测量各能窗的散射/主射线比（SPR），图 3 给出归一化能谱，图 7 给出不同管电流下、25 keV 阈值以上的总计数率。有网格与无网格条件分别使用各自的空束和厚度校准。基准使用发表图中的数字化数值及坐标锚点。[原始实验及图表](https://doi.org/10.1002/mp.70389)

```bash
python benchmark_results/validate_sabounchi_pileup.py --device cpu
python benchmark_results/validate_measured_pcct_scatter.py --device cuda \
  --output /tmp/tactomo-pcct-joint.json
```

## 空束通量与计数损失

用无网格空束的 20、32、63、100 mA 数据拟合固定死时间。有效入射计数率采用作者从低通量实际计数外推的直线，按标称 0.01 mm² 像素面积换算，增益固定为 1。该拟合得到 **1.272 µs 的等效死时间**。其物理解释还依赖独立吸收通量与电子读出标定。8 个留出空束点的计数损失 RMSE 为 4.93 个百分点，线性探测器基线为 27.89 个百分点。125 mA 的实测损失为 57.67%，固定死时间模型预测 49.27%。同样训练点上的延长型平均计数公式得到 2.97 个百分点的留出 RMSE，该对照只覆盖总计数均值。[探测器标定接口](CT_DETECTOR.md) · [实验图 7](https://pmc.ncbi.nlm.nih.gov/articles/PMC13460071/#f7)

给定图 7 中 90 mm 板的低通量直线，模型在 125 mA 预测无网格/有网格的计数损失为 13.41%/10.86%，图中损失为 8.58%/6.54%。较厚板的损失接近读图误差，基准直接比较计数率。图像坐标、像素读数误差估计及外推信息均保存在数据文件中。[通量曲线数据](../benchmark_results/data/sabounchi_pcct_flux.json)

## 180 mm 留出厚度与联合计数预测

只用 90、270 mm 板及空束标定有效的各能窗主射线衰减和散射贡献。能窗主射线分量由总谱除以 `1 + SPR` 得到，计数规模沿用独立的低通量直线。散射核使用 `AdaptiveScatter`，同时比较了按主射线损失插值与在光学厚度上对散射系数作对数插值。这里的每条射线代表探测器区域的等效测量。空间散射分布、光源真实能谱、CdTe 的电荷共享响应及脉冲积分时间需要其他数据单独识别。[测量能谱与散射数据](../benchmark_results/data/sabounchi_pcct_scatter.json)

| 180 mm 留出结果 | 无网格 | 有网格 |
| --- | ---: | ---: |
| 用两组厚度拟合的固定核 SPR RMSE | 0.586 | 0.037 |
| 主射线损失插值的 SPR RMSE | 0.304 | 0.015 |
| 光学厚度对数插值的 SPR RMSE | 0.083 | 0.003 |
| 对数插值的平均能量偏差 | −0.095 keV | −0.125 keV |

将校准得到的主射线与散射光子相加后，再调用 `PulsePileup` 预测 50–125 mA 的留出总计数。厚度 90 mm 的低通量校准采集与被评估的高通量样本分别使用。表中百分比是相对实测总计数率的 L2 误差。

| 板厚 | 无网格，线性 → 含堆积 | 有网格，线性 → 含堆积 |
| --- | ---: | ---: |
| 90 mm | 16.76% → 2.83% | 6.78% → 3.00% |
| 180 mm | 1.35% → 1.01% | 0.63% → 1.81% |

在 90 mm、125 mA 条件下，相对模型自身的理想入射，计数损失为 14.50%/10.99%。相对作者外推的理想入射，实测损失约为 8.5%/6.6%。因此总计数的较小残差包含有效入射与计数损失之间的误差抵消。180 mm 未参与参数拟合，两种插值策略在该厚度上的比较属于探索性评估。高通量各能窗计数需要独立的能量分辨通量扫描验收。空间散射响应的跨厚度和几何验证另使用 Monte Carlo 板件基准。[空间散射核验证](CT_SCATTER_VALIDATION.md)

## 独立探测器的四能窗通量检验

Jenkins 和 Schmidt 的 90 kV 低通量到高通量实验使用另一台 CdTe 探测器。以 0.02、0.03 和 0.06 mA 三点拟合，用 0.09 和 0.12 mA 验证。总计数损失的留出 RMSE 为 9.60 个百分点，线性基线为 19.66 个百分点。低能窗（20–45 keV）的计数占比从最低通量的约 44.87% 升至 53.62% 和 56.38%。从低通量测得的能窗响应出发，正能量叠加模型在训练点选出的积分时间为零，留出能窗占比 RMSE 为 6.32 个百分点。源图的总计数和各能窗计数来自分开读出的两栏，分别用于损失和占比比较。阈值以下光子及能窗内脉冲能量分布未给出，实测的低能窗占比上升还需独立约束探测器响应。[四能窗实验及图 2](https://doi.org/10.1117/1.JMI.8.1.013502) · [数字化锚点](../benchmark_results/data/jenkins_pcct_flux.json)

```bash
python benchmark_results/validate_jenkins_pileup.py --device cpu
```

### 经验响应表的高通量留出预测

同一组三个低通量点还用于拟合固定谱形的聚合响应。经验模型对能窗占比使用随通量变化的线性趋势，并投影到概率单纯形。总计数损失使用零通量处无损失的非负二次损失赔率。将预测结果编入 `RateDependentResponse`，在另一组留出通量上通过 `SpectralCT.air_scan()` 计算计数。下表单位为百分点。[复现脚本](../benchmark_results/validate_empirical_pcct_response.py)

| 模型 | 四能窗占比 RMSE | 总计数损失 RMSE |
| --- | ---: | ---: |
| 非延长型堆积 | 6.32 | 9.60 |
| 在实测区间外沿用端点 | 3.52 | 11.56 |
| 编表后的经验预测 | 1.69 | 1.91 |

经验模型的选择属于探索性比较，从标定最高约 271 千计数/s/像素外推至 541 千计数/s/像素并编表。第二个留出点约为 542 千计数/s/像素，使用最近端点。这组测量只约束固定入射谱的总计数及窗占比。多材料高通量的能量列标定和计数协方差需要更多独立测量。[Jenkins 和 Schmidt 实验](https://doi.org/10.1117/1.JMI.8.1.013502)

在 Sabounchi 的探测器上，使用该设备的空束通量重新拟合相同损失公式，留出空束和 90 mm 无网格板件的总计数损失 RMSE 分别为 3.98 和 2.95 个百分点。延长型均值参考在空束上为 2.97 个百分点。基准覆盖不同探测器条件下的模型比较，系数分别拟合。[Sabounchi 等人的实验](https://doi.org/10.1002/mp.70389)

```bash
python benchmark_results/validate_empirical_pcct_response.py --device cuda
```

## 高通量跨材料透射与厚度反演

Sidky 等人用 PMMA 和铝阶梯标定四个能窗的等效光谱及三次通量响应。基准从论文图 5 的矢量曲线提取探测器平均标定，在图 6–9 的 64 个像素、四个窗和五个通量设置上预测独立的 38.1 mm PTFE 样本，共 1,280 个测量。前向多色积分和材料厚度查找使用 `SpectralCT`。基准在两者之间应用发表的逐窗三次曲线，输入是该窗的归一化透射。当前 `RateDependentResponse` 则按总吸收触发率索引响应表，需要独立测量才能标定各入射能量列。[原始实验及公开 PDF](https://knowledge.uchicago.edu/records/ry18e-k7v42)

| 响应 | 全部读数透射 RMSE | 全部读数厚度 MAE | 54% 透射 RMSE | 54% 厚度 MAE |
| --- | ---: | ---: | ---: | ---: |
| 固定最低通量谱，线性读出 | 10.76 个百分点 | 8.06 mm | 17.63 个百分点 | 12.74 mm |
| 各设置使用其标定谱，线性读出 | 10.66 个百分点 | 7.95 mm | 17.45 个百分点 | 12.48 mm |
| 各设置使用其标定谱和三次响应 | 0.58 个百分点 | 0.47 mm | 0.80 个百分点 | 0.49 mm |

第三个设置的通量在论文图中标为 21%，方法节标为 27%。基准按图中的栏位配对，各设置独立评估。高通量下第三个能窗的响应在高透射端可能下降，厚度反演使用该曲线从零起始的单调区间，并检查测量落在该区间的输出范围内。基准采用矢量曲线和 NIST 的参考 PTFE 密度，原始阶梯计数、绝对通量以及高通量双材料同时反演仍待验证。[论文 §2.5、§3.3 与 §3.4](https://doi.org/10.1002/mp.15942) · [NIST 材料表](https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/teflon.html)

```bash
python benchmark_results/validate_sidky_rate_transfer.py --device cpu
python benchmark_results/validate_sidky_rate_transfer.py --device cuda
# Re-extract the numerical fixture from the cited PDF using Poppler.
python benchmark_results/extract_sidky_rate_transfer.py /path/to/Sidky.pdf --output /tmp/sidky-rate-transfer.json
```

## 高通量双材料混合谱的留出验证

Cammin 等人的 DXMCT-1 台架给出了 120 kVp 下的实测脉冲能谱。基准用图 5 中空束和逐种材料的低通量数据拟合有效单脉冲响应，用图 6 的纯 PMMA 高通量数据拟合积分窗口与死时间的比例，得到 0.215。入射谱使用论文图 8 调整前的 TASMIP 模型。图 7 的 **0.11 mm 钨加 48 mm 的 20% Magnevist 溶液**全部留出，四个实验的报告死时间损失从 12.2% 到 44.1%。谱形在 40–145 keV 内归一化，分成五个能窗比较。[台架数据与图 5–8](https://doi.org/10.1118/1.4866890)

| 留出结果 | 零能量积分窗口 | PMMA 标定的积分窗口 |
| --- | ---: | ---: |
| 四档混合材料能窗占比 RMSE | 3.52 个百分点 | 1.91 个百分点 |
| 44.1% 死时间损失一档的能窗 RMSE | 4.76 个百分点 | 1.76 个百分点 |
| 同档 120–145 keV 能窗占比，实测 7.45% | 1.71% | 6.37% |

单脉冲响应的拟合宽度是有效参数。基准通过 `SpectralCT` 的材料投影计算衰减，并应用 `PulsePileup` 配置的逐能量脉冲高度表。入射规模由论文报告的死时间损失与已知材料路径给定。最大损失档的 60–80 与 80–100 keV 能窗仍分别偏差约 +2.34 和 −2.73 个百分点。对照验证了高通量混合介质的谱形预测，绝对计数与双材料厚度反演还需要独立入射通量、平场和多组混合厚度读数。[单脉冲标定与反演](CT_PULSE_CALIBRATION.md)

```bash
python -m pip install scipy
python benchmark_results/validate_cammin_pileup.py --device cuda
```

CPU 验证改用 `--device cpu`。重提取使用存档 PDF、Poppler 和 xraylib 4.2.1，绝对材料衰减来自 xraylib 与标示成分的溶液近似。已提取数值随源码包提供。[提取脚本](../benchmark_results/extract_cammin_pileup.py) · [Magnevist 成分](https://www.accessdata.fda.gov/drugsatfda_docs/label/2014/019596s057lbl.pdf)

## 独立绝对通量标定的计数回落

Zambon 等人用经 PTB 校准的 Si-PIN 二极管测量绝对入射通量，再读取 CdTe／IBEX 在 60 keV、30 keV 阈值下的总计数。该实验使用延长型模式和低增益，采用 150 与 300 μm 两种像素间距。基准数字化图 7 的 82 个读数和可分辨的纵向误差棒，以入射通量不超过 800 万光子/s/像素的 43 点拟合两参数，其余 39 点留出。两个模型均拟合有效单计数效率和死时间。[论文与图 7](https://doi.org/10.1016/j.nima.2018.03.006) · [数字化数据与图像校验值](../benchmark_results/data/zambon_ct_count_rate.json)

| 像素间距 | 非延长型留出 RMSE | 延长型留出 RMSE | 实测入射通量峰位 | 延长型峰位 |
| ---: | ---: | ---: | ---: | ---: |
| 150 μm | 1.569 | 0.304 | 12.8 | 12.92 |
| 300 μm | 1.083 | 0.899 | 14.5 | 10.22 |

计数率和入射通量均以百万/s/像素计。实测峰位取论文表 2 对图 7 的平滑结果。两种死时间模式均通过 `SpectralCT.air_scan()` 预测总计数，并用独立公式核对。延长型模型再现峰后回落。300 μm 像素的预测峰位提前 4.28 百万光子/s/像素，最高通量处预测 2.25、实测 3.69 百万计数/s/像素。拟合系数是此阈值及读出模式下的有效参数。该实验约束总计数，验证跨能窗响应和反演还需要同一设置下的能量分辨测量。[原始实验图](https://ars.els-cdn.com/content/image/1-s2.0-S0168900218303231-gr7_lrg.jpg)

同一脚本还检验了 Graafsma 等人使用独立 NaI 计数器给定入射通量的 17.45 keV 单通道 Ge 数据。以入射通量不超过 10 万光子/s 的 11 点拟合，6 个留出点的非延长型与延长型计数率 RMSE 分别为 2,597 和 2,665 计数/s。两种模型的拟合效率均达到 1 的上界，最大观测通量约为拟合死时间倒数的 40%。误差接近且对拟合切分敏感。这组数据约束的是中等占空比下的总计数。[原论文](https://doi.org/10.1107/S0909049596005109) · [学位论文重印图](https://pure.uva.nl/ws/files/3281096/13631_UBA002000169_08.pdf#page=7) · [数值数据](../benchmark_results/data/graafsma_ge_count_rate.json)

```bash
python -m pip install scipy matplotlib
python benchmark_results/validate_zambon_count_rate.py --device cuda --figure /tmp/zambon-count-rate.png
```
