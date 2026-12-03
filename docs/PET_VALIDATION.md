# PET 飞行时间验证

## 已知位移的实测点源

Kwon 等人用一对相向的切伦科夫探测器测量移动的 Na-22 点源。验证使用论文图 2 的标注和归一化曲线。把中心点设为时间零，以中心点的 26.4 ps FWHM 配置 `RingPET` 的高斯计时响应。其余四个标称位置为 −50、−25、25 和 50 mm，均留出。模型由已知位移预测时间分布，图中的峰位换算为报告中的位置。[论文与图 2](https://doi.org/10.1038/s41566-021-00871-2) · [图像取样与标注](../benchmark_results/data/kwon_pet_tof_point_source.json)

| 留出对照 | 数值 |
| --- | ---: |
| 峰位换算的平均绝对误差 | 0.55 mm |
| 峰位换算的最大绝对误差 | 0.80 mm |
| FWHM RMSE | 7.14 ps |

中心点的十分之一峰高宽度实测为 68.0 ps，高斯模型给出 48.17 ps。留出点的宽度和尾部也随位置变化。窄峰和峰位可用于验证定位方向与比例，完整环的计时响应和随机符合还需要相应实验测量。[验证脚本](../benchmark_results/validate_pet_tof_point_source.py)

```bash
python benchmark_results/validate_pet_tof_point_source.py --device cpu
python benchmark_results/validate_pet_tof_point_source.py --device cuda
```

## 实测长尾计时响应

Korpar 等人用两块相距 140 mm 的 PbF₂ 晶体测量 Na-22 点源。以中央点的计时拟合配置窄高斯响应，并用同一次拟合的宽峰配置第二个 `RingPET` 响应。按中央拟合的峰面积加权两次仿真。下表比较留出的 ±20 mm 曲线，分布总变差按图中显示的计时窗和计数归一化。图像读数不确定性对总变差的影响上界为 0.90 和 0.64 个百分点。[论文与图 5](https://doi.org/10.1016/j.nima.2011.06.035) · [图像读数](../benchmark_results/data/korpar_pet_tof.json)

| 点源位置 | 实测与预测窄峰之差 | 均匀分布总变差 | 单高斯总变差 | 双高斯总变差 |
| ---: | ---: | ---: | ---: | ---: |
| −20 mm | +1.63 ps | 57.61% | 28.82% | 12.90% |
| +20 mm | −18.30 ps | 57.20% | 30.57% | 17.11% |

单高斯在两个留出位置只预测约 1% 的计数落在距离窄峰至少 100 ps 的时间箱，实测均约 28%。双高斯预测约 24% 至 26%。+20 mm 的峰位残差约为 2.74 mm，说明混合分布改善尾部之后，位置相关的偏差仍可测出。当前公开配置使用单高斯，验证脚本通过组合两个独立算子复现混合响应。[验证脚本](../benchmark_results/validate_pet_tof_korpar.py)

```bash
python benchmark_results/validate_pet_tof_korpar.py --device cpu
python benchmark_results/validate_pet_tof_korpar.py --device cuda
```

## 相同符合事件的重建比较

基准独立计算每条射线与每个像素盒的交段，然后从 Poisson 强度采样事件，在交段内均匀取位置，按到达时间差与 214 ps 高斯时间展宽分到 17 个时间箱。输入为 64² 体模、112 个环形探测器、2,520 条 LOR，使用固定的非均匀衰减、逐 LOR 灵敏度和时间偏移。背景随机符合在相同事件中生成。非 TOF 重建将时间箱计数和背景一并求和。

| 模拟曝光 | 符合数 | ML-EM 迭代 | 非 TOF 活度相对 L2 | TOF 活度相对 L2 |
| ---: | ---: | ---: | ---: | ---: |
| 1 s | 43,796 | 4 | 35.86% | 26.53% |
| 1 s | 43,796 | 24 | 50.16% | 58.56% |
| 4 s | 170,137 | 8 | 25.57% | 20.46% |
| 4 s | 170,137 | 24 | 27.71% | 30.89% |

TOF 更早恢复热区和冷区。两种重建继续迭代都会拟合计数噪声，最佳迭代轮数随 TOF 和数据量变化。开放尾部的 TOF 期望沿时间轴求和，相对非 TOF 的 L2 差约 6.8×10⁻⁸。[独立事件与训练基准](../benchmark_results/benchmark_pet_tof.py)

```bash
python benchmark_results/benchmark_pet_tof.py --device cuda --compare-autograd --figure /tmp/pet-tof.png
python benchmark_results/benchmark_pet_tof.py --device cuda --dwell-time-s 4
```
