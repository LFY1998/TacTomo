# 能量积分探测器的空间响应

`DetectorSpread` 描述闪烁体、光学耦合和像素积分共同形成的有效面板点响应。将其传给 `EnergyIntegratingDetector` 后，主射线及散射光子先沉积能量，再由归一化面板卷积 $B$ 扩散，最后叠加增益、暗场和独立读噪。该模型在每个视角与曝光独立作用，扇束和平行束使用一维核，锥束使用二维核。读数梯度使用同一有限面板上的离散转置。[平板 CBCT 的源与探测器展宽模型](https://arxiv.org/abs/1706.05418) · [接口](CT_PHYSICS.md#面板空间响应与联合材料重建)

设入射各能桶的吸收光子数服从 Poisson 分布，展宽前单元能量的方差为 $v=\sum_e E_e^2 \lambda_e$。默认每个事件的能量按 $B$ 分摊，因而在有限面板上产生 $B\,\mathrm{diag}(v) B^\mathsf{T}$ 型的空间协方差。可选 `localized_fraction=f` 将一部分事件按相同的点响应概率送到单一像素。Poisson 分流给出

```text
Cov(readout) = gain² × ((1 - f) × B diag(v) Bᵀ + f × diag(B v)) + read_noise_std² × I
```

两种事件的平均响应相同。$f$ 可用独立空束噪声频谱标定，是描述像素尺度随机性的有效参数。矩阵形式用于说明统计关系，仿真直接采样光子和卷积。单元响应在面板外零延拓。对称或非对称的有限面板、外部增益、空间变化的能谱、方差和匹配转置均用独立数值参考检查。[采样与梯度测试](../tests/test_ct_detector_spread_integration.py)

## 实测接触边缘与有限焦点

Tilley 等人的接触边缘数据用于标定横向点响应。两项高斯成分的标准差为 0.124 和 0.428 mm，份额约 0.738 和 0.262。接触 MTF 的拟合 RMSE 为 0.0123。将该响应置入能量积分前向模型后，以同样的几何模拟七条放大的钨边缘。有限焦点位置变化只用四处边缘拟合，另三处留出。[论文图 5](https://arxiv.org/pdf/1610.05288v1) · [焦点标定过程](CT_FOCAL_VALIDATION.md)

| 留出边缘位置 | 点源 + 面板 | 固定宽焦点 + 面板 | 倾斜焦点 + 面板 |
| ---: | ---: | ---: | ---: |
| −40.83 mm | 0.399 | 0.110 | 0.021 |
| −1.17 mm | 0.492 | 0.089 | 0.025 |
| +38.54 mm | 0.542 | 0.166 | 0.025 |
| 平均 MTF RMSE | 0.477 | 0.122 | 0.024 |

这里拟合的是沿探测器 U 方向的有效线响应，面板卷积和有限焦点均在仿真中执行。先用点源尖锐探测器的仿真 MTF 消除数值边缘离散误差。横向 MTF 由图中的公开测量标记重建。轴向响应和绝对读数需要独立校准。

```bash
python benchmark_results/validate_tilley_focal_spot.py --device cuda --output /tmp/focal-panel-mtf.json
```

## 实测空束噪声功率谱

Huang 等人用 0.388 mm 采样间距的 PaxScan 4030CB 面板测量接触 MTF 和四组空束径向噪声功率谱（NPS）。点响应仅用接触 MTF 标定，拟合的光学展宽标准差为 0.230 mm，MTF RMSE 为 0.0261。每组 NPS 只取 0.142 mm⁻¹ 的一个幅度锚点，其余十个频率检验谱形。独立测量的同型读出方差取 15.1 ADU²。局部沉积比例 $f=0.1676$ 由 40 kVp/Sn 和 85 kVp/Al 标定，65 kVp/Cu 和 95 kVp/Ag 留出。[接触 MTF 与空束 NPS 实验](https://doi.org/10.1118/1.3691180) · [电子读出测量](https://doi.org/10.1118/1.3447720)

| 留出能谱 | 无扩散谱形 RMSE | 确定性扩散 | 混合沉积 |
| --- | ---: | ---: | ---: |
| 65 kVp/Cu | 0.579 | 0.108 | 0.021 |
| 95 kVp/Ag | 0.557 | 0.130 | 0.020 |

以数值模拟的 256 帧空束复核解析 NPS。频率最高的测量点在 1.279 mm⁻¹，相对锚点的实测值为 0.185 和 0.207，混合模型分别预测 0.228 和 0.227。该对照约束归一化的谱形。绝对幅度来自每组数据的锚点，分流比例描述该面板的有效噪声，数据无法单独识别微观光产生与读出机制。[数字化流程与原始图坐标](../benchmark_results/extract_huang_detector_spread.py)

```bash
python benchmark_results/validate_huang_detector_spread.py --device cuda \
  --fit-localized-fraction --output /tmp/panel-nps.json --figure /tmp/panel-nps.png
```

## 双材料联合重建

独立 NumPy 参考按圆盘与扇束射线的解析交长生成两次多色曝光。数据包含有限焦点、面板散射、Poisson 能量沉积、非对称面板响应和独立电子噪声。复原使用 48 个拟合视角，另 48 个隔角视图参与评分。两种联合拟合共享逐射线分解加 FBP 的初值、对角权重和正则化，均迭代 100 步。全部结果用同一个包含面板响应的前向模型预测留出读数。

| L40 路径 | 水基 RMSE | 骨基 RMSE | 留出读数 RMSE（相对净平场） |
| --- | ---: | ---: | ---: |
| 逐射线分解 + FBP | 0.0550 | 0.0239 | 1.275% |
| 联合材料拟合，点响应 | 0.0462 | 0.0183 | 0.443% |
| 联合材料拟合，标定展宽 | 0.0384 | 0.0096 | 0.224% |

64² 参考体模由圆盘对像素面积积分获得。其 TacTomo 重投影与解析期望的差为净平场的 0.115% RMSE。实验检验原始读数和图像两域的改善。该体模使用已知的采集模型，实测适用性还取决于光谱、面板和散射标定。[联合重建与对比图脚本](../benchmark_results/benchmark_ct_joint_detector.py)

在同一 64² 体模上，L40 的 100 步展宽联合拟合预热后约 2.13 s，额外 CUDA 已分配峰值为 1.60 MiB。另用 `Conv2d` 输出材料图更新，通过包含展宽、有限焦点及散射的期望读数反传。24 步 Adam 后，拟合视角的归一化 MSE 从 1.62×10⁻⁴ 降到 7.44×10⁻⁵，留出读数 RMSE 从 1.275% 降到 0.860%。这是单体模训练流程测试。

```bash
python benchmark_results/benchmark_ct_joint_detector.py --device cuda \
  --training-steps 24 --output /tmp/ct-joint.json --figure /tmp/ct-joint.png
```
