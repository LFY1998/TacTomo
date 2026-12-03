# 单光子响应标定与堆积反演

`interpolate_pulse_height_response(calibrated_energy_kev, pulse_height_kev, measured_histograms, source_energy_kev)` 接收同一探测器和触发设置下的单能直方图。每行按观测计数归一化。算法在相邻标定能量之间匹配等分位数的脉冲高度，将概率沿高度轴移动并分配到相邻格点。这样保留每行概率和、标定点的原始分布，并线性插值平均脉冲高度。请求能量须在标定范围内。[配置示例](CT_DETECTOR.md#单光子脉冲高度标定)

将返回的 `(E,H)` 表交给 `PulsePileup(pulse_height_kev=..., pulse_height_response=...)`。仿真先按入射能量计算材料透射及吸收概率，再在脉冲高度轴处理死时间和堆积。绝对探测效率由 `efficiency` 单独配置。不同脉冲高度舍入到同一格点时会合并概率。

## 同步辐射实测留出

Zambon 等人在 BESSY-II 的 BAMLine 用低通量单能光子测量 CdTe／IBEX 探测器。基准从图 1–3 读取 150 μm 像素、高增益模式的 20、40 和 60 keV 实测曲线。只用 20 和 60 keV 校准，留出 40 keV。数值读取使用 0.25 keV 间隔，分布在可读的 7–70 keV 范围内归一化。预测响应通过 `SpectralCT.air_scan()` 复算各脉冲高度桶。[实验和原始曲线](https://www.sciencedirect.com/science/article/pii/S0168900218303231)

| 40 keV 留出模型 | 总变差距离 | Wasserstein-1 | 37–43 keV 峰区占比 |
| --- | ---: | ---: | ---: |
| 理想点响应 | 0.980 | 16.86 keV | 100% |
| 直方图逐格线性混合 | 0.382 | 4.20 keV | 3.29% |
| 等分位数插值 | 0.190 | 1.73 keV | 20.24% |
| 实测 | — | — | 20.92% |

实测脉冲高度均值为 23.37 keV。等分位数模型仍高估 1.56 keV。20–60 keV 间隔跨越 Cd 和 Te 的 K 吸收边，精细结构和低能尾需要更多标定点。这个对照衡量可见脉冲的条件谱；绝对效率及硬件阈值以下的脉冲需要独立测量。[探测器和 K 边谱形](https://www.sciencedirect.com/science/article/pii/S0168900218303231/pdf#page=4)

## 从堆积原始计数反演双材料

`decompose_material_paths()` 按实际入射光子数、脉冲高度表和时间参数计算非线性计数与路径导数，再用带步长搜索的非负迭代反演。`reconstruct_materials()` 重建各材料的等效空间图。启用可微执行时，反向按同一射线块重算，`ray_chunk_size` 可在吞吐和显存之间调节。已标定的绝对通量和材料谱差异决定反演的可辨识度。

令 \(M\) 为单光子脉冲高度直方图，\(C\) 为积分窗内附加光子的复合 Poisson 高度分布，完成的脉冲谱为 \(F=M*C\)。对于任一材料路径的微小变化，原始脉冲谱的导数为 \(dF=dM*(C+sF)-s\,dn\,F\)，其中 \(s=\tau_i/T\)，\(n\) 为已吸收光子数。反演共用同一组 \(C\) 和 \(F\) 计算所有材料的导数，并按乘积法则计入死时间。最高窗的导数直接按进入该窗的概率累加，可保留低通量下的稀有堆积贡献。

合成基准用两次曝光、逐探测器入射谱和带低脉冲尾的响应，生成同一份高通量原始计数。零积分窗口基线沿用相同的死时间与单脉冲响应。使用堆积模型后，两个材料的路径 RMSE 从约 3.19 和 2.50 mm 降至约 3×10⁻⁶ 和 1×10⁻⁶ mm。材料图 RMSE 分别为 0.00346 和 0.00420，与使用离散几何的参考路径直接重建时相当。该合成对照用于验证反演、离散几何和反传，实际高通量混合谱的独立验证见 Cammin 基准。[高通量混合谱实测](CT_PCCT_JOINT_VALIDATION.md#高通量双材料混合谱的留出验证)

在 L40 上对同一组 40×36 射线做八轮非线性迭代。下表以旧版按材料批量执行前向自动微分为基线，时间取预热后三次同步测量的中位数。显存列为推理加反传的额外峰值。两种分块均得到 2.76×10⁻⁶ 和 1.32×10⁻⁶ mm 的路径 RMSE。向两个版本提供同一份原始计数时，材料路径和完整计数梯度的相对 L2 差异分别约为 7.1×10⁻⁷ 和 1.4×10⁻⁴。

| 每块射线数 | 推理 | 推理加原始计数反传 | 额外峰值显存 |
| ---: | ---: | ---: | ---: |
| 144 | 0.892 → 0.587 s | 3.070 → 2.119 s | 145 → 61 MiB |
| 576 | 0.272 → 0.181 s | 1.108 → 0.775 s | 579 → 252 MiB |

```bash
python benchmark_results/validate_measured_pulse_height.py --device cuda
python benchmark_results/benchmark_pileup_inverse.py --device cuda --chunks 144 576 --repeats 3
python benchmark_results/benchmark_pileup_inverse.py --device cuda --training-steps 6
```

两个基准均可在 CPU 上复现。`--training-steps` 使用材料路径监督信号，通过反演反传到 PyTorch `Conv2d` 计数校正层，再用 Adam 更新参数。对模拟的分通道增益偏差，L40 上六步训练将材料路径均方误差从 2.707 降至 0.544 mm²。同步辐射数值数据随源码包提供，原图校验值及读图范围保存在数据文件中。[图表提取脚本](../benchmark_results/extract_zambon_pulse_height.py)

同一合成基准可用 `--dead-time-model paralyzable --training-steps 6` 验证延长型上升支的反演。L40 上每块 576 射线的反演加反传约 0.779 s，额外峰值显存为 252 MiB。相同增益偏差下，六步训练将材料路径均方误差从约 1.923 降至 0.287 mm²。[延长型配置与反演范围](CT_DETECTOR.md#校正与重建)
