# CT 偏轴能谱与阳极跟效应

`XRaySpectrum.field` 以探测器坐标描述入射能谱随位置的变化。`photons[s, e]` 给出中央射线第 `s` 次曝光和第 `e` 个能量桶的光子数。可以提供各曝光共享的相对因子 `(U, E)` 或 `(U, V, E)`，也可以在前面加曝光轴 `S`。每个角度复用同一入射场。扇束和锥束的 `AnodeHeelEffect` 按射线实际出射角生成这张表。偏心探测器也以中央射线为归一化基准。实测能谱或空间滤过的标定表可直接传入。

```python
from tactomo.ct import AnodeHeelEffect, XRaySpectrum

heel = AnodeHeelEffect(
    anode_angle_deg=8.0,
    emission_depth_mm=0.000504,
    attenuation_mm_inv=tungsten_mu_mm_inv,
    axis="u",
)
spectrum = XRaySpectrum(energy_kev, central_ray_photons, field=heel)
```

示例深度来自下方 40 kV 台架的有效拟合。`attenuation_mm_inv` 对应阳极材料，按能量桶给出线性衰减系数。正阳极角使正 U 一侧更靠近阴极，负角翻转该方向。锥束也可选 `axis="v"`。令实际出射角为 \(\gamma\)、中心阳极角大小为 \(\alpha\)、有效发射深度为 \(d\)，阳极光学厚度相对中央射线增加 \(\mu(E)d(\csc\gamma-\csc\alpha)\)。出射方向被阳极遮挡时，入射主射线为零。`include_geometric_falloff=True` 还按点源到平板像素的立体角加入相对衰减。已经做过距离和面积校正的入射谱可沿用默认配置。[角向 X 射线发射模型](https://doi.org/10.1002/mp.14359) · [20–300 kV 验证](https://doi.org/10.1002/mp.14360)

入射场与物体透射逐能量组合。散射按产生位置的实际入射光子数加权，然后在平板上扩散或转移能量。光子计数响应使用散射和主射线的合计入射率。与有限焦点联用时，场系数按名义源位置或提供的实测表计算，再应用于各子源的加权透射。可叠加均匀滤片及按实际扇角改变能谱的蝶形滤片。[蝶形滤片与实测校准](CT_BOWTIE_VALIDATION.md)

`air_scan()` 返回可在视角上广播的 `(1, S, K, 1, U[, V])` 平场。校正时使用对应位置的平场、暗场和散射估计。单材料校正按像素建立查找表，多材料反演按像素应用线性或通量相关响应。全遮挡像素的空束等于暗场，无法用对数恢复线积分。反演需要可用、且能区分待估材料的能窗。用于重建的平场应覆盖所需射线。[实测平场与材料反演](CT_PHYSICS.md)

## 40 kV 台架的留出偏轴能谱

Sievers 等人使用 8° 钨阳极和距离 320 mm 的 Timepix 测量 N-40 和 X-40 两种束质。验证从论文图 7、8、10、11 的矢量图读取绝对能谱，按表 2–3 核对各束质和角度的平均能量及空气比释动能。中心轴输入分别使用两种实测能谱。用 ±1.16° 处的正计数能量桶拟合一个共享深度 **0.504 μm**，仅在 ±3.49° 比较预测。比释动能比通过对能谱施加空气能量吸收权重近似计算。[实测图表](https://ecap.nat.fau.de/wp-content/uploads/2017/05/2012_Sievers_Dissertation.pdf#page=55) · [NIST 钨衰减](https://physics.nist.gov/PhysRefData/XrayMassCoef/ElemTab/z74.html) · [NIST 干空气系数](https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/air.html)

| 留出条件 | 绝对能谱相对 L2，均匀场 | 绝对能谱相对 L2，阳极模型 | 阳极模型比释动能比偏差 |
| --- | ---: | ---: | ---: |
| N-40、−3.49° | 17.55% | 7.49% | +0.54 个百分点 |
| N-40、+3.49° | 7.14% | 4.68% | +2.02 个百分点 |
| X-40、−3.49° | 26.22% | 6.68% | −3.90 个百分点 |
| X-40、+3.49° | 12.46% | 5.30% | −1.16 个百分点 |

固定深度改善了偏轴绝对通量。归一化谱形在阳极侧仍有偏差，N-40 与 X-40 的总变差由 1.42% 和 2.49% 增至 1.82% 和 2.97%。因此，精细谱形需要实测输入或更完整的角向发射模型。论文比释动能比的统计不确定度为 0.03–0.10 个百分点，图表提取、插值和固定深度近似带来的误差需另计。

## 实测 ImagingRing 平场插值

Reisz 论文图 6.2 给出拆除整形滤片及准直部件后的 60、80、100、120 kV 横向相对强度。使用每隔 10 mm 的采样标定实测平场，中间间隔 5 mm 的 30 个位置仅用于验证。四个曝光在内部 60–260 mm 的归一化 RMSE 从均匀场的 **12.11%** 降至位置插值的 **0.40%**。包括边缘时从 **31.96%** 降至 **1.78%**。最陡边缘的最大误差为 8.83%。此对照验证同批实测强度的空间插值，强度按各电压的峰值归一化。[ImagingRing 采集及图 6.2](https://repositum.tuwien.at/retrieve/6869#page=81)

```bash
python benchmark_results/validate_sievers_heel.py --device cuda
python benchmark_results/validate_reisz_ct_heel.py --device cuda
python examples/ct_focal_training.py --device cuda --steps 20 --heel
```

两项验证使用随源码包提供的数值数据，改用 `--device cpu` 可在 CPU 上复现。源 PDF、锚点及提取方法保存在数值数据和对应提取脚本里。
