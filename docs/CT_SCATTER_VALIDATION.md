# CT 散射的 Compton 输运参照

`ComptonPencilSlab` 以已知能量的非偏振铅笔束垂直照射均匀平板。材料在横向无限延伸，下游探测器是位置固定且宽度有限的平面。入射和出射段使用总线性衰减系数。发生一次 Compton 碰撞后，按自由静止电子的 Klein–Nishina 截面计算出射方向和能量。近似适用于这里的参考几何和指定相互作用次数。原子束缚、相干散射、多次散射和探测器能量响应仍需在全输运或实测验证中考虑。[Geant4 Compton 模型参考](https://geant4.web.cern.ch/documentation/pipelines/master/prm_html/PhysicsReferenceManual/electromagnetic/gamma_incident/compton/compton.html) · [一阶 CT 散射计算](https://doi.org/10.1118/1.3152114)

设平板厚度为 \(L\)，入射能量为 \(E\)，碰撞深度为 \(z\)，散射角为 \(\theta\)，碰撞到探测器面元的距离为 \(r\)。以 \(\mu(E)\) 表示总线性衰减，\(n_e\) 表示电子密度，积分的微元为

\[
\mathrm{d}P =
n_e \frac{\mathrm{d}\sigma_{\mathrm{KN}}}{\mathrm{d}\Omega}
\exp\!\left[-\mu(E)z - \mu(E')\frac{L-z}{\cos\theta}\right]
\frac{\cos\theta}{r^2}\,\mathrm{d}A\,\mathrm{d}z,
\qquad
E' = \frac{E}{1 +(E/m_e c^2)(1-\cos\theta)}.
\]

两个参照路径采用同一物理参数。Gauss–Legendre 积分遍历深度和每个像素的面元。Monte Carlo 独立抽样首次碰撞位置、相互作用类型、散射角和第二次飞行，按实际命中的像素及能窗计数。还用极小中心探测面上的闭式前向截面积分核对绝对量级。结果按 `(能窗, U, V)` 输出每个入射光子的初级、散射计数，以及对应的散射能量和。[参考实现](../src/tactomo/ct/scatter_reference.py) · [数值测试](../tests/test_ct_scatter_reference.py)

`ComptonPencilSlab.quadrature()`、`ComptonPencilSlab.monte_carlo()` 和 `simulate_compton_slab()` 均可指定 `device="cuda"`。求积按探测器区域分块，蒙特卡洛按 `batch_size` 分批输运。返回结果沿用 NumPy 数组。CPU 与 CUDA 使用各自的随机数流，固定设备和种子可复现抽样计数。

## 可复现基准

再现时使用水的 NIST 衰减、80 keV 入射、60 mm 板后空气间距、33 × 33 个 9 mm 像素及能窗 68–74、74–77、77–81 keV。水的参考密度取 1 g/cm³，对应电子密度约 3.3428×10²⁰ mm⁻³。固定随机种子，并以 30 mm 平板拟合现有 Gaussian 核的宽度和振幅，使能量求和后的空间计数 L2 误差最小。将同一组参数应用于 90 mm 和 150 mm 平板。[NIST 液态水衰减数据](https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/water.html)

```bash
PYTHONPATH=src python benchmark_results/validate_compton_scatter.py \
  --histories 2000000 --seed 30415 --output /tmp/tactomo-compton-scatter.json
```

30 mm 平板的每入射光子初级计数为 0.576316，Monte Carlo 估计为 0.576040。细网格积分和 200 万次随机历史在三个散射能窗的差异都在一个抽样标准误以内。深度和像素求积阶数由 12、8 增至 28、16 时，三个能窗的总散射计数相对变化均低于 0.08%。

| 水厚度 | 一阶散射/初级 | Gaussian 总散射相对偏差 | Gaussian 空间相对 L2 |
| ---: | ---: | ---: | ---: |
| 30 mm | 0.186 | −12.8% | 0.134 |
| 90 mm | 0.431 | +116.2% | 1.746 |
| 150 mm | 0.592 | +448.0% | 6.372 |

30 mm 平板约 45% 的单次散射计数落入低于 77 keV 的窗口。Gaussian 核在原能量桶传播散射，所以模型中的散射均落入 77–81 keV 窗。厚板的数字描述相对于**单次散射项**的迁移偏差。绝对总散射还取决于多次相互作用，需更完整的输运模型或实测数据验证。

## 多次 Compton 碰撞

`simulate_compton_slab()` 在同一平板内继续追踪发生 Compton 碰撞的光子，逐次更新方向和能量。各能窗分别记录未碰撞、一次碰撞和至少两次碰撞的计数。输运使用自由电子约化截面，将总衰减中剩余的相互作用视为有效吸收。边界逃逸、吸收、离开能量表及碰撞上限分别计数，便于检查光子预算。[输运实现](../src/tactomo/ct/scatter_transport.py)

```bash
PYTHONPATH=src python benchmark_results/validate_compton_transport.py \
  --histories 2000000 --seed 30415 --output /tmp/tactomo-compton-transport.json
```

每个厚度使用 200 万条历史，沿用相同的水衰减表、80 keV 入射、探测器和能窗。

| 水厚度 | 总散射/初级 | 全部能窗中多次碰撞占散射比例 | 68–74 keV 中多次碰撞占散射比例 |
| ---: | ---: | ---: | ---: |
| 30 mm | 0.2108 | 11.71% ± 0.07 个百分点 | 50.4% |
| 90 mm | 0.5884 | 26.67% ± 0.09 个百分点 | 84.9% |
| 150 mm | 0.9352 | 36.49% ± 0.14 个百分点 | 92.2% |

误差栏为一个 Monte Carlo 标准误。各厚度和能窗的单次碰撞计数与独立求积的差异均在 1.53 个标准误内，所有历史都在碰撞上限内正常终止。即使散射总量已知，能窗污染仍随厚度明显变化。实测设备的多色光源、相干散射、探测器能量响应及工作几何需要单独校准。

同一基准在共享 L40 上复跑时，三个厚度的单次散射计数与求积的差异均在 1.33 个抽样标准误以内。90 mm 水板每次以 50 万条为一批，共输运 200 万条历史。完成 30 mm 算例预热后，CPU 与 L40 的输运时间分别约为 1.68 s 和 0.35 s，计时包含将最终统计结果返回 NumPy。

```bash
PYTHONPATH=src python benchmark_results/validate_compton_transport.py \
  --device cuda --histories 2000000 --batch-size 500000
```

## 散射核的厚度和几何留出验证

用 30、90、150 mm 的水板结果标定三个核，其中板后空气间距均为 60 mm。每个能窗独立调整散射核宽度和进入探测器的总光子概率。固定核使用同样三组训练数据拟合一组参数，`AdaptiveScatter` 按透射损失插值三组参数的光子贡献。训练和留出算例分别模拟 200 万条独立光子历史。以下相对 L2 的分母为对应留出输运结果的 L2 范数。

```bash
PYTHONPATH=src python benchmark_results/validate_adaptive_scatter.py \
  --histories 2000000 --output /tmp/tactomo-adaptive-scatter.json
```

| 水厚度 | 空气间距 | 面板采样 | 固定核各能窗计数 L2 | 自适应核各能窗计数 L2 | 高斯 → 采样核能量与空间 L2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 55 mm | 60 mm | 33×33 | 36.97% | 4.06% | 19.45% → 9.57% |
| 120 mm | 60 mm | 33×33 | 43.96% | 3.80% | 11.79% → 8.56% |
| 120 mm | 60 mm | 27×27 | 43.67% | 4.11% | 10.96% → 7.45% |
| 120 mm | 90 mm | 33×33 | 59.73% | 14.56% | 43.62% → 45.03% |

采样核使用同一批训练光子，为每条能量迁移保留探测器的空间分布。按方形面板的旋转与翻转对称性平均，降低 Monte Carlo 抽样噪声。27×27 面板保持探测器物理范围为 297×297 mm，像素间距为 11 mm。空气间距从 60 mm 改为 90 mm 时，两种核沿用原几何标定，能量与空间 L2 误差随之升高。
