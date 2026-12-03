# CT 蝶形滤片与束硬化校正

`BowtieFilter` 按带符号的扇角插值每种材料内的**完整射线路径**。正角对应探测器正 U，扇角由实际间距和偏移量计算。表格角范围须覆盖探测器采样位置。输入以 mm 表示路径，以 mm⁻¹ 表示逐能量线性衰减系数。锥束默认把中心横截面视作沿 V 轴挤出的形状，再按轴向倾斜角延长材料路径。希望整列沿用同一路径时设置 `axial_path_scaling=False`。[等效滤片建模](https://pmc.ncbi.nlm.nih.gov/articles/PMC3808443/) · [实测等效铝路径表](https://doi.org/10.1016/j.dib.2019.104261)

```python
from tactomo.ct import BowtieFilter, XRayFilter, XRaySpectrum

bowtie = BowtieFilter(
    fan_angles_deg=(-28.0, -14.0, 0.0, 14.0, 28.0),
    ray_lengths_mm=(21.5, 5.4, 1.8, 5.8, 22.2),
    attenuation_mm_inv=mu_aluminum_mm_inv,
)
spectrum = XRaySpectrum(
    energy_kev, photons_before_filters,
    filters=(XRayFilter(mu_copper_mm_inv, thickness_mm=0.08), bowtie),
    field=heel,
)
```

示例路径仅用于说明配置。可在同一滤片栈叠加多种材料，最终透射为 \(\exp[-\sum_m\mu_m(E)\ell_m(\theta)]\)。已知平板法向厚度 \(d\) 时，可把 \(d/\cos\theta\) 采样为完整射线路径。滤片计算穿出的直达光子，复用偏轴能谱的空束读出、光子统计和材料校正流程。[偏轴能谱接口](CT_SOURCE_FIELD.md)

## 用实测透射拟合等效路径

`fit_bowtie_profiles(angles, transmissions, material_mu, spectral_weights)` 接收 `(A,S)` 透射数组。每个值是同一角度、同一读出配置下，装上滤片和拆下滤片后的去暗场比值。`material_mu` 的布局为 `(M,E)`。`spectral_weights` 是拆下滤片时的入射谱乘以线性探测器响应，可用 `(S,E)` 或逐角度的 `(A,S,E)`。拟合在每个角度最小化对数透射残差，并约束所有材料路径非负。

```python
from tactomo.ct import XRaySpectrum, fit_bowtie_profiles

fit = fit_bowtie_profiles(fan_angles_deg, measured_ratios, material_mu, unfiltered_signal_weights)
spectrum = XRaySpectrum(energy_kev, unfiltered_photons, filters=fit.filters)
```

返回的 `.transmission_rmse` 衡量标定透射残差。`.maximum_open_beam_condition_number` 描述最弱角度在空束附近的材料区分度。不同材料厚度组合可给出相同的多色积分读数，尤其在谱形接近或滤过很强时。独立角度或能谱的留出验证可以检验拟合路径的预测能力。[多材料等效路径标定](https://pmc.ncbi.nlm.nih.gov/articles/PMC2801732/)

## GE LightSpeed Pro 16 留出验证

Li 等人固定球管，测量装上和拆下体部滤片时的 GOS 线阵读数。基准从图 10(a) 提取 0°–26° 的 108 个透射比。用 **80 和 120 kV 的偶数角度**拟合，在 **100 和 140 kV 的奇数角度**留出 26 个测量。裸管光谱使用 SPEKTR 发布的 TASMICS 数值，固定铝和石墨预滤过使用论文给出的规格。台架 GOS 的具体有效厚度未公布，主结果采用 0.3 mm 的能量积分近似，并用单位吸收效率复跑灵敏度。已测数据覆盖扇角的一侧。[GE 实验](https://pmc.ncbi.nlm.nih.gov/articles/PMC4600088/) · [TASMICS](https://doi.org/10.1118/1.4866216) · [SPEKTR 数据](https://github.com/I-STAR/SPEKTR) · [NIST GOS 系数](https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/gadolinium.html)

| 模型 | 双重留出透射 RMSE | 最大绝对偏差 |
| --- | ---: | ---: |
| 仅中心铝路径 | 44.44 个百分点 | 68.15 个百分点 |
| 逐角度灰度缩放，跨管电压复用 | 4.42 个百分点 | 8.64 个百分点 |
| 逐角度等效铝路径 | 1.51 个百分点 | 3.85 个百分点 |
| 逐角度铝／PMMA 路径与固定铜片 | 1.12 个百分点 | 2.54 个百分点 |

单铝和双材料结果均在约 1.21 个百分点的读图分辨范围附近。把 GOS 改为全吸收模型后，两者的双重留出 RMSE 分别为 1.92 和 0.85 个百分点。双材料拟合的空束条件数约为 47，路径可相互补偿。图 2 的 24 个附加铝测量用论文的中心预滤过参数复算，透射 RMSE 为 0.21 个百分点。这组对照检查谱和系数的重建，相关中心预滤过参数来自原论文对这组测量的拟合。[实验方法、图 2 和图 10](https://doi.org/10.1118/1.4932364)

## 水模束硬化校正

合成扇束实验使用半径 105 mm 的均匀水模、256² 图像、360 个视角和 512 个探测器。两组校正均使用同一个逐探测器平场和暗场，只改变单材料反演内使用的能谱。相比全场沿用中心谱，逐探测器谱把解析水弦长 RMSE 从 **6.32 mm 降至 0.220 mm**，水模内部图像 RMSE 从 **5.24% 降至 0.408%**。用体素投影的真实水路径直接重建时，内部 RMSE 同为 0.408%。[NIST 水衰减](https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/water.html) · [NIST 铝衰减](https://physics.nist.gov/PhysRefData/XrayMassCoef/ElemTab/z13.html)

```bash
python -m pip install scipy
python benchmark_results/extract_li_bowtie_spectra.py
python benchmark_results/validate_li_ct_bowtie.py --device cuda
python benchmark_results/validate_bowtie_reconstruction.py --device cuda
```

透射数值随源码包提供。`extract_li_ct_bowtie.py` 可用两张已归档原图重建透射数据。复现实验时，`extract_li_bowtie_spectra.py` 使用 SciPy 读取 SPEKTR 固定修订的光谱并核对校验和，再用 `curl` 取得 NIST 表格。两个提取脚本都可指定本地数据路径。输入版本和读图坐标随数据提供。
