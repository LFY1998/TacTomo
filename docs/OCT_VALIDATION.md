# OCT 实测验证

## TU Delft 原始干涉图与设备参考重建

TU Delft 的 Ganymede II 示例文件保存了原始相机谱、参考光 A 线、探测器波数映射和 ThorImageOCT 的同次采集重建。`silicadiffusion.oct` 包含单帧 2,048 条 A 线，`octbscan.oct` 包含 10 帧，每帧 1,024 条 A 线。每条 A 线有 2,048 个光谱样本，每帧另有 25 条参考光谱。[原始数据与设备说明](https://github.com/KaLKMaNLaB/optical-coherence-tomography/tree/e51b172129fa586ba89dbddb339cd97a93dca054/octprocessingsoftware/datademo)

脚本应用文件中的探测器偏置和计数比例，以每帧参考光谱扣除背景并在原始像素坐标下加窗。相机校准表给出相对波数映射，设备记录的轴向步距用于确定波数间距。绝对载频取名义中心波长。对照仅把波数映射改为线性的像素索引，其他处理保持一致。重复采集按功率平均，两套重建直接按同一索引网格在 0.058–1.811 mm 空气等效深度范围比较。[验证脚本](../benchmark_results/validate_oct_thorlabs.py)

| 采集 | 逐像素 dB 相关系数 | 9×9 块均值 dB 相关系数 | 最亮 5% 块交并比 | 主峰深度绝对差中位数 |
| --- | ---: | ---: | ---: | ---: |
| 单帧 `silicadiffusion.oct` | 0.527 → 0.629 | 0.917 → 0.969 | 0.564 → 0.835 | 25.58 → 3.65 µm |
| 重复 `octbscan.oct` | 0.616 → 0.812 | 0.754 → 0.940 | 0.314 → 0.759 | 31.06 → 3.65 µm |

箭头从线性像素基线指向实测波数标定结果。块指标按 9×9 像素块的平均 dB 计算。主峰深度差以设备保存的重建为参考。该参考使用设备自带的 `NFFT2` 与场校正，重复扫描还启用了相关配准。两次采集的公开文件均关闭了设备色散补偿。这个对照评估同次采集的图像一致性，绝对反射率与光学相位需独立测量。

```bash
OCT_DEMO_ROOT=https://raw.githubusercontent.com/KaLKMaNLaB/optical-coherence-tomography/e51b172129fa586ba89dbddb339cd97a93dca054/octprocessingsoftware/datademo
curl -fL "$OCT_DEMO_ROOT/silicadiffusion.oct" -o /tmp/silicadiffusion.oct
curl -fL "$OCT_DEMO_ROOT/octbscan.oct" -o /tmp/octbscan.oct

python benchmark_results/validate_oct_thorlabs.py /tmp/silicadiffusion.oct \
    --device cpu --output /tmp/oct-delft-silica.json
python benchmark_results/validate_oct_thorlabs.py /tmp/octbscan.oct \
    --device cuda --output /tmp/oct-delft-repeat.json
```

安装 `viz` 可选依赖后，可用 `--figure /tmp/oct-comparison.png` 输出对照图。`--dtype float64` 可复核双精度结果。

## 多深度镜面留出验证

Uribe-Patarroyo 等人的 polygon 扫频 OCT 数据提供 301 组镜面记录。使用第一偏振通道，每组有 128 条重复 A 线，每条 1,536 个背景已扣除的谱样本。取零基编号可被 3 整除的 101 组并平均偶数 A 线进行标定。其余 200 组只使用奇数 A 线均值进行留出测试。[实验论文](https://doi.org/10.1364/OE.26.009081) · [作者数据](https://doi.org/10.6084/m9.figshare.5787840) · [验证脚本](../benchmark_results/validate_oct_uribe_mirror.py)

三个模型均使用矩形窗与 8 倍零填充。测量主峰功率半高全宽（FWHM），并换算为原生 DFT 格。波数锚点使用从公开中心波长与 3 dB 带宽推得的名义波长 1,341.5 和 1,238.5 nm。记录中的声光调制载频保留在所选正分支中，绝对深度和零延迟需独立标定。

| 波数与相位模型 | 留出 FWHM 中位数 | 留出 FWHM 第 90 百分位数 | 首个三分组的 FWHM 中位数 |
| --- | ---: | ---: | ---: |
| 均匀波数基线 | 7.625 | 17.216 | 1.934 |
| 拟合波数 | 3.652 | 4.385 | 3.644 |
| 拟合波数与色散 | 2.997 | 3.840 | 3.363 |

标定缩小了整体和尾部峰宽。按采集顺序排列的首个三分组中，均匀波数基线的峰宽更小。保持各留出条纹的实测包络并将相位设为零，得到条件带宽参考，其中位 FWHM 为 1.090 格。联合标定残余峰宽与各自带宽参考之比的中位数为 2.71。

```bash
python benchmark_results/validate_oct_uribe_mirror.py /tmp/oct-polygon-ch1.npz \
    --download --device cpu --output /tmp/oct-polygon.json --figure /tmp/oct-polygon.png
```

首次运行按字节范围读取源文件约 143 MB，并校验第一偏振通道后生成本地缩减缓存。已有作者原始文件时可用 `--mat /path/to/Fringes-Polygon.mat`。缓存建好后可直接运行同一命令并省略 `--download`。

## 数值参考

[自动测试](../tests/test_oct_calibrated_fft.py) 用独立 NumPy 物理深度求和验证非均匀波数重采样、复幅值和原始光谱梯度，并覆盖反序采集、奇偶 FFT 长度、零填充与 PyTorch 批变换。独立合成镜面用于验证色散的仿射相位约定以及标定到其他深度的迁移。

[FFT 与缓存矩阵的耗时、显存和训练对比](DEVELOPMENT_GUIDE.md#多模态体模)

## 匹配网格下的光谱仿真和弱干涉反演

在 128 条横向线、1,024 个均匀波数样本、384 个正深度频率、固定参考场和单位样品响应的模拟中，按同一基准与 `c9d256d` 对比。设备为 L40，PyTorch 2.9.1，复样品使用 `complex64`。模型构造后、首次调用前测量常驻显存。先运行复场和干涉图仿真，再单独记录弱干涉反演的首次调用，热运行取三次预热后 11 次同步计时的中位数。

| 指标 | 相位矩阵及 SVD | 匹配 FFT |
| --- | ---: | ---: |
| 模型常驻显存 | 9.023 MiB | 0.035 MiB |
| 首次弱干涉反演 | 474.34 ms | 21.36 ms |
| 热运行弱干涉反演 | 0.745 ms | 0.294 ms |
| 热运行弱干涉反演额外分配峰值 | 3.88 MiB | 4.02 MiB |
| 复场仿真加输入反传 | 0.309 ms | 0.320 ms |

新路径各输出的 CPU/CUDA 相对 L2 差最大为 7.20×10⁻⁷，弱干涉模型对含样品自干涉项的体模重建误差保持约 0.99%。[解析参考测试](../tests/test_oct.py) 用独立逐波数求和校验相位、复场与梯度，并覆盖逆序采集、奇数长度、不连续的深度频率和非均匀采样。

```bash
PYTHONPATH=src python benchmark_results/benchmark_other_modalities.py --device both --modalities oct_matched --warmup 3 --repeats 11
```
