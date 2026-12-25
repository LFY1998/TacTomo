# 有限焦点标定与实测验证

沿同一探测器方向分别测量贴近探测器和位于已知放大位置的边缘。将两条 MTF 插值到同一组探测器坐标下的空间频率（cycles/mm）。`fit_rectangular_focal_spot_mtf()` 以平方误差拟合均匀线状焦点的有效宽度。源平面宽度为 \(w\) 时，焦点造成的探测器平面展宽为 \(w(M-1)\)，其中 \(M\) 是源到探测器距离与源到测试边缘距离的比值。拟合预测为接触边缘的实测 MTF 乘以该宽度的矩形分布 MTF。[接触边缘与放大边缘测量](https://pmc.ncbi.nlm.nih.gov/articles/PMC7086143/)

```python
from tactomo.ct import fit_rectangular_focal_spot_mtf

fit = fit_rectangular_focal_spot_mtf(
    frequency_per_mm, magnified_edge_mtf, detector_contact_mtf,
    magnification=source_detector_mm / source_edge_mm, max_width_mm=3.0,
)
focal = fit.focal_spot(samples_u=33)
```

`fit` 给出该位置沿探测器 U 轴的有效宽度。测量多个位置后，可用 `fit_tilted_focal_spot()` 标定同一次扫描使用的焦点。`edge_offsets_mm` 是边缘在物平面上相对中央射线的横向位置。`widths_mm` 是每个位置经上述拟合得到的宽度。焦点长度远小于源到边缘距离 \(S\) 时，位置 \(x\) 的表观宽度约为 \(L\lvert\sin\alpha + (x/S)\cos\alpha\rvert\)。选取与中央射线处在绝对值同一分支的标定位置，便可从线性拟合估计阳极角 \(\alpha\) 和源面长度 \(L\)。

```python
from tactomo.ct import fit_tilted_focal_spot

fit = fit_tilted_focal_spot(edge_offsets_mm, widths_mm, source_to_edge_mm=source_edge_mm)
focal = fit.focal_spot(samples_u=65)
```

将 `focal` 传入 `SpectralCT(focal_spot=focal)`。投影使用倾斜源面上的实际子源坐标，对整个探测器采用同一套几何。锥束可以提供独立测量的轴向尺寸 `height_mm`。

两个标定函数均可传入 `device="cuda"`，也可直接使用 CUDA 张量。普通主机数组默认在 CPU 拟合。返回的焦点参数可以用于任一设备的 `SpectralCT`。

## CBCT 台架留出验证

Tilley 等人的 CBCT 台架采用 1080 mm 源到探测器距离和 400 mm 源到测试边缘距离。实验单独测量了探测器接触边缘，以及七个横向位置的放大钨边缘。基准从 arXiv v1 图 5 提取矢量测量标记的位置和 MTF 数值。数据文件记录来源、图轴标记和几何。检测器 MTF 使用独立的接触边缘测量。[论文及原图](https://arxiv.org/pdf/1610.05288v1)

在 −60.60、−21.00、18.67、58.42 mm 的四个位置标定固定宽度与倾斜模型。拟合得到 1.303 mm 的中心等效宽度、14.02° 的阳极角和 5.377 mm 的源面长度。数值仿真把七个边缘放到同一个薄层，用固定面板、28,101 个密采样点和每 0.0125 mm 一个采样点，在每种焦点模型下各投影一次。按位置截取边缘响应后，用点源投影的 MTF 去除边缘离散化影响，再乘以实测探测器 MTF。表中为三处留出位置在公共频率范围内的系统 MTF RMSE。

| 边缘位置 | 点源 | 固定宽度全场投影 | 倾斜焦点全场投影 |
| ---: | ---: | ---: | ---: |
| −40.83 mm | 0.399 | 0.112 | 0.015 |
| −1.17 mm | 0.489 | 0.084 | 0.019 |
| 38.54 mm | 0.539 | 0.159 | 0.020 |
| 平均 | 0.476 | 0.118 | 0.018 |

实测覆盖探测器 U 轴空间分辨率。轴向 MTF 和阳极跟效应涉及各方向的通量及能谱变化，需要另外的实测数据。

```bash
PYTHONPATH=src python benchmark_results/validate_tilley_focal_spot.py --device cpu
PYTHONPATH=src python benchmark_results/validate_tilley_focal_spot.py --device cuda
```

使用 Poppler 22.02.0 的 `pdftocairo` 和论文 PDF 可再提取数据。图形使用测量点的轮廓中心与原图坐标轴锚点。

```bash
PYTHONPATH=src python benchmark_results/validate_tilley_focal_spot.py \
  --extract-pdf /path/to/1610.05288v1.pdf --output /tmp/tilley_cbct_focal_mtf.json
```
