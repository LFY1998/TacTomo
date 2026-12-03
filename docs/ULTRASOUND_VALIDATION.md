# 平面波超声验证

## PICMUS 原始实测通道

PICMUS 使用 Verasonics Vantage 256 和 L11 探头采集 CIRS 040GSE 体模。128 个探头阵元接收 −16° 至 +16° 的 75 次平面波发射，RF 采样率为 20.832 MHz。验证从官方 RF 读取采集时间、阵元坐标和角度，并在官方 609×387 网格上重建。官方文件同时提供线靶位置、囊靶圆形区域、DAS 图像和评分表。[挑战论文](https://doi.org/10.1109/ULTSYM.2016.7728908) · [数据下载](https://www.creatis.insa-lyon.fr/Challenge/IEEE_IUS_2016/download)

两条路径均采用 f/1.75 的 Tukey25 接收孔径和相干求和。PICMUS 用三次样条在原生深度网格上对 RF 做延时插值，沿深度取包络，再重采样到评分网格。TacTomo 在各道 RF 求 Hilbert 正交分量，在评分网格上做线性延时插值，复合后取幅值。包络比较中，相关系数使用全图，L2 误差用单个全局幅度系数对齐。

| 平面波数 | TacTomo 线靶轴向 / 横向 FWHM | PICMUS FWHM | TacTomo / PICMUS 囊靶平均 CNR | 全图包络相关系数，线靶 / 囊靶 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.575 / 0.880 mm | 0.57 / 0.89 mm | 7.50 / 8.15 dB | 0.99606 / 0.99385 |
| 11 | 0.566 / 0.544 mm | 0.56 / 0.54 mm | 10.75 / 11.25 dB | 0.99880 / 0.99813 |
| 75 | 0.566 / 0.566 mm | 0.56 / 0.57 mm | 11.70 / 12.00 dB | 0.99952 / 0.99921 |

75 角线靶重建的峰位到标注位置的最大距离为 0.100 mm。幅度对齐后的包络相对 L2 差为线靶 2.38%、囊靶 2.54%。空囊对比度及线靶宽度使用官方区域和评分规则，线靶峰位距离按官方标注计算。[实测验证脚本](../benchmark_results/validate_ultrasound_picmus.py)

## Field II 留出 RF 波形

数值体模由 Field II 生成，包含 20 个已知位置的点反射。用零度发射的中央接收阵元在 `(0, 30)` mm 处的一道回波确定固定 27 样本脉冲及其相对几何时延。随后保持该脉冲、采样时钟和声速固定，预测其他角度、接收阵元和靶点的 RF。阵元索引、发射角索引和回波间隔筛选均由脚本显式给出。任意两靶的几何到达时间相隔少于 29 个采样时，该回波退出单脉冲比较。[Field II 模型说明](https://field-ii.dk/documents/reprint_jaj_ictca_1999.pdf) · [波形验证脚本](../benchmark_results/validate_ultrasound_field_ii.py)

| 留出范围 | 留出回波数 | 到达时间 RMSE | 对齐前有符号 RF 相关系数中位数 |
| --- | ---: | ---: | ---: |
| 全部孤立回波 | 205 | 18.99 ns | 0.866 |
| 接收角 ≤25° | 93 | 17.45 ns | 0.945 |

到达时间残差取归一化局部相关峰的亚采样偏移。波形幅度按每道归一化，用于检验到达时间与形状。全体最低相关系数为 −0.242，表明单一固定脉冲对部分离轴回波的形状和极性仍有明显误差。该对比也未标定绝对振幅。

## 复现

安装 `h5py`，并下载保留原文件名的 [PICMUS 官方 ZIP](https://www.creatis.insa-lyon.fr/Challenge/IEEE_IUS_2016/download)。压缩包 SHA-256 为 `36cbc1d91ac329939a423df7d230a1319f83675cba4d3b7f6385aaa6f361ec80`。`--data-root` 也可指向已解压的 `archive_to_download` 目录。

```bash
python benchmark_results/validate_ultrasound_picmus.py --archive archive_to_download.zip \
    --phantom resolution --device cpu --torch-threads 6
python benchmark_results/validate_ultrasound_picmus.py --archive archive_to_download.zip \
    --phantom contrast --device cuda --timing-repeats 5 --figure /tmp/picmus-contrast.png
python benchmark_results/validate_ultrasound_field_ii.py --archive archive_to_download.zip --device cpu
python benchmark_results/benchmark_ultrasound_plane_wave.py --device cuda --compare-torch
```
