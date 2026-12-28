# 非笛卡尔 MRI 实测与训练验证

## 多线圈 NUFFT 的 CUDA 对比

在一张 L40 上使用 PyTorch 2.9.1、CUDA 12.8 和 `complex64`，输入为 300×300 合成复图像、12 组线圈灵敏度和 96×512 径向样本。插值工作区设为 16 MiB。两条路径共用相同的轨迹、线圈、图像和随机复梯度。每个操作先调用一次，再同步测量 21 次取中位数。显存为操作期间额外的 PyTorch 分配峰值。首次前向包含轨迹准备、CuPy 与原生内核加载，本次为 189 ms。

| 操作 | PyTorch CUDA | 融合 CUDA | PyTorch 额外峰值 | 融合后额外峰值 |
| --- | ---: | ---: | ---: | ---: |
| 编码 | 3.64 ms | 0.49 ms | 115.36 MiB | 74.16 MiB |
| 伴随 | 1.98 ms | 0.97 ms | 98.88 MiB | 65.92 MiB |
| 编码加反传 | 13.19 ms | 1.85 ms | 115.36 MiB | 74.16 MiB |

两条路径的全部样本与图像梯度相对 L2 差分别为 1.04×10⁻⁷ 和 1.83×10⁻⁷。独立双精度稠密 DFT 对 24 个采样位置的编码、伴随及梯度参考误差分别为 2.63×10⁻⁴、7.26×10⁻⁶ 和 7.26×10⁻⁶。[复现脚本](../benchmark_results/benchmark_mri_noncartesian.py)

```bash
python benchmark_results/benchmark_mri_noncartesian.py --device cuda --backend nufft \
    --size 300 --coils 12 --spokes 96 --readout 512 --workspace-mib 16 --repeats 21 --compare-torch
```

## ISMRM 径向脑部数据

ISMRM RRSG Challenge 1 的脑部数据包含 12 个接收线圈、96 条径向线和每条 512 个复样本。文件中的坐标以周期/FOV 为单位，重建网格为 300×300。TacTomo 交换坐标列以匹配 `(ky,kx)`，再除以 300 得到周期/像素。读出与线圈顺序沿用原始文件。[采集与参考代码](https://ismrm.github.io/rrsg/challenge_one/) · [RRSG 论文](https://doi.org/10.1002/mrm.28569)

对照运行 RRSG 汇总版 Python 参考，使用它的 Walsh 灵敏度、各欠采样档的密度权重和相同的 10 次 CG 迭代。显示图经过同一 k 空间滤波。图像 NRMSE 按一个全局幅度对齐。原始数据误差从未滤波的重建重新编码计算，使用物理轨迹和原始幅度。[参考验证脚本](../benchmark_results/validate_mri_rrsg.py)

| 保留径向线 | 参考图像幅度 NRMSE | 拟合 k 空间 NRMSE，官方线圈图 | 留出 k 空间 NRMSE，仅由保留数据标定 |
| ---: | ---: | ---: | ---: |
| 96 | 4.62% | 24.76% | — |
| 48 | 4.43% | 17.13% | 43.70% |
| 24 | 3.55% | 16.55% | 37.22% |
| 12 | 2.68% | 16.10% | 35.46% |

每档的保留与留出角度不同，误差分母也随之改变。48 条的档位中，来自所有采集线的官方 Walsh 图给出 39.94% 的留出原始数据 NRMSE。仅由保留线自标定为 43.70%。图像域与参考的吻合度和留出测量的预测误差反映了不同的验证条件。

RRSG 参考在取整后采用 512 点 FFT 网格，但插值坐标使用取整前的网格倍数。单独将这个约定施加到 TacTomo 的参考对照时，轨迹乘以 0.99805069，幅度 NRMSE 降至 **0.76%–0.79%**。图像对照使用全局求得的幅度系数。留出测量评分仍使用物理轨迹。

```bash
git clone https://github.com/ISMRM/rrsg_challenge_01 /tmp/rrsg_challenge_01
git -C /tmp/rrsg_challenge_01 checkout 830b6b91748676d5056c7b425103d59092c337c4
python -m pip install h5py scipy pyfftw scikit-image
python benchmark_results/validate_mri_rrsg.py --reference-root /tmp/rrsg_challenge_01 \
    --device cuda --figure /tmp/rrsg.png
```

## Bonn 7 T 实测螺旋与梯度响应

Bonn 原始 ISMRMRD 文件包含 32 个接收线圈、噪声专用采集、独立 Cartesian ACS 和 15 个螺旋臂。基准按序列记录的 1.5 µs ADC 间隔重建 220² 图像。GIRF 路径在扫描仪坐标中用实测梯度脉冲响应预测梯度，再积分并重采样为 k 空间坐标。两条路径均处理发射与读出延迟和采集视野相位。[Bonn 开放重建流程](https://doi.org/10.1002/mrm.29384) · [原始数据与 BART 重建](https://github.com/mrphysics-bonn/python-ismrmrd-reco/tree/cd6e3e3b606d9cc488728e8c2265233b31ea749a)

噪声采集用于 `estimate_noise_covariance` 和 `CoilTransform.fit` 预白化，独立 ACS 用于 8 个虚拟线圈的压缩和灵敏度标定。同一批标定噪声在变换后的协方差与单位阵相对 Frobenius 差为 1.54×10⁻¹⁵。两条轨迹都用同样的 12 个螺旋臂做 15 次 CG，保留 3 臂用于原始复 k 空间评分。官方 BART 幅值图使用全部 15 臂。以独立 ACS 确定 BART 存储轴方向，然后用一个全局幅度系数对齐图像。

| 轨迹 | BART 幅度图相对 L2 | 留出复 k 空间相对 L2 |
| --- | ---: | ---: |
| 名义梯度 | 33.89% | 29.69% |
| GIRF 预测 | 25.06% | 29.36% |

梯度校准提高了这次采集与参考图的吻合度。留出数据的复数误差降幅较小，仍约 29%。[Bonn 验证脚本](../benchmark_results/validate_mri_bonn_spiral.py)

```bash
python benchmark_results/validate_mri_bonn_spiral.py /tmp/tactomo-bonn --download \
    --device cuda --figure /tmp/bonn.png
```

### Bonn 螺旋的密度补偿

使用上述 GIRF 轨迹和同一 ACS 标定的 8 个虚拟线圈。12 个螺旋臂用于 NUFFT 伴随，另外 3 臂用于留出评估。密度加权用输入的 12 臂估计 10 轮。预测留出复数信号用一个仅从输入臂拟合的全局复尺度。BART 参考图仍使用完整采集。[可复现脚本](../benchmark_results/validate_mri_bonn_density.py)

| NUFFT 伴随 | BART 幅度图相对 L2 | 留出复 k 空间相对 L2 |
| --- | ---: | ---: |
| 均匀权重 | 40.16% | 61.62% |
| 密度补偿 | 24.19% | 30.55% |

```bash
python benchmark_results/validate_mri_bonn_density.py /tmp/tactomo-bonn --download --device cpu
```

## 实测 k 空间上的 PyTorch 训练

同一原始采集按零基径向线索引模 4 切分。余数 0 和 2 用于线圈标定、压缩和 CG 数据一致性，余数 1 用于优化损失，余数 3 用于留出评估。用 `Conv2d` 生成复图像先验，经过 24 次 CG-SENSE 后将输出重新编码到监督角度。160² 网格和 8 个虚拟线圈的 L40 实验中，14 步 Adam 更新将监督 NMSE 从 **0.1835 降到 0.1671**，留出 NMSE 从 **0.1823 降到 0.1662**。这是单次扫描内的留出测量验证。[可复现的训练流程](../benchmark_results/benchmark_mri_cg_sense.py)

300²、12 线圈、24 次 CG 的 L40 结果如下。时间为 3 次同步测量的中位数，显存为前向加反传期间超出输入和已缓存轨迹的 PyTorch 分配峰值。

| FFT 同批线圈数 | CG 反传 | 额外分配峰值 | 耗时 |
| ---: | --- | ---: | ---: |
| 12 | 展开 | 186.57 MiB | 264 ms |
| 12 | 每 5 轮重算 | 156.28 MiB | 352 ms |
| 3 | 展开 | 88.83 MiB | 392 ms |
| 3 | 每 5 轮重算 | 58.54 MiB | 522 ms |

以全部线圈展开路径为参照，3 线圈分批并重算时，图像、k 空间梯度和先验梯度的相对 L2 差分别为 1.10×10⁻⁶、4.45×10⁻⁶ 和 2.26×10⁻⁶。

原始 HDF5 位于 [ISMRM RRSG 数据仓库](https://raw.githubusercontent.com/ISMRM/rrsg/26ef75c1d574c2556ea839b9119e57ab378d21c2/challenges/challenge_01/rawdata_brain_radial_96proj_12ch.h5)。

```bash
python benchmark_results/benchmark_mri_cg_sense.py --raw rawdata_brain_radial_96proj_12ch.h5 \
    --device cuda --size 160 --coils 8 --coil-batch-size 2 --iterations 24 --checkpoint-interval 5 --steps 14
python benchmark_results/benchmark_mri_cg_sense.py --raw rawdata_brain_radial_96proj_12ch.h5 \
    --device cuda --size 300 --coils 12 --coil-batch-size 3 --iterations 24 --checkpoint-interval 5 --steps 0
```
