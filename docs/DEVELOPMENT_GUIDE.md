# 开发与验证

```bash
pip install -e '.[test,viz]'
python -m pytest -q
```

测试涵盖投影和伴随内积、解析重建与物理参考、输入保留、梯度、批次、自定义算子注册、完整图编译、非默认 CUDA 流和迭代重建。CUDA 用例在没有 CUDA 设备时跳过。自动测试位于 `tests/`，`unit_test/` 中是历史演示与外部库对比脚本，部分需要扫描数据、图形环境或 ASTRA/ODL。

增加原生算子时，在 `src/tactomo/ct/kernels/` 中放置 `.cu` 源码，使用 `_portability.h` 的编译宏，共享 CPU 和 CUDA 实现。CPU 入口通过 `TACTOMO_CPU_PARAM` 追加线程预算，CUDA 入口保留原参数。只有写入互不重叠的输出才能并行，散射写入按独立批次划分。在 Python 算子层提供形状推导、设备实现和对应转置，用 `torch.library.opcheck` 验证注册约定。原生执行层会核对指针与标量参数。修改离散投影的采样或插值后，同时验证离散转置的内积关系。

CUDA 基准应分别记录冷启动和充分预热后的耗时，预热后报告值使用同步计时。使用[对比脚本](../benchmark_results/compare_backends.py)比较旧版时，分别启动 Python 进程，保证设备、几何、输入及 PyTorch 环境一致。

## CUDA 内核实测

[冷启动与小算子复测](../benchmark_results/startup_and_sparse.md)记录了按需编译、并行预热和减少反传临时分配的效果。较早的[自适应执行对照](../benchmark_results/adaptive_runtime.md)使用 NVRTC 版本作基线，覆盖二维 CT、完整 FDK、CT 与 MRI 的 CGLS、峰值显存和冷启动。开发新调优分支时，将硬件默认配置放在首位，只使用可安全重复执行的候选。分别验证每个候选、通用路径和伴随，尤其要在每次试算后恢复私有累加缓冲区。

若关注重复调用的调度成本，可单独测量[普通 CT 的参数处理](../benchmark_results/eager_dispatch.md)和[固定几何的 CUDA Graph 重放](../benchmark_results/prepared_performance.md)。后者分别列出准备耗时、常驻显存、活跃分配与保留显存的差异。[六模态执行计划验收](../benchmark_results/validate_prepared_systems.py)覆盖组合采样、缺测 CGLS 和分段反传。

以下报告使用同一张 NVIDIA L40，对照本轮优化前的工作区快照。耗时采用数据已驻留 GPU 的公开接口中位数，包含 Python 调用和设备同步。各报告给出输入、复现命令、误差、小规模结果和显存口径。

| 工作负载 | 优化前 → 优化后 | 计算方式 |
| --- | ---: | --- |
| [二维扇束 CT，512²，1200×912，投影损失与反传](../benchmark_results/kernel_planar.md) | 10.29 → 7.43 ms | 按射线主轴选择内存布局 |
| [锥束 CT，320²×160，完整 FDK](../benchmark_results/kernel_cone.md) | 120.71 → 40.58 ms | 同一条 Z 轴上复用投影坐标和权重 |
| [径向 MRI，256²，16 线圈，NUFFT 编码与反传](../benchmark_results/kernel_mri.md) | 6.90 → 1.75 ms | 共享内存合并邻近采样的写入 |
| [平面波超声，256²，31 次发射，DAS 包络](../benchmark_results/kernel_ultrasound.md) | 17.58 → 6.77 ms | 复用接收路径及 I/Q 插值 |

四组结果对应不同物理任务。首次编译、轨迹规划、主机传输和小批次调度均会影响实际收益。上述历史基准使用 CuPy 调度。当前默认通过 NVRTC 与 CUDA Driver API 调用内核，继续使用 PyTorch 张量和当前流。参见[即时编译与调度复测](../benchmark_results/native_runtime.md)。

## 多模态体模

[体模脚本](../examples/multimodal_phantoms.py) 运行光谱 CT、多线圈 MRI、SPECT、PET、超声和频域 OCT 的仿真与重建。脚本报告测量轴形状及对各自体模的 RMSE。通过 `--verify` 校验数值与输出约定，通过 `--figure` 保存参考与重建的对照图。

### 可微训练验收

在仓库根目录运行[训练验收脚本](../benchmark_results/validate_multimodal_training.py)。每个系统均接受三组检查。

1. 用公开的[算子检查](OPERATOR_VALIDATION.md)核对前向与伴随的线性、内积恒等式及双向梯度，各误差上限为 1e-4。
2. 在指定采集轴上用固定种子选择一半的测量，重复其中一项，加上非均匀增益，沿最后一轴每九个位置屏蔽一个。检查预测与实测配对，执行 5 轮带掩膜 CGLS，每 2 轮划分一个重算区间，验证有效数据残差下降和缺测位置梯度为零。
3. 将完整测量的伴随图像送进一个 3×3 卷积层，最小化预测测量相对目标测量的归一化均方误差。复值场以实、虚两个通道表示。检查梯度有限，且 12 步 Adam 后损失降低。

```bash
python benchmark_results/validate_multimodal_training.py --device cpu
python benchmark_results/validate_multimodal_training.py --device cuda
```

使用 PyTorch 2.9.1 和 L40 时，初始损失均为 1。六种模态的输入梯度与显式伴随的最大相对 L2 差小于 3e-7。表中的损失衡量合成测量的拟合程度。

| 系统 | CPU 末步损失 | CUDA 末步损失 | 另测 CGLS 有效测量相对 L2 残差（CUDA） |
| --- | ---: | ---: | ---: |
| 扇束 CT | 0.238 | 0.238 | 3.03% |
| 径向双线圈 MRI | 0.296 | 0.296 | 1.72% |
| 平行孔 SPECT | 0.260 | 0.260 | 3.43% |
| 环形 PET | 0.320 | 0.320 | 2.06% |
| 脉冲回波超声 | 0.426 | 0.426 | 5.92% |
| 光谱 OCT | 0.075 | 0.075 | 4.19% |

### 部分采集的计算成本

[采样基准](../benchmark_results/benchmark_selected_acquisition.py) 使用种子 105，比较先完整编码再按索引抽取和直接编码选中样本。测试在 L40、PyTorch 2.9.1 上执行，预热 3 次，记录 21 次同步计时的中位数，包含前向及对图像的一次反向传播。表格每项为耗时和该调用的额外峰值显存，常驻几何与输入已在 GPU。三种配置的前向输出逐项相同，输入梯度相对 L2 差小于 3.3×10⁻⁷。

| 每批 8 张图像 | 完整编码再筛选 | 直接选择 |
| --- | ---: | ---: |
| 512² 扇束 CT，1,200 视角选 60，912 个探测器 | 13.57 ms / 43.67 MiB | 4.44 ms / 9.67 MiB |
| 64² 四线圈 MRI 直接傅里叶编码，4,096 点选 256 | 9.48 ms / 19.13 MiB | 2.50 ms / 18.10 MiB |
| 128² 四线圈 MRI NUFFT，65,536 点选 4,096 | 4.22 ms / 49.00 MiB | 2.44 ms / 36.56 MiB |

小批次下调用开销可能抵消计算量的下降。单张图像时，扇束 CT 从 2.39 ms 降到 2.32 ms，额外峰值从 8.56 降到 1.42 MiB。NUFFT 仍使用完整过采样 FFT 和固定的轨迹插值表，单张耗时从 2.18 ms 增到 2.42 ms。具体收益应按实际采样数和批次大小复测。

```bash
python benchmark_results/benchmark_selected_acquisition.py --device cuda --batch-size 8 --repeats 21
python benchmark_results/benchmark_selected_acquisition.py --device cuda --batch-size 1 --repeats 21
python benchmark_results/benchmark_selected_acquisition.py --device cpu --batch-size 1 --repeats 3
```

固定几何的优化在同一设备上测量。分别核对插值计划的常驻显存、训练额外峰值和同步计时，并对照独立参考、配对算子或旧版输出。[螺旋 CT 分块训练](../benchmark_results/helical_rebin_report.md#固定几何的重排与反向传播) · [多线圈 MRI](MRI_VALIDATION.md) · [SPECT](SPECT.md) · [PET](PET.md) · [超声](ULTRASOUND.md) · [OCT](OCT_VALIDATION.md)

非笛卡尔 MRI 的实测流程包括官方径向参考复跑、留出测量评分，以及带图像先验的 CG-SENSE 训练。300²、12 线圈的分批 FFT 与分段重算实测对照记录在 [MRI 验证](MRI_VALIDATION.md)。

[SPECT、PET、超声与 OCT 基准](../benchmark_results/benchmark_other_modalities.py) 使用相同的输入对比 CPU 和 CUDA。它报告几何和校准构建耗时、前向、伴随、输入反传、重建、CUDA 额外分配峰值，以及内积、输入梯度和重建误差。SPECT 和 PET 的重建含 18 轮 ML-EM。OCT 分别测量复场和原始干涉图的路径。

```bash
python benchmark_results/benchmark_other_modalities.py --device both --warmup 3 --repeats 11
```

在 4 个 Xeon 线程和 L40 上，四种模态的最大内积相对误差为 3.48×10⁻⁷，输入梯度与伴随的最大相对差为 1.10×10⁻⁷，CPU/CUDA 输出的最大相对 L2 差为 2.61×10⁻⁶。64² 的 SPECT 和 PET 重建在 L40 上分别约为 7.65 ms 和 4.66 ms，40×48 的超声重建约为 0.30 ms。

深度相关的 SPECT 基准使用 64² 图像、60×96 个投影采样，并比较复用固定伴随与 PyTorch 对同一稀疏算子的默认反传。L40 的前向加反传额外分配峰值从 72.0 降至 3.31 MiB，模型常驻约 20.88 MiB。三次预热后 11 次同步测量的中位数为 0.88 ms，四线程 CPU 为 5.50 ms。两条反传路径的梯度相对 L2 差小于 10⁻⁸。在 18 轮 ML-EM 中，CPU/CUDA 重建的相对 L2 差为 4.56×10⁻⁶。用 `Conv2d` 输出活动图，并通过 SPECT 投影计算损失，Adam 更新六步将合成计数的相对 MSE 从 1.222 降至 0.104。[SPECT 实测与 Monte Carlo 对照](SPECT_VALIDATION.md)

```bash
python benchmark_results/benchmark_other_modalities.py --device both --modalities spect_collimator \
    --warmup 3 --repeats 11 --compare-spect-autograd
```

PET TOF 的 64² 基准在 L40 上对 2,520 条 LOR 和 17 个时间箱执行前向加反传。复用匹配的稀疏转置使额外分配峰值从 PyTorch 默认反传的 174.31 MiB 降到 0.82 MiB。模型常驻 49.67 MiB。两次预热后七次测量的耗时中位数从 2.11 ms 降至 0.86 ms，梯度相对 L2 差约 3.7×10⁻⁸。用 `Conv2d` 输出活动图并通过 TOF 算子反传，六步 Adam 更新使计数相对 MSE 从 0.0942 降至 0.0571。[实测时间展宽和同事件重建](PET_VALIDATION.md)

平面波超声性能脚本分别测量 RF 仿真、匹配伴随、连续执行二者和相干包络重建。`--compare-torch` 在同一 GPU 上复测分块 PyTorch 路径。训练用 `Conv2d` 输出反射图，对独立 NumPy 回波计算归一化 RF MSE，再用 Adam 更新。25 步后损失从 1.2564 降到 0.04080。[实测线靶、囊靶与 Field II 对照](ULTRASOUND_VALIDATION.md)

| L40 输入 | 算子 | PyTorch / 原生 CUDA 中位耗时 | PyTorch / 原生 CUDA 额外分配峰值 |
| --- | --- | ---: | ---: |
| 1 × 64²，9 × 64 × 1024 RF | 前向与伴随连跑 | 2.99 / 0.80 ms | 50.84 / 13.10 MiB |
| 1 × 64²，9 × 64 × 1024 RF | 相干包络重建 | 3.37 / 0.89 ms | 54.60 / 18.81 MiB |
| 2 × 128²，15 × 96 × 1536 RF | 前向与伴随连跑 | 43.48 / 3.64 ms | 61.77 / 65.80 MiB |
| 2 × 128²，15 × 96 × 1536 RF | 相干包络重建 | 51.36 / 2.88 ms | 65.02 / 77.58 MiB |

两组输入在两条路径上的最大相对 L2 差为 4.96×10⁻⁷。较大输入下，原生路径的传播时间块占用更多显存，连跑耗时约为分块 PyTorch 的十二分之一。

```bash
python benchmark_results/benchmark_ultrasound_plane_wave.py --device cuda --compare-torch
python benchmark_results/benchmark_ultrasound_plane_wave.py --device cuda --compare-torch \
    --size 128 --transmits 15 --receivers 96 --samples 1536 --batch 2 --training-steps 0
```

OCT 的同进程对比使用 128 条横向线、80 个深度点和每线 192 个波数样本。复用 SVD 后，原始干涉图重建的中位耗时在 CPU 上从 4.52 ms 降到 0.52 ms，在 L40 上从 43.57 ms 降到 1.74 ms。L40 的额外分配峰值从 7.32 MiB 降到 0.77 MiB，算子另常驻 0.43 MiB 的校准分解。配对的重建值和输入梯度逐元素相同。首次重建仍需计算分解，表中耗时使用 3 次预热、15 次同步测量。

标定后的 OCT FFT 基准用两层反射体生成实干涉谱。直接求和基准预先将线性重采样、窗和色散补偿折叠成同一个复数矩阵。下表对比同一输入和同一复梯度，预热后同步测量 21 次并取中位数。L40 使用 PyTorch 2.9.1，CPU 使用四线程和 PyTorch 2.4.0。[实测验证](OCT_VALIDATION.md)

| 设备与输入（横向线 × 波数样本） | FFT 每块横向线 | 路径 | 前向 / 前向加反传 | 额外 CUDA 峰值，前向 / 前向加反传 |
| --- | ---: | --- | ---: | ---: |
| L40，2048 × 2048 | 512 | 融合 CUDA + FFT | 0.39 / 2.28 ms | 32.00 / 52.00 MiB |
| | | PyTorch FFT 路径 | 0.75 / 2.91 ms | 40.00 / 56.01 MiB |
| | | 缓存复矩阵 | 0.88 / 1.75 ms | 48.00 / 48.00 MiB |
| L40，2048 × 4096 | 256 | 融合 CUDA + FFT | 0.60 / 3.88 ms | 48.00 / 84.00 MiB |
| | | PyTorch FFT 路径 | 0.51 / 4.85 ms | 56.00 / 88.02 MiB |
| | | 缓存复矩阵 | 3.47 / 10.88 ms | 96.00 / 96.00 MiB |
| CPU，512 × 1024 | 128 | PyTorch FFT 路径 | 1.81 / 3.41 ms | — |
| | | 缓存复矩阵 | 3.80 / 6.38 ms | — |

额外峰值是 PyTorch 相对已分配基线统计。计时和峰值排除了标定准备、CuPy 编译及已缓存的系数。两组 L40 的复矩阵常驻分别为 16 和 64 MiB，FFT 常驻表按波数及 FFT 长度线性增长。FFT 的复剖面和输入梯度相对矩阵的最大 L2 误差为 1.28×10⁻⁶。以干涉谱校正网络的复剖面误差训练 `Conv2d`，L40 上 12 步 Adam 使合成数据的归一化损失从 0.0802 降至 0.0536。

```bash
python benchmark_results/benchmark_oct_calibrated_fft.py --device cuda --lines 2048 \
  --samples 2048 --chunk-size 512 --repeats 21 --compare-torch --train
python benchmark_results/benchmark_oct_calibrated_fft.py --device cuda --lines 2048 \
  --samples 4096 --chunk-size 256 --repeats 21 --compare-torch
python benchmark_results/benchmark_oct_calibrated_fft.py --device cpu --lines 512 \
  --samples 1024 --chunk-size 128 --repeats 21 --train
```

## 多色 CT 射线和材料梯度

基准生成两种材料及两次曝光的扇束投影。默认点源算例用 float64 的显式逐能量求和检查读数，有限焦点算例检验不同分块大小的结果一致性。另有独立射线求交的几何和梯度参照。[读数基准](../benchmark_results/benchmark_spectral_ct.py) · [焦点测试](../tests/test_ct_focal.py)

```bash
python benchmark_results/benchmark_spectral_ct.py --device cuda
python benchmark_results/benchmark_spectral_ct.py --device cuda --focal-width-mm 0.6
python benchmark_results/benchmark_spectral_ct.py --device cuda --focal-width-mm 0.6 --plain-backward
```

128²、180×192 射线、64 能量桶的有限焦点算例在 L40 上消耗 52.08 ms 和 48.87 MiB（前向加反传额外分配峰值）。逐块重算透射后为 55.32 ms 和 14.23 MiB。两者的有限焦点分块误差均约为 6.2×10⁻⁸（相对 L2）。训练使用 eager 的透射重算路径。

全场焦点基准使用 512² 材料图、720×768 射线、64 个能量桶和 5 个等权子源，固定宽度和 12° 倾斜源的中心等效宽度均为 1.2 mm。L40 上两者的前向中位耗时分别为 16.29 和 16.65 ms，前向加反传分别为 154.58 和 154.26 ms。两种模型的额外显存峰值均为 55.37 MiB（前向）及 105.47 MiB（前向加反传）。基准使用七次同步测量。`--focal-tilt-deg` 启用时，`--focal-width-mm` 表示沿阳极面测量的焦点长度。[全场实测验证](CT_FOCAL_VALIDATION.md)

```bash
python benchmark_results/benchmark_spectral_ct.py --device cuda --size 512 --views 720 \
  --detector-pixels 768 --ray-chunk-size 32768 --repeats 7 --focal-width-mm 1.2
python benchmark_results/benchmark_spectral_ct.py --device cuda --size 512 --views 720 \
  --detector-pixels 768 --ray-chunk-size 32768 --repeats 7 \
  --focal-width-mm 5.77168121 --focal-tilt-deg 12
python examples/ct_focal_training.py --device cuda --steps 20
```

偏轴能谱基准比较同一扇束扫描中的均匀谱与阳极模型。128² 图像、180×192 条射线、64 个能量桶、两次曝光和四个能窗，在 L40 上预热后测量 15 次。8192 射线分块时，均匀谱、偏轴能谱的前向耗时中位数为 1.13、2.49 ms，前向加反传为 7.42、9.94 ms，训练额外分配峰值为 11.12、10.77 MiB。97 射线的小块保留在各自视角内，偏轴能谱的训练额外分配峰值从跨视角索引方式的 13.97 MiB 降至 5.54 MiB。两种分块的计数和梯度相对 L2 差分别为 3.52×10⁻⁸ 和 1.65×10⁻⁷。[偏轴能谱实测验证](CT_SOURCE_FIELD.md)

```bash
python benchmark_results/benchmark_spectral_ct.py --compare-heel --device cuda \
  --comparison-ray-chunk-size 97 --repeats 15
```

散射能量迁移另用 45 个 192×96 面板视角、12 个能量桶、12 条迁移和两次曝光测量。在 L40 上，前向耗时 3.30 ms，额外显存峰值为 91.82 MiB。前向加反传为 10.93 ms 和 127.45 MiB。结果是 11 次预热后同步测量的耗时中位数与额外分配峰值，计时仅覆盖散射算子。

```bash
python benchmark_results/benchmark_spectral_ct.py --device cuda --redistribution-only --repeats 11
python benchmark_results/benchmark_spectral_ct.py --device cuda --redistribution-only --tabulated-scatter --repeats 11
```

`--tabulated-scatter` 在同一面板上设置两个标定点和 24 条 33×33 采样核迁移。L40 的前向为 12.67 ms 和 104.23 MiB，前向加反传为 43.08 ms 和 145.77 MiB。两次命令均使用 float32，显存是 PyTorch 额外已分配峰值。

## 通量响应与材料反演

光子计数读出基准用 16,384 条射线、两次曝光、64 个入射能量桶和 8 个能窗。与逐射线构造完整响应矩阵的参考相比，8 个通量节点下的前向加反传额外显存从 330.88 MiB 降到 22.50 MiB，耗时从 2.77 ms 增至 3.02 ms。16 个节点使用逐能窗重算，额外显存为 75.13 MiB，耗时约 6.80 ms。两种情况的梯度相对 L2 差均低于 5.2×10⁻⁷。[读出基准脚本](../benchmark_results/benchmark_rate_response.py)

双材料反演基准使用 64² 扇束体模、72×96 射线、32 个入射能量桶、两次曝光和 4 个能窗。10 轮非负拟合后，与已知材料投影相比的路径相对 L2 误差为 1.34×10⁻⁶。L40 推理约 124 ms 和 5.01 MiB。对原始计数反传时，按 1728 条射线一块重算使额外显存峰值从 180.88 MiB 降到 46.67 MiB，耗时从 393 ms 增至 591 ms。材料路径和原始计数梯度在两种反传方式下逐元素相同。耗时在共享 L40 上同步测量。[反演基准脚本](../benchmark_results/benchmark_rate_decomposition.py)

延长型采样基准用 40×36 射线、三档 100 万／800 万／2,400 万光子/s/像素的入射通量、1 ms 曝光、100 ns 死时间、60 ns 积分窗和四个能窗。PyTorch 2.9.1 的 L40 采样耗时 0.248 s，预热后三次同步测量的额外显存峰值为 56 MiB。样本均值相对解析期望的 L2 误差为 0.088%。PyTorch 2.4 CPU 四线程采样约 1.49 s，误差为 0.072%。基准对每条射线按死时间长度划块，几何跳跃略过空块，仅采样可确定触发和积分窗口的到达信息。[采样基准](../benchmark_results/benchmark_paralyzable_sampling.py) · [事件时序对照](../tests/test_ct_paralyzable.py)

```bash
python benchmark_results/benchmark_rate_response.py --device cuda
python benchmark_results/benchmark_rate_response.py --device cuda --knots 16
python benchmark_results/benchmark_rate_decomposition.py --device cuda
```

## FDK 数值基线

独立对照使用解析生成的三球线积分。TacTomo 和 ASTRA 读取相同射线的投影，直接比较原始重建值。对照包括居中和 U/V 偏移全扫及居中 Parker 短扫，也验证了 CPU 输入和输出的 CUDA 分块重建。先按安装说明准备 TacTomo CUDA 环境，再安装基准所需的 ASTRA。[ASTRA FDK 文档](https://astra-toolbox.com/docs/algs/FDK_CUDA.html)

```bash
python -m pip install astra-toolbox==2.5.0
python benchmark_results/compare_fdk_astra.py
```

在 NVIDIA L40、PyTorch 2.9.1+cu128 和 ASTRA 2.5.0 上，体积为 64×56×48，探测器为 120×88。全扫使用 180 个视角，205.36° 的居中短扫使用 244 个视角。相对 L2 误差以参照体积的 L2 范数为分母。

| 扫描范围 | 探测器 U/V 偏移 | TacTomo 对 ASTRA | 分块对完整重建 | 三球核心最大衰减偏差 |
| --- | --- | ---: | ---: | ---: |
| 360° | (0, 0) mm | 0.0497% | 4.32×10⁻⁷ | 0.3665% |
| 360° | (2.4, −1.8) mm | 0.0532% | 4.25×10⁻⁷ | 0.3665% |
| 205.36° | (0, 0) mm | 0.0452% | 5.43×10⁻⁷ | 1.0141% |

实测对照使用公开的圆柱样品 CBCT 扫描，隔帧取 180 个视角，将 350×350 的测量强度做 2×2 合并后转为线积分，按发布者记录的距离和像素间距重建 128³ 体积。TacTomo 对 ASTRA 的相对 L2 误差是 **2.15%（全体积）**和 **0.31%（中心半径 30 mm 的圆柱内）**，TacTomo 分块和完整结果在该用例中逐元素相等。[采集数据与参数](https://github.com/thmspllgr/CBCT-Reconstruction/tree/530e74944a28c030ebfc10ea18983dca8609af6f)

```bash
git clone https://github.com/thmspllgr/CBCT-Reconstruction.git
git -C CBCT-Reconstruction checkout --detach 530e74944a28c030ebfc10ea18983dca8609af6f
python -m pip install pillow
python benchmark_results/compare_fdk_astra.py --measured-dir CBCT-Reconstruction/data/360
```

该对照沿用发布者的空气参考估计，两套实现共享同一份输入和几何。结果衡量重建实现之间的差异。定量衰减标定仍需有独立参考值的扫描体模。

### GPU 常驻的独立对照

同一 L40 上，以 240 个居中全扫视角、256×224 探测器和 160³ 输出对比 ASTRA 2.5.0 与 TacTomo。输入使用相同的解析线积分，轴序转换后逐元素相同。两套库所需的输入轴序和输出轴序不同，表中的计时使用各自的原生排列。预热后同步测量七次。ASTRA 使用已链接的设备缓冲，其 FDK 会修改投影。保留输入的路径把设备内复制计入测量。[ASTRA FDK](https://astra-toolbox.com/docs/algs/FDK_CUDA.html)

| GPU 输入与输出 | 耗时中位数 |
| --- | ---: |
| TacTomo 完整路径 | 4.48 ms |
| ASTRA，调用方已准备好可写投影缓冲 | 10.72 ms |
| ASTRA，复制后保留原始投影 | 9.95 ms |

ASTRA 两组测量的耗时有重叠。独立统计的输入 AUV 到 VAU 转换为 0.219 ms，输出 ZYX 到 XYZ 转换为 0.069 ms。TacTomo 与 ASTRA 的体积相对 L2 差为 0.0427%。GPU 链接版和使用主机对象的 ASTRA 结果逐元素相同。两条常驻路径的 CUDA 时间线都没有传输完整投影或体积。显存单独采样，ASTRA 外部分配和预先链接的缓冲不在 PyTorch 分配器峰值内。

```bash
python benchmark_results/compare_fdk_astra.py --resident-benchmark --resident-runs 7 \
    --resident-trace-dir /tmp/fdk-resident-traces
```

### C 臂短扫规模基准

规模基准按视角块生成三球解析投影，使用历史 C 臂脚本的采集规格。扫描范围为 239.28°，探测器有 U/V 偏移。输入为 CPU 上的 472×1344×1344 投影，输出为 CPU 上的 576×576×690 重建。脚本分别计算完整体积和保证可见区域的误差，并记录 PyTorch 显存及主机进程 RSS。[规模基准与采集参数](../benchmark_results/benchmark_fdk_scale.py)

```bash
python benchmark_results/benchmark_fdk_scale.py \
    --mode full --mode auto --mode stream \
    --workspace-mib 128 --workspace-mib 512 --warmup 1 --runs 1
```

下表为 L40 和 PyTorch 2.9.1+cu128 上旧薄层传输路径的基线。每条路径预热一次并测量一次，耗时包含数据传输，显存为 PyTorch 额外已分配峰值。

| 模式 | 工作区 | 耗时 | 额外显存 | 与完整路径的相对 L2 |
| --- | ---: | ---: | ---: | ---: |
| `full` | 128 MiB | 2.99 s | 7.21 GiB | 参照 |
| `auto` | 128 MiB | 3.00 s | 7.21 GiB | 0 |
| `stream` | 128 MiB | 21.98 s | 69.58 MiB | 0 |
| `stream` | 512 MiB | 28.40 s | 261.60 MiB | 4.83×10⁻⁹ |

探测器在各视角均只覆盖部分重建体积。保证可见的中心圆柱内，解析体模的 RMSE 为 4.34×10⁻⁴ mm⁻¹，三个球的核心平均衰减相对偏差最大约 0.061%。同一算例的 512 MiB 流式时间线累计记录到主机上传约 25.35 GiB、下载约 23.03 GiB。下载事件累计约 13.45 s，原生薄层反投影内核累计约 0.39 s。时间线单独采样，各阶段事件的时间总和与端到端耗时采用不同口径。

```bash
python benchmark_results/benchmark_fdk_scale.py \
    --mode stream --workspace-mib 512 --trace /tmp/tactomo-fdk.trace.json
```

视角优先路径在适合的 CPU 输出用例中复用两块有上限的页锁定主机缓冲区，并按连续薄层传输。在一组同进程 L40 对照中，512 MiB 工作区下原传输耗时 30.89 s，页锁定路径耗时 16.64 s，额外 CUDA 分配峰值均为 261.60 MiB，输出逐元素相等。两次都包含一次预热和一次同步计时。

```bash
python benchmark_results/benchmark_fdk_scale.py \
    --mode stream --workspace-mib 512 --compare-pageable-offload --warmup 1 --runs 1
```

当前 CUDA 路径对 CPU 输出可选择让每个 Z 薄层驻留，直到所有视角完成再回传。FDK 滤波沿 U 进行，所以可用锥束几何界定需要的 V 列，再滤波和上传对应数据。相邻薄层的列范围重叠时会重复滤波部分数据。探测器边界和双线性插值仍使用原始探测器坐标。计划按预计重复上传与节省的薄层传输选择路径。适合的非连续输出薄层复用一块不超过 64 MiB 的页锁定主机缓冲区。遇到显存分配失败时可重试视角优先路径。[传输与 CUDA 流](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#data-transfer-between-host-and-device)

同一块 L40 上使用相同的原尺寸 C 臂短扫，比较旧版页锁定路径与当前路径。两者均使用 CPU 输入和输出、四个主机线程、一次预热及三次同步测量的中位数。显存为额外 CUDA 分配峰值。

| 工作区 | 旧版耗时 | 当前耗时 | 旧版显存 | 当前显存 | 当前结果对完整 FDK 的相对 L2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 MiB | 18.49 s | 1.64 s | 69.6 MiB | 108.2 MiB | 7.42×10⁻¹⁰ |
| 512 MiB | 6.26 s | 1.79 s | 261.6 MiB | 466.9 MiB | 0 |

同次测量的完整 FDK 使用约 7.21 GiB 额外显存，耗时约 2.96–3.07 s。128 MiB 路径使用一块 50.6 MiB 的页锁定主机缓冲区。覆盖区的解析体模 RMSE 在两种工作区均为 4.34×10⁻⁴ mm⁻¹。分块性能与体积、探测器覆盖、输入位置和主机传输速度有关。[规模基准](../benchmark_results/benchmark_fdk_scale.py)

另行记录的 CUDA 时间线显示，512 MiB 路径的主机上传从 25.35 降至 3.79 GiB，下载从 23.03 降至 0.85 GiB。128 MiB 路径上传 6.26 GiB，下载 0.80 GiB。该算例中有一层完全位于探测器覆盖外，可直接在 CPU 输出上填零。时间线统计的是设备复制事件的字节数；计时表使用独立的同步端到端测量。

### 大型主机投影的自动执行

对无输入梯度、每个批次与通道至少有 256 MiB 投影的大型 CPU 输入，`auto` 将设备可用显存、工作区和数据放置一起纳入路径决策。CPU 输出优先考虑视角增长时只回传一次的常驻薄层，按薄层所需的 V 列评估重复滤波和上传。显存充足时，小输入和常驻 CUDA 投影可走完整路径。

请求 `FDKConfig(output_device="compute")` 时，流式路径在最终 CUDA 体积上按视角块累加。显存峰值仍包含最终输出体积，工作区单独用于滤波和当前投影块。主机上传可复用最多 64 MiB 的页锁定缓冲区。超过缓冲区的探测器块按完整视角分多次上传到同一设备块，FFT 和反投影的分组由设备工作区单独控制。无法分配页锁定缓冲区时使用普通传输。

使用上述解析投影，在同型号 L40、128 MiB 工作区下比较前一版和当前的公开自动模式。耗时为一次预热后同步测量的中位数，前一版的 CUDA 放置通过共享同一主机存储的 NumPy 输入指定。当前版直接使用主机 Torch 张量和 `output_device="compute"`。

| 采集规模与输出位置 | 旧 `auto` | 当前 `auto` | 额外 CUDA 峰值 |
| --- | ---: | ---: | ---: |
| 原尺寸，CPU | 3.00 s | 1.29 s | 7,379 → 108 MiB |
| 原尺寸，CUDA | 2.59 s | 约 1.0 s | 7,379 → 982 MiB |
| 2× 合并，CPU | 192 ms | 78 ms | 923 → 115 MiB |
| 2× 合并，CUDA | 144 ms | 58 ms | 923 → 220 MiB |

原尺寸与 2× 合并相对完整重建的最大 L2 差分别为 7.42×10⁻¹⁰ 和 3.45×10⁻⁶。原尺寸 CUDA 体积本身占 873 MiB。单独记录的 CUDA 时间线统计到 3.176 GiB 主机到设备上传，没有设备到主机的结果传输。原尺寸 CPU 输出显式流式路径在 128 MiB 工作区中，页锁定上传由对照的 1.731 s 降至 1.272 s。2× 合并在 512 MiB 下的页锁定上传收益较小，CUDA 输出时间在该比较中从 94.4 ms 变为 98.7 ms。视角块、FFT 分组与传输形态会随工作区共同变化。

```bash
python benchmark_results/benchmark_fdk_scale.py --mode full --mode auto --mode stream \
    --output-device cpu --output-device cuda --workspace-mib 128 --workspace-mib 512 \
    --warmup 1 --runs 3 --threads 4
python benchmark_results/benchmark_fdk_scale.py --binning 2 --mode stream \
    --output-device cpu --output-device cuda --compare-pageable-input \
    --workspace-mib 128 --workspace-mib 512 --warmup 1 --runs 3 --threads 4
```

## OS-SART 训练内存

OS-SART 在反传时按前向实际执行的子集顺序逆序计算梯度。列灵敏度缓存按整组子集填满可用的 `sensitivity_cache_bytes`，其余子集在需要时重算。启用非负约束后，每个更新为每个体素保留一位截断状态。CUDA 默认在 `activity_cache_bytes=32*1024**2` 内保存这些位，超出的部分转存 CPU。每次重建最多使用 64 MiB 页锁定内存存放外溢掩码，页锁定空间用完后继续用普通主机内存。操作以实际记录的掩码为准。重放整个前向来推断掩码可能受 CUDA 原子累加舍入影响，尤其是在零附近。

原生 CUDA 算子直接打包并读取这些位。计算收敛误差时按子集归约，避免生成完整角度的残差数组。求二阶导数时，应用固定的局部雅可比或其转置，省去逐更新记录浮点中间量。收敛误差仍是全体测量的平均平方差，归约顺序发生变化，极接近停止容差时可能影响早停。

在 L40 和 PyTorch 2.9.1 上，用同一正值体模比较 64³ 锥束、20×88×80 投影、4 个打乱的子集和零灵敏度缓存。以下为 8 次迭代的前向加反传额外 CUDA 分配峰值。耗时为预热后 3 次测量的中位数。

| 配置 | 原峰值 | 当前峰值 | 原耗时 | 当前耗时 |
| --- | ---: | ---: | ---: | ---: |
| 无非负约束 | 38.35 MiB | 7.21 MiB | 102.23 ms | 102.54 ms |
| 非负约束 | 69.43 MiB | 8.46 MiB | 105.53 ms | 113.21 ms |

这组对照的重建最大绝对差为 7.75×10⁻⁷，梯度最大绝对差为 3.58×10⁻⁷。CUDA 散射在截断阈值附近的舍入可能改变不同运行的分支。反传使用本次前向记录的实际截断状态。

```bash
git worktree add --detach /tmp/tactomo-ossart-before 6c12e32
PYTHONPATH=/tmp/tactomo-ossart-before/src python benchmark_results/compare_ossart.py --iterations 1 8 --repeat 3
PYTHONPATH=src python benchmark_results/compare_ossart.py --iterations 1 8 --repeat 3
```

### 160³ 与 256³ 锥束训练

比较归档的 FDK 传输候选包与当前实现。旧 wheel 的 SHA-256 为 `1c45989606b4408d5421840b35529ad73a8e066b46258e499984eaac89234fd3`。两版使用同一组三球解析线积分，关闭早停并启用非负约束。表中峰值为相对输入已驻留后的额外 CUDA 分配。第一阶是前向加向量–雅可比乘积。二阶包括构建梯度图以及实际 Hessian–向量乘积。

| 算例 | 列灵敏度缓存 | 截断 CUDA 缓存 | 一阶峰值，旧 → 新 | 二阶峰值，旧 → 新 |
| --- | ---: | ---: | ---: | ---: |
| 160³，80 视角，16 轮 × 8 子集 | 0 MiB | 8 MiB | 193 → 120 MiB | 3,000 → 166 MiB |
| 160³，同一采集与迭代 | 128 MiB | 8 MiB | 305 → 232 MiB | 1,093 → 278 MiB |
| 256³，112×352×336 投影，20 轮 × 8 子集 | 0 MiB | 32 MiB | 839 → 467 MiB | — |

160³ 的 128 份截断掩码共 62.5 MiB。设置 8 MiB 时，CUDA 保留 7.81 MiB，主机保存 54.69 MiB。在列灵敏度缓存为 0 时，前向加反传的中位耗时约 612 → 617 ms。计算二阶导数的测量耗时约 1.10 → 1.20 s。跨测试预算的最大重建相对 L2 差为 1.74×10⁻⁷，Hessian–向量乘积的最大相对差为 2.68×10⁻⁵。CUDA 原子累加在近零边界仍可能使不同运行产生细小差异。

256³ 算例的掩码 CUDA 存储从 320 降至 32 MiB，288 MiB 移到了主机。前向加反传的中位耗时为 4.36 → 4.40 s，两版对解析参考体模的重建相对 L2 均为 0.1188。测试使用 L40、PyTorch 2.9.1、一次预热和三次同步计时。

```bash
python benchmark_results/compare_ossart.py --preset cone160 --subsets 8 --iterations 16 \
    --cache-mib 0 128 --activity-cache-mib 8 --nonnegative-only --higher-order --warmup 1 --repeat 3
python benchmark_results/compare_ossart.py --preset cone160 --volume-size 256 256 256 \
    --detector-size 352 336 --views 112 --subsets 8 --iterations 20 \
    --cache-mib 0 --activity-cache-mib 32 --nonnegative-only --warmup 1 --repeat 3
```

实测 2DeteCT 算例将小型 `Conv2d` 的低剂量读数校正通过非负 OS-SART 接到高剂量透射损失，另留出 60 个未用于重建或训练的角度验证原始读数。[实测训练与复现](CT_RAW_VALIDATION.md#实测低剂量-os-sart-训练)

新增模态的目录与验收条件见[架构说明](ARCHITECTURE.md)。

## GPU 性能回归检查

在同一张空闲 GPU 上分别运行基线和改动版本。每次都用相同的环境变量、线程数、驱动和电源配置。输出路径必须是新文件，脚本不会改写基线。

```bash
export PYTHONPATH="$PWD/src"
export CUDA_VISIBLE_DEVICES=0 TACTOMO_CUDA_BACKEND=driver
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
out=$(mktemp -d)
python tools/check_gpu_regression.py --output "$out/baseline.json"
# 切换到待测版本，保留同一组测量脚本
python tools/check_gpu_regression.py --baseline "$out/baseline.json" --output "$out/current.json"
```

[检查脚本](../tools/check_gpu_regression.py)分别运行固定求解计划、CT 训练和按层 FDK。默认每项在独立子进程中测三轮，保存原始结果及逐项中位数。相同 GPU 型号、UUID、PyTorch、CUDA、后端设置、OMP 线程数、轮数和指标名才能比较。驱动版本、CPU 亲和性、其他进程负载及主机带宽仍应另行核对。耗时增加超过 20% 或显存增量超过基线的 10% 和 2 MiB 两个阈值时，命令以非零状态结束。可用 `--rounds`、`--time-pct`、`--memory-pct` 和 `--memory-slack-mib` 设置检查条件。计时异常时先看各轮原始样本，再在隔离环境复测。单次检查不衡量数值精度和冷启动。

新版本加入二次正则的展开迭代、分段重算和隐式反传各两项指标，合计 38 项。旧的 32 项基线会被拒绝，需在相同的基准脚本版本上重新测量。数值和训练验证见[流式重建与标定报告](../benchmark_results/streamed_training.md)。

仓库提供 `.github/workflows/gpu-regression.yml`，仅支持从默认分支手动触发。配置变量 `TACTOMO_GPU_RUNNER` 指向受信任的专用运行器标签，运行器需提前备好 Python、PyTorch CUDA、测试和可视化依赖及编译环境。未配置标签时跳过。可选变量 `TACTOMO_GPU_BASELINE` 填写运行器可读的基线 JSON 路径。未提供基线时只测量。结果写入运行日志及临时目录，需长期使用的基线应另行保存。此工作流不会从外部 PR 启动自托管计算。

[逆问题、标定、流式计算与部署验证](../benchmark_results/inverse_platform.md)
