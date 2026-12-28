# 磁盘迭代重建、隐式训练和可微标定验收

本轮在 Linux、NVIDIA L40、PyTorch 2.9.1+cu128 上使用 CUDA Driver 与 NVRTC。测量分成三个问题。分块是否保持结果和梯度，大文件下资源开销是否可控，拟合出的设备参数能否改善未参与拟合的测量。真实采集和合成对照分别报告。

## 1. 从文件执行完整迭代

[实测 CT 对照](validate_2detect_streamed.py)复用 [2DeteCT 4531 的暗场、平场和扫描几何](../docs/CT_RAW_VALIDATION.md#2detect-实测低剂量扇束数据)。60 个低剂量视角，956 个通道，图像 192²，另外 60 个不重叠的高剂量角度留出。两种路径共用零初值、非负约束、TV 系数 0.5、80 步 PDHG、每 10 步分段重算和相同的图像域损失。固定数据写入临时 NumPy 文件，每块最多 7 个视角。以下是打包后的一次 L40 运行。

| 测量 | 常驻 GPU | 按块读文件 |
| --- | ---: | ---: |
| 留出线积分 NRMSE | 7.296749% | 7.296749% |
| 相对常驻结果的图像 L₂ 差 | 参考 | 1.41 × 10⁻⁶ |
| 初值梯度相对 L₂ 差 | 参考 | 1.08 × 10⁻⁴ |
| 观测读取块数，正向 / 反向 | 0 / 0 | 18 / 0 |
| 掩码读取块数，正向 / 反向 | 0 / 0 | 9 / 0 |
| 单次求解和反传 | 0.60 s | 1.16 s |

诊断开启时第二遍读数用于直接计算目标，关闭后只读 9 块。初值梯度范数约 8.98 × 10⁻⁶，非负截断和 TV 只分段可微。开发初版对每次正规算子调用都重读掩码，累计 2,277 个掩码块。现在首次读入后会按工作区和实际形状决定是否复用[小权重缓存](../docs/STREAMING_DATA.md#预取掩码与生命周期)。小文件能常驻时，直接保留张量通常更合适。表中耗时含首次执行开销，无法用于预测其他采集的稳定吞吐量。

一次开发期的 CPU 预处理与 NumPy 公式比较失败，报告的最大绝对差约 4.07 × 10⁻⁵。未更改公式或容差。同一进程交替 4 线程和单线程复查 120 次，随后 12 个新进程各校验高低两组采集，均未复现。新进程中低、高剂量最大绝对差分别为 2.38 × 10⁻⁷ 和 1.19 × 10⁻⁷。原因未确定，实测脚本保留严格断言。

## 2. 双卡、预取和内存

[大文件测试](benchmark_streamed_inverse.py)用非对称合成体模实际逐块写入 1,024 × 384 × 384 个 float32 线积分，共 576 MiB。重建体积 96³，沿视角每 16 帧一组，单次读取最大 9 MiB。每卡工作区目标 128 MiB，测试程序将本进程的每卡 PyTorch 分配器上限设为 384 MiB。写文件不计时，计时包含读取、主机打包、上传、GPU 算子和主卡归约，已同步所有计算卡。预热一次，交替执行五轮取中位数。

| 任务 | 单卡同步 | 单卡预取 | 双卡同步 | 双卡预取 |
| --- | ---: | ---: | ---: | ---: |
| 匹配伴随 | 612.76 ms | 454.59 ms | 228.60 ms | 185.76 ms |
| TV-PDHG 固定 3 步 | 480.63 ms | 492.86 ms | 348.53 ms | 358.18 ms |

- 两条路径都只读了 64 块。相对单卡同步的图像 L₂ 差均小于 1.7 × 10⁻⁷。双卡迭代时，主卡和另一张卡的活跃显存峰值分别为 104.68 与 28.15 MiB。主卡负责图像和迭代状态。峰值未计入主机页缓存、锁页缓冲、其他程序和 CUDA 上下文。
- 相同硬件下，开发中将只读 NumPy 窗口直接复制到页锁定缓冲，省去一次主机复制。不同轮次测得双卡预取求解中位数从 403.42 ms 到 358.18 ms。共享主机的 I/O 和调度有波动。伴随和迭代求解使用不同的归约与同步路径。预取对独立伴随有利，对此处的完整求解略慢，默认关闭。
- 固定 3 步只检验吞吐量，用保守的统一步长，图像相对体模误差仍为 90.79%。另在同一几何上，单卡预取、自动幂迭代估计步长，执行 60 步 TV-PDHG，图像相对误差降至 10.85%。一次求解用时 7.84 s，活跃峰值 104.70 MiB，也只读取一遍文件。该试验使用无噪声、同算子模拟数据。系统文件缓存可能使测量优于冷盘。

## 3. 求解、正则与训练

[梯度与显存对照](benchmark_implicit_ridge.py)使用相同的 256² 扇束 CT、256 个视角、512 个探测器、缺测掩码和上游图像梯度。正则系数 16,384，最多 32 步，相对正规残差容差 10⁻⁵。一次前向加对观测的反传，预热后 7 次同步计时。峰值为高于调用前活跃分配的增量。参考值为同配置展开 CGLS 的一次独立运行。

| 路径 | 中位耗时 | 额外活跃显存峰值 | 图像相对 L₂ 差 | 对观测的梯度相对 L₂ 差 |
| --- | ---: | ---: | ---: | ---: |
| 展开 CGLS | 116.79 ms | 34.38 MiB | 1.24 × 10⁻⁷ | 3.83 × 10⁻⁷ |
| 每 4 步重算 | 186.70 ms | 14.03 MiB | 1.77 × 10⁻⁷ | 5.55 × 10⁻⁷ |
| 隐式 ridge | 56.88 ms | 3.01 MiB | 3.63 × 10⁻⁶ | 8.44 × 10⁻⁶ |

该问题使用较强的正则以保证求解良好。隐式路径检查前向和反向的实际残差，达到容差后可以提前结束。两种导数的数学定义不同，见[隐式求解约束](../docs/IMPLICIT_RIDGE.md)。当需要某个固定迭代程序的梯度时保留展开方法。

- [双线圈 MRI 训练](../examples/implicit_training.py)同时学习卷积先验和正则系数。20 步 Adam 后训练 MSE 由 0.03646 降至 0.00685。仅为两幅合成样本的训练验收。
- [Poisson 计数重建](../docs/POISSON_SOLVER.md)在合成 PET、SPECT 上使用已知背景和非负约束。加入 TV 后，60 步 PDHG 的 PET RMSE 由 0.08944 降至 0.06049，SPECT 由 0.07063 降至 0.04698。未使用实测 PET 或 SPECT 计数，Poisson 求解暂需完整测量和对偶状态。
- [六模态训练](validate_multimodal_training.py)的常规前向、匹配伴随、带缺测的重建和网络训练在 CPU、CUDA 上均通过。新增方法另用[实复数闭式解](../tests/test_implicit_ridge.py)、[计数模型解析解](../tests/test_poisson_solver.py)和[磁盘梯度对照](../tests/test_streamed_inverse.py)测试。

## 4. CT 与 MRI 标定

[CT 位姿拟合](../docs/CT_POSE_FIT.md)使用分块雅可比、列尺度归一化、阻尼步长和可选 Huber 损失，返回训练历史、秩及终止状态。在已知偏移的合成离群点实验中，改用 Huber 后留出投影误差从 2.608% 降至 0.01774%。在实测 2DeteCT 上，使用高剂量重建作为固定参考图像，在低剂量 60 帧拟合，另 60 帧留出。标称初值的线积分 NRMSE 从 18.0111% 到 17.9995%，求解以停滞结束。另一初值用尽 12 步后为 17.9999%。拟合参数随初值变化，不能解释为设备真实位移。这里预测已知参考体模的低剂量测量，任务与第 1 节不同。

[可微 MRI 编码](../docs/MRI_DIFFERENTIABLE.md)同时支持图像、轨迹、线圈灵敏度的导数。220²、8 线圈、97,440 点合成 NUFFT 中，分块重算及每组 2 线圈将额外活跃峰值从 369.56 MiB 降至 128.22 MiB，前向与反传合计平均时间从 32.50 ms 增至 119.14 ms。直接傅里叶路径适合少量标定点。固定轨迹仍可复用原有 CUDA 内核。

实测 Bonn 7 T 使用 12 条螺旋臂拟合，留出另外 3 臂。初次标称轨迹留出复数相对 L₂ 从 0.296916 降至 0.296553。打包版本在同一张卡连续重复五次，校正后减校正前的差值为 −3.47 × 10⁻⁴ 至 −3.19 × 10⁻⁴。已有梯度脉冲响应校正（GIRF）时差值为 −8.42 × 10⁻⁵ 至 +3.68 × 10⁻⁵，方向不一致。该数据没有独立延迟真值，不能据此推荐在 GIRF 后继续拟合。

## 工程验收和复测

以源码包中的测试和解压 wheel 的库代码运行。没有向本机 Python 安装项目。CUDA 默认保持按需即时编译。

| 环境 | 结果 |
| --- | --- |
| Python 3.10，PyTorch 2.4.0 CPU，NumPy 1.23.5 | 1,137 通过，619 跳过，1 预期失败 |
| Python 3.12，PyTorch 2.9.1+cu128，双 L40 | 1,757 通过 |
| 单卡 SM89 离线镜像，新增专项 | 83 通过，9 跳过 |
| 单卡 CuPy 可选后端，新增专项 | 83 通过，9 跳过 |

预期失败对应 [PyTorch 2.4 自定义算子嵌套前向微分编译](../tests/test_ct_transforms.py)。专项单卡运行跳过需要双卡的用例。两次三轮中位数比较的 [38 项回归检查](../docs/DEVELOPMENT_GUIDE.md#gpu-性能回归检查)通过。只在本机校验工作流语法和执行命令，未触发 GitHub 远程任务。

以下命令使用已准备好的环境。按当前设备选择可见卡号，按主机可用核心设置 CPU 亲和性。实测 CT 需要 Pillow 和[校验和固定的 2DeteCT 切片](../docs/CT_RAW_VALIDATION.md#2detect-实测低剂量扇束数据)。MRI 需要 h5py 和 [Bonn 数据目录](../docs/MRI_VALIDATION.md)。文件压力测试会产生并清理临时投影。

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0,1 TACTOMO_CUDA_BACKEND=driver
python -m pytest -q
for example in implicit_training poisson_reconstruction refine_mri_trajectory robust_ct_calibration; do
    python "examples/$example.py" --device cuda --verify
done
python benchmark_results/benchmark_implicit_ridge.py --repeat 7
python benchmark_results/benchmark_streamed_inverse.py --gpus 2 --repeat 5 --side 96 --views 1024 --detector 384
python benchmark_results/benchmark_streamed_inverse.py --gpus 1 --repeat 1 --side 96 --views 1024 --detector 384 --accuracy-steps 60
python benchmark_results/validate_2detect_streamed.py "$ARCHIVE" --device cuda
python benchmark_results/validate_2detect_calibration.py "$ARCHIVE" --device cuda
python benchmark_results/validate_mri_bonn_calibration.py "$BONN_DIR" --device cuda
```
