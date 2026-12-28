# 多 GPU 流式计算、可微标定和正则重建验证

本轮在 Linux 和 NVIDIA L40 上使用 PyTorch 2.9.1+cu128、CUDA Driver 后端及 NVRTC。实测 CT、合成压力测试和数值一致性分别报告。开发版接口见[分块数据](../docs/STREAMING_DATA.md)、[逆问题求解](../docs/INVERSE_PROBLEMS.md)和[离散 CT 标定](../docs/DIFFERENTIABLE_CT.md)。

## 实测稀疏角 CT

[验证脚本](validate_2detect_inverse.py)使用 [2DeteCT 4531 切片及其标定流程](../docs/CT_RAW_VALIDATION.md#2detect-实测低剂量扇束数据)。脚本在读取前核对压缩包 SHA-256。低剂量 3600 帧选取 0、60、120 等共 60 帧用于重建。高剂量采集选取 30、90、150 等 60 个不重叠角度，共 57,360 条有效射线用于评价。相邻探测器列合并后为 956 个通道。按暗场、前后平场校准，两组使用各自的增益。输出图像为 192²，按发布方坐标及像素间距与参考重建对齐。

| L40 结果 | 发布图像 ROI NRMSE | 留出线积分 NRMSE | 留出原始读数归一化 RMSE |
| --- | ---: | ---: | ---: |
| PDHG | 38.396% | 7.613% | 5.643% |
| PDHG + TV 0.5 | 32.090% | 7.297% | **5.338%** |
| PDHG + TV 5 | **29.331%** | **7.171%** | 5.493% |
| FISTA | 87.130% | 9.649% | 6.384% |
| FISTA + L1 0.01 | 87.130% | 9.646% | 6.382% |
| CGLS 32 步，二次正则 0.05 | 175.704% | 17.585% | 11.571% |

- PDHG 和 FISTA 使用相同观测、有效掩码、零初值、非负约束和 80 步迭代，步长按各自加权系统估计。可直接比较同算法加正则前后。CGLS 的迭代次数和约束不同，仅作参照。L1 在该配置下对图像误差影响很小。固定轮数的表现不代表收敛后的最优误差。
- 图像误差按圆形区域内 26,692 个像素计算。发布的高剂量重建是参考图像，无法提供独立的物理真值。原始读数由预测线积分取负指数，再以高剂量净平场和暗场还原，误差用扣暗后实测读数的二范数归一化。增大 TV 权重后，图像与线积分指标继续改善，原始读数误差反而略升。仅此一张切片，不据此选择通用正则系数。
- 用 TV 0.5 的重建结果检查 `partition(..., axis="A", chunk_size=7).data_loss`。线积分和有效掩码由主机数组按块读取，和常驻测量的完整投影及反传比较。CPU 与 CUDA 上损失、图像梯度的相对差均小于 5 × 10⁻⁷。实际磁盘压力另见下节。

## 流式重建与显存

[单卡和双卡实测](../docs/FDK_PIPELINE.md#同机对照)使用固定的合成投影，结果送回 CPU，不含写盘。相对本轮之前的逐层执行，512³ 体积、32 × 256 × 256 投影，单卡中位数从 269.30 ms 降至 35.36 ms，双卡为 20.63 ms。三组体积逐体素对照与原单卡一致。较多输入会限制加速幅度。对于 512² × 256 体积、600 × 960 × 576 内存投影，按需访问 `BlockSource` 时单卡为 183.20 ms，双卡为 150.06 ms，预热一次后计三次取中位数。

[磁盘测试](benchmark_fdk_out_of_core.py)实际写入 1200 × 2048 × 2048 个 float32 值，共 18.75 GiB。体模是居中均匀球体，各个角度的投影相同，扫描顺序与文件长度均保留。体积 384³，双卡每卡工作区目标 256 MiB，测试程序把本进程的每卡 PyTorch 分配器上限设为 512 MiB。该上限仅用于压力测试。

| 操作 | 首次测试 | 调整预算复查逻辑后复测 | 各卡活跃峰值 | 各卡预留峰值 |
| --- | ---: | ---: | ---: | ---: |
| 读取投影、逐 Z 块 FDK、主机求和 | 15.18 s | 7.13 s | 224.10 MiB | 244 MiB |
| 逐视角 FDK 转置、读取投影、主机内积 | 70.68 s | 89.51 s | 124.06 MiB | 384 MiB |

两次测试均为共享主机上的单次运行，卡组和并发负载有变化，耗时不能用来判断改动的提速或退化。计时不含生成文件，包含主机处理和同步。系统页缓存会影响文件访问。内存统计不含主机、页缓存、CUDA 上下文及其他运行库开销。工作区是张量估算，预留显存还取决于分配历史。

- 正向只读取投影中与当前 Z 层相交的探测器窗口，共读取 300 块，单块最大 50 MiB，逻辑读取量 14.65 GiB。重建中心值 0.0200012，设定值 0.02。
- 对重建算子 $F$ 和全 1 体积 $g$ 检查 $\langle Fy,g\rangle=\langle y,F^*g\rangle$。两次相对误差分别为 7.12 × 10⁻⁷ 和 7.14 × 10⁻⁷。转置耗时包括完整投影读回与内积。每个视角组都遍历体积。常规自动微分仍需完整输入梯度，生产场景可通过[显式分块转置](../docs/STREAMING_DATA.md#大体积-fdk-的转置)逐组写出。

## 标定和训练

在[无噪声标定实验](../examples/refine_discrete_ct.py)中，原生内核生成含三个位移参数的投影。用 18 帧中的 1,536 条射线拟合已知体模，6 帧留出误差从 0.121 降至 6.90 × 10⁻⁷，最大参数误差小于 5 × 10⁻⁷ mm。该值仅反映同模型模拟的数值精度。真实标定仍需独立体模、姿态约束及含噪验证。位姿投影用可微的 PyTorch 运算，分段可导，固定几何可切回原生投影。

[六模态脚本](validate_multimodal_training.py)采用合成体模，分别检查网络优化和带掩码的迭代重建。网络以反投影为输入，归一化数据损失初值为 1，使用 Adam 更新 12 次。求解器实验保留约一半采样、一个重复观测和非均匀增益，每 9 个末轴位置屏蔽一个，测量置 NaN。三种算法各更新 5 次，按两步重算，检查有效位置梯度有限且有非零信号，缺测位置梯度为零。

| 模态 | 训练最终损失 | CGLS 相对残差 | TV-PDHG 相对残差 | L1-FISTA 相对残差 |
| --- | ---: | ---: | ---: | ---: |
| CT | 0.238 | 0.030 | 0.188 | 0.109 |
| MRI | 0.296 | 0.017 | 0.254 | 0.135 |
| SPECT | 0.260 | 0.034 | 0.203 | 0.110 |
| PET | 0.320 | 0.021 | 0.182 | 0.076 |
| 超声 | 0.426 | 0.059 | 0.321 | 0.174 |
| OCT | 0.075 | 0.042 | 0.174 | 0.078 |

表为 L40 结果，CPU 也通过相同验收。合成测试按已知体模及测量能量设置 TV 和 L1 尺度。各算法目标不同，相对残差只检查训练方向和数值稳定性。设备的幂迭代随机探针和浮点归约可能不同。跨设备复现实验可显式提供同一可靠的算子范数上界。

## 部署与回归

使用源码包中的测试，Python 路径指向解压的 wheel，未向主机环境安装项目。默认 GPU 路径仍为即时编译。双卡全量测试使用 CUDA Driver 后端，单卡另外验证了预编译镜像和可选 CuPy 后端。

| 环境 | 测试结果 |
| --- | --- |
| Python 3.10，PyTorch 2.4.0 CPU，NumPy 1.23.5 | 1,086 通过，580 跳过，1 预期失败 |
| Python 3.12，PyTorch 2.9.1+cu128，双 L40 | 1,667 通过 |
| 单 L40，离线 SM89 镜像，新增专项 | 105 通过，15 跳过 |
| 单 L40，CuPy 后端，新增专项 | 105 通过，15 跳过 |

CPU 已知预期失败为 PyTorch 2.4 下自定义算子编译嵌套前向自动微分，见[对应测试](../tests/test_ct_transforms.py)。单卡专项的双卡用例在全量测试中覆盖。另验证了从文档提取的示例代码和本地工作流语法，未在 GitHub 远端执行。

[回归检查](../docs/DEVELOPMENT_GUIDE.md#gpu-性能回归检查)覆盖 32 项时间及分配指标。开发时同代码的一轮 MRI 常规求解从 1.855 ms 波动至 3.480 ms，触发耗时告警。改用三轮独立进程的中位数后，该项两次测量为 2.179 和 2.195 ms，其余项目也在默认阈值内。此处检查同一版本复测的一致性。未在异构设备间比较，也没有将本机绝对时间作为通用阈值。

## 复测命令

使用当前源码和已准备好的环境。实测脚本需要 Pillow 和上述固定校验和的数据包。GPU 测试按实际可见设备选择卡号。磁盘测试会创建并清理临时文件，大规模配置预留至少 20 GiB。较小环境可先只使用 `--check-adjoint`。

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0,1 TACTOMO_CUDA_BACKEND=driver
python -m pytest -q
for device in cpu cuda; do
    python examples/regularized_reconstruction.py --device "$device" --verify
    python examples/refine_discrete_ct.py --device "$device" --checkpoint --verify
    python benchmark_results/validate_multimodal_training.py --device "$device"
    python benchmark_results/validate_2detect_inverse.py "$ARCHIVE" --device "$device"
done
python benchmark_results/benchmark_fdk_out_of_core.py --gpus 2 --side 384 --views 1200 \
    --detector 2048 --workspace-mib 256 --allocator-mib 512 --check-adjoint
```

[异步 FDK 同机对照命令](../docs/FDK_PIPELINE.md#复测)包含保存基线、逐体素对照和 24 轮预留显存跟踪。以下命令单独验证可选后端，离线镜像架构按目标 GPU 调整。

```bash
export CUDA_VISIBLE_DEVICES=0
set -- tests/test_regularized_inverse.py tests/test_discrete_poses.py tests/test_fdk_view_adjoint.py \
       tests/test_fdk_pipeline.py tests/test_block_source.py tests/test_gpu_regression_tool.py
images=$(mktemp -d)
python tools/build_cuda_images.py --arch 89 --output "$images"
TACTOMO_CUDA_IMAGE_DIR="$images" TACTOMO_CUDA_BACKEND=driver python -m pytest -q "$@"
TACTOMO_CUDA_BACKEND=cupy python -m pytest -q "$@"
```
