# 大体积、匹配伴随与重复求解实测

2026-12-26 在 NVIDIA L40、PyTorch 2.9.1+cu128、NVRTC 12.8 上测试。基线是本轮开始前的源码快照，已含[启动与小任务优化](startup_and_sparse.md)。下文的“常规”直接执行当前 Python 接口，“计划”复用固定采集的求解或训练计算图。所有对照保留 float32 或 complex64 计算精度。各项数字是本机观测，不能作为服务延迟承诺。

## 端到端结果

使用同一张 L40，主机线程绑定到 24–27 号 CPU。在 3 个独立进程中各预热 4 次，计时 21 次，先取进程内中位数，再取三个进程的中位数。每次调用后同步。基线与当前版交替启动，当前版本的两种执行方式每轮交换测量顺序。投影、测量和输出在 GPU。首次编译、创建计划及输入生成另计。数据来自种子 409，CGLS 从零开始做 4 步，正则项 0.25，容差为 0，保留求解器的机器精度下限。

| 任务 | 基线 ms | 当前常规 ms | 当前计划 ms | 基线到计划降幅 |
|---|---:|---:|---:|---:|
| CT 128²，180×256，CGLS | 2.154 | 1.992 | 0.620 | 71.2% |
| CT 512²，60×912，CGLS | 2.111 | 2.142 | 1.112 | 47.3% |
| CT 512²，1200×912，CGLS | 12.688 | 9.654 | 9.046 | 28.7% |
| 单线圈笛卡尔 MRI 128²，CGLS | 1.784 | 1.809 | 0.513 | 71.3% |

同脚本的 512²、1200×912 扇束**独立匹配伴随**由 2.057 降至 1.421 ms，降幅 30.9%。三次当前版分别为 1.421、1.444 和 1.409 ms。与 1.3 ms 目标相差约 0.12 ms。密集 CGLS 目标为降耗 30%，这组还差 1.3 个百分点。60 视角的独立伴随为 0.166 → 0.175 ms，未启用额外打包。关于单进程的波动、不同几何与显存回退，见[条带累加实验](packed_adjoint.md)。

CT 全部计划与保存的基线结果的最大相对 L2 差为 2.72×10⁻⁷ 以内，MRI 此组逐位一致。CUDA 图重放时一次读取三个检查结果，分别对应观测有效性、是否需要重标度、输出与迭代是否有限。极端增益重新求解，零权重可屏蔽缺测。反向传播和前向自动微分由常规求解器处理。[梯度、快照与极端量级测试](../tests/test_prepared_cgls.py)

### 准备开销

在同一几何的常规求解之后创建计划，典型准备时间和 PyTorch 显存增量如下。活跃量使用 `memory_allocated`，预留量使用 `memory_reserved`，图私有池也可能保留中间结果所需空间。后者受调用顺序及分配器复用影响。密集 CT 的常规四步求解额外峰值由 19.71 增至 29.06 MiB。打包的代价会随规模变化。

| 任务 | 准备 ms | 准备活跃峰值 MiB | 计划常驻活跃 MiB | 准备后预留增量 MiB |
|---|---:|---:|---:|---:|
| 小型 CT | 18.15 | 1.14 | 0.24 | 4 |
| 稀疏 CT | 10.27 | 7.64 | 1.21 | 16 |
| 密集 CT | 13.25 | 34.25 | 5.19 | 102 |
| MRI | 8.09 | 1.38 | 0.25 | 2 |

### 稀疏训练

[图像梯度示例](../examples/graph_ct_training.py)采用单张 512² 图像、60 个等角扇束视角、912 个探测器，源距 600 mm，中心到面板 400 mm，间距 1.2 mm。三轮各同步测量 41 次，常规计算 1.061 ms，整个损失和梯度一起重放 **0.224 ms**，降幅 78.9%。包括输入复制、投影、MSE、图像梯度以及复制出独立结果。未计入 Adam 更新。图的中位准备时间 16.5 ms，常驻活跃量约 2.21 MiB。梯度相对 L2 差不超过 3.63×10⁻⁸，20 步 Adam 使投影 MSE 从 79,233.46 降至 7,700.54。

该示例达到 0.4 ms 目标的条件是固定几何、测量和输入规格，使用一个 CUDA 流并只求一阶图像梯度。常规动态训练仍高于目标。每步更换采样或训练位姿时需要使用相应的动态算子。

## 大体积 FDK

[同一三球模型](fdk_streamed_fusion.md)的 288×288×345 短扫，CPU 投影输入、64 MiB 流式工作区。输出到 CPU 的中位耗时由 123.19 降至 68.62 ms，降幅 44.3%。输出到 GPU 由 50.42 降至 39.15 ms，降幅 22.4%。后者未达到 30%。这次优化主要影响流式滤波和分组，不应套用到全量常驻 FDK。独立复跑七组随机投影的最大相对 L2 差为 3.99×10⁻⁷。

以下为 `iter_fdk` 内存压力测试。单卡与双卡均使用 L40，每卡工作区 256 MiB，PyTorch 进程分配器限额 512 MiB。每个规模使用 32×256×256 的同种子合成投影，先预热一轮，再逐块回传 CPU、用 float64 求和并释放输出。每项完整遍历一次。没有将完整体积保留在内存或写到磁盘。

| 体积 | 完整输出 | 分块 | 单卡秒 | 双卡秒 | 双卡各自额外活跃峰值 MiB | 累加校验和 |
|---|---:|---:|---:|---:|---:|---:|
| 1024³ | 4 GiB | 17 | 5.95 | 5.94 | 253.33 / 253.28 | −797.116862 |
| 2048³ | 32 GiB | 137 | 48.71 | 47.77 | 242.75 / 242.75 | −3211.813203 |

单、双卡都覆盖所有 Z 层，累加校验和一致。该项包含 CPU 归约与传输开销，双卡没有显著提速。校验和仅用于发现明显遗漏。数值与一阶梯度用[逐元素小体积测试](../tests/test_fdk_iterator.py)对照完整 FDK。投影为合成数据，不能据此评价真实设备成像质量。

## 复测命令

从项目根目录执行。`BEFORE_SRC` 为本轮前快照的 `src` 绝对路径，使用当前脚本测试两套源码。更换 CPU 编号时应让两版保持一致。各入口可单独运行。训练和压力测试不需要旧源码。

```bash
set -eu
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TACTOMO_CUDA_BACKEND=driver
export CUDA_VISIBLE_DEVICES=0
out=$(mktemp -d)
export TACTOMO_CACHE_DIR="$out/cache"
for i in 1 2 3; do
    order="base current"
    if [ "$i" = 2 ]; then order="current base"; fi
    for version in $order; do
        if [ "$version" = base ]; then
            PYTHONPATH="$BEFORE_SRC" taskset -c 24-27 python benchmark_results/benchmark_solve_plan.py \
                --eager-only --save-reference "$out/ref.npz" >"$out/base$i.json"
        else
            export PYTHONPATH="$PWD/src"
            taskset -c 24-27 python benchmark_results/benchmark_solve_plan.py \
                --reference "$out/ref.npz" >"$out/current$i.json"
            taskset -c 24-27 python examples/graph_ct_training.py --repeats 41 >"$out/grad$i.json"
        fi
    done
done
for side in 1024 2048; do
    taskset -c 24-27 python benchmark_results/benchmark_slab_iterator.py --side "$side" --allocator-mib 512
    CUDA_VISIBLE_DEVICES=1,2 python benchmark_results/benchmark_slab_iterator.py \
        --gpus 2 --side "$side" --allocator-mib 512
done
echo "$out"
```

使用[多 GPU 与分块指南](../docs/SCALING.md)选择接口。标定位姿的验证范围和测试方法见[解析几何识别](../docs/CT_ANALYTIC_CALIBRATION.md)和[连续场姿态优化](../docs/CT_CONTINUOUS.md)。

## 训练和部署回归

从源码分发包取测试与示例，在独立目录加载解包后的 wheel。CPU 使用 Python 3.10 和 PyTorch 2.4.0，CUDA 使用 Python 3.12 和 PyTorch 2.9.1，默认驱动路径的环境未引入 CuPy。

| 环境 | 结果 |
|---|---|
| 两卡可见，CUDA 驱动与 NVRTC | 1,547 通过 |
| CPU | 1,026 通过，520 跳过，1 项 PyTorch 2.4 嵌套前向自动微分编译预期失败 |
| 单卡，NVRTC 预构建的 sm_89 七模块离线包 | 102 通过，8 项多 GPU 用例跳过 |
| 单卡，CuPy 兼容分发 | 102 通过，8 项多 GPU 用例跳过 |

[跨模态训练](validate_multimodal_training.py)的归一化损失初值均为 1，12 步 Adam 后，CT 为 0.238，MRI 为 0.296，SPECT 为 0.260，PET 为 0.320，超声为 0.426，OCT 为 0.075。[六模态固定算子快照](validate_prepared_systems.py)与常规执行对照，求解梯度的最大相对 L2 差为 1.34×10⁻⁶ 以内。这里验证的是算子训练以及原有 `prepare` 的兼容性。新整段 `prepare_cgls` 的验证覆盖 CT、MRI 与受控增益系统。

[位姿反演](../examples/refine_ct_geometry.py)只用 15 个视角拟合，留出 5 个视角验证。已知偏移和漂移为 0.54 和 −0.23 mm。扇束与平行束反演系数绝对误差均小于 5×10⁻⁷ mm。训练和标定示例采用合成数据，未验证特定真实设备在未知物体、散射和噪声下的几何辨识精度。

```bash
python -m pytest -q
python benchmark_results/validate_multimodal_training.py --device cuda
python benchmark_results/validate_prepared_systems.py --device cuda --backend cuda_graph
python examples/refine_ct_geometry.py --beam fan --device cuda --checkpoint --verify
python examples/refine_ct_geometry.py --beam parallel --device cuda --verify
python examples/stream_fdk.py "$out/volume.npy" --devices cuda:0 cuda:1
python tools/build_cuda_images.py --arch 89 --output "$out/cubin"
files="tests/test_packed_adjoint.py tests/test_prepared_cgls.py tests/test_fdk_streamed_fusion.py
tests/test_fdk_iterator.py tests/test_partitioned.py tests/test_ct_trainable_geometry.py
tests/test_ct_analytic_calibration.py"
CUDA_VISIBLE_DEVICES=0 TACTOMO_CUDA_IMAGE_DIR="$out/cubin" TACTOMO_CUDA_BACKEND=driver python -m pytest -q $files
CUDA_VISIBLE_DEVICES=0 TACTOMO_CUDA_BACKEND=cupy python -m pytest -q $files
```
