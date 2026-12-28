# L40 上的自适应执行、显存与训练验证

本报告记录自适应执行首次引入时的数据。之后已将二维 CT 和 FDK 按需拆分编译，并减少反向传播时的布局变换。[后续复测](startup_and_sparse.md)给出了当前冷启动与小规模训练耗时。

以本轮改动前保存的工作区源码为基线。该快照已包含 PyTorch、NVRTC、CUDA Driver API 和 CUDA Graph，含当时尚未提交的工作，不能用发布版 v0.2.0 或单独的 Git HEAD 替代。两版在同一张 NVIDIA L40 上交替运行，Linux、Python 3.12、PyTorch 2.9.1+cu128、NVRTC 12.8、CPU 线程数 4。除注明外，输入和输出常驻 GPU，采用默认硬件策略，使用空的调优目录，无手工选择或显式调优。

每种版本运行三个独立 Python 进程，取三个进程各自中位数的中位数。时间单位为 ms，包含公开 API 调用和同步，预热以及首次编译单列。峰值为相对调用前的 PyTorch 活跃分配增量，包含返回值，单位 MiB。此口径不包含分配器预留、驱动上下文和已有的常驻表，不等同于显卡总占用。

## 扇束 CT 的三个目标

[连续调用基准](benchmark_ct_eager.py)固定随机种子 25。像素间距 1，源到中心 600，中心到探测器 400，探测单元间距 1.2，单张 float32 图像。每个计时块前后同步，连续调用后除以次数，测 24 块。反传项使用固定的上游张量计算 `torch.autograd.grad`，不包含损失函数、网络和优化器。

| 图像和投影 | 块内次数 | 正投影，基线 → 当前 | 匹配伴随，基线 → 当前 | 正投影及反传，基线 → 当前 |
| --- | ---: | ---: | ---: | ---: |
| 512²，1200×912 | 2 | 0.851 → **0.554** | 5.408 → **2.000** | 6.208 → **2.735** |
| 512²，60×912 | 24 | 0.140 → 0.150 | 0.498 → 0.108 | 1.047 → 1.181 |
| 128²，90×256 | 64 | 0.0588 → 0.0611 | 0.0579 → 0.0605 | 1.054 → 1.082 |

1200 视角的三项耗时分别下降 34.9%、63.0%、55.9%。新版本三个进程分别落在 0.546–0.555、1.992–2.051、2.691–2.766 ms，均达到 0.6、3、4 ms 的目标。稀疏扫描存在反例，60 视角的正投影及反传在这个口径下慢了 12.8%。小算子更容易受 Python 调度、反向传播和计时方式影响。

### 独立计时与数值对照

[逐次同步基准](benchmark_planar_kernels.py)改用种子 1741 在 CPU 生成输入，逐项预热后分别调用 25 次，每次同步。最后一列计算投影、均方误差和对输入的梯度。这组数字与连续调用基准的样本、同步和损失均不同，不能直接相减。

| 工作量 | 正投影 | 匹配伴随 | 投影 MSE 及反传 |
| --- | ---: | ---: | ---: |
| 512²，1200×912，扇束 | 0.852 → 0.506 | 5.464 → 1.514 | 6.767 → 2.890 |
| 同尺寸，平行束 | 0.702 → 0.458 | 4.611 → 1.281 | 5.867 → 2.352 |
| 同尺寸，逐视角探测器偏移 | 0.868 → 0.591 | 5.453 → 1.974 | 6.662 → 3.161 |
| 512²，60×912，扇束 | 0.247 → 0.214 | 0.624 → 0.229 | 1.747 → 1.403 |
| 191×257，359×471，偏置平行束 | 0.230 → 0.233 | 0.648 → 0.290 | 1.773 → 1.544 |
| 128²，180×256，扇束 | 0.200 → 0.225 | 0.283 → 0.298 | 1.429 → 1.542 |

与基线保存的数组比较，六组正投影及适用的 FBP 输出相对 L2 差为 0。伴随最大相对 L2 差为 7.59×10⁻⁷，MSE 梯度为 5.78×10⁻⁷。并行散射的加法顺序会变化，不能承诺逐位重复。匹配伴随提供投影的离散转置。解析 FBP 另有加权与滤波，完整扇束的 FBP 耗时 0.974 → 0.976，60 视角时 0.623 → 0.694。

- 正投影保留 Joseph 积分、首尾部分像素和插值顺序。工作量足够时暂存转置图像，单独处理射线两端，对齐内部读取并展开循环。暂存上限 64 MiB，内存紧张时可跳过。此限制只针对可选临时图像。60 视角的正投影额外峰值从 0.209 增至 1.209 MiB。
- 匹配伴随按 GPU 的多处理器数量和共享内存选择视角分组与条带。在线程块内分别累加两种主轴，最后合并到全局图像，减少全局原子写。完整扇束、平行束和标定扇束的伴随额外峰值从 2 降至 1 MiB。长宽比过大、共享内存不足或工作量很小时保留直接散射。
- 额外用独立进程验证分配失败路径。3072² 图像、128×1200 扇束，同一输入保留一份副本。清空空闲缓存后在当前保留量上增加 4 MiB 作为进程分配器预算，本机为 78 MiB。36 MiB 的可选转置分配失败后，普通投影仍返回与充足显存时逐元素相同的结果，输入保持不变。必要的输出和输入仍须装得下。

## 三维 FDK

[解析球体基准](benchmark_cone_kernel.py)直接生成单位衰减球的解析弦长，按体素中心判断真值。单次完整重建包含加权、滤波和反投影，`memory_mode="full"`，预热三次后测 11 次。另测独立反投影及其转置。以下结论只适用于给定的全量重建，不外推到流式任务。

| 体积 XYZ | 投影 AUV | 完整 FDK | 耗时降低 | 额外峰值 MiB | 当前 RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| 64²×32 | 120×212×98 | 0.612 → 0.295 | 51.8% | 107.37 → 10.99 | 0.032746 |
| 192²×96 | 240×634×293 | 7.119 → 4.665 | 34.5% | 259.63 → 183.57 | 0.021499 |
| 256²×128 | 300×512×250 | 9.905 → 9.857 | 0.5% | 239.38 → 178.48 | 0.022289 |
| 320²×160 | 480×640×384 | 41.181 → 32.986 | 19.9% | 545.50 → 512.50 | 0.017856 |

两组达到降低 30% 的目标。四组 RMSE 相对基线的绝对变化均小于 4.5×10⁻⁷，新版反投影转置内积相对差小于 2×10⁻⁹。256²×128 的三个基线进程分别为 8.405、9.905、11.493 ms，新版分别为 9.857、9.181、10.004 ms。两版区间重叠，不能认为这一尺寸有稳定提速。

连续 float32 投影的 U 宽为 129 至 2048 且工作区足够时，逐行融合加权、正逆 FFT 和滤波。非连续输入、超出范围的宽度和极小显存预算等场景仍可走通用实现。320²×160 的独立反投影从 30.101 降到 27.157 ms，仍占完整耗时约 82%。实测缩小视角块和改变体素块形状未能消除这个瓶颈。[滤波实现与另一张 L40 的独立复测](fdk_adaptive.md)给出了具体分组和实验限制。

启动参数的小幅领先也不稳定。初试 320²×160 时，128 线程比 512 线程快约 5%，切换后两个独立进程的完整 FDK 却分别耗时 36.884 和 37.875 ms。现在只有实测中位耗时比默认低超过 8% 才会切换。最终复测该候选为 27.831 对 29.497 ms，保留 512 线程。这个阈值用于减少误选，不能保证跨进程一定加速。

## 迭代重建和训练

[四步 CGLS 基准](benchmark_iterative_runtime.py)使用随机种子 105、正则项 0.25、停止容差 0，每个进程预热三次、测 17 次。CT 与上面的 1200 视角扇束一致，MRI 使用两幅单通道图像、四线圈、complex64 笛卡尔采集和非负随机权重。下表为求解本身的耗时和显存，展开反传需要单独加 `--train`。

| 任务 | 耗时 | 耗时降低 | 额外峰值 MiB |
| --- | ---: | ---: | ---: |
| CT 512² | 30.596 → 12.354 | 59.6% | 25.88 → 19.71 |
| MRI 128² | 2.446 → 2.351 | 3.9% | 10.51 → 8.01 |
| MRI 512² | 2.634 → 2.542 | 3.5% | 168.01 → 128.01 |

CT 受益于更快的正投影与伴随。公共求解器提前释放已消费的投影和临时张量，复用初始能量，跳过最后一次不会再使用的搜索方向更新。三种负载都减少约 24% 的额外峰值。MRI 主要受益于显存降低。加权实数、复数、输入别名、最后一步的非有限值和分段反传见[求解器测试](../tests/test_iterative_runtime.py)。

[固定采集基准](benchmark_prepared.py)从完整扫描中按种子 105 随机选择固定的 60 个视角，与直接定义 60 个均匀视角的工作负载不同。交替测普通调用与图重放，每个进程每项 21 次。下面使用投影域 MSE 对输入求梯度，准备成本和常驻显存单列。

| 任务 | 基线图重放 | 当前普通调用 | 当前图重放 | 当前准备耗时 | 常驻 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512²，固定抽取 60 视角 | 1.522 | 1.722 | 0.938 | 3.411 | 2.43 |
| 128²，180 视角 | 1.013 | 1.336 | 0.855 | 2.203 | 0.48 |
| 512²，1200 视角 | 6.294 | 3.088 | 2.532 | 3.328 | 10.37 |

训练前可用 [`autotune()`](../docs/ACCELERATION.md#显式调优) 比较启动配置，再运行 [`prepare()`](../docs/ACCELERATION.md#使用固定采集计划)。[卷积网络示例](../examples/prepared_training.py)用完整 512² 扇束、两层卷积和 Adam 做 20 步训练。本次调优选择正投影 64 线程，伴随 480 线程、每块 6 行和 32 个视角。常规执行和 CUDA Graph 的归一化投影损失都从 1.18063 降到 0.14215，参数梯度有限。默认的 96² 稀疏示例从 1.17662 降到 0.13209。

## JIT 开销及可移植性

下表使用三组全新缓存，每组启动两个独立进程，取命令中各模块加载时间的中位数。首模块包括 CUDA 初始化的一部分，不含 Python 进程启动、导入、系统构造和实际投影。第二个模块在已有上下文中加载。

| 模块 | 缓存为空 | 新进程命中缓存 |
| --- | ---: | ---: |
| 基线 `ct/planar` | 704.49 | 167.38 |
| 当前 `ct/planar` | 1161.75 | 153.58 |
| 当前 `ct/fdk_filter`，排在 planar 之后 | 910.86 | 3.95 |

即时编译的代价随特化代码增加。短任务需考虑首轮开销，可在训练前预热。仅调用二维投影不会编译 FDK 滤波模块。编译缓存和可选调优记录独立，均不要求复制到另一台机器。

从 sdist 构建 wheel，解包后在源码树外导入。两套环境都不含 CuPy。CUDA 12.8、PyTorch 2.9.1 下 1427 项通过。CPU、PyTorch 2.4.0 下 950 项通过、476 项跳过，嵌套前向自动微分在 2.4 的编译用例为已知预期失败。六模态投影域训练的损失均下降，图重放与常规执行的前向、伴随、输入梯度、CGLS 和求解梯度最大相对 L2 差为 7.87×10⁻⁷。另在 CuPy 后端复测 42 项，七个 CUDA 模块均成功生成和加载离线 sm_89 镜像。未在其他 GPU 架构上实测性能。

## 复测命令

从当前源码根目录执行。将 `BEFORE_SRC` 指向已保存的基线 `src` 绝对路径，确保当前 Python 环境有 CUDA PyTorch 和 NVRTC。用同一张空闲 GPU，绑定本机可用的四个 CPU 核心。本次使用 `taskset -c 24-27`。下面的命令保留原始 JSON。按脚本、维度和操作分别取三次中位数。参考数组只用同一份基线生成，两个版本均使用当前脚本。

```bash
set -eu
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
out=$(mktemp -d)
export TACTOMO_CACHE_DIR="$out/cache"
scripts="$PWD/benchmark_results"
PYTHONPATH="$BEFORE_SRC" python "$scripts/benchmark_planar_kernels.py" \
    --save-reference "$out/reference.npz" >"$out/reference.json"
for run in 1 2 3; do
    for version in base current; do
        if [ "$version" = base ]; then
            export PYTHONPATH="$BEFORE_SRC"
            mode=--save-reference
        else
            export PYTHONPATH="$PWD/src"
            mode=--reference
        fi
        prefix="$out/$version-$run"
        python "$scripts/benchmark_ct_eager.py" --rounds 24 >"$prefix-ray.json"
        python "$scripts/benchmark_iterative_runtime.py" --repeats 17 >"$prefix-cgls.json"
        python "$scripts/benchmark_planar_kernels.py" --reference "$out/reference.npz" \
            --repeats 25 >"$prefix-planar.json"
        python "$scripts/benchmark_cone_kernel.py" --repeat 11 >"$prefix-fdk.json"
        python "$scripts/benchmark_prepared.py" --case sparse --case small --case full \
            --repeats 21 "$mode" "$out/graph.npz" >"$prefix-graph.json"
    done
done
echo "$out"
```

冷启动测试的第一条命令在同一缓存连续执行两次，基线只指定 `ct/planar`。每组选择新的空目录。调优与训练放在计时结束后。

```bash
export PYTHONPATH="$PWD/src"
export TACTOMO_CACHE_DIR=$(mktemp -d)
python -m tactomo.acceleration --warmup ct/planar ct/fdk_filter
python -m tactomo.acceleration --warmup ct/planar ct/fdk_filter
python examples/autotune_ct.py --device cuda --refresh
python examples/prepared_training.py --device cuda --dense --backend cuda_graph
python examples/prepared_training.py --device cuda --dense --backend eager
python benchmark_results/validate_multimodal_training.py --device cuda
python benchmark_results/validate_prepared_systems.py --device cuda --backend cuda_graph
python -m pytest -q tests/test_kernel_tuning.py tests/test_planar_kernels.py \
    tests/test_fdk_adaptive.py tests/test_iterative_runtime.py tests/test_oct_tuning.py
```
