# 多 GPU 异步 FDK

`iter_fdk` 可以边读投影边输出体积。适合输入为 CPU 数组、内存映射或按块读取的数据集，重建结果也要在 CPU 上消费或写盘的情况。需要完整设备输出时，参见[常规 FDK](API_REFERENCE.md#大体积-fdk)。

给定体积梯度后，可以用 [`iter_fdk_adjoint`](STREAMING_DATA.md#大体积-fdk-的转置) 按视角组写出完整 FDK 的输入梯度，见 [18.75 GiB 文件实测](../benchmark_results/inverse_platform.md)。

```python
from contextlib import closing

import numpy as np
from tactomo.core import BlockSource
from tactomo.ct import iter_fdk

# scanner 已声明 XYZ 布局并配置 FDK。输入为按采集顺序排列的 AUV 线积分。
data = np.load("line_integrals.npy", mmap_mode="r")
source = BlockSource.from_array(data)
with closing(iter_fdk(scanner, source, devices=["cuda:0", "cuda:1"],
                      workspace_bytes=128 << 20)) as blocks:
    for z, slab in blocks:
        print(z, slab.shape)
        # 在这里消费或写出 slab。提前结束时，closing 会等待已提交的传输完成。
        del slab
```

## 调度与生命周期

- 调用者依次收到按 Z 排列的 CPU 张量，无需等待额外的 GPU 事件。每块拥有独立存储。输入文件需要保持打开，读操作须支持重复访问同一探测器窗口。迭代结束或关闭之前不要修改投影或标定。
- 输入、输出都在 CPU，计算设备为 CUDA，至少有两个分块，且 float32 输入或输出总量达到 16 MiB 时，普通固定张量和 `BlockSource` 自动使用异步路径。每个 GPU 至多预取一个后续薄层。读取和打包由调用线程处理，会在交付当前块前为后续块读取部分数据。读取失败会立即向调用者抛出异常。提前结束时推荐显式关闭迭代器。
- 每台设备使用一条计算流和一条上传流。上传与上一个视角块的反投影可以重叠。输入暂存区要等传输完成后才能重新写入，原始投影的设备缓冲区在滤波结束后可以复用。滤波结果单独保存供反投影读取。使用 `record_stream` 保护遇到异常时的跨流分配。通过 CUDA 事件交付已完成的 CPU 结果。
- 迭代器完成、取消或出错时，清理流程等待本次分配的计算流和上传流。各卡缓存至多一对空闲流，取还通过锁保护。正在使用的流不放回池，避免并发迭代器互相覆盖工作区。CUDA 同步失败时放弃该批流。库不会重置 CUDA 上下文或清空进程的显存缓存。
- 数据需要梯度时，保留逐层一阶转置路径，不启用上述预取。每个薄层的反传仍需完整的投影梯度。`BlockSource` 只读，不支持对数据源反向传播。CPU 计算、直接返回 CUDA 张量、单块重建和小任务均使用原执行路径。

## 工作区

显存规划先保证最小可行的视角和 FFT 行，再为额外视角对保留最多四分之一的工作区。大多数场景可以减少单视角滤波的启动次数。指定的 `slab_depth` 是上限，同一几何的分块数可以随工作区和设备数量改变。每卡的输入上传使用最多 64 MiB 的页锁定主机暂存。单个探测器窗口过大时直接复制到 GPU。单块结果不超过 256 MiB 时优先使用独立的页锁定主机张量，分配失败或结果更大时改用常规 CPU 复制。

`workspace_bytes` 约束每卡的工作张量估算，不包含主机内存、文件映射、标定缓存、调用者保留的结果或 PyTorch 分配器的缓存。逐块消费和释放结果能减少主机占用。若将结果全放入列表，可能在主机上保留整个重建体积的页锁定内存。设备显存被其他程序占用时仍可能出现 OOM。

## 同机对照

两张 NVIDIA L40，PyTorch 2.9.1+cu128，驱动后端与 NVRTC，四个 CPU 计算线程。CPU 随机输入数据与扫描几何固定，预热两次，同步计时五次取中位数。计时覆盖读取 CPU 数组、上传、重建、传回 CPU 和迭代器关闭。写盘、逐体素对比及 CPU 求和另做。基线为引入流水线前的 [Z 块版本](../benchmark_results/scale_runtime.md)。表中单位为 ms。

| 体积 XYZ | 投影 AUV | 每卡预算 MiB | 原单卡 | 当前单卡 | 原双卡 | 当前双卡 | 当前双卡中最高额外活跃峰值 MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 256² × 128 | 128 × 512 × 251 | 32 | 57.02 | 12.56 | 14.17 | 10.57 | 23.60 |
| 288² × 345 | 236 × 672 × 672 | 64 | 160.66 | 37.29 | 140.55 | 34.18 | 53.71 |
| 512³ | 32 × 256 × 256 | 128 | 269.30 | 35.36 | 269.27 | 20.63 | 122.00 |

三组单卡和双卡相对原单卡的最大逐体素绝对差均为 0。512³ 组双卡相比当前单卡约为 1.71 倍。输入较多时，主机打包、重复读取探测器窗口、PCIe 带宽均会影响扩展性。第一组原单卡样本范围为 45.72 至 92.66 ms，波动较大。这里的性能数据来自合成投影，磁盘读取慢、连续扫描输入和其他硬件需另测。

重复创建新流会令 PyTorch 分配器保留多份工作区。使用 256² × 128 体积、32 MiB 工作区的双卡模拟，在同一进程连续执行 24 次。实验中每轮新建两条流时，每卡预留量由 40 MiB 增至 610 MiB。复用流后每卡保持在 40 MiB。这里测量的是该进程预留量，可能随 PyTorch 分配器和调用顺序变化。

## 复测

在项目根目录执行，`BEFORE_SRC` 为本轮修改前的 `src` 目录。使用[同一基准脚本](../benchmark_results/benchmark_fdk_pipeline.py)，参考文件需约 654 MiB 空间。没有旧快照时也可仅在当前版本独立执行脚本。

```bash
set -eu
export CUDA_VISIBLE_DEVICES=0,1 TACTOMO_CUDA_BACKEND=driver
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
out=$(mktemp -d)
bench() {
    taskset -c 52-67 python benchmark_results/benchmark_fdk_pipeline.py "$@"
}
PYTHONPATH="$BEFORE_SRC" bench --gpus 1 --write-reference "$out"
PYTHONPATH="$BEFORE_SRC" bench --gpus 2 --compare-reference "$out"
export PYTHONPATH="$PWD/src"
bench --gpus 1 --compare-reference "$out"
bench --gpus 2 --compare-reference "$out"
bench --gpus 2 --case small --warmup 0 --repeat 24 --memory-trace
bench --gpus 2 --case dense --lazy --warmup 1 --repeat 3
python -m pytest -q tests/test_fdk_pipeline.py tests/test_fdk_iterator.py tests/test_block_source.py
```

按本机可用核心调整 `taskset`。使用 `--lazy` 时在内存数组上按块调用 `BlockSource`，单独验证接口开销。真正的按需文件访问可用本页的输入示例。
