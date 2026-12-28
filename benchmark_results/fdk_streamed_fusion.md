# 流式 FDK 的滤波与分块

沿用[原有 C 臂解析投影基准](benchmark_fdk_scale.py)，在一张 L40 上比较本轮起点快照与新版本。使用 PyTorch 2.9.1+cu128、NVRTC、四个主机线程，预热三次后按七次同步墙钟时间取中位数。计时覆盖主机输入、权重、滤波、反投影和指定位置的输出，不含 JIT 和数据生成。

## 三球模型

短扫描 236 个视角，探测器 672 × 672，体积 288 × 288 × 345。输入为主机 float32，滤波器为 Ramp，流式工作区 64 MiB。额外显存为相对每次调用前的 PyTorch 活跃分配峰值，GPU 输出包含 109.2 MiB 的结果体积。工作区预算不含最终输出。

| 结果位置 | 基线 ms | 当前 ms | 基线峰值 MiB | 当前峰值 MiB |
| --- | ---: | ---: | ---: | ---: |
| GPU | 50.42 | 39.15 | 163.90 | 159.99 |
| CPU | 123.19 | 68.62 | 56.31 | 50.09 |

以解析球体模型为参照，两版全体积 RMSE 均约 4.83035 × 10⁻⁴ mm⁻¹。对比同一进程的未分块 FDK，基线流式重建的相对 L2 差为 3.13 × 10⁻⁶，当前为 0。CPU 输出的基线耗时在 112.9 至 189.0 ms 间波动，主机拷贝开销会受系统负载影响。

## 策略与限制

- 连续的 CUDA float32 视角块可以复用[共享内存 FFT](fdk_adaptive.md)，覆盖完整探测器和裁剪后的 V 窗口。正向先加权，转置后加权。已有的 cuFFT 行预算也用来限制生成旋转因子的临时分配。预算不足、U 宽度超出 129 至 2048、内核不可用时按原计划分列滤波。
- 可用的 CUDA 行滤波器让分块预算在更多视角间摊分，规划时采用 16 列代替原来的 64 列。仅切换融合滤波、保留 64 列时，三球模型的 GPU 与 CPU 输出分别耗时 42.54 和 90.40 ms，峰值 143.25 与 39.08 MiB。增加视角数有时会多占视角缓冲，但仍受同一预算限制。
- 另对比了每线程 2、4、8 个 Z 采样与不同的 XY 线程布局。8 层能加快部分大体积的反投影，却会使 16 层薄块变慢。保留现有反投影内核及转置，避免给其他工作负载增加编译和执行开销。
- 自动调度在运行时可查询进程显存份额时会尊重该上限，结合可复用缓存估计剩余空间。压力测试在独立进程中将分配器限制为 150 MiB，执行 128² × 72 的流式正向和转置。相比完整 FDK，正向相对 L2 差为 0，梯度相对 L2 差约为 2.2 × 10⁻⁷。此限制仅用于测试。

## 复测

将 `BEFORE_SRC` 指向起点快照的 `src`，在同一张空闲卡上分别用 `SRC="$BEFORE_SRC"` 和 `SRC=src` 执行下列基准。

```bash
PYTHONPATH="$SRC" python benchmark_results/benchmark_fdk_scale.py \
  --binning 2 --mode full --mode stream --output-device cuda --output-device cpu \
  --workspace-mib 64 --warmup 3 --runs 7 --threads 4
PYTHONPATH=src python -m pytest -q tests/test_fdk_streamed_fusion.py tests/test_fdk_adaptive.py \
  tests/test_fdk_streaming.py tests/test_cone_kernel_tiles.py
```

## 不同工作区和输入位置

[全周扫描脚本](benchmark_fdk_streamed_fusion.py)使用固定随机投影检查两份源码的差异。各项预热三次，重复五次取中位数。相对 L2 误差以起点快照的输出为参照，由两份重建结果的差计算，衡量两次计算的一致性。重建物理准确度见上面的解析模型基准。

| 体积 | 投影 AUV | 输入 → 输出 | 预算 MiB | 毫秒，基线 → 当前 | 额外显存 MiB，基线 → 当前 | 相对 L2 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 128² × 72 | 120 × 365 × 157 | GPU → GPU | 8 | 8.49 → 1.65 | 10.61 → 6.69 | 3.33e-7 |
| 192² × 96 | 240 × 634 × 293 | GPU → GPU | 16 | 33.10 → 5.10 | 24.88 → 18.46 | 3.67e-7 |
| 256² × 128 | 180 × 541 × 267 | GPU → CPU | 32 | 30.30 → 14.50 | 28.01 → 22.23 | 3.35e-7 |
| 192² × 96 | 240 × 634 × 293 | CPU → CPU | 16 | 104.03 → 38.29 | 13.29 → 10.55 | 3.67e-7 |
| 288² × 345 | 236 × 672 × 672 | GPU → GPU | 64 | 40.39 → 35.07 | 147.53 → 135.00 | 3.61e-7 |
| 320² × 160 | 240 × 1301 × 312 | GPU → GPU | 64 | 26.94 → 21.13 | 103.54 → 84.18 | 3.72e-7 |
| 384² × 192 | 320 × 915 × 498 | GPU → GPU | 128 | 47.09 → 43.77 | 185.70 → 160.15 | 3.99e-7 |

大工作区的加速幅度明显变小。例如最后一组降低约 7%，主要成本仍在反投影。限制分配器的测试应在单独的新进程运行，实际限制由预热后已预留的显存加 72 MiB 计算。梯度探针固定随机种子，原子累加顺序可能引入末位差异。

```bash
export OMP_NUM_THREADS=4
reference=$(mktemp -d)
script=benchmark_results/benchmark_fdk_streamed_fusion.py
PYTHONPATH="$BEFORE_SRC" python "$script" --write-reference "$reference"
PYTHONPATH=src python "$script" --compare-reference "$reference"
PYTHONPATH=src python "$script" --pressure
```
