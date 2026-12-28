# 平面波超声 CUDA 内核实测

同一张 NVIDIA L40，PyTorch 2.9.1+cu128、CuPy 14.2.0，使用本轮优化开始时的工作区作为基线。图像与 RF 均为驻留 GPU 的单张单通道 float32 张量。采样率 20.832 MHz，脉冲长度 13，种子 4107。DAS 使用动态接收孔径、F 数 1.75、Tukey25 窗、有效权重归一化和解析信号包络。每项预热 5 次，计入 Python 入口、分块、临时分配和同步，报告 21 次的中位数。首次 CUDA 编译和几何初始化不在计时内。

| 图像和 RF 形状 | 前向 ms | 伴随 ms | 前向接伴随 ms | DAS 包络 ms | DAS 额外峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32²，3×16×256 | 0.267 → 0.183 | 0.259 → 0.168 | 0.477 → 0.318 | 0.817 → 0.298 | 1.09 → 0.28 |
| 128²，9×64×1024 | 0.493 → 0.397 | 0.636 → 0.451 | 1.072 → 0.687 | 1.334 → 0.582 | 60.35 → 13.86 |
| 256²，31×128×2048 | 6.858 → 5.501 | 8.831 → 7.138 | 14.295 → 12.572 | 17.578 → 6.772 | 105.50 → 80.04 |

额外峰值采用操作开始前后的 PyTorch 已分配显存统计，包含输出。最大案例中，前向额外峰值从 68.00 降至 64.00 MiB，伴随从 68.25 降至 40.17 MiB。前向接伴随单独计时，中间没有主机同步。微小工作负载受 CPU 调度影响较大。

## 执行方式和限制

- 在一个 CUDA 内核中构造发射和接收路径、每通道延迟与孔径权重。分块复用双精度路径表，通常最多 2²⁰ 项，极多通道时至少处理一个像素。采样点的插值仍按双精度延迟计算。
- RF 散射按接收通道和像素分块，跨发射角复用接收路径。使用原子加法，重复运行时最低有效位可能变化。要求确定性时沿用 Torch 散射。
- 对连续 RF 张量的 2 到 128 抽头脉冲，用直接卷积及其转置替代多次分块卷积调用。单位脉冲跳过滤波，单抽头直接缩放，较长脉冲和非连续输入沿用分块 Torch 卷积。
- 解析信号的实部和正交分量共享一次插值和权重归一化。反传分别应用延迟算子的转置及 Hilbert 变换的转置。梯度计算包含额外的散射与 FFT，表中 DAS 为推理耗时。
- 本轮也测试了每个时延在独立线程处理和为常见时延增加 32 位索引分支。两者在大尺寸案例中均未带来稳定收益，最终采用跨发射角复用和统一的 64 位索引。

## 精度验证

三个规模共 12 组输出与优化前结果的最大相对 L2 差为 8.88×10⁻⁷。最大案例的 RF 前向、伴随、前向接伴随及 DAS 包络分别为 2.32×10⁻⁷、8.88×10⁻⁷、4.08×10⁻⁷、5.01×10⁻⁷。独立的四点散射体 NumPy 插值参考与 CUDA RF 仿真的相对 L2 差为 4.87×10⁻⁸，小型卷积网络的归一化 RF 均方误差经 25 步 Adam 训练从 1.256 降到 0.0408。全部训练梯度有限。这些比较检查数值实现，不能据此判断实测组织的成像质量。

[回归测试](../tests/test_ultrasound_plane_wave.py) 还覆盖脉冲长于记录、首尾截断、分块末尾 17 个像素、多批次与非连续 RF、逐接收通道延迟、归一化与非归一化的包络反传、非默认流、前向自动微分和二阶梯度。

## 复现

将环境变量 `BEFORE_SRC` 指向优化前包含 `tactomo/` 的源码目录。两个版本使用同一份[基准脚本](benchmark_ultrasound_plane_wave.py)，保存参考输出和比较均在计时之外进行。

```bash
results=$(mktemp -d)
for shape in "32 3 16 256" "128 9 64 1024" "256 31 128 2048"; do
    set -- $shape
    args=(--device cuda --size "$1" --transmits "$2" --receivers "$3" --samples "$4" --warmup 5 --runs 21 --training-steps 0)
    PYTHONPATH="$BEFORE_SRC" python benchmark_results/benchmark_ultrasound_plane_wave.py "${args[@]}" --save-outputs "$results/$1.npz"
    PYTHONPATH=src python benchmark_results/benchmark_ultrasound_plane_wave.py "${args[@]}" --reference "$results/$1.npz"
done
PYTHONPATH=src python benchmark_results/benchmark_ultrasound_plane_wave.py --device cuda --size 32 --transmits 3 --receivers 16 --samples 256 --compare-torch
```
