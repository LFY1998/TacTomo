# 二维 CT 的匹配伴随与额外显存

同卡三轮的[最终复测](scale_runtime.md)为 **2.057 → 1.421 ms**。以下记录较早的单进程实验及线程配置筛选。

单张 512² 图像、1200 个视角、912 个探测器的扇束匹配伴随，在 NVIDIA L40 上的单次同步调用中位数从 1.547 ms 降至 1.056 ms，耗时减少 31.8%。PyTorch 在这一步的额外分配峰值从 1.00 增至 17.70 MiB，包含 1 MiB 的输出图像。带均方误差的正投影与反向传播一起测量时，峰值从 20.88 增至 21.88 MiB。各算子的峰值出现在不同阶段，不能直接相加。

## 计算方法与内存限制

旧的分块伴随由每个线程块对一组视角和两个方向的图像条带做部分求和。512² 图像按每条带 6 行需要 86 个条带，相同的射线会重复进行裁剪、斜率和截距计算。

新路径先按射线并行，直接累加首尾相交层的贡献，保留实际交长和采样位置。如果只穿过一层，只累加一次。内部各层恰好长一个像素，直接在整数像素中心做 Joseph 插值。每条射线暂存 16 字节，包括 float32 斜率、截距、乘过路径尺度的输入，以及用 32 位保存的积分上下界和主方向。这里用整数编码索引，没有降低插值参数精度。条带内的第二个内核复用这些数据。每次调用都在当前 PyTorch 流生成记录，用完释放，不跨训练步骤缓存投影数据。

现有 CUDA 条带路径满足以下条件时才尝试分配记录。

- 图像短边至少 256，整个批次的射线数乘短边至少为 67,108,864。
- 整个批次最多 2,097,152 条射线，暂存上限为 32 MiB。

未满足条件或 PyTorch 无法分配记录时，继续使用不需要这份工作区的条带伴随。512²、60 视角、912 探测器的稀疏采集仍走原路径。此处的上限只约束新增暂存，不是对整卡或模型显存的限制。

## 测量

基线为[小规模与启动优化版本](startup_and_sparse.md)之后、本轮开始时的源码快照。单张 float32 图像，数据驻留设备，PyTorch 2.9.1+cu128，NVRTC 即时编译，未开启显式调优和 CUDA Graph。下表为每版一个进程的公开 API 预热后 31 次调用中位数，单位 ms，每次等待 GPU 完成。训练列包含正投影、均方误差及图像梯度。独立脚本保存基线数组，用相同随机输入比较另一进程的计算结果。

| 几何 | 伴随基线 | 伴随本轮 | 训练基线 | 训练本轮 | 伴随相对 L2 | 梯度相对 L2 |
|---|---:|---:|---:|---:|---:|---:|
| 扇束 | 1.547 | 1.056 | 2.572 | 2.043 | 1.85e-7 | 9.86e-8 |
| 平行束 | 1.366 | 0.892 | 2.097 | 1.718 | 1.74e-7 | 1.06e-7 |
| 逐视角标定扇束 | 1.979 | 1.058 | 2.938 | 1.904 | 1.85e-7 | 9.82e-8 |
| 60 视角扇束 | 0.237 | 0.243 | 1.083 | 1.010 | 5.60e-8 | 4.80e-8 |

脚本的六组正投影和五组 FBP 结果与快照逐位相同。伴随采用浮点原子累加，归约顺序会变。另用每组连续两次调用再同步、18 组取中位数的脚本复测，完整扇束伴随为 1.968 → 1.323 ms。共享主机负载有波动，不能把单次测试的 1.056 ms 视为稳定上限。60 视角的连续正反传为 0.768 → 0.781 ms，未观察到明确加速。

## 线程块选择

以上数据在沿用原先的线程块选择时测得，912 个探测器对应每个线程块 480 个线程。打包后的射线可跨视角连续读取，无需对齐每个视角的尾部。进一步在同张 L40 上对 294 组配置做筛选。每组连续 3 次调用，交替测试 45 组，480 与 512 线程的两次扇束伴随对照分别为 1.283 → 1.240 ms、1.334 → 1.294 ms，平行束为 1.323 → 1.283 ms。最终对打包且探测器数量至少 512 的任务优先使用 512 线程，显式调优仍可选择原候选。使用 CUDA 驱动后端、绑定四个 CPU 核心、每组 2 次调用的脚本复测 24 组，完整扇束投影、伴随、正反传分别为 0.546、1.360、2.055 ms。

## 复测

在工程根目录运行，环境变量 `BEFORE_SRC` 指向基线快照中的 `src` 目录。脚本均来自当前版本。

```bash
set -eu
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
out=$(mktemp -d)
export TACTOMO_CACHE_DIR="$out/cache"
PYTHONPATH="$BEFORE_SRC" python benchmark_results/benchmark_planar_kernels.py \
    --save-reference "$out/ref.npz" --repeats 31 > "$out/before.json"
PYTHONPATH="$PWD/src" python benchmark_results/benchmark_planar_kernels.py \
    --reference "$out/ref.npz" --repeats 31 > "$out/after.json"
PYTHONPATH="$BEFORE_SRC" python benchmark_results/benchmark_ct_eager.py --rounds 18 > "$out/before_eager.json"
PYTHONPATH="$PWD/src" python benchmark_results/benchmark_ct_eager.py --rounds 18 > "$out/after_eager.json"
PYTHONPATH="$PWD/src" python -m pytest -q tests/test_packed_adjoint.py tests/test_planar_kernels.py tests/test_kernel_tuning.py
TACTOMO_CUDA_BACKEND=driver PYTHONPATH="$PWD/src" taskset -c 24-27 \
    python benchmark_results/benchmark_ct_eager.py --rounds 24 > "$out/driver.json"
echo "$out"
```
