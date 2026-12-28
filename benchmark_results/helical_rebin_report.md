# 螺旋 CT 轴位正弦图基准

测试在单张 NVIDIA L40 上运行，使用 PyTorch 2.9.1、CUDA 12.8 和 `float32` 投影。各方法共享同一份解析生成的螺旋投影。参考正弦图由非对称三维高斯体模在目标 Z 平面上单独积分得到。误差为共同覆盖射线上，残差的 L2 范数除以参考的 L2 范数。

重建再投影使用 `reproject()`，源配置为 12 轮、每轮 8 个子集的 OS-SART。输入已驻留在 GPU。每轮计时在调用前后同步 GPU，包含重排时的几何计算，或全部三维重建和二维前向投影。体模生成和扫描仪构造在计时之外。热运行取同一进程内 10 轮直接重排或 3 轮重建再投影的中位数。新方法的首轮在独立 Python 进程中先于其他方法测量，包含首次调用开销，使用主机已有 CUDA 缓存。

## 同一组数据复测

- 标准配置使用 `720×128×40` 源投影、`96×96×65` 体积、每圈 18 mm 进给，目标 `z=5 mm`。
- 较大锥角与进给配置保留 `720×128×40` 源投影，使用 `96×96×89` 体积、115 mm 源到旋转轴距离、200 mm 源到探测器中心平面距离、2 mm 探测器行距及每圈 27 mm 进给，目标 `z=12 mm`。轴向全锥角约 22°，标称螺距约 0.59。
- 大输入配置使用 `1200×912×32` 源投影、`256×256×65` 体积、450 mm 源到旋转轴距离、750 mm 源到探测器中心平面距离、1.8 mm 探测器行距及每圈 18 mm 进给，目标 `z=5 mm`。

各直接重排方法的几何覆盖率均为 100%。每格给出热运行耗时与相对 L2 误差。

| 配置 / 目标 | 180° 重排 | 360° 重排 | `cone-linear` | `cone-consistency` | 重建再投影 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 标准 / 扇束 | 2.20 ms / 1.57% | 2.18 ms / 3.67% | 2.50 ms / 0.24% | 6.88 ms / 0.24% | 83.47 ms / 0.15% |
| 标准 / 平行束 | 2.24 ms / 1.57% | 2.19 ms / 1.59% | 2.54 ms / 0.25% | 6.99 ms / 0.25% | 83.62 ms / 0.15% |
| 较大锥角与进给 / 扇束 | 2.20 ms / 3.19% | 2.18 ms / 5.40% | 2.49 ms / 0.55% | 6.87 ms / 0.55% | 80.80 ms / 0.12% |
| 较大锥角与进给 / 平行束 | 2.23 ms / 3.19% | 2.19 ms / 6.23% | 2.53 ms / 0.56% | 6.95 ms / 0.56% | 80.64 ms / 0.12% |
| 大输入 / 扇束 | 10.00 ms / 1.47% | 7.25 ms / 3.47% | 11.05 ms / 0.25% | 21.00 ms / 0.25% | 1773.81 ms / 0.14% |
| 大输入 / 平行束 | 5.88 ms / 1.47% | 4.91 ms / 1.49% | 6.45 ms / 0.25% | 16.15 ms / 0.25% | 1774.68 ms / 0.14% |

在较大锥角与进给用例中，`cone-linear` 相对 180° 重排的误差降幅约为 83%，热运行耗时增加约 13%，约为重建再投影耗时的 1/32。大输入中，`cone-linear` 比重建再投影快约 161 倍（扇束）和 275 倍（平行束）。`cone-linear` 的独立进程首轮测量约为 125–149 ms。这三组数据中双侧锥斜率足以支持校正，`cone-consistency` 的误差与 `cone-linear` 一致。

## 大锥角、高螺距压力测试

沿用 `720×128×40` 投影布局、`96×96×89` 体积、解析体模及目标 `z=12 mm`。将源到旋转轴距离改为 100 mm，源到探测器中心平面距离改为 150 mm，探测器行距改为 2.8 mm，每圈进给改为 100 mm。按中心处的名义总准直宽度计算，标称螺距约为 1.34，轴向全锥角约为 40°。各方法的几何覆盖率均为 100%。

| 目标 | 180° 重排 | 360° 重排 | `cone-linear` | `cone-consistency` | 重建再投影 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 扇束 | 2.19 ms / 10.67% | 2.18 ms / 21.31% | 2.50 ms / 10.67% | 6.88 ms / 3.96% | 35.62 ms / 0.43% |
| 平行束 | 2.25 ms / 10.69% | 2.20 ms / 12.57% | 2.55 ms / 10.69% | 6.93 ms / 3.96% | 35.44 ms / 0.42% |

该配置下，`cone-linear` 因单侧锥斜率覆盖退回 180° 重排。`cone-consistency` 用两个邻近轴位估计一阶误差，扇束和平行束的误差均下降约 63%，热运行比重建再投影快约 5.1 倍。`cone-consistency` 的独立进程首轮耗时为 175.06 ms（扇束）和 162.30 ms（平行束）。各项计时均以单个目标层和单种目标几何为单位。对同一采集生成多个层时，可以复用一次三维重建，再逐层投影。

在同一压力用例给线积分加入一组高斯噪声后，标准差取峰值线积分的 1% 时，校正前后的误差约为 10.9% 和 4.6%。标准差取峰值的 3% 时，扇束误差从 12.83% 降到 10.27%，平行束从 12.57% 降到 9.77%。噪声由 CUDA 随机数生成器以种子 23 生成，这些误差用于衡量该扰动下的敏感性。

## 固定几何的重排与反向传播

在同一张 L40 上使用 PyTorch 2.9.1 和 float32。沿用上面的大输入与高螺距体模，目标均为扇束。使用种子 43 生成固定的输出梯度，测量一次重排和对全部输入求梯度的总成本。每条路径先执行一次，再同步计时 7 次取中位数。下表中每格为耗时和相对调用前的额外 PyTorch 显存峰值，含输入梯度。单次调用包含几何计算，复用计划的常驻开销单列。

| 配置与射线块上限 | 原版单次 `c9d256d` | 新版单次 | 复用计划 | 计划构造耗时与常驻显存 |
| --- | ---: | ---: | ---: | ---: |
| 大输入 `cone-linear`，65,536 | 49.45 ms / 391.04 MiB | 25.83 ms / 360.86 MiB | 1.68 ms / 148.08 MiB | 18.99 ms / 50.27 MiB |
| 大输入 `cone-linear`，8,192 | 204.25 ms / 362.86 MiB | 80.55 ms / 187.57 MiB | 5.38 ms / 137.58 MiB | 63.75 ms / 50.25 MiB |
| 高螺距 `cone-consistency`，65,536 | 40.58 ms / 83.93 MiB | 36.98 ms / 86.00 MiB | 12.78 ms / 17.78 MiB | 26.30 ms / 9.49 MiB |

新版分块反传共用一份输入梯度。大输入的完整 float32 梯度本身占 133.59 MiB，缩小射线块能进一步降低几何计算的临时开销，也会增加调度耗时。高螺距单次调用的额外峰值增加了约 2 MiB。反复使用同一几何和 Z 层时，可用 [HelicalRebinPlan](../docs/TOOLS.md) 保留几何权重。需要随测量变化的空气边界判定和锥角校正仍逐次计算。

三组配置中，复用计划与新版单次调用的输出相同，梯度相对 L2 差均小于 5×10⁻⁸。相比解析参考，大输入与高螺距的投影相对 L2 误差分别保持在 0.254% 和 3.956%。[高螺距回归测试](../tests/test_ct_helical_consistency.py) 同时检查转置输入、边界条件变化和梯度。

可用[训练基准](benchmark_helical_training.py)复测。将 `PYTHONPATH` 设为旧版检出目录的 `src` 路径，可用同一脚本复跑原版单次调用。

```bash
PYTHONPATH=src python benchmark_results/benchmark_helical_training.py
PYTHONPATH=src python benchmark_results/benchmark_helical_training.py --chunk-size 8192
PYTHONPATH=src python benchmark_results/benchmark_helical_training.py --case stress --method cone-consistency
```

## 复现

在仓库根目录用现有 Torch/CuPy CUDA 环境运行。对平行束将 `--target fan` 改为 `--target parallel`。使用独立进程和 `--first` 指定需要测量首轮开销的方法。[基准脚本](benchmark_helical_rebin.py)

```bash
PYTHONPATH=src python benchmark_results/benchmark_helical_rebin.py --target fan \
  --extra-method cone-linear --extra-method cone-consistency --first cone-linear
PYTHONPATH=src python benchmark_results/benchmark_helical_rebin.py --target fan \
  --extra-method cone-linear --extra-method cone-consistency --first cone-linear \
  --source-distance 115 --detector-distance 85 --row-spacing 2 \
  --travel-per-turn 27 --axial-size 89 --axial-index 51
PYTHONPATH=src python benchmark_results/benchmark_helical_rebin.py --target fan \
  --extra-method cone-linear --extra-method cone-consistency --first cone-linear \
  --views-per-turn 300 --detectors 912 --rows 32 --image-size 256 \
  --source-distance 450 --detector-distance 300 --row-spacing 1.8
PYTHONPATH=src python benchmark_results/benchmark_helical_rebin.py --target fan \
  --extra-method cone-linear --extra-method cone-consistency --first cone-consistency \
  --source-distance 100 --detector-distance 50 --row-spacing 2.8 \
  --travel-per-turn 100 --axial-size 89 --axial-index 51
```
