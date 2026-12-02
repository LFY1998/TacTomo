# 开发与验证

```bash
pip install -e '.[test,viz,cuda12]'
python -m pytest -q
```

测试涵盖投影和伴随内积、解析重建与物理参考、输入保留、梯度、批次、自定义算子注册、完整图编译、非默认 CUDA 流和迭代重建。CUDA 用例在没有 CUDA 设备时跳过。自动测试位于 `tests/`，`unit_test/` 中是历史演示与外部库对比脚本，部分需要扫描数据、图形环境或 ASTRA/ODL。

增加原生算子时，在 `src/tactomo/ct/kernels/` 中放置 `.cu` 源码，使用 `_portability.h` 的编译宏，以同签名导出 CPU 和 CUDA 算子。在 Python 算子层提供形状推导、设备实现和对应转置，用 `torch.library.opcheck` 验证注册约定。原生执行层会核对指针与标量参数。修改离散投影的采样或插值后，同时验证离散转置的内积关系。

CUDA 基准应分别记录冷启动和充分预热后的耗时，预热后报告值使用同步计时。使用[对比脚本](../benchmark_results/compare_backends.py)比较旧版时，分别启动 Python 进程，保证设备、几何、输入及 PyTorch 环境一致。

## FDK 数值基线

独立对照使用解析生成的三球线积分。TacTomo 和 ASTRA 读取同一份投影，直接比较原始重建值。对照包括居中探测器和 U/V 偏移探测器，也验证了 CPU 输入和输出的 CUDA 分块重建。先按安装说明准备 TacTomo CUDA 环境，再安装基准所需的 ASTRA。[ASTRA FDK 文档](https://astra-toolbox.com/docs/algs/FDK_CUDA.html)

```bash
python -m pip install astra-toolbox==2.5.0
python benchmark_results/compare_fdk_astra.py
```

在 NVIDIA L40、PyTorch 2.9.1+cu128 和 ASTRA 2.5.0 上，体积为 64×56×48，探测器为 120×88，采集一圈 180 个视角。相对 L2 误差以参照体积的 L2 范数为分母。

| 探测器 U/V 偏移 | TacTomo 对 ASTRA | 分块对完整重建 | 三球核心最大衰减偏差 |
| --- | ---: | ---: | ---: |
| (0, 0) mm | 0.0497% | 4.32×10⁻⁷ | 0.3665% |
| (2.4, −1.8) mm | 0.0532% | 4.25×10⁻⁷ | 0.3665% |

实测对照使用公开的圆柱样品 CBCT 扫描，隔帧取 180 个视角，将 350×350 的测量强度做 2×2 合并后转为线积分，按发布者记录的距离和像素间距重建 128³ 体积。TacTomo 对 ASTRA 的相对 L2 误差是 **2.15%（全体积）**和 **0.31%（中心半径 30 mm 的圆柱内）**，TacTomo 分块和完整结果在该用例中逐元素相等。[采集数据与参数](https://github.com/thmspllgr/CBCT-Reconstruction/tree/530e74944a28c030ebfc10ea18983dca8609af6f)

```bash
git clone https://github.com/thmspllgr/CBCT-Reconstruction.git
git -C CBCT-Reconstruction checkout --detach 530e74944a28c030ebfc10ea18983dca8609af6f
python -m pip install pillow
python benchmark_results/compare_fdk_astra.py --measured-dir CBCT-Reconstruction/data/360
```

该对照沿用发布者的空气参考估计，两套实现共享同一份输入和几何。结果衡量重建实现之间的差异。定量衰减标定仍需有独立参考值的扫描体模。

新增模态的目录与验收条件见[架构说明](ARCHITECTURE.md)。
