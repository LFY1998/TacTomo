# 组合线性算子

`tactomo.operators` 将带有匹配伴随的成像系统与固定采样、增益或自定义线性模块串联。结果仍是 `TensorLinearSystem`，可以直接调用、求伴随、反向传播或交给 [CGLS](SOLVERS.md) 重建。

## 对预测和实测使用相同的采样

下面用完整扇束投影模拟一组已采集数据。训练时只选取部分视角，并让第 5 号视角重复参与两次。实际使用时，将 `full` 替换成同一几何下、相同轴序的线积分。

```python
import torch
from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FanBeamGeometry
from tactomo.operators import select_measurements, weight_measurements
from tactomo.solvers import cgls

scanner = CTSimulator(
    FanBeamGeometry((24, 32), 40, 64, 80.0, 40.0),
    layout="HW", execution=ExecutionConfig(device="cpu", differentiable=True),
)
reference = torch.zeros(24, 32, device=scanner.device)
reference[4:12, 9:22] = 1
full = scanner(reference)

views = select_measurements(scanner, [5, 7, 5, 15, 21, 32], axis="A")
gains = torch.linspace(0.5, 1.0, 64, device=scanner.device)
model = weight_measurements(views, gains)
observed = model.transform_measurements(full)
torch.testing.assert_close(observed, full[[5, 7, 5, 15, 21, 32]] * gains)

estimate = cgls(model, observed, max_iterations=5, regularization=0.01)
assert estimate.shape == reference.shape
loss = (model(estimate) - observed).square().mean()
```

将 `device` 改为 `"cuda"` 可在 GPU 上计算。索引和增益在构造时复制到计算设备并固定，后续修改原数组不会改变该采集。原始系统是组合模块的子模块，可以通过 `model.source` 访问。调用 `model.to(device)` 会一起移动原始系统和已保存的采样、增益。

- `model(image)` 计算有序采样并施加增益后的预测。
- `model.transform_measurements(full)` 对原始系统的完整测量施加同一组后续操作。已经按上述顺序采集并乘过增益的数据可直接用作 `observed`。
- `model.adjoint(residual)` 按相反次序施加增益的共轭、散射累加和扫描仪伴随。重复位置的贡献相加。

## 选轴和加权

`select_measurements(system, indices, *, axis=None)` 接受一维非空整数序列、NumPy 数组或 Torch 张量。索引从零开始，保留传入的顺序和重复项。轴名区分大小写，必须是 `system.measurement_spec.sample_axes` 中的一个字符。

| 原测量布局 | 选择方式 | 结果布局 |
| --- | --- | --- |
| CT `BCAU` | `axis="A"` 选视角 | `BCAU`，A 的长度为索引数 |
| 多线圈 MRI `BCKN` | `axis="K"` 选线圈 | `BCKN`，K 的长度为索引数 |
| CT `BCAU` | 省略 `axis`，索引为 `a * n_detectors + u` | `BCN`，N 的长度为索引数 |
| OCT `XK` | 省略 `axis`，每条扫描线取同一组波数 | `XN` |

省略轴名时，按最后一维变化最快的次序展平单次测量。各批次轴保留独立性。如果自定义批次轴已使用 `N`，新轴自动选择空闲字母，可从 `measurement_layout` 读取。

将选轴紧接在扫描仪后，CT 的 `A` 轴和非笛卡尔 MRI 的 `N` 轴可直接计算所选部分。NUFFT 仍需要过采样傅里叶网格。其他情况默认先仿真再选取，伴随需回填原测量网格。注册模块钩子时保留常规调用路径。

`weight_measurements(system, weights)` 接受能广播到单次测量形状的有限 NumPy 数组或 Torch 张量。各批次共享一组增益。复数系统可用复增益，实数系统支持有符号实增益。零增益会屏蔽对应的 NaN。支持双精度的系统遇到双精度增益时会提升计算精度。

增益 `g` 同时作用在预测和观测上，最小二乘的系数为 `|g|²`。若已有非负方差倒数权重 `w`，可直接调用 `cgls(views, selected_data, weights=w)`。也可以对 `views` 调用 `weight_measurements(views, w.sqrt())` 并通过 `transform_measurements(full)` 处理原始观测。两种方法选用一种即可。

## 接入自定义线性模块

`compose(first, second, *others)` 按传入次序执行。下例接着上面的 `views`，将每两个相邻探测器的线积分取平均。平均算子的伴随把每个值的一半分配给两个输入单元。

```python
from dataclasses import replace
from tactomo import TensorLinearSystem
from tactomo.operators import compose

class DetectorAverage(TensorLinearSystem):
    layout = measurement_layout = "AU"
    image_shape = (6, 64)
    measurement_shape = (6, 32)

    def __init__(self, execution):
        super().__init__()
        self._execution = execution
        self.register_buffer("placement", torch.empty(0, device=execution.resolve_device()))

    @property
    def device(self):
        return self.placement.device

    @property
    def execution(self):
        return replace(self._execution, device=self.device)

    def simulate(self, image):
        x, device = self.prepare_input(image)
        return x.unflatten(-1, (32, 2)).mean(-1).to(device)

    def adjoint(self, measurements):
        y, device = self.prepare_input(measurements, measurement=True)
        return (y.repeat_interleave(2, dim=-1) / 2).to(device)

binned = compose(views, DetectorAverage(views.execution))
torch.testing.assert_close(binned(reference), binned.transform_measurements(full))
```

组合时检查相邻模块的测量与输入声明，包括轴名、顺序、固定形状和实数或复数域。还需使用同一设备、相同的 `differentiable` 设置和 `output="torch"`。物理单位、坐标原点和标定由调用方核对。嵌套组合按调用顺序展开，`transform_measurements` 始终从第一个系统的原始测量开始。
