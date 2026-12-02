# 公共可视化与指标

安装绘图依赖后即可在脚本、Notebook 和无界面环境里使用相同接口。

```bash
pip install -e '.[viz]'
```

| 工具 | 输入与结果 |
| --- | --- |
| `plot_images(images)` | 选好的单张或多张 2D 图像，对比图像使用共享显示范围 |
| `plot_slices(volume, axes=(0, 1, 2), indices=None)` | 一个 3D 体，按指定轴取切片，默认每轴取中心 |
| `plot_comparison(reference, estimate)` | 同形 2D 图像，显示参考、估计与绝对误差 |
| `rmse(reference, estimate)` | 同形数组的均方根误差，复数使用复值差的幅度 |
| `psnr(reference, estimate, data_range=...)` | 使用显式强度范围的 PSNR |

调用绘图前自行选择批次和通道。MRI 的复数输入须显式选 `component="magnitude"`、`"phase"`、`"log_magnitude"`、`"real"` 或 `"imag"`。`plot_comparison` 的误差为原始数值差的幅度，显示组件只控制左侧两张图。绘图函数返回 Matplotlib Figure，由调用者展示或保存。

```python
from tactomo.tools import plot_comparison, plot_slices, psnr, rmse

# 对 BCHW 数据显式取出第一个样本和通道
fig = plot_comparison(reference[0, 0], prediction[0, 0])
fig.savefig("comparison.png", dpi=150)

# 从 (X,Y,Z) 体数据选择三个中心切片
volume_fig = plot_slices(volume)
error = rmse(reference, prediction)
score = psnr(reference, prediction, data_range=1.0)
```
