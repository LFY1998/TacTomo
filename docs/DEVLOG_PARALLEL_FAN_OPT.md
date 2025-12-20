# Parallel/FanBeam 投影算子性能优化开发记录

> 2025-12-19 重构提示：核心代码已拆分为包 `tactomo`（src 布局：`src/tactomo/`）；旧单文件实现保存在 `legacy/Simulator_legacy_single_file.py`（仅供参考）。
> 本文中的“旧文件名/旧函数名”可在 `src/tactomo/kernels/*`、`src/tactomo/components/projectors.py`、`src/tactomo/ops/*` 中找到对应实现（部分 step kernel 路径已移除，仅保留 Joseph 路径）。

## 背景
在迭代重建（例如 SART/OSEM/ADMM）中，平行束/扇形束的 `forward + backward` 会被高频调用。旧路径虽然能跑通，但在 **torch+CUDA** 的典型工作流下，主要耗时往往不是 kernel 本身，而是数据搬运与 Taichi field 的管理开销。

本记录总结一次针对 **ParallelBeam / FanBeam** 的无梯度路径重构：目标是在 **计算等价** 的前提下尽量提升吞吐，同时保持显存稳定，不引入 OOM 风险。

## 旧实现慢的核心原因（Parallel/Fan）
1. **依赖 `ti.field` 的复用/初始化路径仍有不小开销**
   - 即使开启缓存，首次创建 `ti.field`/SNodeTree 仍会触发明显初始化成本；
   - 在多种尺寸/多实例并存时，缓存管理复杂，容易出现“要么不清导致显存上涨、要么清了导致频繁重建”的两难。

2. **kernel 内部重复三角函数计算**
   - 旧核多处在 `angle_idx × det_idx` 或 `angle_idx × pixel` 的双重循环内计算 `sin/cos`，在大角度数场景下会放大开销。

3. **FanBeam 后向投影存在可化简的通用求交流程**
   - 旧实现（或更通用版本）通常会显式构造射线并与探测器求交（含 `sqrt`/归一化等），对于“圆轨迹 + 平板探测器”的标准扇束几何，这些步骤可以用闭式映射等价替换。

## 新实现做了什么

### 1) torch CUDA Tensor ↔ Taichi `ti.ndarray` 直连（主加速点）
在 `Simulator.py` 中新增并接入 Parallel/Fan 的 ndarray kernel：

- Parallel：
  - `parallel_forward_step_kernel`
  - `parallel_forward_joseph_kernel`
  - `parallel_backward_kernel`
- Fan：
  - `fanbeam_forward_step_kernel`
  - `fanbeam_forward_joseph_kernel`
  - `fanbeam_backward_kernel`

对应在 `ParallelBeamProjector._forward_no_grad/_backward_no_grad` 与 `FanBeamProjector._forward_no_grad/_backward_no_grad` 中加入：

- 主路径统一走 `ti.types.ndarray` 直连（torch CUDA/CPU 都可用；CUDA 下收益最大）；
- 不再维护/依赖 `ti.field` 路径与 field 缓存，避免生命周期与 OOM 风险。

这样可避免：
- 额外的 `ti.field` 分配与 SNodeTree 初始化；
- 不必要的 CPU 往返拷贝（尤其是 torch+CUDA 工作流）。

### 2) 预存 `cos/sin` 并在 kernel 内直接读取
在 `ProjectionOperator` 初始化时统一缓存：
- `angles_cos`
- `angles_sin`

ndarray kernels 直接使用 `cos_angles/sin_angles`，避免每次循环调用 `ti.sin/ti.cos`。

### 3) FanBeam 后向投影闭式映射（等价化简）
将 FanBeam 的 backprojection 改为与 ConeBeam 类似的闭式映射（2D 版本）：

- 旋转坐标系（Xr 径向，Yr 切向）：
  - `Xr = x*cos(a) + y*sin(a)`
  - `Yr = -x*sin(a) + y*cos(a)`
- 透视缩放：
  - `U = SOD + Xr`
  - `s = SID / U`，其中 `SID = SOD + ODD`
- 探测器坐标：
  - `u_phys = Yr * s`
  - `det_pos = (u_phys - det_offset)/det_spacing + det_center`
- 权重（与发散束几何一致）：
  - `w = s^2`

该映射等价于“从源点到像素点的射线与探测器平面求交”，但避免显式求交/归一化流程，减少 `sqrt` 等开销。

### 4) 角度归一化/常量缓存
在 `ProjectionOperator` 中缓存：
- `self._angle_increment = (angles[-1]-angles[0])/(n-1)`
- `self._angle_increment_divergent = self._angle_increment / magnification`（Fan/Cone），其中 `magnification = SID/SOD`

Parallel/Fan 的 ndarray backprojection 直接使用缓存的角度归一化系数，避免在高频调用中反复构造 `geometry.angles`。

## 为什么现在更快且不容易 OOM
1. **更快**
   - 主路径不再反复触发 `ti.field`/SNodeTree 的初始化与管理；
   - 去掉 kernel 内高频 `sin/cos`；
   - FanBeam backward 用闭式映射替代通用求交流程。

2. **更不容易 OOM**
   - ndarray 直连路径不引入“同尺寸额外拷贝”（输入输出都在 torch CUDA Tensor 内完成）；
   - 避免因 field 缓存策略不当造成的显存累积（主路径不再依赖 field 缓存）。

## 使用建议
- 在 **torch+CUDA** 工作流下：默认走 `ti.types.ndarray` 直连路径（更快、更稳）。
- 在 CPU 环境：仍可运行（Taichi `arch=ti.cpu`），但速度受限于 CPU。
- 若遇到 Taichi/PyTorch 互操作问题：建议检查版本匹配；该路径不提供 `ti.field` fallback。
