# ConeBeam FDK 重建性能优化开发记录

## 背景
项目中 ConeBeam FDK 的典型规模约为：`A≈472, U=V≈1344, volume≈(576,576,576)`（数量级与 `test_conebeam_recon.py` 接近）。该规模下，性能瓶颈与显存峰值都非常敏感。

本文记录一次针对 ConeBeam（主要是 FDK）的重构：目标是在 **不 OOM** 的前提下尽可能提高重建速度。

## 旧实现为什么慢
旧版 ConeBeam 的无梯度重建/后向投影路径存在几个“结构性慢点”：

1. **CPU↔GPU 往返拷贝成为主耗时**
   - `backward_project` 在无梯度分支会把 `projection` 先 `cpu().numpy()`，再在 chunk 内 `from_numpy/to_numpy`。
   - 对于 (A,U,V)≈(472,1344,1344) 的投影和 (576^3) 的体数据，单次 D2H/H2D 就是数 GB 级传输，远超一次 kernel 计算的收益，导致整体被 PCIe/拷贝拖慢。

2. **分块框架每个 chunk 反复 new/destroy Taichi field/SNodeTree**
   - `_backward_no_grad_chunked` 每个角度块都会创建 3 个 field（projection/volume/angles）并 `FieldsBuilder.finalize()`，随后再 `destroy()`。
   - 这种“按 chunk 初始化 Taichi 数据结构”的开销在大规模任务下非常显著，且会造成显存/内存碎片化风险。

3. **缓存策略的 key 设计使“想复用”与“避免 OOM”互相矛盾**
   - 旧版为了避免冲突，chunk 中通过时间戳构造 `unique_key`，这会导致：
     - 一旦开启缓存，key 永远不重复，缓存会无限增长，最终 OOM；
     - 关闭缓存又会回到每 chunk 反复构建/销毁，性能很差。
   - 本质问题是：缓存粒度/生命周期没有绑定到“单次重建任务”或“单个 projector 实例”，而是混在全局里，缺少可控的释放点。

4. **后向投影核函数计算量偏大**
   - 旧核在每 voxel×angle 内做了“射线方向 + 与探测器平面求交 + 距离计算”等通用流程（包含大量 `sqrt/sin/cos`）。
   - 对圆轨迹 + 平板探测器几何而言，这些步骤可用闭式映射化简，旧实现等价但不够快。

5. **频繁 `torch.cuda.empty_cache()` 会明显降速**
   - 为了“看起来更不容易 OOM”，旧逻辑在多个位置主动 `empty_cache()`，这会强制释放 PyTorch caching allocator 的缓存，增加后续重新分配成本，吞吐显著下降。

## 旧实现的核心问题（总结）
旧框架的核心矛盾是：

- **为了不 OOM**：禁用缓存、分块、手动清理；
- **为了性能**：需要复用（fields/angles/cos-sin/中间缓冲）并减少拷贝；

但旧框架的复用机制依赖全局缓存 + 不稳定 key（时间戳），导致复用不可控；同时数据流把大张量频繁拉回 CPU，性能被结构性锁死。

## 新架构做了什么（关键改动）
本次重构把 ConeBeam 的常用路径改为“torch CUDA 张量直连 Taichi ndarray”，并配合闭式几何与预计算：

1. **用 `ti.ndarray` 直连 torch CUDA Tensor（避免 field/FieldsBuilder）**
   - 新增 ndarray 版本 kernel：
     - `conebeam_backward_add_fast_ndarray`（后向投影，直接累加到输出 volume）
     - `conebeam_forward_ndarray_step_kernel` / `conebeam_forward_ndarray_joseph_kernel`（前向投影）
   - 常用的无梯度后向投影路径改为：
     - 输入投影保持在 GPU（不再 `cpu().numpy()`）
     - 输出 volume 在 GPU 直接累计（不再每 chunk `to_numpy()` 累加）

2. **后向投影采用闭式几何映射**
   - 使用旋转坐标系下的闭式关系：
     - `U = SOD + Xr`，`s = SID / U`
     - `u_phys = Yr * s`，`v_phys = z * s`
     - 权重 `w = s^2`
   - 避免“射线-平面求交”、避免 `sqrt(ray_length)` 等无必要计算。

3. **预存 `cos/sin`，减少 kernel 内三角函数**
   - `ProjectionOperator` 初始化时缓存 `angles_cos/angles_sin`（放在同一 device 上），kernel 内直接读取。

4. **缓存策略收敛：ConeBeam 默认禁用 Taichi field 全局缓存**
   - ConeBeam 主路径不再依赖 taichi field 缓存；全局缓存主要服务 2D（Parallel/Fan）小 field 的复用。

5. **将 `empty_cache()` 变为可选开关**
   - `FDKFilter` 增加 `aggressive_cuda_cache_clear=False`（默认关闭），避免为“显存看起来更干净”牺牲吞吐。

## 为什么现在能直接重建且更不容易 OOM
1. **显存峰值更低：避免“同尺寸额外拷贝”**
   - 旧版最大风险来自：`projection` 的多份拷贝（torch->numpy、chunk->field、field->numpy）以及 `volume` 的反复 CPU/GPU 往返。
   - 新版后向投影在 GPU 上只额外分配一份输出 `volume`（以及很小的 `cos/sin`）；输入 `projection` 不复制，直接作为只读 ndarray 使用。

2. **不再“缓存越跑越大”**
   - 旧版若开启缓存，时间戳 key 导致缓存永远不命中、只增长不释放，最终 OOM。
   - 新版 ConeBeam 主路径不使用 field 缓存；即使存在 fallback，`set_cache_mode` 也不会重复触发全量清理导致性能抖动。

3. **不再每 chunk 重建 Taichi 数据结构**
   - 旧版每 chunk `FieldsBuilder.finalize()` / `destroy()` 既慢又容易造成碎片化。
   - 新版 ndarray 直连路径完全绕开此问题。

4. **FDK 滤波本身已是“按 V 维流式/分块”的（控制 FFT 临时峰值）**
   - `FDKFilter` 的 V 维分块策略用于控制 FFT 临时张量峰值；新版后向投影不再引入额外的同规模中间体，整体更稳定。

## 使用建议（避免误用导致退化）
- 建议在 **torch+CUDA** 环境下跑 ConeBeam FDK：该路径会优先走 ndarray 直连；若直连失败会自动回退到旧的 field 逻辑（会更慢）。
- 如果你更关注速度而不是“显存看起来更干净”，请保持 `FDKFilter(aggressive_cuda_cache_clear=False)`（默认就是 False）。

## 后续可继续优化的方向（可选）
- 角度维流式 FDK（滤波后立刻 backproject 累加、避免存完整滤波投影）可进一步降低峰值显存。
- 为 ConeBeam/FDK 增加简单的数值回归测试（例如小规模 phantom 的 L2 误差阈值）以便未来重构更安心。
