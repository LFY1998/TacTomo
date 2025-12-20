# ConeBeam FDK 性能优化开发记

> 2025-12-19 重构提示：核心代码已拆分为包 `tactomo`（src 布局：`src/tactomo/`）；旧单文件实现保存在 `legacy/Simulator_legacy_single_file.py`（仅供参考）。
> 本文中提到的脚本 `test_conebeam_recon.py` 位于 `unit_test/test_conebeam_recon.py`。

## 背景
项目中 ConeBeam FDK 的典型规模约为：`A≈72, U=V≈344, volume≈576×576×576`（数量级与 `test_conebeam_recon.py` 接近）。该规模下，性能瓶颈与显存峰值都非常敏感。本记录涵盖一次面向“不 OOM”前提下尽量提升重建速度的改进。

## 旧实现的核心问题（简述）
- CPU↔GPU 往返拷贝成为主耗时（projection/volume 频繁 to/from numpy）。
- 分块流程每块 new/destroy Taichi field/SNodeTree，开销大且易碎片。
- 缓存 key 设计导致“想复用”和“避 OOM”互相冲突，缓存无限增长或性能极差。
- 后向核未充分利用圆轨迹+平板几何的闭式映射，存在不必要的 sqrt/sin/cos 与除法。
- 频繁 `torch.cuda.empty_cache()` 使得 caching allocator 失效，反而拖慢。

## 新框架做了什么（旧文档保留）
保持“torch CUDA 张量直连 Taichi ndarray”，预存 sin/cos、闭式几何映射、关闭全局 field 缓存、减少 empty_cache 等（详见旧内容）。

## 新增、修订的优化点（2025-12）
- **新 Taichi kernel：支持一次性写入和 Z-slab 取块**
  - `conebeam_backward_set_kernel` / `conebeam_backward_kernel`：对同一 volume 一次性写入或累加，适用于全角/分角度累加。
  - `conebeam_backward_set_zslab_kernel` / `conebeam_backward_zslab_kernel`：按 Z 取块写入/累加 volume，支撑显存不足时的 Z-slab 回退，保证全局 Z 坐标正确。
- **FDK 无梯度后向增强 OOM 回退**
  - 优先在目标 CUDA 设备上分配完整 volume；失败则切 Z 片在 GPU 重建、CPU 存放，projection 可按角度流式搬运。
  - 动态估算可用显存 `free + max(0, reserved - allocated)` 决定角度/Z 取块，首块用 set-kernel，后续用 add-kernel 累加。
  - 可能返回 CPU volume（`force_output_device=cpu`），并通过 `warnings.warn` 明示已触发 OOM 回退。
- **设备参数正规化**
  - `self.device` 无论是字符串还是 `torch.device`，统一解析成 `device_obj`，显存查询使用 `dev_for_mem`（若无 index 则传 None 给 `mem_get_info`），彻底消除 `ValueError: got: cuda`。
- **内核微优化：倒数替代多次除法**
  - forward/backward 内预先计算 `inv_step_size`、`inv_voxel_size`、`inv_det_spacing` 等，内核用乘法替代重复除法，降低 ALU 压力（数值行为不变）。
- **滤波环节减少峰值：改用 rFFT**
  - Parallel/Fan/FDK 滤波统一改为 `rfft/irfft`，频域乘法用原地 `mul_`，降低复数频谱与临时张量开销。

## 为什么现在更稳、更快（简述）
- 减少峰值显存：输入 projection 不再额外复制，volume 仅一份，Z-slab/角度分块按可用显存自适应。
- 回退路径可控：GPU OOM 时有明确的 Z-slab + 角度流式策略，且允许返回 CPU 结果。
- 计算内核更轻：闭式映射 + 倒数乘法，减少不必要的除法与三角函数调用。

## 后续可继续优化的方向（可选）
- 角度维流式 FDK（滤波后立刻 backproject 累加，避免存完整滤波后的投影）。
- 增加 ConeBeam/FDK 的数值回归测试（小规模 phantom 的 L2 阈值）。
