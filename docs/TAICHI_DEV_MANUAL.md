# Taichi 开发手册（CTSimulator 实战版）

> 2025-12-19 重构提示：核心代码已拆分为包 `tactomo`（src 布局：`src/tactomo/`）；旧单文件实现保存在 `legacy/Simulator_legacy_single_file.py`（仅供参考）。
> 本文中出现的 `Simulator.py`/“旧实现”多指重构前的单文件版本，其结论仍适用于当前的 `src/tactomo/kernels/*` + `src/tactomo/ops/*` + `src/tactomo/components/*` 分层架构。

> 目标：为后续新算子/新计算框架提供一套“选型清晰、性能可控、显存可控、可调试”的 Taichi 开发规范。  
> 关键词：`ti.field` / `ti.ndarray` / `ti.types.ndarray`（ndarray kernel）/ torch 直连 / 分块 / 缓存生命周期。

## 0. 痛点复盘（本项目踩过的坑）
- **慢**：把 torch CUDA Tensor 拉回 `cpu().numpy()`，再 `from_numpy/to_numpy` 往返；PCIe/拷贝远大于 kernel 计算。
- **慢**：按 chunk/trunk 反复 `FieldsBuilder.finalize()` + `destroy()`；SNodeTree 初始化/销毁成本在大规模循环中被放大。
- **OOM**：field 缓存 key 设计不当（例如时间戳 unique key）导致“缓存永远命不中，只增不减”。
- **抖动**：频繁 `torch.cuda.empty_cache()` 强制清 PyTorch allocator 缓存，后续又要重分配，吞吐明显下降。
- **不稳定**：多线程环境（例如 autograd/backward 或 dataloader worker）并发触发 Taichi kernel，可能出现线程安全/上下文问题。

## 1. 快速选型：什么时候用什么

### 1.1 决策表（优先级从上到下）
| 需求/约束 | 推荐方案 | 关键理由 |
|---|---|---|
| 输入/输出主要是 **torch Tensor（CUDA）**，算子是“纯计算映射/累加” | **ndarray kernel：`ti.types.ndarray` 直连 torch** | 避免 field 初始化与隐式缓存；避免 CPU 往返拷贝；更容易做分块与显存控制 |
| 需要 **Taichi Tape 自动微分**（`ti.ad.Tape` / `needs_grad`）在 Taichi 内闭环 | **`ti.field` + field kernel** | Tape 体系主要围绕 field 设计；ndarray 不适合走 Taichi AD |
| 需要 **稀疏/动态数据结构**（pointer/bitmasked/dynamic）、粒子列表、占用图 | **`ti.field`（稀疏 SNode）** | ndarray 无法表达/优化稀疏存储 |
| 需要 Taichi 侧长期驻留状态（多步迭代，完全在 Taichi 内推进） | **`ti.field`（一次分配，多次复用）** | 减少 Python/外部框架参与，适合长迭代内循环 |
| 需要 **运行时可变 shape**，但仍希望 Taichi 管理一块密集内存 | **`ti.ndarray`（容器）+ `ti.types.ndarray`（参数）** | 比 field 更“数组化”，又比外部 torch/np 更可控；但功能弱于 field |
| 需要兼容 **numpy/CPU-only**（无 torch/GPU） | **`ti.types.ndarray` + numpy（`arch=ti.cpu`）或纯 numpy** | 保持可用性；性能上限由 CPU 决定 |

### 1.2 一句话规则（强约束）
- **torch 为主的数据流：优先 `ti.types.ndarray`**；除非你明确需要 field 的稀疏/Tape/持久化能力。
- **field 只做“长期资产”**（一次分配、多次复用），不要把 field 当“每个 chunk 的临时 buffer”。
- **显存预算优先**：先决定分块策略，再决定 kernel 写法；不要靠“事后清缓存”赌运气。

## 2. 三种开发路线（框架级别）

### 路线 A：Torch-centric（推荐默认）
适用：算子嵌入 torch 训练/迭代重建；输入输出都在 torch Tensor 上；GPU 吞吐优先。
- 数据：torch Tensor（CUDA）为权威数据源。
- kernel：`@ti.kernel` 参数用 `ti.types.ndarray` 直接读写 torch Tensor。
- 反向：用 `torch.autograd.Function` 包一层，forward/backward 都调用 ndarray kernels。
- 显存：中间结果尽量不落地（能流式就流式）；必要时按维度分块（例如按角度/按 V/按 batch）。

### 路线 B：Taichi-native（field-centric）
适用：稀疏结构、Tape AD、或主要迭代都在 Taichi 内完成（外部框架只是驱动）。
- 数据：`ti.field`（必要时稀疏 SNode）。
- kernel：读写 field；只在边界做一次 I/O（to/from torch/np）。
- 复用：field 生命周期与“算子实例/任务实例”绑定，避免全局缓存失控。

### 路线 C：Hybrid（兼容性优先）
适用：既要 torch+GPU 高性能，也要 CPU/numpy 环境可跑。
- 主路径：Torch-centric ndarray kernels。
- fallback：CPU 或特殊环境下切换到 field 或纯 numpy（但要明确告诉用户“更慢”）。

## 3. `ti.field` 使用规范（用就要用对）
- **一次分配，多次复用**：把 field 分配放在算子/类的 `__init__` 或显式 `build()`，不要放在每次调用里。
- **shape 策略**：
  - shape 固定：直接固定分配。
  - shape 变化：优先“按最大上界分配 + 传入有效范围”；不要频繁 destroy/recreate。
- **缓存策略**（避免 OOM 的硬规则）：
  - 缓存必须有清晰生命周期：绑定到对象实例，提供 `close()/release()`；不要做“全局无界缓存”。
  - 缓存 key 必须稳定可复用：禁止用时间戳/uuid 作为 key（会导致只增不减）。
  - 大对象缓存要有上限：LRU/容量上限/显式释放点三选一（至少一个）。

## 4. ndarray kernel（`ti.types.ndarray`）使用规范（高性能主路）
- **适用边界**：把 Taichi 当“高性能算子后端”，数据仍由 torch/np 持有；Taichi 不承担大缓存生命周期。
- **输入输出要求**：
  - dtype/ndim 固定（尽量全程 `float32`），避免频繁触发多份编译/分支路径。
  - 内存布局尽量 contiguous；torch 侧调用前 `contiguous()`。
- **避免隐藏拷贝**：
  - 热路径禁止 `cpu().numpy()`、禁止反复 `from_numpy/to_numpy`。
  - 需要分块时：分块切片在 torch 侧做，kernel 只处理当前块并写入输出块。
- **典型模板**
  - kernel：输入/输出都作为参数传入（不要在 kernel 内分配大数组）。
  - wrapper：负责 `contiguous()`、dtype 对齐、输出预分配、同步计时。

```python
@ti.kernel
def op(out: ti.types.ndarray(dtype=ti.f32, ndim=2),
       x: ti.types.ndarray(dtype=ti.f32, ndim=2)):
    for i, j in ti.ndrange(out.shape[0], out.shape[1]):
        out[i, j] = x[i, j] * 2.0

def op_torch(x: "torch.Tensor") -> "torch.Tensor":
    x = x.contiguous()
    out = torch.empty_like(x)
    op(out, x)
    return out
```

- **需要 torch autograd**：按数学推导分别实现 `forward kernel` 与 `backward kernel`，用 `torch.autograd.Function` 在 backward 里调用后者（避免在 ctx 里塞大张量）。

## 5. 性能关键点（算子层）
- **减少三角函数/开方**：能预计算就预计算（`sin/cos`、角度步长、几何常量），kernel 内只做查表或线性运算。
- **闭式几何映射优先**：对标准几何（圆轨迹+平板探测器）尽量用闭式投影/反投影映射替代“通用求交流程”。
- **减少分支与发散**：把裁剪/越界判断前移并合并；尽量让同一 warp 走同路径。
- **写入冲突要正视**：体素累加类算子往往需要 `atomic_add`，这会成为瓶颈；必要时考虑：
  - 更换并行策略（voxel-driven vs ray-driven）。
  - 分块/分区减少原子冲突（例如按角度块累加）。
- **计时要同步**：GPU 上 benchmark 前后加 `ti.sync()` / `torch.cuda.synchronize()`，否则时间不准。

## 6. 显存与 OOM 规约（框架层）
- **先算账，再写代码**：明确每个张量的形状与 dtype，估算峰值显存（含临时 buffer/FFT/workspace）。
- **流式分块优先级**（从高到低）：
  1) 角度维流式（A 分块）  
  2) 探测器 V/U 分块（FDK/FFT 常见）  
  3) 体素 Z/Y/X 分块（最后手段，往往更复杂）
- **避免“清缓存救火”**：
  - 不要在循环里频繁 `torch.cuda.empty_cache()`；需要时做成可选开关，并明确其性能代价。
- **显式的释放点**：长期任务结束后，释放大 tensor 引用（`del`）再视情况 `empty_cache()`；不要在每个 chunk 清。

## 7. 并发与线程（稳定性）
- **保守策略**：默认认为 Taichi kernel 调用在多线程下可能出问题（不同版本/后端差异很大）。
- **工程解法**：在算子入口加全局锁串行化 Taichi 调用；或要求“主线程调用”并在文档中写清楚。
- **注意**：torch 的 autograd/backward 可能在不同线程触发自定义 Function，务必验证你的调用路径。

## 8. 正确性与回归（必须做）
- **先做小尺寸 reference**：用 numpy/torch 写一个慢但可信的参考实现（或用 ODL/ASTRA 作为对照）。
- **数值等价标准**：给出 L2/相对误差阈值；明确 float32 下允许的误差范围。
- **回归测试**：每个新算子至少覆盖：
  - CPU vs GPU（如果支持）
  - ndarray 路径 vs fallback 路径
  - 多个随机种子/多个几何参数组合

## 9. 反模式清单（看到就该改）
- 每个 chunk/trunk 里 new/destroy `ti.field` 或 `FieldsBuilder.finalize()`。
- 为“复用”引入无界全局缓存，且没有清晰释放点/容量上限。
- 在热路径中做 `torch Tensor -> cpu numpy -> taichi -> numpy -> torch` 往返。
- 在循环中无脑 `torch.cuda.empty_cache()`。
- kernel 内重复算 `sin/cos/sqrt`，不做预计算。
- 计时不做 `sync`，导致 benchmark 失真。

## 10. 建议的交付物（新算子落地 checklist）
- `op.py`：Python wrapper（I/O 归一化、dtype/contiguous、分块策略、fallback）。
- `op_kernels.py`：Taichi kernels（ndarray 主路径 + 必要时 field 版本）。
- `test_op.py`：小尺寸数值回归（reference 对照 + 误差阈值）。
- `benchmark_op.py`：吞吐与峰值显存记录（固定输入规模，固定同步计时方式）。
