# 架构说明（tactomo 分层设计）

## 1. 目标与原则

编码风格：

- **低耦合高内聚**：几何只管几何、kernel 只管计算、接口只管调度
- **分层清晰**：上层依赖下层抽象，下层不反向依赖上层
- **可扩展**：新增几何/算子/重建算法时，尽量做到“增量开发、局部改动”
- **对用户友好**：默认入口统一在 `CTSimulator`（Facade），并在 `tactomo/__init__.py` 暴露常用 API

## 2. 目录结构与职责

```
src/tactomo/
  __init__.py                # 对外导出稳定 API
  types.py                   # Enum / 类型别名（尽量叶子节点）
  constants.py               # 常量（PI/INF 等）
  taichi_runtime.py          # Taichi 初始化（幂等）

  config/
    reconstruction.py        # FBPConfig/FDKConfig/OSSARTConfig（纯数据对象）

  geometry/
    base.py                  # CTGeometry 抽象基类
    parallel.py              # ParallelBeamGeometry
    fan.py                   # FanBeamGeometry
    cone.py                  # ConeBeamGeometry
    validator.py             # SamplingValidator（几何采样诊断）

  kernels/                   # 最底层：Taichi kernel（不依赖 torch）
    common.py                # 插值、Joseph 积分等通用 @ti.func
    parallel.py              # 平行束 kernels
    fan.py                   # 扇束 kernels
    cone.py                  # 锥束 kernels

  ops/                       # torch.autograd.Function（桥接层）
    parallel_ops.py
    fan_ops.py

  components/                # 面向张量的可复用组件
    projectors.py            # Projector（调用 ops/kernels，负责 I/O 归一化）
    filters.py               # Ramp/FDK/Parker 等滤波/权重
    utils.py                 # TensorUtils / TaichiMainThreadExecutor / TaichiFieldManager(legacy)

  reconstruction/            # 重建算法层
    base.py                  # ReconstructionAlgorithm
    analytical.py            # FBP/FDK
    iterative.py             # OS-SART（Parallel/Fan；Cone 暂不支持）

  simulator.py               # CTSimulator（Facade 组装入口）
```

## 3. 依赖方向（硬规则）

建议遵循如下依赖方向（上层可以依赖下层，下层不能依赖上层）：

```
simulator
  └─ reconstruction, components
      ├─ ops (仅在需要 autograd 时)
      ├─ filters
      ├─ geometry
      └─ kernels
           ├─ constants
           └─ taichi_runtime
types/config/constants 作为底层公共模块，被上层引用
```

这样可以显著降低拆分后最常见的问题：**循环引用**。

## 4. Taichi 初始化策略（幂等）

Taichi 的 `ti.init()` 不是可重入的；多次初始化会导致异常。

本项目在 `src/tactomo/taichi_runtime.py` 中提供：

- `ensure_taichi_initialized()`：CUDA 优先、CPU fallback，并确保只初始化一次

`src/tactomo/kernels/*` 与 `src/tactomo/components/utils.py` 会调用 `ensure_taichi_initialized()`，确保 kernel 定义/执行前 runtime 已就绪。

> 如果你需要更细粒度的 `ti.init` 控制（例如自定义 arch / offline cache），建议在入口脚本中显式初始化，并保证不会重复调用。

## 5. Autograd 支持范围

- Parallel/Fan：支持 `grad_enabled=True`，通过 `src/tactomo/ops/*` 的 `torch.autograd.Function` 调用 forward/backward kernels。
- Cone：当前不支持可微投影（在 `CTSimulator` 构造时会显式阻止）。

## 6. 扩展点（推荐做法）

### 6.1 新增几何

- 在 `src/tactomo/geometry/` 增加新几何类（数据字段 + validate + 派生属性）
- 如需采样诊断，扩展 `SamplingValidator`

### 6.2 新增 Taichi kernel

- 通用函数放到 `src/tactomo/kernels/common.py`
- 几何相关 kernel 放到对应 `src/tactomo/kernels/<type>.py`
- 保持 kernels **不依赖 torch**

### 6.3 新增可微算子（torch autograd）

- 在 `src/tactomo/ops/` 增加 `Function`（forward/backward）
- 仅在 ops 层处理 `ctx`、contiguous、dtype/device 对齐

### 6.4 新增重建算法

- 新增算法类放在 `src/tactomo/reconstruction/`
- 新增配置放在 `src/tactomo/config/`
- 在 `src/tactomo/simulator.py` 中挂接（或未来改为注册机制）
