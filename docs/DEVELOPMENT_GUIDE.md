# 开发指南

本指南面向需要在 `tactomo` 基础上继续开发（新增 kernel/算子/算法/几何）的维护者。源码采用 src 布局，核心代码位于 `src/tactomo/`。

## 1. 代码分层与改动边界

请先阅读：`docs/ARCHITECTURE.md`

最重要的两条硬约束：

1. `src/tactomo/kernels/*` **不允许依赖 torch**（只依赖 Taichi + 纯常量/初始化工具）。
2. autograd 相关逻辑集中在 `src/tactomo/ops/*`，不要把 `ctx`/梯度细节塞进 kernels。

## 2. Taichi 初始化（重要）

- 统一入口：`src/tactomo/taichi_runtime.py`
- 推荐做法：让 `tactomo` 自己初始化（默认 CUDA 优先、CPU fallback），避免在脚本里重复 `ti.init()`。

如果你必须自定义 `ti.init()`（例如指定 `ti.cuda`/`ti.cpu`、cache 等），请确保：

- 在 import `tactomo` 前完成初始化；或
- 修改 `ensure_taichi_initialized()` 的策略，并保证全项目只有一次初始化。

## 3. 一个关键坑：不要在 kernels 模块使用 `from __future__ import annotations`

`Taichi 1.7.x` 在解析 `@ti.func` 的参数注解时，对 `ti.template()` 等写法要求是真实对象。

如果在 `src/tactomo/kernels/*.py` 顶部启用 `from __future__ import annotations`，类型注解会被延迟为字符串，可能触发类似错误：

- `TaichiSyntaxError: Invalid type annotation ... ti.template()`

因此当前 kernels 模块**刻意不使用**该 future import。

## 4. 如何新增/修改 kernel（建议流程）

1. 在 `src/tactomo/kernels/<type>.py` 或 `src/tactomo/kernels/common.py` 修改/新增 `@ti.func` / `@ti.kernel`
2. 在 `src/tactomo/components/projectors.py` 的无梯度路径或 `src/tactomo/ops/*` 的 autograd 路径接入
3. 在 `unit_test/` 编写最小可复现用例（小尺寸、可视化/误差指标）
4. 以小尺寸对照（numpy/ODL/ASTRA/慢实现）验证数值正确性，再做性能优化

Taichi 开发规范详见：`docs/TAICHI_DEV_MANUAL.md`

## 5. 如何新增重建算法（推荐）

以新增 `XXXConfig + XXXReconstructor` 为例：

1. 在 `src/tactomo/config/` 新增配置 dataclass（纯数据对象，不引用算法类）
2. 在 `src/tactomo/reconstruction/` 新增算法实现（依赖 `ProjectionOperator`）
3. 在 `src/tactomo/simulator.py` 的 `_create_reconstructor()` 挂接（或后续改为注册机制）
4. 写回归：至少覆盖 1 个几何 + 1 个随机输入/体模

## 6. 如何运行/组织测试脚本

脚本位置：`unit_test/`

推荐从仓库根目录运行（避免导入路径问题）：

```powershell
conda run -n <你的环境名> python -m pip install -e .
conda run -n <你的环境名> python unit_test\test_offset.py
```

> 注意：`unit_test/` 下部分脚本可能依赖本机数据路径/可视化后端（如 TkAgg）。不建议把这些当作 CI 测试；更适合作为开发验证脚本。
