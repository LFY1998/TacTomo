# 迁移指南：旧版 `Simulator.py` ➜ `ct_sim/`

## 1. 推荐迁移目标

从：

```python
from Simulator import CTSimulator, ParallelBeamGeometry, FBPConfig
```

迁移到：

```python
from ct_sim import CTSimulator, ParallelBeamGeometry, FBPConfig
```

## 2. 兼容策略（无需立刻改旧代码）

仓库根目录保留了 `Simulator.py` 作为薄封装：

```python
from ct_sim import *  # re-export
```

因此历史脚本仍可继续 `from Simulator import ...`（只要运行时能找到仓库根目录）。

> 对于 `unit_test/` 下的脚本：`unit_test/Simulator.py` 已做 `sys.path` 兼容，可直接在 `unit_test/` 目录执行脚本。

## 3. 构造参数变化（重要）

### 3.1 `CTSimulator` 不再接收“散乱参数”

如果你的旧代码使用类似：

```python
CTSimulator(geometry=geo, reconstruction_method=..., filter_type=...)
```

需要改为通过 `config` 传入：

- 平行束/扇束 FBP：`config=FBPConfig(filter_type=...)`
- 锥束 FDK：`config=FDKConfig(filter_type=...)`
- OS-SART：`config=OSSARTConfig(...)`

原因：配置与逻辑解耦，避免入口出现大量参数，便于扩展与维护。

## 4. 文件与模块位置变化（速查表）

| 概念 | 旧位置 | 新位置 |
|---|---|---|
| 几何（Parallel/Fan/Cone） | `Simulator.py` | `ct_sim/geometry/*` |
| Taichi kernels | `Simulator.py` | `ct_sim/kernels/*` |
| torch autograd Function | `Simulator.py` | `ct_sim/ops/*` |
| Projector / Filter | `Simulator.py` | `ct_sim/components/*` |
| 重建算法 | `Simulator.py` | `ct_sim/reconstruction/*` |
| CTSimulator | `Simulator.py` | `ct_sim/simulator.py` |
| 旧单文件实现（保留参考） | `Simulator.py` | `ct_sim/_legacy_simulator.py` |

## 5. 运行脚本的建议方式

### 5.1 从仓库根目录运行（推荐）

```powershell
conda run -n <你的环境名> python unit_test\test_offset.py
```

### 5.2 在 `unit_test/` 目录内运行

```powershell
cd unit_test
conda run -n <你的环境名> python test_offset.py
```

