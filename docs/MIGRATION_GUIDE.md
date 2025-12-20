# 迁移指南：旧单文件实现 ➜ `tactomo`

如果你的历史脚本基于旧版单文件 `Simulator.py`（目前仅作为参考保存在 `legacy/Simulator_legacy_single_file.py`），请按本指南迁移到新包 `tactomo`（`src/tactomo/`，import 使用小写）。

> 本项目**不保留兼容层**：不再支持历史入口的导入。迁移后统一使用 `from tactomo import ...`。

## 1. 导入方式变化

迁移到：

```python
from tactomo import CTSimulator, ParallelBeamGeometry, FBPConfig
```

## 2. 构造参数变化（重要）

### 2.1 `CTSimulator` 不再接收“散乱参数”

如果你的旧代码使用类似：

```python
CTSimulator(geometry=geo, reconstruction_method=..., filter_type=...)
```

需要改为通过 `config` 传入：

- 平行束/扇束 FBP：`config=FBPConfig(filter_type=...)`
- 锥束 FDK：`config=FDKConfig(filter_type=...)`
- OS-SART：`config=OSSARTConfig(...)`

原因：配置与逻辑解耦，避免入口出现大量参数，便于扩展与维护。

## 3. 文件与模块位置变化（速查表）

| 概念 | 旧位置（单文件） | 新位置（分层包，src 布局） |
|---|---|---|
| 几何（Parallel/Fan/Cone） | `Simulator.py` | `src/tactomo/geometry/*` |
| Taichi kernels | `Simulator.py` | `src/tactomo/kernels/*` |
| torch autograd Function | `Simulator.py` | `src/tactomo/ops/*` |
| Projector / Filter | `Simulator.py` | `src/tactomo/components/*` |
| 重建算法 | `Simulator.py` | `src/tactomo/reconstruction/*` |
| CTSimulator | `Simulator.py` | `src/tactomo/simulator.py` |
| 旧单文件参考 | `Simulator.py` | `legacy/Simulator_legacy_single_file.py` |

## 4. 运行脚本的建议方式（src 布局）

推荐先在环境里安装 editable（最不容易遇到导入路径问题）：

```powershell
conda run -n <你的环境名> python -m pip install -e .
conda run -n <你的环境名> python unit_test\test_offset.py
```

如果你不想安装，也可以显式设置 `PYTHONPATH` 指向 `src/`：

```powershell
$env:PYTHONPATH = (Resolve-Path .\\src)
conda run -n <你的环境名> python unit_test\test_offset.py
```
