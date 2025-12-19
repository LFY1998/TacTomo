# 常见问题与排错

## 1. `ModuleNotFoundError: No module named 'ct_sim'`

常见原因：你在子目录（例如 `unit_test/`）直接运行脚本，Python 的 `sys.path` 不包含仓库根目录。

推荐解决方式（任选其一）：

1) 从仓库根目录运行脚本：

```powershell
conda run -n <你的环境名> python unit_test\test.py
```

2) 在 `unit_test/` 内运行：确保使用 `unit_test/Simulator.py`（已自动把仓库根目录加入 `sys.path`）。

```powershell
cd unit_test
conda run -n <你的环境名> python test.py
```

3) 显式设置 `PYTHONPATH` 指向仓库根目录（更适合长期开发环境）。

## 2. Taichi 重复初始化（`ti.init()` 报错）

现象：

- 报错类似 “Taichi has already been initialized”
- 或行为异常（不同版本表现不同）

原因：

- `ct_sim` 会在 `ct_sim/kernels/*` 导入时调用一次 `ensure_taichi_initialized()`；
- 你的脚本里又手动调用了 `ti.init()`，导致重复初始化。

建议：

- **一般情况下不要在脚本里手动 `ti.init()`**，交给 `ct_sim` 管理；
- 如果你必须手动初始化，请在 import `ct_sim` 前完成，并避免后续再次 init。

## 3. `torch.cuda.is_available() == False`

常见原因：

- 你安装的是 CPU 版 PyTorch；
- CUDA 驱动/运行库不匹配；
- conda 环境里 torch 与系统 CUDA 不匹配。

排查命令：

```powershell
conda run -n <你的环境名> python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
```

## 4. ConeBeam 开启 `grad_enabled=True` 报错

说明：锥束目前不支持可微投影（梯度模式），这是显式设计约束。

解决：将 `CTSimulator(..., grad_enabled=False)`。

## 5. 显存 OOM / 速度抖动

建议优先级：

1. 降低尺寸（体素/探测器/角度数），先验证正确性再扩规模
2. 关闭不必要的梯度：`grad_enabled=False`
3. 避免在循环里频繁 `torch.cuda.empty_cache()`（会导致 allocator 抖动）
4. 参考：`docs/TAICHI_DEV_MANUAL.md` 的“显存与 OOM 规约”

## 6. 多线程/Backward 期间警告：Taichi kernel 在非主线程被调用

原因：PyTorch autograd 的 backward 可能在非主线程触发；Taichi 运行时并发不总是安全。

本项目在 `TaichiMainThreadExecutor` 中使用全局锁串行化 kernel 调用，保证稳定性（但可能牺牲部分梯度性能）。

## 7. 可视化报错（TkAgg / 显示后端）

`unit_test/` 下部分脚本强制设置 `matplotlib.use('TkAgg')`。在无图形环境或缺少 Tk 组件时可能报错。

解决：

- 切换到可用后端（例如 Agg），或注释 `matplotlib.use('TkAgg')`；
- 或仅运行不依赖 GUI 的脚本/分支。

