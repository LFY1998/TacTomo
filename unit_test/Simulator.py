"""
Backward-compatible shim for the refactored package.

原单文件实现已拆分为 `ct_sim/` 分层架构；此文件仅用于保持历史脚本的导入路径不变：

    from Simulator import CTSimulator, ParallelBeamGeometry, OSSARTConfig, ...

建议新代码直接使用：

    from ct_sim import CTSimulator, ParallelBeamGeometry, OSSARTConfig, ...
"""

from __future__ import annotations

import sys
from pathlib import Path

# 允许直接在 `unit_test/` 目录下运行脚本：
#   cd unit_test
#   python test.py
# 此时需要把仓库根目录加入 sys.path，才能 import `ct_sim`。
_repo_root = str(Path(__file__).resolve().parent.parent)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from ct_sim import *  # noqa: F401,F403
