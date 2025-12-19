"""
Backward-compatible shim for the refactored package.

原单文件实现已拆分为 `ct_sim/` 分层架构；此文件仅用于保持历史脚本的导入路径不变：

    from Simulator import CTSimulator, ParallelBeamGeometry, OSSARTConfig, ...

建议新代码直接使用：

    from ct_sim import CTSimulator, ParallelBeamGeometry, OSSARTConfig, ...
"""

from ct_sim import *  # noqa: F401,F403

