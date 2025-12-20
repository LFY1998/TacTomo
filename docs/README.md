# TacTomo 文档

本项目已从单文件实现重构为 Python 包 **TacTomo**（`import tactomo`，src 布局：`src/tactomo/`），目标是低耦合高内聚、接口清晰、便于扩展与维护。

> 推荐新代码直接使用：`from tactomo import ...`  
> 本项目**不保留兼容层**：不再支持历史入口的导入。旧单文件仅保存在 `legacy/Simulator_legacy_single_file.py` 供参考。

## 文档地图

- 快速上手：`docs/QUICKSTART.md`
- API 参考：`docs/API_REFERENCE.md`
- 架构说明：`docs/ARCHITECTURE.md`
- 迁移指南（旧单文件 ➜ tactomo）：`docs/MIGRATION_GUIDE.md`
- 开发指南（Taichi/Torch/调试/性能）：`docs/DEVELOPMENT_GUIDE.md`
- 打包与发布（PyPI）：`docs/PACKAGING.md`
- 常见问题与排错：`docs/TROUBLESHOOTING.md`

## 历史文档（开发记录/手册）

这些文档保留作为背景资料，其中部分内容会提到旧文件名/旧脚本路径；阅读时请结合迁移指南理解映射关系：

- 项目手册：`docs/PROJECT_MANUAL.md`
- Taichi 开发手册：`docs/TAICHI_DEV_MANUAL.md`
- 性能优化记录（Parallel/Fan）：`docs/DEVLOG_PARALLEL_FAN_OPT.md`
- 性能优化记录（ConeBeam/FDK）：`docs/DEVLOG_CONEBEAM_FDK_OPT.md`
