# CTSimulator 文档

本项目已从单文件 `Simulator.py` 重构为分层包 `ct_sim/`，目标是低耦合高内聚、接口清晰、便于扩展与维护。

> 推荐新代码直接使用：`from ct_sim import ...`  
> 为兼容历史脚本，仍保留 `Simulator.py` 作为薄封装入口（`from Simulator import ...`）。

## 文档地图

- 快速上手：`docs/QUICKSTART.md`
- API 参考：`docs/API_REFERENCE.md`
- 架构说明：`docs/ARCHITECTURE.md`
- 迁移指南（旧版 `Simulator.py` ➜ `ct_sim/`）：`docs/MIGRATION_GUIDE.md`
- 开发指南（Taichi/Torch/调试/性能）：`docs/DEVELOPMENT_GUIDE.md`
- 常见问题与排错：`docs/TROUBLESHOOTING.md`

## 现有历史文档（开发记录/手册）

这些文档保留作为背景资料，其中部分内容引用了旧文件名/旧脚本路径，阅读时请结合迁移指南：

- 项目手册：`docs/PROJECT_MANUAL.md`
- Taichi 开发手册：`docs/TAICHI_DEV_MANUAL.md`
- 性能优化记录（Parallel/Fan）：`docs/DEVLOG_PARALLEL_FAN_OPT.md`
- 性能优化记录（ConeBeam/FDK）：`docs/DEVLOG_CONEBEAM_FDK_OPT.md`

