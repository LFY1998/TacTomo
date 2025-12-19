# 项目手册

## 关键改进：物理中心对齐
- 已在 `Simulator.py` 中统一了所有核函数（平行束/扇束/锥束前向与后向）的坐标系：原点置于中心像素/体素，物理覆盖半径为 `(N-1)/2·spacing`。相关 Taichi kernels：`parallel_forward_step_kernel`/`parallel_forward_joseph_kernel`、`fanbeam_forward_step_kernel`/`fanbeam_forward_joseph_kernel`、`conebeam_forward_step_kernel`/`conebeam_forward_joseph_kernel`，以及 `parallel_backward_kernel`/`fanbeam_backward_kernel`/`conebeam_backward_add_kernel`。
- 该改动使 CTSimulator 的物理几何与 ODL 的 `uniform_discr` / `FanBeamGeometry` 原点一致，避免 0.5 像素/体素偏移。
- 结果：`odl_compare.py` 中 ODL 生成的投影已经可以用 CTSimulator 的 FBP 精确重建，残差很小（参见脚本的指标打印与对比图）。

## 已验证场景（ODL ➜ CTSimulator）
1. 运行 `python odl_compare.py`（需要 astra 后端和 TkAgg 可用）。
2. ODL 使用 `RayTransform` 生成投影；CTSimulator 以等效几何、RAMP 滤波 FBP 重建。
3. 脚本打印前向与重建指标，并输出对比图 `odl_vs_ctsim_complete_comparison.png`。
4. 如需使用内置 Shepp-Logan，可解除 `phantom = odl.phantom.shepp_logan(...)` 的注释并去掉外部 `.npy` 路径。

## CTS ➜ ODL 验证（已在 `odl_compare.py` 中实现）
- 新增 `reconstruct_cts_sino_with_odl`，并在主流程中调用：CTSimulator 前向投影 → ODL FBP 重建 → 指标打印与最终总结。
- 运行 `python odl_compare.py` 会同时覆盖 ODL➜CTSim 和 CTS➜ODL 两个路径，并在控制台输出 CTS 投影经 ODL FBP 的 PSNR / 相关系数等指标。

## 后续
- 如需批量测试，可在 `odl_compare.py` 中添加上述 CTS➜ODL 路径的封装函数与可视化，以统一输出指标。
