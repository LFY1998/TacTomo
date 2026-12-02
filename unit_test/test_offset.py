import torch
import numpy as np
import matplotlib.pyplot as plt
import time
from tactomo import ExecutionConfig
from tactomo.ct import (
    ConeBeamGeometry, CTSimulator, FanBeamGeometry, FanBeamProjector,
    FBPConfig, FBPReconstructor, FDKConfig, ParallelBeamGeometry,
)



def create_phantom(size=256, type="dot"):
    """创建测试体模"""
    img = torch.zeros((1, 1, size, size), dtype=torch.float32)
    center = size // 2

    if type == "dot":
        # 中心点源，最适合测试几何偏移
        radius = 3
        y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
        mask = ((x - center) ** 2 + (y - center) ** 2) <= radius**2
        img[0, 0][mask] = 1.0

    elif type == "off_center_dot":
        # 偏心点源，测试旋转一致性
        radius = 3
        y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
        # 放在右上方
        mask = ((x - (center + 30)) ** 2 + (y - (center - 30)) ** 2) <= radius**2
        img[0, 0][mask] = 1.0

    return img.cuda() if torch.cuda.is_available() else img


def show_results(title, img_list, title_list):
    """可视化对比结果"""
    n = len(img_list)
    plt.figure(figsize=(4 * n, 4))
    plt.suptitle(title, fontsize=16)

    for i in range(n):
        plt.subplot(1, n, i + 1)
        data = img_list[i].detach().cpu().numpy().squeeze()

        # 针对 Sinogram 和 Image 使用不同的显示比例
        if "Sinogram" in title_list[i]:
            plt.imshow(data, cmap="gray", aspect="auto")
        else:
            plt.imshow(data, cmap="gray", vmin=0, vmax=data.max())

        plt.title(title_list[i])
        plt.axis("off")

    plt.tight_layout()
    plt.show()


def test_fanbeam_offset_artifact():
    print("\n" + "=" * 60)
    print("测试 1: 扇形束探测器偏移 (验证伪影与校正)")
    print("=" * 60)

    # 1. 配置参数
    img_size = 256
    pixel_size = 1.0  # mm

    # 设置一个明显的物理偏移量 (例如 3.0 mm)
    # 如果 detector_spacing 是 1.0，这相当于 3 个像素的偏移
    physical_offset = 3.0

    # 几何 A: 带有真实偏移的几何 (用于产生数据)
    geo_true = FanBeamGeometry(
        image_size=img_size,
        n_angles=360,
        n_detectors=300,
        source_distance=600,
        detector_distance=400,
        detector_spacing=1.0,
        pixel_size=pixel_size,
        detector_offset=physical_offset,  # <--- 关键：设置偏移
        auto_validate_sampling=False,
    )

    # 几何 B: 假设没有偏移的几何 (用于模拟校正错误的重建)
    geo_wrong = FanBeamGeometry(
        image_size=img_size,
        n_angles=360,
        n_detectors=300,
        source_distance=600,
        detector_distance=400,
        detector_spacing=1.0,
        pixel_size=pixel_size,
        detector_offset=0.0,  # <--- 关键：无偏移
        auto_validate_sampling=False,
    )

    # 2. 创建体模 (点源)
    phantom = create_phantom(img_size, type="dot")

    # 3. 创建仿真器
    sim_true = CTSimulator(geo_true, layout="BCHW", reconstruction=FBPConfig())

    # 4. 前向投影 (生成带偏移的 Sinogram)
    print("-> 正在生成投影数据 (Geometry with Offset)...")
    sinogram_true = sim_true.project(phantom)

    # 5. 重建 A (匹配): 使用正确的几何 (Offset = 3.0)
    print("-> 正在重建 (Matched Geometry)...")
    recon_matched = sim_true.reconstruct(sinogram_true)

    # 6. 重建 B (失配): 使用错误的几何 (Offset = 0.0)
    # 我们手动创建一个使用错误几何的重建器
    print("-> 正在重建 (Mismatched Geometry - Expecting Artifacts)...")
    projector_wrong = FanBeamProjector(geo_wrong, layout="BCHW")
    reconstructor_wrong = FBPReconstructor(projector_wrong)
    recon_mismatched = reconstructor_wrong.reconstruct(sinogram_true)

    # 7. 验证结果
    print("-> 展示结果...")
    show_results(
        "FanBeam Detector Offset Test",
        [phantom, sinogram_true, recon_matched, recon_mismatched],
        [
            "Phantom (Dot)",
            "Sinogram (Shifted)",
            "Recon (Matched Offset)\nShould be sharp",
            "Recon (No Offset)\nLook for 'Tuning Fork'",
        ],
    )

    print("测试 1 完成。请观察最后一张图是否出现了‘音叉’状或模糊伪影。")


def test_conebeam_fdk_offset():
    print("\n" + "=" * 60)
    print("测试 2: 锥束 (ConeBeam) FDK 偏移支持")
    print("=" * 60)

    # 为了速度，使用较小的尺寸
    vol_size = 128

    # 设置 UV 方向的偏移
    offset_u = 2.0
    offset_v = -1.5

    geo = ConeBeamGeometry(
        volume_size=(vol_size, vol_size, vol_size),
        n_angles=180,
        detector_size=(160, 120),
        detector_spacing=(1.0, 1.0),
        source_distance=800,
        detector_distance=400,
        detector_offset=(offset_u, offset_v),  # <--- 双向偏移
        auto_validate_sampling=False,
    )

    # 创建 3D 体模 (中心球体)
    volume = torch.zeros(
        (1, 1, vol_size, vol_size, vol_size),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    center = vol_size // 2
    z, y, x = torch.meshgrid(
        torch.arange(vol_size),
        torch.arange(vol_size),
        torch.arange(vol_size),
        indexing="ij",
    )
    mask = ((x - center) ** 2 + (y - center) ** 2 + (z - center) ** 2) <= (
        vol_size // 6
    ) ** 2
    volume[0, 0][mask] = 1.0

    # 仿真器
    sim = CTSimulator(geo, layout="BCXYZ", reconstruction=FDKConfig())

    # 运行
    print("-> 运行 3D FDK 前向投影...")
    t0 = time.time()
    proj = sim.project(volume)
    t1 = time.time()
    print(f"   耗时: {t1-t0:.4f}s")

    print("-> 运行 3D FDK 重建...")
    t0 = time.time()
    recon = sim.reconstruct(proj)
    t1 = time.time()
    print(f"   耗时: {t1-t0:.4f}s")

    # 取中间切片展示
    mid_slice_recon = recon[0, 0, :, :, vol_size // 2]
    mid_slice_orig = volume[0, 0, :, :, vol_size // 2]

    show_results(
        "ConeBeam FDK 3D Test (Center Slice)",
        [mid_slice_orig, proj[0, 0, 0], mid_slice_recon],
        ["Original Volume (Z-slice)", "Projection (Angle 0)", "FDK Recon (Z-slice)"],
    )

    print("测试 2 完成。")


def test_autograd_with_offset():
    print("\n" + "=" * 60)
    print("测试 3: 梯度传播检查 (Autograd Check)")
    print("=" * 60)

    img_size = 64
    geo = ParallelBeamGeometry(
        image_size=img_size,
        n_angles=20,
        n_detectors=80,
        detector_offset=1.5,  # 设置偏移
        auto_validate_sampling=False,
    )

    phantom = torch.randn(
        1,
        1,
        img_size,
        img_size,
        requires_grad=True,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    sim = CTSimulator(geo, layout="BCHW", execution=ExecutionConfig(differentiable=True))

    print("-> 前向传播 (带梯度)...")
    sino = sim.project(phantom)
    loss = sino.sum()

    print("-> 反向传播...")
    loss.backward()

    if phantom.grad is not None:
        print(
            f"-> 成功! Gradient shape: {phantom.grad.shape}, Mean abs grad: {phantom.grad.abs().mean().item():.6f}"
        )
    else:
        print("-> 失败! No gradient found.")


if __name__ == "__main__":
    # 1. 验证关键的扇形束偏移伪影 (最直观)
    test_fanbeam_offset_artifact()

    # 2. 验证 ConeBeam 3D 流程
    test_conebeam_fdk_offset()

    # 3. 验证 Autograd 是否还在工作
    test_autograd_with_offset()
