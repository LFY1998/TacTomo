import time

import PIL
import matplotlib
import odl
from PIL import Image

import Simulator as cts
import torch
import numpy as np
import matplotlib.pyplot as plt
matplotlib.use('TkAgg')
import odl
import numpy as np
from typing import Any, Dict, Tuple


# ==================== 初始化 ODL 参数 ====================
class initialization:
    def __init__(self):
        self.param = {}
        self.reso = 512 / 416 * 0.03

        # image
        self.param['nx_h'] = 416
        self.param['ny_h'] = 416
        self.param['sx'] = self.param['nx_h'] * self.reso
        self.param['sy'] = self.param['ny_h'] * self.reso

        ## view
        self.param['startangle'] = 0
        self.param['endangle'] = 2 * np.pi
        self.param['nProj'] = 640

        ## detector
        self.param['su'] = 2 * np.sqrt(self.param['sx'] ** 2 + self.param['sy'] ** 2)
        self.param['nu_h'] = 641
        self.param['dde'] = 1075 * self.reso
        self.param['dso'] = 1075 * self.reso

        self.param['u_water'] = 0.192


def build_gemotry(param):
    reco_space_h = odl.uniform_discr(
        min_pt=[-param.param['sx'] / 2.0, -param.param['sy'] / 2.0],
        max_pt=[param.param['sx'] / 2.0, param.param['sy'] / 2.0],
        shape=[param.param['nx_h'], param.param['ny_h']],
        dtype='float32')

    angle_partition = odl.uniform_partition(param.param['startangle'],
                                            param.param['endangle'],
                                            param.param['nProj'])

    detector_partition_h = odl.uniform_partition(-(param.param['su'] / 2.0),
                                                 (param.param['su'] / 2.0),
                                                 param.param['nu_h'])

    geometry_h = odl.tomo.FanBeamGeometry(angle_partition, detector_partition_h,
                                          src_radius=param.param['dso'],
                                          det_radius=param.param['dde'])

    ray_trafo_hh = odl.tomo.RayTransform(reco_space_h, geometry_h, impl='astra_cuda')
    return ray_trafo_hh


# ==================== 评估指标 ====================
def calculate_psnr(image1: np.ndarray, image2: np.ndarray,
                   data_range: float = None) -> float:
    """计算PSNR"""
    if data_range is None:
        data_range = max(image1.max(), image2.max()) - min(image1.min(), image2.min())

    mse = np.mean((image1 - image2) ** 2)
    if mse == 0:
        return float('inf')

    psnr = 20 * np.log10(data_range / np.sqrt(mse))
    return psnr


def calculate_metrics(image1: np.ndarray, image2: np.ndarray) -> Dict[str, float]:
    """计算多种评估指标"""
    # RMSE
    rmse = np.sqrt(np.mean((image1 - image2) ** 2))

    # 相对误差
    relative_error = np.linalg.norm(image1 - image2) / np.linalg.norm(image1)

    # 相关系数
    correlation = np.corrcoef(image1.flatten(), image2.flatten())[0, 1]

    # PSNR
    data_range = max(image1.max(), image2.max()) - min(image1.min(), image2.min())
    psnr = calculate_psnr(image1, image2, data_range)

    # SSIM (简化版)
    mean1, mean2 = image1.mean(), image2.mean()
    var1, var2 = image1.var(), image2.var()
    cov = np.mean((image1 - mean1) * (image2 - mean2))
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    ssim = ((2 * mean1 * mean2 + c1) * (2 * cov + c2)) / \
           ((mean1 ** 2 + mean2 ** 2 + c1) * (var1 + var2 + c2))

    return {
        'RMSE': rmse,
        'Relative Error': relative_error,
        'Correlation': correlation,
        'PSNR (dB)': psnr,
        'SSIM': ssim
    }


def reconstruct_cts_sino_with_odl(ray_trafo: Any, sinogram_np: np.ndarray,
                                  phantom_np: np.ndarray) -> Dict[str, Any]:
    """
    使用 ODL FBP 对 CTSimulator 生成的投影进行重建。

    Args:
        ray_trafo (odl.tomo.RayTransform): 与 CTSimulator 等效的 ODL 几何。
        sinogram_np (np.ndarray): 形状 [A, U] 的 CTS 投影数据。
        phantom_np (np.ndarray): 原始体模，用于计算重建指标。

    Returns:
        Dict[str, Any]: 包含重建结果、耗时和质量指标。
    """
    odl_fbp = odl.tomo.fbp_op(ray_trafo, filter_type='Ram-Lak')
    sinogram_odl = ray_trafo.range.element(sinogram_np)

    t = time.time()
    recon_odl = odl_fbp(sinogram_odl)
    elapsed = time.time() - t

    recon_np = np.array(recon_odl).astype(np.float32)
    metrics = calculate_metrics(phantom_np, recon_np)

    return {
        'reconstruction': recon_np,
        'metrics': metrics,
        'elapsed': elapsed
    }


# ==================== 主测试函数 ====================
def test_odl_vs_ctsim_complete():
    """完整对比测试：ODL vs CT Simulator"""

    print("\n" + "=" * 70)
    print("初始化几何参数")
    print("=" * 70)

    # 1. 创建 ODL 几何
    odl_param = initialization()
    ray_trafo_odl = build_gemotry(odl_param)

    # 2. 创建等效的 CT Simulator 几何
    reso = 512 / 416 * 0.03
    su = 2 * np.sqrt(odl_param.param['sx'] ** 2 + odl_param.param['sy'] ** 2)
    detector_spacing = su / odl_param.param['nu_h']

    geometry = cts.FanBeamGeometry(
        image_size=odl_param.param['nx_h'],
        n_angles=odl_param.param['nProj'],
        n_detectors=odl_param.param['nu_h'],
        source_distance=odl_param.param['dso'],
        detector_distance=odl_param.param['dde'],
        detector_spacing=detector_spacing,
        angle_range=((2*np.pi-np.pi/odl_param.param['nProj']), np.pi/odl_param.param['nProj']),
        pixel_size=reso,
        unit='mm',
        auto_validate_sampling=False  # 关闭自动验证，避免警告
    )

    simulator = cts.CTSimulator(
        geometry=geometry,
        reconstruction_method=cts.ReconstructionMethod.FBP,
        filter_type=cts.FilterType.RAMP,
        backend='torch',
        step_size=0.4,
        ray_mode='joseph'
    )

    print(f"✅ ODL 几何参数:")
    print(f"   Image Size        : {odl_param.param['nx_h']} × {odl_param.param['ny_h']}")
    print(f"   FOV               : {odl_param.param['sx']:.3f} × {odl_param.param['sy']:.3f} mm")
    print(f"   Detector Elements : {odl_param.param['nu_h']}")
    print(f"   Detector Spacing  : {detector_spacing:.5f} mm")
    print(f"   Angles            : {odl_param.param['nProj']}")
    print(f"   SID               : {odl_param.param['dso'] + odl_param.param['dde']:.3f} mm")

    # 3. 创建测试体模（Shepp-Logan）
    print("\n" + "=" * 70)
    print("生成 Shepp-Logan 体模")
    print("=" * 70)

    # phantom = odl.phantom.shepp_logan(ray_trafo_odl.domain, modified=True)
    # phantom_np = np.array(phantom).astype(np.float32)

    phantom_np = np.array(Image.fromarray(np.load(r'J:/MAR Data/Train/Image/Target/body3/target_2500.npy')).resize((416, 416), PIL.Image.BILINEAR))
    print(f"✅ 体模范围: [{phantom_np.min():.4f}, {phantom_np.max():.4f}]")

    # 4. 前向投影对比
    print("\n" + "=" * 70)
    print("前向投影对比")
    print("=" * 70)

    # ODL 前向投影
    t = time.time()
    odl_sinogram = ray_trafo_odl(phantom_np)
    print(f"✅ ODL 前向投影耗时: {time.time() - t:.3f} s")
    odl_sino_np = np.array(odl_sinogram).astype(np.float32)

    # CT Simulator 前向投影
    phantom_torch = torch.from_numpy(phantom_np)
    cts_sinogram = simulator.forward_project(phantom_torch)
    cts_sino_np = cts_sinogram.cpu().numpy().astype(np.float32)

    # 计算前向投影指标
    fp_metrics = calculate_metrics(odl_sino_np, cts_sino_np)

    print(f"ODL Sinogram Shape    : {odl_sino_np.shape}")
    print(f"CTS Sinogram Shape    : {cts_sino_np.shape}")
    print(f"ODL Sinogram Range    : [{odl_sino_np.min():.4f}, {odl_sino_np.max():.4f}]")
    print(f"CTS Sinogram Range    : [{cts_sino_np.min():.4f}, {cts_sino_np.max():.4f}]")
    print(f"\n前向投影误差:")
    for key, value in fp_metrics.items():
        print(f"  {key:.<20}: {value:.6f}")

    # 5. 重建对比
    print("\n" + "=" * 70)
    print("重建对比")
    print("=" * 70)

    # ODL FBP 重建

    odl_fbp = odl.tomo.fbp_op(ray_trafo_odl, filter_type='Ram-Lak')
    t = time.time()
    odl_recon = odl_fbp(odl_sinogram)
    print(f"✅ ODL FBP 耗时: {time.time() - t:.3f} s")
    odl_recon_np = np.array(odl_recon).astype(np.float32)

    # CT Simulator FBP 重建
    cts_recon = simulator.reconstruct(torch.from_numpy(odl_sino_np))
    cts_recon_np = cts_recon.cpu().numpy().astype(np.float32)

    # CTS 投影用 ODL FBP 重建
    cts_sino_odl_result = reconstruct_cts_sino_with_odl(
        ray_trafo_odl, cts_sino_np, phantom_np
    )
    cts_sino_odl_np = cts_sino_odl_result['reconstruction']
    cts_sino_odl_metrics = cts_sino_odl_result['metrics']
    cts_sino_odl_vs_cts_metrics = calculate_metrics(cts_recon_np, cts_sino_odl_np)

    # 计算重建误差（相对于原始体模）
    odl_recon_metrics = calculate_metrics(phantom_np, odl_recon_np)
    cts_recon_metrics = calculate_metrics(phantom_np, cts_recon_np)

    # 计算两种重建方法的残差
    recon_diff_metrics = calculate_metrics(odl_recon_np, cts_recon_np)

    print(f"ODL Reconstruction Range : [{odl_recon_np.min():.4f}, {odl_recon_np.max():.4f}]")
    print(f"CTS Reconstruction Range : [{cts_recon_np.min():.4f}, {cts_recon_np.max():.4f}]")

    print(f"\nODL 重建质量（相对原始体模）:")
    for key, value in odl_recon_metrics.items():
        print(f"  {key:.<20}: {value:.6f}")

    print(f"\nCTS 重建质量（相对原始体模）:")
    for key, value in cts_recon_metrics.items():
        print(f"  {key:.<20}: {value:.6f}")

    print(f"\nODL vs CTS 重建残差:")
    for key, value in recon_diff_metrics.items():
        print(f"  {key:.<20}: {value:.6f}")

    print(f"\nCTS 投影经 ODL FBP 重建（相对原始体模）:")
    print(f"  Time (s)............: {cts_sino_odl_result['elapsed']:.3f}")
    for key, value in cts_sino_odl_metrics.items():
        print(f"  {key:.<20}: {value:.6f}")

    print(f"\nCTS 投影 ODL 重建 vs CTS 重建残差:")
    for key, value in cts_sino_odl_vs_cts_metrics.items():
        print(f"  {key:.<20}: {value:.6f}")

    # 6. 绘图对比
    print("\n" + "=" * 70)
    print("生成对比图像")
    print("=" * 70)

    fig = plt.figure(figsize=(20, 12))

    # ==================== 第一行：原始体模和投影 ====================
    # 原始体模
    ax1 = plt.subplot(3, 4, 1)
    im1 = ax1.imshow(phantom_np, cmap='gray', vmin=0, vmax=1)
    ax1.set_title('Original Phantom', fontsize=12, fontweight='bold')
    ax1.axis('off')
    plt.colorbar(im1, ax=ax1, fraction=0.046)

    # ODL 投影
    ax2 = plt.subplot(3, 4, 2)
    im2 = ax2.imshow(odl_sino_np, cmap='gray', aspect='auto')
    ax2.set_title('ODL Sinogram', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Detector')
    ax2.set_ylabel('Angle')
    plt.colorbar(im2, ax=ax2, fraction=0.046)

    # CT Simulator 投影
    ax3 = plt.subplot(3, 4, 3)
    im3 = ax3.imshow(cts_sino_np, cmap='gray', aspect='auto')
    ax3.set_title('CT Simulator Sinogram', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Detector')
    ax3.set_ylabel('Angle')
    plt.colorbar(im3, ax=ax3, fraction=0.046)

    # 投影残差
    ax4 = plt.subplot(3, 4, 4)
    sino_diff = np.abs(odl_sino_np - cts_sino_np)
    im4 = ax4.imshow(sino_diff, cmap='hot', aspect='auto')
    ax4.set_title(f'Sinogram Residual\n(Max: {sino_diff.max():.4f})',
                  fontsize=12, fontweight='bold')
    ax4.set_xlabel('Detector')
    ax4.set_ylabel('Angle')
    plt.colorbar(im4, ax=ax4, fraction=0.046)

    # ==================== 第二行：重建对比 ====================
    # ODL 重建
    ax5 = plt.subplot(3, 4, 5)
    im5 = ax5.imshow(odl_recon_np, cmap='gray', vmin=0, vmax=1)
    ax5.set_title(f'ODL FBP Reconstruction\nPSNR: {odl_recon_metrics["PSNR (dB)"]:.2f} dB',
                  fontsize=12, fontweight='bold')
    ax5.axis('off')
    plt.colorbar(im5, ax=ax5, fraction=0.046)

    # CT Simulator 重建
    ax6 = plt.subplot(3, 4, 6)
    im6 = ax6.imshow(cts_recon_np, cmap='gray', vmin=0, vmax=1)
    ax6.set_title(f'CT Sim FBP Reconstruction\nPSNR: {cts_recon_metrics["PSNR (dB)"]:.2f} dB',
                  fontsize=12, fontweight='bold')
    ax6.axis('off')
    plt.colorbar(im6, ax=ax6, fraction=0.046)

    # 重建残差
    ax7 = plt.subplot(3, 4, 7)
    recon_diff = np.abs(odl_recon_np - cts_recon_np)
    im7 = ax7.imshow(recon_diff, cmap='hot', vmin=0, vmax=0.1)
    ax7.set_title(f'Reconstruction Residual\n(Max: {recon_diff.max():.4f})',
                  fontsize=12, fontweight='bold')
    ax7.axis('off')
    plt.colorbar(im7, ax=ax7, fraction=0.046)

    # ODL 重建误差（相对原始）
    ax8 = plt.subplot(3, 4, 8)
    odl_error = np.abs(phantom_np - odl_recon_np)
    im8 = ax8.imshow(odl_error, cmap='hot', vmin=0, vmax=0.1)
    ax8.set_title(f'ODL Reconstruction Error\n(vs Phantom)',
                  fontsize=12, fontweight='bold')
    ax8.axis('off')
    plt.colorbar(im8, ax=ax8, fraction=0.046)

    # ==================== 第三行：切片对比 ====================
    mid_row = phantom_np.shape[0] // 2

    # 水平切片对比
    ax9 = plt.subplot(3, 4, 9)
    ax9.plot(phantom_np[mid_row, :], label='Phantom', linewidth=2, alpha=0.7)
    ax9.plot(odl_recon_np[mid_row, :], label='ODL Recon', linewidth=2, alpha=0.7)
    ax9.plot(cts_recon_np[mid_row, :], label='CTS Recon', linewidth=2, alpha=0.7, linestyle='--')
    ax9.set_title(f'Horizontal Profile (Row {mid_row})', fontsize=12, fontweight='bold')
    ax9.set_xlabel('Column')
    ax9.set_ylabel('Intensity')
    ax9.legend()
    ax9.grid(True, alpha=0.3)

    # 投影切片对比
    mid_angle = odl_sino_np.shape[0] // 2
    ax10 = plt.subplot(3, 4, 10)
    ax10.plot(odl_sino_np[mid_angle, :], label='ODL', linewidth=2, alpha=0.7)
    ax10.plot(cts_sino_np[mid_angle, :], label='CT Sim', linewidth=2, alpha=0.7, linestyle='--')
    ax10.set_title(f'Sinogram Profile (Angle {mid_angle})', fontsize=12, fontweight='bold')
    ax10.set_xlabel('Detector')
    ax10.set_ylabel('Intensity')
    ax10.legend()
    ax10.grid(True, alpha=0.3)

    # 投影残差分布
    ax11 = plt.subplot(3, 4, 11)
    ax11.hist(sino_diff.flatten(), bins=50, color='red', alpha=0.7, edgecolor='black')
    ax11.set_title(f'Sinogram Residual Distribution\nMean: {sino_diff.mean():.6f}',
                   fontsize=12, fontweight='bold')
    ax11.set_xlabel('Residual Magnitude')
    ax11.set_ylabel('Frequency')
    ax11.grid(True, alpha=0.3)

    # 重建残差分布
    ax12 = plt.subplot(3, 4, 12)
    ax12.hist(recon_diff.flatten(), bins=50, color='orange', alpha=0.7, edgecolor='black')
    ax12.set_title(f'Reconstruction Residual Distribution\nMean: {recon_diff.mean():.6f}',
                   fontsize=12, fontweight='bold')
    ax12.set_xlabel('Residual Magnitude')
    ax12.set_ylabel('Frequency')
    ax12.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('odl_vs_ctsim_complete_comparison.png', dpi=200, bbox_inches='tight')
    print(f"✅ 对比图像已保存: odl_vs_ctsim_complete_comparison.png")
    plt.show()

    # 7. 返回所有结果
    return {
        'phantom': phantom_np,
        'odl_sinogram': odl_sino_np,
        'cts_sinogram': cts_sino_np,
        'odl_reconstruction': odl_recon_np,
        'cts_reconstruction': cts_recon_np,
        'cts_sino_odl_reconstruction': cts_sino_odl_np,
        'fp_metrics': fp_metrics,
        'odl_recon_metrics': odl_recon_metrics,
        'cts_recon_metrics': cts_recon_metrics,
        'recon_diff_metrics': recon_diff_metrics,
        'cts_sino_odl_metrics': cts_sino_odl_metrics,
        'cts_sino_odl_vs_cts_metrics': cts_sino_odl_vs_cts_metrics
    }


# ==================== 运行测试 ====================
if __name__ == "__main__":
    results = test_odl_vs_ctsim_complete()

    # 打印最终总结
    print("\n" + "=" * 70)
    print("最终评估总结")
    print("=" * 70)
    print(f"✅ 前向投影 PSNR      : {results['fp_metrics']['PSNR (dB)']:.2f} dB")
    print(f"✅ 前向投影相关系数    : {results['fp_metrics']['Correlation']:.6f}")
    print(f"✅ ODL 重建 PSNR      : {results['odl_recon_metrics']['PSNR (dB)']:.2f} dB")
    print(f"✅ CTS 重建 PSNR      : {results['cts_recon_metrics']['PSNR (dB)']:.2f} dB")
    print(f"✅ 重建残差 PSNR      : {results['recon_diff_metrics']['PSNR (dB)']:.2f} dB")
    print(f"✅ 重建方法相关系数    : {results['recon_diff_metrics']['Correlation']:.6f}")
    print(f"✅ CTS投影-ODL FBP PSNR: {results['cts_sino_odl_metrics']['PSNR (dB)']:.2f} dB")
    print(f"✅ CTS投影-ODL相关系数 : {results['cts_sino_odl_metrics']['Correlation']:.6f}")
    print(f"✅ ODL重建 vs CTS投影-ODL 残差PSNR: {results['cts_sino_odl_vs_cts_metrics']['PSNR (dB)']:.2f} dB")
    print("=" * 70)
