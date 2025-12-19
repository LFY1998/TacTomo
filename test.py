"""
CT Simulator Test Suite - Fixed Version
========================================
Comprehensive tests for the gradient-enabled CT simulation framework.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.data import shepp_logan_phantom
from skimage.transform import resize
import time
import os

from torch.autograd import set_multithreading_enabled

from Simulator import (
    ParallelBeamGeometry, FanBeamGeometry, ConeBeamGeometry,
    CTSimulator, ReconstructionMethod, FilterType, TaichiFieldManager
)


# ==================== Utility Functions ====================

def create_shepp_logan(size: int) -> np.ndarray:
    """创建Shepp-Logan模型"""
    phantom = shepp_logan_phantom()
    phantom = resize(phantom, (size, size), order=1, anti_aliasing=True)
    return phantom.astype(np.float32)


def visualize_2d_results(phantom, sinogram, reconstruction,
                         psnr, ssim, save_path=None):
    """可视化2D结果"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes[0, 0].imshow(phantom, cmap='gray', vmin=(-160 + 1024) / 4096,
           vmax=(240 + 1024) / 4096)
    axes[0, 0].set_title('Original Phantom', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(sinogram, cmap='gray', aspect='auto')
    axes[0, 1].set_title('Sinogram', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Detector')
    axes[0, 1].set_ylabel('Angle')

    axes[0, 2].imshow(reconstruction, cmap='gray', vmin=(-160 + 1024) / 4096,
           vmax=(240 + 1024) / 4096)
    axes[0, 2].set_title(f'Reconstruction\nPSNR: {psnr:.2f} dB | SSIM: {ssim:.4f}',
                         fontsize=14, fontweight='bold')
    axes[0, 2].axis('off')

    diff = np.abs(reconstruction - phantom)
    im = axes[1, 0].imshow(diff, cmap='hot')
    axes[1, 0].set_title('Absolute Difference', fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')
    plt.colorbar(im, ax=axes[1, 0], fraction=0.046)

    center = phantom.shape[0] // 2
    axes[1, 1].plot(phantom[center, :], 'b-', label='Original', linewidth=2)
    axes[1, 1].plot(reconstruction[center, :], 'r--', label='Reconstructed', linewidth=1.5)
    axes[1, 1].set_title('Horizontal Profile', fontsize=14, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    axes[1, 2].plot(phantom[:, center], 'b-', label='Original', linewidth=2)
    axes[1, 2].plot(reconstruction[:, center], 'r--', label='Reconstructed', linewidth=1.5)
    axes[1, 2].set_title('Vertical Profile', fontsize=14, fontweight='bold')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Results saved to: {save_path}")

    plt.close()


# ==================== Test Functions ====================

def test_parallel_beam_no_grad():
    """测试1: 平行束重建（无梯度，高性能）"""
    print("\n" + "=" * 80)
    print("Test 1: Parallel Beam FBP (No Gradient - High Performance)")
    print("=" * 80)

    geometry = ParallelBeamGeometry(
        image_size=512,
        n_angles=768,
        n_detectors=912,
        detector_spacing=42  * np.sqrt(2.0) / 912,
        pixel_size=42 / 512,
        detector_offset=5,
    )

    simulator = CTSimulator(
        geometry=geometry,
        # reconstruction_method=ReconstructionMethod.FBP,
        reconstruction_method=ReconstructionMethod.SART,
        filter_type=FilterType.RAMP,
        backend="torch",
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        grad_enabled=False,  # ✓ 无梯度模式
        step_size=0.5,
        ray_mode="joseph",
    )

    # phantom = create_shepp_logan(512)
    phantom = np.load(r'J:/MAR Data/Train/Image/Target/body3/target_2500.npy')
    phantom_torch = torch.from_numpy(phantom).to(simulator.device)

    print(f"\nGeometry: {geometry.get_type().value}")
    print(f"Image size: {geometry.img_size_2d}")
    print(f"Angles: {geometry.n_angles}")
    print(f"Detectors: {geometry.n_detectors}")

    # 预热
    _ = simulator.full_pipeline(phantom_torch)

    # 正式测试
    results = simulator.full_pipeline(phantom_torch)
    simulator.print_timing()

    sinogram = results['sinogram'].cpu().numpy()
    reconstruction = results['reconstruction'].cpu().numpy()

    psnr = peak_signal_noise_ratio(phantom, reconstruction, data_range=1)
    ssim = structural_similarity(phantom, reconstruction, data_range=1)

    print(f"\nMetrics:")
    print(f"  PSNR: {psnr:.2f} dB (Expected: >32 dB)")
    print(f"  SSIM: {ssim:.4f} (Expected: >0.90)")

    visualize_2d_results(phantom, sinogram, reconstruction, psnr, ssim,
                         'test1_parallel_beam_no_grad.png')

    return psnr > 31.0  # 允许一定误差


def test_fanbeam_no_grad():
    """测试2: 扇形束重建（无梯度）"""
    print("\n" + "=" * 80)
    print("Test 2: Fan Beam FBP (No Gradient)")
    print("=" * 80)

    geometry = FanBeamGeometry(
        image_size=512,
        n_angles=805,
        n_detectors=1525,
        detector_spacing=0.13,
        pixel_size=0.08203125,
        source_distance=200,
        detector_distance=200,
        angle_range=(0, 2*np.pi),
        unit="mm",
        detector_offset=0,
    )

    simulator = CTSimulator(
        geometry=geometry,
        # reconstruction_method=ReconstructionMethod.FBP,
        reconstruction_method= ReconstructionMethod.SART,
        filter_type=FilterType.RAMP,
        backend='torch',
        grad_enabled=False,
        ray_mode='joseph'
    )

    # phantom = create_shepp_logan(512)
    phantom = np.load(r'J:/MAR Data/Train/Image/Target/body3/target_2500.npy')
    phantom_torch = torch.from_numpy(phantom).cuda()

    print(f"\nGeometry: {geometry.get_type().value}")
    print(f"Source distance: {geometry.source_distance}")
    print(f"Detector distance: {geometry.detector_distance}")
    print(f"Magnification: {geometry.magnification:.2f}")

    # 预热
    _ = simulator.full_pipeline(phantom_torch)

    results = simulator.full_pipeline(phantom_torch)
    simulator.print_timing()

    sinogram = results['sinogram'].cpu().numpy()
    reconstruction = results['reconstruction'].cpu().numpy()

    psnr = peak_signal_noise_ratio(phantom, reconstruction, data_range=1)
    ssim = structural_similarity(phantom, reconstruction, data_range=1)

    print(f"\nMetrics:")
    print(f"  PSNR: {psnr:.2f} dB (Expected: >28 dB)")
    print(f"  SSIM: {ssim:.4f}")

    visualize_2d_results(phantom, sinogram, reconstruction, psnr, ssim,
                         'test2_fanbeam_no_grad.png')

    return psnr > 26.0


def test_conebeam_fdk_no_grad():
    """测试3: 锥束FDK重建（无梯度）"""
    print("\n" + "=" * 80)
    print("Test 3: Cone Beam FDK (No Gradient)")
    print("=" * 80)

    geometry = ConeBeamGeometry(
        volume_size=(1024, 1024, 2048),
        n_angles=965,  # ✅ 1.2× Nyquist
        detector_size=(1152, 1152),  # ✅ 1.5× 体素（考虑放大）
        detector_spacing=(0.11, 0.11),  # ✅ 匹配投影体素
        source_distance=600.0,  # ✅ 增大距离
        detector_distance=400.0,  # ✅ 降低锥角
        voxel_size=(42 / 1024, 42 / 1024, 42 / 2048),
        unit="mm",
        angle_range=(0, np.pi * 3 / 2),
        detector_offset=(5, 5),
    )

    simulator = CTSimulator(
        geometry=geometry,
        reconstruction_method=ReconstructionMethod.FDK,
        backend='torch',
        grad_enabled=False,
        ray_mode='joseph'
    )
    import scipy
    # phantom_2d = create_shepp_logan(128)
    phantom_2d = scipy.ndimage.zoom(
        np.load(r"J:\MAR Data\Train\Image\Target\body3\target_2560.npy"),(2,2)
    )
    phantom_3d = np.stack([phantom_2d] * 2048, axis=2).astype(np.float32)
    phantom_torch = torch.from_numpy(phantom_3d).cuda()

    print(f"\nGeometry: {geometry.get_type().value}")
    print(f"Volume size: {geometry.volume_size}")
    print(f"Detector size: {geometry.detector_size}")
    print(f"Input shape: {phantom_torch.shape}")

    # 预热
    # _ = simulator.full_pipeline(phantom_torch)

    results = simulator.full_pipeline(phantom_torch)
    simulator.print_timing()

    reconstruction = results['reconstruction'].cpu().numpy()

    print(f"Reconstruction shape: {reconstruction.shape}")

    if reconstruction.ndim == 5:
        mid_slice = reconstruction[0, 0, 64, :, :]
    elif reconstruction.ndim == 4:
        if reconstruction.shape[0] == 1:
            mid_slice = reconstruction[0, 64, :, :]
        else:
            mid_slice = reconstruction[64, :, :, 0]
    elif reconstruction.ndim == 3:
        mid_slice = reconstruction[:, :, 64]
    else:
        raise ValueError(f"Unexpected shape: {reconstruction.shape}")

    psnr = peak_signal_noise_ratio(phantom_2d, mid_slice, data_range=1)
    ssim = structural_similarity(phantom_2d, mid_slice, data_range=1)
    print(f"\nMid-slice PSNR: {psnr:.2f} dB (Expected: >25 dB)")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(phantom_2d, cmap='gray')
    axes[0].set_title('Original (Mid-slice)')
    axes[1].imshow(mid_slice, cmap='gray')
    axes[1].set_title(f'FDK Reconstruction\nPSNR: {psnr:.2f} dB')
    axes[2].imshow(np.abs(mid_slice - phantom_2d), cmap='hot')
    axes[2].set_title('Difference')
    plt.tight_layout()
    plt.savefig('test3_conebeam_fdk_no_grad.png', dpi=150)
    plt.close()

    print("[OK] Results saved to: test3_conebeam_fdk_no_grad.png")
    visualize_2d_results(phantom_2d, results["sinogram"][:,:,64].cpu().numpy(), mid_slice, psnr, ssim,
                         'test3_conebeam_no_grad.png')
    return psnr > 23.0


def test_autograd_parallel():
    """测试4: 平行束自动微分"""
    print("\n" + "=" * 80)
    print("Test 4: Parallel Beam with Automatic Differentiation")
    print("=" * 80)

    geometry = ParallelBeamGeometry(
        image_size=128,
        n_angles=180,
        n_detectors=192,
        detector_spacing=1.0
    )

    simulator = CTSimulator(
        geometry=geometry,
        reconstruction_method=ReconstructionMethod.FBP,
        backend='torch',
        grad_enabled=True  # ✓ 启用梯度
    )

    phantom = create_shepp_logan(128)
    phantom_torch = torch.from_numpy(phantom).cuda().requires_grad_(True)

    print("Testing forward projection gradient...")
    try:
        sinogram = simulator.forward_project(phantom_torch)
        loss = sinogram.sum()
        with set_multithreading_enabled(False):
            loss.backward()

        print(f"  Gradient shape: {phantom_torch.grad.shape}")
        print(f"  Gradient norm: {phantom_torch.grad.norm().item():.6f}")
        print(
            f"  Gradient range: [{phantom_torch.grad.min().item():.6f}, {phantom_torch.grad.max().item():.6f}]"
        )

        # 检查梯度是否合理
        assert not torch.isnan(phantom_torch.grad).any(), "Gradient contains NaN"
        assert not torch.isinf(phantom_torch.grad).any(), "Gradient contains Inf"
        print("  Forward projection is differentiable")
        forward_pass = True
    except Exception as e:
        print(f"  FAILED: {str(e)}")
        forward_pass = False

    print("\nTesting backward projection gradient...")
    try:
        sino_torch = torch.randn(180, 192).cuda().requires_grad_(True)
        image = simulator.backward_project(sino_torch)
        loss = image.sum()
        with set_multithreading_enabled(False):
            loss.backward()

        print(f"  Gradient shape: {sino_torch.grad.shape}")
        print(f"  Gradient norm: {sino_torch.grad.norm().item():.6f}")
        print("  Backward projection is differentiable")
        backward_pass = True
    except Exception as e:
        print(f"  FAILED: {str(e)}")
        backward_pass = False

    # 清理缓存
    TaichiFieldManager.clear_cache()

    return forward_pass and backward_pass


def test_learned_reconstruction():
    """测试5: 学习型重建"""
    print("\n" + "=" * 80)
    print("Test 5: Learned Reconstruction with Neural Network")
    print("=" * 80)

    class LearnedReconstructor(torch.nn.Module):
        """可学习的重建网络"""

        def __init__(self, simulator):
            super().__init__()
            self.simulator = simulator
            self.refine1 = torch.nn.Sequential(
                torch.nn.Conv2d(1, 16, 3, padding=1),
                torch.nn.ReLU(),
                torch.nn.Conv2d(16, 16, 3, padding=1),
                torch.nn.ReLU(),
                torch.nn.Conv2d(16, 1, 3, padding=1)
            )
            self.refine2 = torch.nn.Sequential(
                torch.nn.Conv2d(1, 16, 3, padding=1),
                torch.nn.ReLU(),
                torch.nn.Conv2d(16, 16, 3, padding=1),
                torch.nn.ReLU(),
                torch.nn.Conv2d(16, 1, 3, padding=1)
            )

        def forward(self, phantom):
            # 前向投影
            x = self.refine1(phantom.unsqueeze(0).unsqueeze(0))
            sinogram = self.simulator.forward_project(x)

            # FBP重建（使用detach避免过深的反向传播）
            fbp = self.simulator.reconstruct(sinogram)

            # 神经网络精化
            x = fbp
            x = self.refine2(x)
            return x.squeeze()

    geometry = ParallelBeamGeometry(
        image_size=128,
        n_angles=90,  # 稀疏角度
        n_detectors=128,
        detector_spacing=1.0
    )

    simulator = CTSimulator(
        geometry=geometry,
        reconstruction_method=ReconstructionMethod.FBP,
        backend='torch',
        grad_enabled=True  # ✓ 启用梯度
    )

    model = LearnedReconstructor(simulator).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    phantom = create_shepp_logan(128)
    phantom_torch = torch.from_numpy(phantom).cuda()

    print("Training learned reconstructor...")
    print("(Using sparse angles: 90 instead of 180)")

    losses = []
    try:
        for epoch in range(10):
            optimizer.zero_grad()

            reconstruction = model(phantom_torch)

            loss = torch.nn.functional.mse_loss(reconstruction, phantom_torch)
            with set_multithreading_enabled(False):
                loss.backward()
            optimizer.step()

            losses.append(loss.item())
            print(f"  Epoch {epoch + 1}/10, Loss: {loss.item():.6f}")

            # 清理 Taichi 缓存（梯度模式下不应有缓存，但为保险起见）
            if (epoch + 1) % 5 == 0:
                TaichiFieldManager.clear_cache()

        # 测试最终重建质量
        with torch.no_grad():
            final_recon = model(phantom_torch).cpu().numpy()

        psnr = peak_signal_noise_ratio(phantom, final_recon, data_range=phantom.max())
        print(f"\nFinal PSNR: {psnr:.2f} dB")
        print("Learned reconstruction works!")

        # 可视化学习曲线
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(losses)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss')
        plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.imshow(final_recon, cmap='gray')
        plt.title(f'Final Reconstruction (PSNR: {psnr:.2f} dB)')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig('test5_learned_reconstruction.png', dpi=150)
        plt.close()

        print("[OK] Results saved to: test5_learned_reconstruction.png")

        return True
    except Exception as e:
        print(f"FAILED: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        TaichiFieldManager.clear_cache()


def test_performance_comparison():
    """测试6: 性能对比（梯度 vs 无梯度）"""
    print("\n" + "=" * 80)
    print("Test 6: Performance Comparison (Gradient vs No-Gradient)")
    print("=" * 80)

    geometry = ParallelBeamGeometry(
        image_size=256,
        n_angles=360,
        n_detectors=384,
        detector_spacing=1.0
    )

    phantom = create_shepp_logan(256)
    phantom_torch = torch.from_numpy(phantom).cuda()

    # 测试无梯度模式
    print("\n[1] No-Gradient Mode:")
    simulator_no_grad = CTSimulator(
        geometry=geometry,
        reconstruction_method=ReconstructionMethod.FBP,
        backend='torch',
        grad_enabled=False
    )

    # 预热
    _ = simulator_no_grad.full_pipeline(phantom_torch)

    t0 = time.time()
    for _ in range(10):
        _ = simulator_no_grad.full_pipeline(phantom_torch)
    torch.cuda.synchronize()
    time_no_grad = (time.time() - t0) / 10
    print(f"  Average forward projection time: {time_no_grad * 1000:.2f} ms")

    # 测试梯度模式
    print("\n[2] Gradient Mode:")
    simulator_grad = CTSimulator(
        geometry=geometry,
        reconstruction_method=ReconstructionMethod.FBP,
        backend='torch',
        grad_enabled=True
    )

    phantom_torch.requires_grad_(True)

    # 预热
    sino = simulator_grad.full_pipeline(phantom_torch)
    # with set_multithreading_enabled(False):
    #     sino.sum().backward()
    phantom_torch.grad = None

    t0 = time.time()
    for _ in range(10):
        sino = simulator_grad.full_pipeline(phantom_torch)
        # with set_multithreading_enabled(False):
        #     sino.sum().backward()
        # phantom_torch.grad = None
    torch.cuda.synchronize()
    time_grad = (time.time() - t0) / 10
    print(f"  Average forward+backward time: {time_grad * 1000:.2f} ms")

    speedup = time_grad / time_no_grad
    print(f"\nSpeedup (no-grad vs grad): {speedup:.2f}x")
    print(f"  No-gradient mode is {speedup:.1f}x faster!")

    # 清理
    del simulator_no_grad, simulator_grad
    TaichiFieldManager.clear_cache()

    return speedup > 2.5  # 期望至少2.5x加速


def run_all_tests():
    """运行所有测试"""
    print("=" * 80)
    print("CT SIMULATOR COMPREHENSIVE TEST SUITE")
    print("=" * 80)
    print("Testing gradient-enabled CT simulation framework")
    print("=" * 80)

    # 创建结果目录
    os.makedirs("test_results", exist_ok=True)
    os.chdir("test_results")

    tests = [
        ("Parallel Beam (No Gradient)", test_parallel_beam_no_grad),
        ("Fan Beam (No Gradient)", test_fanbeam_no_grad),
        ("Cone Beam FDK (No Gradient)", test_conebeam_fdk_no_grad),
        ("Automatic Differentiation", test_autograd_parallel),
        ("Learned Reconstruction", test_learned_reconstruction),
        ("Performance Comparison", test_performance_comparison)
    ]

    results = {}
    for name, test_func in tests:
        try:
            passed = test_func()
            results[name] = "PASSED" if passed else "DEGRADED"
        except Exception as e:
            results[name] = f"FAILED: {str(e)}"
            import traceback
            traceback.print_exc()

    # 打印总结
    print("\n" + "=" * 80)
    print("TEST RESULTS SUMMARY")
    print("=" * 80)
    for name, result in results.items():
        print(f"{name:.<60} {result}")
    print("=" * 80)

    # 统计
    passed = sum(1 for r in results.values() if "PASSED" in r)
    total = len(results)
    print(f"\nPassed: {passed}/{total} ({passed / total * 100:.1f}%)")
    print(f"All results saved to: test_results/")
    print("=" * 80)


if __name__ == "__main__":
    import sys

    # 检查CUDA可用性
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available, tests will run on CPU (slower)")

    # if len(sys.argv) > 1:
    #     test_name = sys.argv[1].lower()
    #     tests = {
    #         'parallel': test_parallel_beam_no_grad,
    #         # 'fanbeam': test_fanbeam_no_grad,
    #         # 'conebeam': test_conebeam_fdk_no_grad,
    #         # 'autograd': test_autograd_parallel,
    #         # 'learned': test_learned_reconstruction,
    #         # 'performance': test_performance_comparison,
    #         # 'all': run_all_tests
    #     }
    #
    #     if test_name in tests:
    #         tests[test_name]()
    #     else:
    #         print(f"Unknown test: {test_name}")
    #         print(f"Available tests: {', '.join(tests.keys())}")
    # else:
    #     run_all_tests()
    test_parallel_beam_no_grad()
    test_fanbeam_no_grad()
    # test_conebeam_fdk_no_grad()
