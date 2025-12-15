import matplotlib
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path
from typing import List, Dict
import time
matplotlib.use('TkAgg')
# ✅ 配置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


class IterativeReconstructionAnalyzer:
    """迭代式重建分析器 (改进版)"""

    def __init__(self,
                 geometry,
                 reconstruction_method,
                 filter_type,
                 step_size: float = 0.3,
                 device: str = 'cuda'):
        self.geometry = geometry
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        from Simulator_copy import CTSimulator  # 替换为你的实际模块
        self.simulator = CTSimulator(
            geometry=geometry,
            reconstruction_method=reconstruction_method,
            filter_type=filter_type,
            step_size=step_size,
            backend='torch',
            device=self.device,
            grad_enabled=False,
            ray_mode='joseph'
        )

        self.results = {
            'images': [],
            'sinograms': [],  # ✅ 新增: 保存投影数据
            'mse': [],
            'psnr': [],
            'ssim': [],
            'diff_norm': [],  # ✅ 新增: 相邻迭代差异
            'timing': []
        }

    def run_iterations(self, phantom: np.ndarray, n_iterations: int = 10):
        """运行迭代重建 (改进版)"""
        print(f"\n{'=' * 70}")
        print(f"开始迭代式重建分析 (共 {n_iterations} 次)")
        print(f"{'=' * 70}\n")

        current_image = torch.from_numpy(phantom).float().to(self.device)
        original_phantom = current_image.clone()

        # 保存初始状态
        self.results['images'].append(current_image.cpu().numpy())
        self.results['mse'].append(0.0)
        self.results['psnr'].append(float('inf'))
        self.results['ssim'].append(1.0)
        self.results['diff_norm'].append(0.0)

        prev_image = current_image.clone()

        for i in range(n_iterations):
            t_start = time.time()

            # 前向投影
            sinogram = self.simulator.forward_project(current_image)
            self.results['sinograms'].append(sinogram.cpu().numpy())

            # 重建
            reconstructed = self.simulator.reconstruct(sinogram)

            t_end = time.time()

            # 计算误差指标
            mse = self._compute_mse(original_phantom, reconstructed)
            psnr = self._compute_psnr(original_phantom, reconstructed)
            ssim = self._compute_ssim(original_phantom, reconstructed)

            # ✅ 计算相邻迭代差异 (重要!)
            diff_norm = torch.norm(reconstructed - prev_image).item()

            # 保存结果
            self.results['images'].append(reconstructed.cpu().numpy())
            self.results['mse'].append(mse)
            self.results['psnr'].append(psnr)
            self.results['ssim'].append(ssim)
            self.results['diff_norm'].append(diff_norm)
            self.results['timing'].append(t_end - t_start)

            # 打印进度
            print(f"迭代 {i + 1:2d}/{n_iterations} | "
                  f"MSE: {mse:.6f} | "
                  f"PSNR: {psnr:6.2f} dB | "
                  f"SSIM: {ssim:.4f} | "
                  f"变化: {diff_norm:8.2f} | "
                  f"耗时: {(t_end - t_start) * 1000:.1f}ms")

            prev_image = reconstructed.clone()
            current_image = reconstructed

        print(f"\n{'=' * 70}")
        print(f"✅ 分析完成!")
        self._print_degradation_analysis()
        print(f"{'=' * 70}\n")

        return self.results

    def _print_degradation_analysis(self):
        """打印退化分析"""
        print(f"\n{'=' * 70}")
        print("退化原因分析")
        print(f"{'=' * 70}")

        # 1. 指标衰减速率
        psnr_drop = self.results['psnr'][1] - self.results['psnr'][-1]
        ssim_drop = self.results['ssim'][1] - self.results['ssim'][-1]
        print(f"PSNR 衰减: {psnr_drop:.2f} dB ({psnr_drop / len(self.results['psnr']):.2f} dB/iter)")
        print(f"SSIM 衰减: {ssim_drop:.4f} ({ssim_drop / len(self.results['ssim']):.4f} /iter)")

        # 2. 误差累积趋势
        mse_growth = self.results['mse'][-1] / (self.results['mse'][1] + 1e-10)
        print(f"MSE 增长倍数: {mse_growth:.2f}×")

        # 3. 主要原因
        print("\n可能原因:")
        print("  1️⃣  插值误差累积 (双线性/最近邻)")
        print("  2️⃣  滤波器引入的高频失真")
        print("  3️⃣  浮点运算精度损失")
        print("  4️⃣  离散采样导致的信息丢失")

    def _compute_mse(self, img1, img2):
        return torch.mean((img1 - img2) ** 2).item()

    def _compute_psnr(self, img1, img2):
        mse = self._compute_mse(img1, img2)
        if mse == 0:
            return float('inf')
        max_val = torch.max(img1).item()
        return 20 * np.log10(max_val / np.sqrt(mse))

    def _compute_ssim(self, img1, img2):
        from torch.nn.functional import avg_pool2d
        C1, C2 = 0.01 ** 2, 0.03 ** 2

        mu1 = avg_pool2d(img1.unsqueeze(0).unsqueeze(0), 11, 1, 5)
        mu2 = avg_pool2d(img2.unsqueeze(0).unsqueeze(0), 11, 1, 5)

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = avg_pool2d(img1.unsqueeze(0).unsqueeze(0) ** 2, 11, 1, 5) - mu1_sq
        sigma2_sq = avg_pool2d(img2.unsqueeze(0).unsqueeze(0) ** 2, 11, 1, 5) - mu2_sq
        sigma12 = avg_pool2d(img1.unsqueeze(0).unsqueeze(0) * img2.unsqueeze(0).unsqueeze(0), 11, 1, 5) - mu1_mu2

        ssim = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        return ssim.mean().item()

    def plot_enhanced_results(self, save_path: str = None):
        """增强版可视化 (修复中文显示)"""
        n_iters = len(self.results['images']) - 1
        display_iters = [0, 1, 2, 3, 5, 10] if n_iters >= 10 else list(range(n_iters + 1))
        display_iters = [i for i in display_iters if i <= n_iters]

        fig = plt.figure(figsize=(22, 14))
        n_cols = len(display_iters)

        # ===== 第1行: 重建图像 =====
        for idx, iter_num in enumerate(display_iters):
            ax = plt.subplot(5, n_cols, idx + 1)
            img = self.results['images'][iter_num]
            im = ax.imshow(img, cmap='gray', vmin=0, vmax=img.max())
            ax.set_title(f'迭代 {iter_num}', fontsize=11, fontweight='bold')
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046)

        # ===== 第2行: 差异图 =====
        for idx, iter_num in enumerate(display_iters):
            if iter_num > 0:
                ax = plt.subplot(5, n_cols, n_cols + idx + 1)
                diff = np.abs(self.results['images'][0] - self.results['images'][iter_num])
                im = ax.imshow(diff, cmap='hot', vmin=0, vmax=diff.max())
                ax.set_title(f'误差 (iter {iter_num})', fontsize=10)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046)

        # ===== 第3行: 投影数据 =====
        if self.results['sinograms']:
            for idx, iter_num in enumerate(display_iters):
                if iter_num > 0:
                    ax = plt.subplot(5, n_cols, 2 * n_cols + idx + 1)
                    sino = self.results['sinograms'][iter_num - 1]
                    im = ax.imshow(sino, cmap='gray', aspect='auto')
                    ax.set_title(f'投影 {iter_num}', fontsize=10)
                    ax.set_xlabel('探测器', fontsize=8)
                    ax.set_ylabel('角度', fontsize=8)
                    plt.colorbar(im, ax=ax, fraction=0.046)

        # ===== 第4行: 误差曲线 =====
        iterations = list(range(n_iters + 1))

        # MSE曲线
        ax1 = plt.subplot(5, 4, 13)
        ax1.semilogy(iterations, self.results['mse'], 'b-o', linewidth=2, markersize=4)
        ax1.set_xlabel('迭代次数', fontsize=10)
        ax1.set_ylabel('MSE (对数尺度)', fontsize=10)
        ax1.set_title('均方误差 (对数)', fontsize=11, fontweight='bold')
        ax1.grid(True, alpha=0.3)

        # PSNR曲线
        ax2 = plt.subplot(5, 4, 14)
        psnr_values = [p for p in self.results['psnr'] if p != float('inf')]
        ax2.plot(iterations[1:], psnr_values, 'g-o', linewidth=2, markersize=4)
        ax2.set_xlabel('迭代次数', fontsize=10)
        ax2.set_ylabel('PSNR (dB)', fontsize=10)
        ax2.set_title('峰值信噪比', fontsize=11, fontweight='bold')
        ax2.grid(True, alpha=0.3)

        # SSIM曲线
        ax3 = plt.subplot(5, 4, 15)
        ax3.plot(iterations, self.results['ssim'], 'r-o', linewidth=2, markersize=4)
        ax3.set_xlabel('迭代次数', fontsize=10)
        ax3.set_ylabel('SSIM', fontsize=10)
        ax3.set_title('结构相似性', fontsize=11, fontweight='bold')
        ax3.grid(True, alpha=0.3)

        # ✅ 相邻迭代变化
        ax4 = plt.subplot(5, 4, 16)
        ax4.semilogy(iterations, self.results['diff_norm'], 'm-o', linewidth=2, markersize=4)
        ax4.set_xlabel('迭代次数', fontsize=10)
        ax4.set_ylabel('L2范数 (对数)', fontsize=10)
        ax4.set_title('逐次变化量', fontsize=11, fontweight='bold')
        ax4.grid(True, alpha=0.3)

        # ===== 第5行: 统计信息 =====
        ax5 = plt.subplot(5, 2, 9)
        ax5.axis('off')
        stats = f"""
迭代统计报告
{'=' * 40}
总迭代次数: {n_iters}
总耗时: {sum(self.results['timing']):.2f}s
平均耗时: {np.mean(self.results['timing']):.3f}s

最终指标:
  MSE:  {self.results['mse'][-1]:.6f}
  PSNR: {self.results['psnr'][-1]:.2f} dB
  SSIM: {self.results['ssim'][-1]:.4f}

衰减分析:
  PSNR下降: {self.results['psnr'][1] - self.results['psnr'][-1]:.2f} dB
  SSIM下降: {self.results['ssim'][1] - self.results['ssim'][-1]:.4f}
        """
        ax5.text(0.1, 0.5, stats, fontsize=9, verticalalignment='center',
                 fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\n✅ 结果已保存: {save_path}")

        plt.show()


def main():
    """主函数 (改进版)"""
    from Simulator_copy import FanBeamGeometry, ReconstructionMethod, FilterType  # 替换实际路径

    # 1. 加载数据
    phantom_path = r'J:/MAR Data/Train/Image/Target/body3/target_2500.npy'
    phantom = np.load(phantom_path)
    print(f"✅ 加载数据: {phantom_path}")
    print(f"   图像尺寸: {phantom.shape}")
    print(f"   数值范围: [{phantom.min():.4f}, {phantom.max():.4f}]")

    # 2. 配置几何
    geometry = FanBeamGeometry(
        image_size=512, n_angles=805, n_detectors=1525,
        detector_spacing=0.1, pixel_size=42 / 512,
        source_distance=200, detector_distance=200, unit="cm",
    )

    # 3. 创建分析器
    analyzer = IterativeReconstructionAnalyzer(
        geometry=geometry,
        reconstruction_method=ReconstructionMethod.FBP,
        filter_type=FilterType.RAMP,
        step_size=0.3,
        device='cuda'
    )

    # 4. 运行分析
    results = analyzer.run_iterations(phantom, n_iterations=5)

    # 5. 可视化
    save_path = "./iterative_analysis_enhanced.png"
    analyzer.plot_enhanced_results(str(save_path))



if __name__ == "__main__":
    main()
