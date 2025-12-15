import matplotlib
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
import seaborn as sns
matplotlib.use('TkAgg')
# Configure matplotlib
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# Assume your module imports
from Simulator import (
    CTSimulator,
    FanBeamGeometry,
    ReconstructionMethod,
    FilterType, ParallelBeamGeometry
)


class GaussianNoiseReconstructionAnalyzer:
    """Gaussian Noise Reconstruction Analyzer"""

    def __init__(self, geometry, reconstruction_method, filter_type, step_size=0.3, device='cuda'):
        """
        Initialize analyzer

        Args:
            geometry: CT geometry configuration
            reconstruction_method: Reconstruction method
            filter_type: Filter type
            step_size: Ray tracing step size
            device: Computation device
        """
        self.geometry = geometry
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # Create CT simulator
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

    def generate_gaussian_noise(self, shape=(512, 512), mean=0.0, std=1.0):
        """
        Generate standard Gaussian noise

        Args:
            shape: Image size
            mean: Mean value
            std: Standard deviation

        Returns:
            numpy array [H, W]
        """
        noise = np.random.normal(mean, std, shape)
        return noise.astype(np.float32)

    def analyze_statistics(self, image, name="Image"):
        """
        Analyze image statistical properties

        Args:
            image: Input image (numpy array)
            name: Image name

        Returns:
            Statistics dictionary
        """
        stats_dict = {
            'name': name,
            'mean': np.mean(image),
            'std': np.std(image),
            'var': np.var(image),
            'min': np.min(image),
            'max': np.max(image),
            'median': np.median(image),
            'skewness': stats.skew(image.flatten()),
            'kurtosis': stats.kurtosis(image.flatten()),
            'histogram': np.histogram(image.flatten(), bins=100),
        }

        # Normality test (Shapiro-Wilk test, sample to avoid large data)
        sample_size = min(5000, image.size)
        sample = np.random.choice(image.flatten(), sample_size, replace=False)
        _, p_value = stats.shapiro(sample)
        stats_dict['normality_p_value'] = p_value
        stats_dict['is_normal'] = p_value > 0.05  # Significance level 0.05

        return stats_dict

    def run_analysis(self, image_size=(512, 512), mean=0.0, std=1.0):
        """
        Run complete analysis pipeline

        Args:
            image_size: Image size
            mean: Gaussian noise mean
            std: Gaussian noise standard deviation

        Returns:
            Results dictionary
        """
        print(f"\n{'=' * 70}")
        print(f"Gaussian Noise Reconstruction Analysis")
        print(f"{'=' * 70}")
        print(f"Input: N({mean}, {std}^2) Gaussian Noise")
        print(f"Image Size: {image_size}")
        print(f"{'=' * 70}\n")

        # 1. Generate Gaussian noise
        print("📊 Generating standard Gaussian noise...")
        original_noise = self.generate_gaussian_noise(image_size, mean, std)

        # 2. Analyze original noise statistics
        print("📈 Analyzing original noise statistics...")
        original_stats = self.analyze_statistics(original_noise, "Original Noise")

        # 3. Forward projection and reconstruction
        print("🔄 Executing forward projection and reconstruction...")
        noise_tensor = torch.from_numpy(original_noise).float().to(self.device)

        # Forward projection
        sinogram = self.simulator.forward_project(noise_tensor)
        print(f"   Sinogram shape: {sinogram.shape}")

        # Reconstruction
        reconstructed = self.simulator.reconstruct(sinogram)
        reconstructed_noise = reconstructed.cpu().numpy()
        print(f"   Reconstructed image shape: {reconstructed_noise.shape}")

        # 4. Analyze reconstructed statistics
        print("📈 Analyzing reconstructed noise statistics...")
        reconstructed_stats = self.analyze_statistics(reconstructed_noise, "Reconstructed Noise")

        # 5. Print comparison report
        self._print_comparison_report(original_stats, reconstructed_stats)

        return {
            'original_noise': original_noise,
            'reconstructed_noise': reconstructed_noise,
            'sinogram': sinogram.cpu().numpy(),
            'original_stats': original_stats,
            'reconstructed_stats': reconstructed_stats
        }

    def _print_comparison_report(self, orig_stats, recon_stats):
        """Print statistical comparison report"""
        print(f"\n{'=' * 70}")
        print("Statistical Comparison Report")
        print(f"{'=' * 70}")
        print(f"{'Metric':<15} {'Original':>15} {'Reconstructed':>15} {'Change %':>15}")
        print(f"{'-' * 70}")

        metrics = [
            ('Mean', 'mean'),
            ('Std Dev', 'std'),
            ('Variance', 'var'),
            ('Min', 'min'),
            ('Max', 'max'),
            ('Median', 'median'),
            ('Skewness', 'skewness'),
            ('Kurtosis', 'kurtosis'),
        ]

        for name, key in metrics:
            orig_val = orig_stats[key]
            recon_val = recon_stats[key]
            change = ((recon_val - orig_val) / (abs(orig_val) + 1e-10)) * 100
            print(f"{name:<15} {orig_val:>15.6f} {recon_val:>15.6f} {change:>14.2f}%")

        print(f"{'-' * 70}")
        print(f"{'Normality Test':<15} {'p={:.4f}'.format(orig_stats['normality_p_value']):>15} "
              f"{'p={:.4f}'.format(recon_stats['normality_p_value']):>15}")
        print(f"{'Is Normal':<15} {str(orig_stats['is_normal']):>15} "
              f"{str(recon_stats['is_normal']):>15}")
        print(f"{'=' * 70}\n")

    def plot_comprehensive_analysis(self, results, save_path=None):
        """
        Plot comprehensive analysis

        Args:
            results: Analysis results dictionary
            save_path: Save path
        """
        fig = plt.figure(figsize=(20, 12))

        original = results['original_noise']
        reconstructed = results['reconstructed_noise']
        orig_stats = results['original_stats']
        recon_stats = results['reconstructed_stats']

        # ===== Row 1: Image Comparison =====
        # Original noise
        ax1 = plt.subplot(3, 4, 1)
        im1 = ax1.imshow(original, cmap='gray', vmin=-3, vmax=3)
        ax1.set_title('Original N(0,1) Noise', fontsize=12, fontweight='bold')
        ax1.axis('off')
        plt.colorbar(im1, ax=ax1, fraction=0.046)

        # Reconstructed noise
        ax2 = plt.subplot(3, 4, 2)
        im2 = ax2.imshow(reconstructed, cmap='gray',
                         vmin=reconstructed.min(), vmax=reconstructed.max())
        ax2.set_title('Reconstructed Noise', fontsize=12, fontweight='bold')
        ax2.axis('off')
        plt.colorbar(im2, ax=ax2, fraction=0.046)

        # Difference map
        ax3 = plt.subplot(3, 4, 3)
        diff = reconstructed - original
        im3 = ax3.imshow(diff, cmap='seismic',
                         vmin=-np.abs(diff).max(), vmax=np.abs(diff).max())
        ax3.set_title('Difference (Recon - Original)', fontsize=12, fontweight='bold')
        ax3.axis('off')
        plt.colorbar(im3, ax=ax3, fraction=0.046)

        # Sinogram
        ax4 = plt.subplot(3, 4, 4)
        sinogram = results['sinogram']
        im4 = ax4.imshow(sinogram, cmap='gray', aspect='auto')
        ax4.set_title('Sinogram', fontsize=12, fontweight='bold')
        ax4.set_xlabel('Detector')
        ax4.set_ylabel('Angle')
        plt.colorbar(im4, ax=ax4, fraction=0.046)

        # ===== Row 2: Histogram Comparison =====
        # Original noise histogram
        ax5 = plt.subplot(3, 4, 5)
        counts, bins, _ = ax5.hist(original.flatten(), bins=100,
                                   density=True, alpha=0.7, color='blue',
                                   edgecolor='black', label='Original')
        # Overlay theoretical normal distribution
        x = np.linspace(-4, 4, 1000)
        ax5.plot(x, stats.norm.pdf(x, 0, 1), 'r-', linewidth=2, label='N(0,1) Theory')
        ax5.set_xlabel('Pixel Value')
        ax5.set_ylabel('Probability Density')
        ax5.set_title('Original Noise Distribution', fontsize=11, fontweight='bold')
        ax5.legend()
        ax5.grid(True, alpha=0.3)

        # Reconstructed noise histogram
        ax6 = plt.subplot(3, 4, 6)
        ax6.hist(reconstructed.flatten(), bins=100,
                 density=True, alpha=0.7, color='green',
                 edgecolor='black', label='Reconstructed')
        # Overlay fitted normal distribution
        mu_r, std_r = recon_stats['mean'], recon_stats['std']
        x_r = np.linspace(reconstructed.min(), reconstructed.max(), 1000)
        ax6.plot(x_r, stats.norm.pdf(x_r, mu_r, std_r),
                 'r-', linewidth=2, label=f'N({mu_r:.3f},{std_r:.3f}) Fit')
        ax6.set_xlabel('Pixel Value')
        ax6.set_ylabel('Probability Density')
        ax6.set_title('Reconstructed Noise Distribution', fontsize=11, fontweight='bold')
        ax6.legend()
        ax6.grid(True, alpha=0.3)

        # Q-Q plot (original)
        ax7 = plt.subplot(3, 4, 7)
        stats.probplot(original.flatten()[::100], dist="norm", plot=ax7)
        ax7.set_title('Q-Q Plot: Original', fontsize=11, fontweight='bold')
        ax7.grid(True, alpha=0.3)

        # Q-Q plot (reconstructed)
        ax8 = plt.subplot(3, 4, 8)
        stats.probplot(reconstructed.flatten()[::100], dist="norm", plot=ax8)
        ax8.set_title('Q-Q Plot: Reconstructed', fontsize=11, fontweight='bold')
        ax8.grid(True, alpha=0.3)

        # ===== Row 3: Statistical Comparison =====
        # Mean and variance comparison
        ax9 = plt.subplot(3, 4, 9)
        metrics = ['Mean', 'Std Dev', 'Variance']
        orig_vals = [orig_stats['mean'], orig_stats['std'], orig_stats['var']]
        recon_vals = [recon_stats['mean'], recon_stats['std'], recon_stats['var']]

        x_pos = np.arange(len(metrics))
        width = 0.35
        ax9.bar(x_pos - width / 2, orig_vals, width, label='Original', alpha=0.8)
        ax9.bar(x_pos + width / 2, recon_vals, width, label='Reconstructed', alpha=0.8)
        ax9.set_xticks(x_pos)
        ax9.set_xticklabels(metrics)
        ax9.set_ylabel('Value')
        ax9.set_title('Mean/Std/Variance Comparison', fontsize=11, fontweight='bold')
        ax9.legend()
        ax9.grid(True, alpha=0.3, axis='y')

        # Skewness and kurtosis comparison
        ax10 = plt.subplot(3, 4, 10)
        metrics2 = ['Skewness', 'Kurtosis']
        orig_vals2 = [orig_stats['skewness'], orig_stats['kurtosis']]
        recon_vals2 = [recon_stats['skewness'], recon_stats['kurtosis']]

        x_pos2 = np.arange(len(metrics2))
        ax10.bar(x_pos2 - width / 2, orig_vals2, width, label='Original', alpha=0.8)
        ax10.bar(x_pos2 + width / 2, recon_vals2, width, label='Reconstructed', alpha=0.8)
        ax10.set_xticks(x_pos2)
        ax10.set_xticklabels(metrics2)
        ax10.set_ylabel('Value')
        ax10.set_title('Skewness/Kurtosis Comparison', fontsize=11, fontweight='bold')
        ax10.legend()
        ax10.grid(True, alpha=0.3, axis='y')

        # Power spectral density comparison
        ax11 = plt.subplot(3, 4, 11)
        from scipy.fft import fft2, fftshift

        # Compute power spectrum
        fft_orig = fftshift(fft2(original))
        psd_orig = np.abs(fft_orig) ** 2
        psd_orig = np.mean(psd_orig, axis=0)  # Average

        fft_recon = fftshift(fft2(reconstructed))
        psd_recon = np.abs(fft_recon) ** 2
        psd_recon = np.mean(psd_recon, axis=0)

        freqs = np.fft.fftfreq(original.shape[1])
        freqs_shifted = np.fft.fftshift(freqs)

        ax11.semilogy(freqs_shifted, psd_orig, 'b-', label='Original', alpha=0.7)
        ax11.semilogy(freqs_shifted, psd_recon, 'g-', label='Reconstructed', alpha=0.7)
        ax11.set_xlabel('Normalized Frequency')
        ax11.set_ylabel('Power Spectral Density')
        ax11.set_title('PSD Comparison', fontsize=11, fontweight='bold')
        ax11.legend()
        ax11.grid(True, alpha=0.3)

        # Statistical summary text
        ax12 = plt.subplot(3, 4, 12)
        ax12.axis('off')

        info_text = f"""
Statistical Analysis Summary
{'=' * 35}

Original N(0,1) Noise:
  Mean:      {orig_stats['mean']:>10.6f}
  Std Dev:   {orig_stats['std']:>10.6f}
  Variance:  {orig_stats['var']:>10.6f}
  Skewness:  {orig_stats['skewness']:>10.6f}
  Kurtosis:  {orig_stats['kurtosis']:>10.6f}
  Normality: p={orig_stats['normality_p_value']:.4f}

Reconstructed Noise:
  Mean:      {recon_stats['mean']:>10.6f}
  Std Dev:   {recon_stats['std']:>10.6f}
  Variance:  {recon_stats['var']:>10.6f}
  Skewness:  {recon_stats['skewness']:>10.6f}
  Kurtosis:  {recon_stats['kurtosis']:>10.6f}
  Normality: p={recon_stats['normality_p_value']:.4f}

Key Findings:
  Std Dev Change: {((recon_stats['std'] / orig_stats['std'] - 1) * 100):.2f}%
  {('Maintains Normality' if recon_stats['is_normal'] else 'Deviates from Normal')}
        """

        ax12.text(0.05, 0.5, info_text, fontsize=9,
                  verticalalignment='center', fontfamily='monospace',
                  bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\n✅ Results saved: {save_path}")

        plt.show()


def main():
    """Main function"""
    # 1. Configure geometry
    geometry = FanBeamGeometry(
        image_size=512,
        n_angles=805,
        n_detectors=1525,
        detector_spacing=0.1,
        pixel_size=42 / 512,
        source_distance=200,
        detector_distance=200,
        unit="cm"
    )
    # geometry = ParallelBeamGeometry(
    #     image_size=512,
    #     n_angles=768,
    #     n_detectors=912,
    #     detector_spacing=42  * np.sqrt(2.0) / 912,
    #     pixel_size=42 / 512,
    # )

    # 2. Create analyzer
    analyzer = GaussianNoiseReconstructionAnalyzer(
        geometry=geometry,
        reconstruction_method=ReconstructionMethod.FBP,
        filter_type=FilterType.RAMP,
        step_size=0.3,
        device='cuda'
    )

    # 3. Run analysis
    results = analyzer.run_analysis(
        image_size=(512, 512),
        mean=0.0,
        std=1.0
    )

    # 4. Plot results
    save_path = Path("gaussian_noise_reconstruction_analysis.png")
    analyzer.plot_comprehensive_analysis(results, save_path=str(save_path))

    # 5. Save numerical data
    np.savez(
        "gaussian_noise_analysis_data.npz",
        original_noise=results['original_noise'],
        reconstructed_noise=results['reconstructed_noise'],
        sinogram=results['sinogram'],
        original_stats=results['original_stats'],
        reconstructed_stats=results['reconstructed_stats']
    )
    print(f"✅ Numerical data saved: gaussian_noise_analysis_data.npz")


if __name__ == "__main__":
    main()
