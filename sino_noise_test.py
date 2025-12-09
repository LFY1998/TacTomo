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

# Import your modules
from Simulator import (
    CTSimulator,
    FanBeamGeometry,
    ReconstructionMethod,
    FilterType
)


class MaskedProjectionNoiseAnalyzer:
    """Masked Projection Domain Gaussian Noise Analyzer"""

    def __init__(self, geometry, reconstruction_method, filter_type, step_size=0.3, device='cuda'):
        """
        Initialize analyzer

        Args:
            geometry: CT geometry configuration
            reconstruction_method: Reconstruction method
            filter_type: Filter type
            step_size: Ray tracing step size
            device: Computing device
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
            grad_enabled=False
        )

        # Initialize mask
        self.projection_mask = None

    def generate_projection_mask(self, threshold=1e-6):
        """
        Generate projection mask by projecting an all-ones image

        Args:
            threshold: Threshold for binarization

        Returns:
            Binary mask [n_angles, n_detectors]
        """
        print("🎭 Generating projection mask...")

        # Create all-ones image
        ones_image = torch.ones(
            (self.geometry.image_size, self.geometry.image_size),
            dtype=torch.float32,
            device=self.device
        )
        print(f"   Created all-ones image: {ones_image.shape}")

        # Forward project
        projection_M = self.simulator.forward_project(ones_image)
        projection_M_np = projection_M.cpu().numpy()
        print(f"   Projection M shape: {projection_M_np.shape}")
        print(f"   Projection M range: [{projection_M_np.min():.6f}, {projection_M_np.max():.6f}]")

        # Binarize to create mask
        mask = (projection_M_np > threshold).astype(np.float32)
        coverage = mask.sum() / mask.size * 100
        print(f"   Mask coverage: {coverage:.2f}%")
        print(f"   Valid pixels: {int(mask.sum())} / {mask.size}")

        self.projection_mask = mask
        return mask, projection_M_np

    def generate_gaussian_projection(self, mean=0.0, std=1.0):
        """
        Generate Gaussian noise projection

        Args:
            mean: Mean value
            std: Standard deviation

        Returns:
            numpy array [n_angles, n_detectors]
        """
        shape = (self.geometry.n_angles, self.geometry.n_detectors)
        noise_projection = np.random.normal(mean, std, shape)
        return noise_projection.astype(np.float32)

    def apply_mask(self, projection):
        """
        Apply mask to projection

        Args:
            projection: Input projection

        Returns:
            Masked projection
        """
        if self.projection_mask is None:
            raise ValueError("Mask not generated. Call generate_projection_mask() first.")

        masked_projection = projection * self.projection_mask

        # Calculate statistics for masked region only
        valid_pixels = projection[self.projection_mask > 0]
        print(f"   Valid region statistics:")
        print(f"      Mean: {valid_pixels.mean():.6f}")
        print(f"      Std:  {valid_pixels.std():.6f}")
        print(f"      Min:  {valid_pixels.min():.6f}")
        print(f"      Max:  {valid_pixels.max():.6f}")

        return masked_projection

    def analyze_statistics(self, data, name="Data", mask=None):
        """
        Analyze data statistical properties

        Args:
            data: Input data (numpy array)
            name: Data name
            mask: Optional mask to analyze only valid region

        Returns:
            Statistics dictionary
        """
        if mask is not None:
            # Analyze only masked region
            flat_data = data[mask > 0].flatten()
        else:
            flat_data = data.flatten()

        stats_dict = {
            'name': name,
            'mean': np.mean(flat_data),
            'std': np.std(flat_data),
            'var': np.var(flat_data),
            'min': np.min(flat_data),
            'max': np.max(flat_data),
            'median': np.median(flat_data),
            'skewness': stats.skew(flat_data),
            'kurtosis': stats.kurtosis(flat_data),
            'histogram': np.histogram(flat_data, bins=100),
        }

        # Normality test (Shapiro-Wilk test, sampling to avoid large data)
        sample_size = min(5000, flat_data.size)
        if sample_size > 3:  # Need at least 3 samples
            sample = np.random.choice(flat_data, sample_size, replace=False)
            _, p_value = stats.shapiro(sample)
            stats_dict['normality_p_value'] = p_value
            stats_dict['is_normal'] = p_value > 0.05
        else:
            stats_dict['normality_p_value'] = np.nan
            stats_dict['is_normal'] = False

        return stats_dict

    def run_analysis(self, mean=0.0, std=1.0):
        """
        Run complete analysis pipeline

        Args:
            mean: Gaussian noise mean
            std: Gaussian noise standard deviation

        Returns:
            Results dictionary
        """
        print(f"\n{'=' * 70}")
        print(f"Masked Projection Domain Gaussian Noise Analysis")
        print(f"{'=' * 70}")
        print(f"Input: N({mean}, {std}^2) Gaussian Noise Projection")
        print(f"Projection Shape: ({self.geometry.n_angles}, {self.geometry.n_detectors})")
        print(f"{'=' * 70}\n")

        # 1. Generate projection mask
        mask, projection_M = self.generate_projection_mask()

        # 2. Generate Gaussian noise projection
        print("\n📊 Generating Gaussian noise projection...")
        raw_noise_projection = self.generate_gaussian_projection(mean, std)
        print(f"   Raw projection shape: {raw_noise_projection.shape}")

        # 3. Analyze raw noise statistics (before masking)
        print("\n📈 Analyzing raw noise statistics (before masking)...")
        raw_noise_stats = self.analyze_statistics(
            raw_noise_projection,
            "Raw Noise Projection"
        )

        # 4. Apply mask
        print("\n🎭 Applying mask to noise projection...")
        masked_noise_projection = self.apply_mask(raw_noise_projection)

        # 5. Analyze masked noise statistics
        print("\n📈 Analyzing masked noise statistics...")
        masked_noise_stats = self.analyze_statistics(
            masked_noise_projection,
            "Masked Noise Projection",
            mask=mask
        )

        # 6. Reconstruct image
        print("\n🔄 Performing FBP reconstruction...")
        projection_tensor = torch.from_numpy(masked_noise_projection).float().to(self.device)
        reconstructed_image = self.simulator.reconstruct(projection_tensor)
        reconstructed_image_np = reconstructed_image.cpu().numpy()
        print(f"   Reconstructed image shape: {reconstructed_image_np.shape}")

        # 7. Analyze reconstructed image statistics
        print("\n📈 Analyzing reconstructed image statistics...")
        reconstructed_stats = self.analyze_statistics(
            reconstructed_image_np,
            "Reconstructed Image"
        )

        # 8. Reproject
        print("\n🔄 Performing reprojection...")
        reprojection = self.simulator.forward_project(reconstructed_image)
        reprojection_np = reprojection.cpu().numpy()
        print(f"   Reprojection shape: {reprojection_np.shape}")

        # 9. Analyze reprojection statistics
        print("\n📈 Analyzing reprojection statistics...")
        reprojection_stats = self.analyze_statistics(
            reprojection_np,
            "Reprojection",
            mask=mask
        )

        # 10. Print comparison report
        self._print_comparison_report(
            raw_noise_stats,
            masked_noise_stats,
            reconstructed_stats,
            reprojection_stats
        )

        return {
            'projection_M': projection_M,
            'mask': mask,
            'raw_noise_projection': raw_noise_projection,
            'masked_noise_projection': masked_noise_projection,
            'reconstructed_image': reconstructed_image_np,
            'reprojection': reprojection_np,
            'raw_noise_stats': raw_noise_stats,
            'masked_noise_stats': masked_noise_stats,
            'reconstructed_stats': reconstructed_stats,
            'reprojection_stats': reprojection_stats
        }

    def _print_comparison_report(self, raw_stats, masked_stats, recon_stats, reproj_stats):
        """Print statistical comparison report"""
        print(f"\n{'=' * 100}")
        print("Statistical Comparison Report")
        print(f"{'=' * 100}")
        print(f"{'Metric':<15} {'Raw Noise':>18} {'Masked Noise':>18} {'Reconstructed':>18} {'Reprojection':>18}")
        print(f"{'-' * 100}")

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
            raw_val = raw_stats[key]
            masked_val = masked_stats[key]
            recon_val = recon_stats[key]
            reproj_val = reproj_stats[key]
            print(f"{name:<15} {raw_val:>18.6f} {masked_val:>18.6f} "
                  f"{recon_val:>18.6f} {reproj_val:>18.6f}")

        print(f"{'-' * 100}")
        print(f"{'Normality Test':<15} "
              f"{'p={:.4f}'.format(raw_stats['normality_p_value']):>18} "
              f"{'p={:.4f}'.format(masked_stats['normality_p_value']):>18} "
              f"{'p={:.4f}'.format(recon_stats['normality_p_value']):>18} "
              f"{'p={:.4f}'.format(reproj_stats['normality_p_value']):>18}")
        print(f"{'Is Normal':<15} "
              f"{str(raw_stats['is_normal']):>18} "
              f"{str(masked_stats['is_normal']):>18} "
              f"{str(recon_stats['is_normal']):>18} "
              f"{str(reproj_stats['is_normal']):>18}")
        print(f"{'=' * 100}\n")

        # Key findings
        print("📊 Key Findings:")
        print(f"   Masking effect on Std: {(masked_stats['std'] / raw_stats['std']):.6f}")
        print(f"   Reprojection vs Masked Std Ratio: {(reproj_stats['std'] / masked_stats['std']):.6f}")
        print(f"   Std Change: {((reproj_stats['std'] / masked_stats['std'] - 1) * 100):.2f}%\n")

    def plot_comprehensive_analysis(self, results, save_path=None):
        """
        Plot comprehensive analysis

        Args:
            results: Analysis results dictionary
            save_path: Save path
        """
        fig = plt.figure(figsize=(24, 16))

        projection_M = results['projection_M']
        mask = results['mask']
        raw_noise_proj = results['raw_noise_projection']
        masked_noise_proj = results['masked_noise_projection']
        reconstructed = results['reconstructed_image']
        reprojection = results['reprojection']

        raw_noise_stats = results['raw_noise_stats']
        masked_noise_stats = results['masked_noise_stats']
        recon_stats = results['reconstructed_stats']
        reproj_stats = results['reprojection_stats']

        # ===== Row 1: Mask Generation and Application =====
        # Projection M (all-ones image projection)
        ax1 = plt.subplot(4, 4, 1)
        im1 = ax1.imshow(projection_M, cmap='viridis', aspect='auto')
        ax1.set_title('Projection M (All-Ones Image)', fontsize=11, fontweight='bold')
        ax1.set_xlabel('Detector')
        ax1.set_ylabel('Angle')
        plt.colorbar(im1, ax=ax1, fraction=0.046)

        # Binary mask
        ax2 = plt.subplot(4, 4, 2)
        im2 = ax2.imshow(mask, cmap='binary', aspect='auto')
        ax2.set_title(f'Binary Mask ({mask.sum() / mask.size * 100:.1f}% coverage)',
                      fontsize=11, fontweight='bold')
        ax2.set_xlabel('Detector')
        ax2.set_ylabel('Angle')
        plt.colorbar(im2, ax=ax2, fraction=0.046)

        # Raw noise projection
        ax3 = plt.subplot(4, 4, 3)
        im3 = ax3.imshow(raw_noise_proj, cmap='gray', aspect='auto',
                         vmin=-3 * raw_noise_stats['std'],
                         vmax=3 * raw_noise_stats['std'])
        ax3.set_title('Raw Gaussian Noise N(0,1)', fontsize=11, fontweight='bold')
        ax3.set_xlabel('Detector')
        ax3.set_ylabel('Angle')
        plt.colorbar(im3, ax=ax3, fraction=0.046)

        # Masked noise projection
        ax4 = plt.subplot(4, 4, 4)
        im4 = ax4.imshow(masked_noise_proj, cmap='gray', aspect='auto',
                         vmin=-3 * masked_noise_stats['std'],
                         vmax=3 * masked_noise_stats['std'])
        ax4.set_title('Masked Noise Projection', fontsize=11, fontweight='bold')
        ax4.set_xlabel('Detector')
        ax4.set_ylabel('Angle')
        plt.colorbar(im4, ax=ax4, fraction=0.046)

        # ===== Row 2: Reconstruction and Reprojection =====
        # Reconstructed image
        ax5 = plt.subplot(4, 4, 5)
        im5 = ax5.imshow(reconstructed, cmap='gray')
        ax5.set_title('Reconstructed Image', fontsize=11, fontweight='bold')
        ax5.axis('off')
        plt.colorbar(im5, ax=ax5, fraction=0.046)

        # Reprojection
        ax6 = plt.subplot(4, 4, 6)
        im6 = ax6.imshow(reprojection, cmap='gray', aspect='auto')
        ax6.set_title('Reprojection', fontsize=11, fontweight='bold')
        ax6.set_xlabel('Detector')
        ax6.set_ylabel('Angle')
        plt.colorbar(im6, ax=ax6, fraction=0.046)

        # Masked reprojection difference
        ax7 = plt.subplot(4, 4, 7)
        reproj_diff = (reprojection - masked_noise_proj) * mask
        im7 = ax7.imshow(reproj_diff, cmap='seismic', aspect='auto',
                         vmin=-np.abs(reproj_diff).max(),
                         vmax=np.abs(reproj_diff).max())
        ax7.set_title('Masked Difference (Reproj - Original)', fontsize=11, fontweight='bold')
        ax7.set_xlabel('Detector')
        ax7.set_ylabel('Angle')
        plt.colorbar(im7, ax=ax7, fraction=0.046)

        # Difference histogram (masked region only)
        ax8 = plt.subplot(4, 4, 8)
        valid_diff = reproj_diff[mask > 0].flatten()
        ax8.hist(valid_diff, bins=100, density=True,
                 alpha=0.7, color='red', edgecolor='black', label='Masked Difference')
        ax8.set_xlabel('Pixel Value')
        ax8.set_ylabel('Probability Density')
        ax8.set_title('Masked Difference Distribution', fontsize=11, fontweight='bold')
        ax8.legend()
        ax8.grid(True, alpha=0.3)

        # ===== Row 3: Distribution Analysis =====
        # Raw noise histogram
        ax9 = plt.subplot(4, 4, 9)
        ax9.hist(raw_noise_proj.flatten(), bins=100, density=True,
                 alpha=0.7, color='blue', edgecolor='black', label='Raw Noise')
        x = np.linspace(-4, 4, 1000)
        ax9.plot(x, stats.norm.pdf(x, 0, 1), 'r-', linewidth=2, label='N(0,1) Theory')
        ax9.set_xlabel('Pixel Value')
        ax9.set_ylabel('Probability Density')
        ax9.set_title('Raw Noise Distribution', fontsize=11, fontweight='bold')
        ax9.legend()
        ax9.grid(True, alpha=0.3)

        # Masked noise histogram
        ax10 = plt.subplot(4, 4, 10)
        masked_values = masked_noise_proj[mask > 0].flatten()
        ax10.hist(masked_values, bins=100, density=True,
                  alpha=0.7, color='cyan', edgecolor='black', label='Masked Noise')
        mu_m, std_m = masked_noise_stats['mean'], masked_noise_stats['std']
        x_m = np.linspace(masked_values.min(), masked_values.max(), 1000)
        ax10.plot(x_m, stats.norm.pdf(x_m, mu_m, std_m),
                  'r-', linewidth=2, label=f'N({mu_m:.3f},{std_m:.3f}) Fit')
        ax10.set_xlabel('Pixel Value')
        ax10.set_ylabel('Probability Density')
        ax10.set_title('Masked Noise Distribution', fontsize=11, fontweight='bold')
        ax10.legend()
        ax10.grid(True, alpha=0.3)

        # Reconstructed image histogram
        ax11 = plt.subplot(4, 4, 11)
        ax11.hist(reconstructed.flatten(), bins=100, density=True,
                  alpha=0.7, color='green', edgecolor='black', label='Reconstructed')
        mu_r, std_r = recon_stats['mean'], recon_stats['std']
        x_r = np.linspace(reconstructed.min(), reconstructed.max(), 1000)
        ax11.plot(x_r, stats.norm.pdf(x_r, mu_r, std_r),
                  'r-', linewidth=2, label=f'N({mu_r:.3f},{std_r:.3f}) Fit')
        ax11.set_xlabel('Pixel Value')
        ax11.set_ylabel('Probability Density')
        ax11.set_title('Reconstructed Distribution', fontsize=11, fontweight='bold')
        ax11.legend()
        ax11.grid(True, alpha=0.3)

        # Reprojection histogram
        ax12 = plt.subplot(4, 4, 12)
        reproj_values = reprojection[mask > 0].flatten()
        ax12.hist(reproj_values, bins=100, density=True,
                  alpha=0.7, color='orange', edgecolor='black', label='Reprojection')
        mu_rp, std_rp = reproj_stats['mean'], reproj_stats['std']
        x_rp = np.linspace(reproj_values.min(), reproj_values.max(), 1000)
        ax12.plot(x_rp, stats.norm.pdf(x_rp, mu_rp, std_rp),
                  'r-', linewidth=2, label=f'N({mu_rp:.3f},{std_rp:.3f}) Fit')
        ax12.set_xlabel('Pixel Value')
        ax12.set_ylabel('Probability Density')
        ax12.set_title('Reprojection Distribution', fontsize=11, fontweight='bold')
        ax12.legend()
        ax12.grid(True, alpha=0.3)

        # ===== Row 4: Q-Q Plots and Summary =====
        # Q-Q plot (masked noise)
        ax13 = plt.subplot(4, 4, 13)
        stats.probplot(masked_values[::100], dist="norm", plot=ax13)
        ax13.set_title('Q-Q Plot: Masked Noise', fontsize=11, fontweight='bold')
        ax13.grid(True, alpha=0.3)

        # Q-Q plot (reconstructed)
        ax14 = plt.subplot(4, 4, 14)
        stats.probplot(reconstructed.flatten()[::100], dist="norm", plot=ax14)
        ax14.set_title('Q-Q Plot: Reconstructed', fontsize=11, fontweight='bold')
        ax14.grid(True, alpha=0.3)

        # Statistical metrics comparison
        ax15 = plt.subplot(4, 4, 15)
        metrics = ['Mean', 'Std Dev', 'Variance']
        raw_vals = [raw_noise_stats['mean'], raw_noise_stats['std'], raw_noise_stats['var']]
        masked_vals = [masked_noise_stats['mean'], masked_noise_stats['std'],
                       masked_noise_stats['var']]
        recon_vals = [recon_stats['mean'], recon_stats['std'], recon_stats['var']]
        reproj_vals = [reproj_stats['mean'], reproj_stats['std'], reproj_stats['var']]

        x_pos = np.arange(len(metrics))
        width = 0.2
        ax15.bar(x_pos - 1.5 * width, raw_vals, width, label='Raw Noise', alpha=0.8)
        ax15.bar(x_pos - 0.5 * width, masked_vals, width, label='Masked Noise', alpha=0.8)
        ax15.bar(x_pos + 0.5 * width, recon_vals, width, label='Reconstructed', alpha=0.8)
        ax15.bar(x_pos + 1.5 * width, reproj_vals, width, label='Reprojection', alpha=0.8)
        ax15.set_xticks(x_pos)
        ax15.set_xticklabels(metrics)
        ax15.set_ylabel('Value')
        ax15.set_title('Statistical Metrics Comparison', fontsize=11, fontweight='bold')
        ax15.legend(fontsize=8)
        ax15.grid(True, alpha=0.3, axis='y')

        # Statistical summary
        ax16 = plt.subplot(4, 4, 16)
        ax16.axis('off')

        info_text = f"""
Statistical Analysis Summary
{'=' * 45}

Raw Noise N(0,1):
  Mean:      {raw_noise_stats['mean']:>10.6f}
  Std Dev:   {raw_noise_stats['std']:>10.6f}
  Variance:  {raw_noise_stats['var']:>10.6f}
  Normality: p={raw_noise_stats['normality_p_value']:.4f}

Masked Noise (Valid Region Only):
  Mean:      {masked_noise_stats['mean']:>10.6f}
  Std Dev:   {masked_noise_stats['std']:>10.6f}
  Variance:  {masked_noise_stats['var']:>10.6f}
  Normality: p={masked_noise_stats['normality_p_value']:.4f}

Reconstructed Image:
  Mean:      {recon_stats['mean']:>10.6f}
  Std Dev:   {recon_stats['std']:>10.6f}
  Variance:  {recon_stats['var']:>10.6f}
  Normality: p={recon_stats['normality_p_value']:.4f}

Reprojection (Valid Region Only):
  Mean:      {reproj_stats['mean']:>10.6f}
  Std Dev:   {reproj_stats['std']:>10.6f}
  Variance:  {reproj_stats['var']:>10.6f}
  Normality: p={reproj_stats['normality_p_value']:.4f}

Key Findings:
  Mask Coverage: {mask.sum() / mask.size * 100:.2f}%
  Std Change: {((reproj_stats['std'] / masked_noise_stats['std'] - 1) * 100):.2f}%
  {'Maintains Normality' if reproj_stats['is_normal'] else 'Deviates from Normal'}
        """

        ax16.text(0.05, 0.5, info_text, fontsize=8,
                  verticalalignment='center', fontfamily='monospace',
                  bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.3))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\n✅ Results saved: {save_path}")

        plt.show()


def main():
    """Main function"""
    # 1. Configure geometry parameters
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

    # 2. Create analyzer
    analyzer = MaskedProjectionNoiseAnalyzer(
        geometry=geometry,
        reconstruction_method=ReconstructionMethod.FBP,
        filter_type=FilterType.RAMP,
        step_size=0.3,
        device='cuda'
    )

    # 3. Run analysis
    results = analyzer.run_analysis(
        mean=0.0,
        std=1.0
    )

    # 4. Plot results
    save_path = Path("masked_projection_noise_analysis.png")
    analyzer.plot_comprehensive_analysis(results, save_path=str(save_path))

    # 5. Save numerical data
    np.savez(
        "masked_projection_noise_data.npz",
        projection_M=results['projection_M'],
        mask=results['mask'],
        raw_noise_projection=results['raw_noise_projection'],
        masked_noise_projection=results['masked_noise_projection'],
        reconstructed_image=results['reconstructed_image'],
        reprojection=results['reprojection'],
        raw_noise_stats=results['raw_noise_stats'],
        masked_noise_stats=results['masked_noise_stats'],
        reconstructed_stats=results['reconstructed_stats'],
        reprojection_stats=results['reprojection_stats']
    )
    print(f"✅ Numerical data saved: masked_projection_noise_data.npz")


if __name__ == "__main__":
    main()
