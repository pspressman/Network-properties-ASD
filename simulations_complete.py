"""
L2R Complete Simulation Suite - Publication Ready
==================================================
Generates ALL figures AND tables for full reproducibility:

FIGURES:
- Figure 6: Parallel Network Precision (n² relationship)
- Figure 8: Distributed Network Information Capture (sin²θ)
- Figure 9: Functional Connectivity Paradox

TABLES:
- Table 1: Derivative approximation error versus sampling density
- Table 2: Information independence versus fiber angle
- Table 3: Functional connectivity versus signal complexity

Author: Peter Pressman / JONATHAN
Date: December 2024

Dependencies: pip install numpy matplotlib scipy pandas
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import matplotlib.gridspec as gridspec
from scipy.interpolate import interp1d
from scipy.fft import fft, fftfreq
from scipy import stats
import pandas as pd
import os

# =============================================================================
# PUBLICATION SETTINGS
# =============================================================================
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'mathtext.fontset': 'dejavusans',
    'font.size': 13,
    'axes.titlesize': 15,
    'axes.labelsize': 13,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
})

COLORS = {
    'true_signal': '#000000',
    'n1': '#cc0000',
    'n2': '#cc0000',
    'n5': '#00aa00',
    'n10': '#00aa00',
    'n15': '#0055ff',
    'n20': '#0055ff',
    'theoretical': '#cc0000',
    'linear_ref': '#00aa00',
    'nyquist': '#9467bd',
    'low_diversity': '#cc0000',
    'high_diversity': '#0055ff',
    'pc1': '#cc0000',
    'pc2': '#0055ff',
    'high_complexity': '#0055ff',
    'low_complexity': '#cc0000',
}

# =============================================================================
# TABLE 1: DERIVATIVE APPROXIMATION ERROR VS SAMPLING DENSITY
# =============================================================================

def generate_table1():
    """
    Table 1: Derivative approximation error versus sampling density.
    
    Validates Model A (Parallel Network Precision) by computing numerical
    derivative error for a compound waveform at varying sampling densities.
    """
    print("\n" + "="*60)
    print("GENERATING TABLE 1: Derivative Error vs Sampling Density")
    print("="*60)
    
    # Generate compound waveform (4 sinusoidal components)
    t_dense = np.linspace(0, 10, 10000)  # Dense reference
    
    def compound_waveform(t):
        return (np.sin(2*np.pi*0.5*t) + 
                0.6*np.sin(2*np.pi*1.2*t) + 
                0.4*np.sin(2*np.pi*2.5*t) + 
                0.2*np.sin(2*np.pi*4.0*t))
    
    def analytical_derivative(t):
        return (2*np.pi*0.5*np.cos(2*np.pi*0.5*t) + 
                0.6*2*np.pi*1.2*np.cos(2*np.pi*1.2*t) + 
                0.4*2*np.pi*2.5*np.cos(2*np.pi*2.5*t) + 
                0.2*2*np.pi*4.0*np.cos(2*np.pi*4.0*t))
    
    # Sampling density multipliers
    n_values = [1, 2, 3, 4, 5, 8, 10, 15, 20]
    base_samples = 50
    
    results = []
    
    for n in n_values:
        n_samples = base_samples * n
        t = np.linspace(0, 10, n_samples)
        f = compound_waveform(t)
        
        # Central difference derivative (excluding edges)
        dt = t[1] - t[0]
        df_numerical = np.zeros_like(f)
        df_numerical[1:-1] = (f[2:] - f[:-2]) / (2 * dt)
        
        # Analytical derivative
        df_analytical = analytical_derivative(t)
        
        # RMSE (excluding edge effects - first and last 10%)
        margin = int(0.1 * len(t))
        rmse = np.sqrt(np.mean((df_numerical[margin:-margin] - df_analytical[margin:-margin])**2))
        
        results.append({
            'n': n,
            'Samples': n_samples,
            'RMSE': rmse
        })
    
    # Calculate relative precision
    baseline_rmse = results[0]['RMSE']
    for r in results:
        r['Relative Precision'] = baseline_rmse / r['RMSE']
    
    # Power law fit
    log_n = np.log(np.array([r['n'] for r in results]))
    log_rmse = np.log(np.array([r['RMSE'] for r in results]))
    slope, intercept, r_value, p_value, std_err = stats.linregress(log_n, log_rmse)
    
    # Create DataFrame
    df = pd.DataFrame(results)
    df['RMSE'] = df['RMSE'].round(3)
    df['Relative Precision'] = df['Relative Precision'].round(2)
    
    print("\nTable 1. Derivative approximation error versus sampling density.")
    print(df.to_string(index=False))
    print(f"\nPower law: RMSE ∝ n^{slope:.2f} (R² = {r_value**2:.3f})")
    
    # Save to CSV
    df.to_csv('table_1_sampling_density.csv', index=False)
    print("Saved: table_1_sampling_density.csv")
    
    return df, slope, r_value**2


# =============================================================================
# TABLE 2: INFORMATION INDEPENDENCE VS FIBER ANGLE
# =============================================================================

def generate_table2():
    """
    Table 2: Information independence versus fiber angle.
    
    Validates Model B (Distributed Network Information Capture) by computing
    independent variance for signal pairs at various angular separations.
    
    Runs 100 simulations per angle and reports mean ± SD.
    """
    print("\n" + "="*60)
    print("GENERATING TABLE 2: Information Independence vs Fiber Angle")
    print("="*60)
    
    angles = [0, 10, 30, 45, 60, 85, 90]
    n_runs = 100
    n_samples = 10000
    
    results = []
    
    for theta in angles:
        theta_rad = np.deg2rad(theta)
        predicted = np.sin(theta_rad)**2
        r = np.cos(theta_rad)
        
        observed_list = []
        for seed in range(n_runs):
            np.random.seed(seed)
            x1 = np.random.randn(n_samples)
            x2 = r * x1 + np.sqrt(max(0, 1 - r**2)) * np.random.randn(n_samples)
            observed_r = np.corrcoef(x1, x2)[0, 1]
            observed_list.append(1 - observed_r**2)
        
        mean_obs = np.mean(observed_list)
        std_obs = np.std(observed_list)
        
        results.append({
            'Angle (θ)': f"{theta}°",
            'Predicted sin²(θ)': round(predicted, 3),
            'Observed (mean ± SD)': f"{mean_obs:.3f} ± {std_obs:.3f}"
        })
    
    df = pd.DataFrame(results)
    
    print("\nTable 2. Information independence versus fiber angle.")
    print(f"(n = {n_runs} simulations per angle, {n_samples} samples each)")
    print(df.to_string(index=False))
    
    # Save to CSV
    df.to_csv('table_2_angular_diversity.csv', index=False)
    print("Saved: table_2_angular_diversity.csv")
    
    return df


# =============================================================================
# TABLE 3: FUNCTIONAL CONNECTIVITY VS SIGNAL COMPLEXITY
# =============================================================================

def generate_table3():
    """
    Table 3: Functional connectivity versus signal complexity.
    
    Validates Model C (Hyperconnectivity Paradox) by computing inter-region
    correlation across varying levels of signal complexity.
    
    Model: Both regions share a base oscillation. Rich connectivity adds
    independent frequency components on top. When those are lost (impoverished),
    only the shared base remains, producing high correlation — the paradox.
    
    Runs 100 simulations per condition and reports mean ± SD.
    """
    print("\n" + "="*60)
    print("GENERATING TABLE 3: Functional Connectivity vs Complexity")
    print("="*60)
    
    n_samples = 1000
    t = np.linspace(0, 10, n_samples)
    
    # Shared infrastructure - identical in both regions
    shared_base = np.sin(2*np.pi*1*t)  # 1 Hz base rhythm
    
    # Conditions: number of independent components added
    conditions = [
        ('Impoverished connectivity', 'Low', 0),
        ('Moderate connectivity', 'Mid', 4),
        ('Rich connectivity', 'High', 8)
    ]
    
    n_runs = 100
    results = []
    
    for condition_name, complexity_label, n_independent in conditions:
        correlations = []
        
        for seed in range(n_runs):
            np.random.seed(seed)
            
            # Both regions start with shared base
            region1 = shared_base.copy()
            region2 = shared_base.copy()
            
            # Add independent components (different phases for each region)
            for i in range(n_independent):
                freq = 2 + i * 0.7  # Higher frequencies than base
                phase1 = np.random.uniform(0, 2*np.pi)
                phase2 = np.random.uniform(0, 2*np.pi)
                region1 += 0.5 * np.sin(2*np.pi*freq*t + phase1)
                region2 += 0.5 * np.sin(2*np.pi*freq*t + phase2)
            
            correlations.append(np.corrcoef(region1, region2)[0, 1])
        
        mean_corr = np.mean(correlations)
        std_corr = np.std(correlations)
        
        results.append({
            'Condition': condition_name,
            'Complexity': complexity_label,
            'Inter-region Correlation (mean ± SD)': f"{mean_corr:.2f} ± {std_corr:.2f}"
        })
    
    df = pd.DataFrame(results)
    
    print("\nTable 3. Functional connectivity versus signal complexity.")
    print(f"(n = {n_runs} simulations per condition)")
    print(df.to_string(index=False))
    print("\nAs predicted, reduced signal complexity (reflecting impoverished")
    print("distributed connectivity) paradoxically produces higher apparent")
    print("functional connectivity.")
    
    # Save to CSV
    df.to_csv('table_3_connectivity_paradox.csv', index=False)
    print("Saved: table_3_connectivity_paradox.csv")
    
    return df


# =============================================================================
# FIGURE 6: PARALLEL NETWORK PRECISION (from original code)
# =============================================================================

def generate_bandlimited_signal(t, n_components, f_max, seed=42):
    np.random.seed(seed)
    frequencies = np.linspace(0.5, f_max, n_components)
    signal = np.zeros_like(t)
    for i, freq in enumerate(frequencies):
        amplitude = 1.0 / (1 + 0.1 * i)
        phase = np.random.uniform(0, 2 * np.pi)
        signal += amplitude * np.sin(2 * np.pi * freq * t + phase)
    return signal, frequencies


def simulate_fiber_sampling(n_fibers, t, true_signal, refractory_period):
    dt = t[1] - t[0]
    samples_per_refractory = int(refractory_period / dt)
    
    all_times, all_values = [], []
    for fiber_idx in range(n_fibers):
        phase_offset = int(fiber_idx * samples_per_refractory / n_fibers)
        sample_indices = np.arange(phase_offset, len(t), samples_per_refractory)
        all_times.extend(t[sample_indices])
        all_values.extend(true_signal[sample_indices])
    
    sorted_idx = np.argsort(all_times)
    combined_times = np.array(all_times)[sorted_idx]
    combined_values = np.array(all_values)[sorted_idx]
    
    unique_mask = np.diff(combined_times, prepend=-1) > dt/2
    combined_times = combined_times[unique_mask]
    combined_values = combined_values[unique_mask]
    
    if len(combined_times) > 1:
        interp_func = interp1d(combined_times, combined_values, kind='linear',
                               bounds_error=False, fill_value=(combined_values[0], combined_values[-1]))
        reconstructed = interp_func(t)
    else:
        reconstructed = np.full_like(t, np.nan)
    
    return {'sample_times': combined_times, 'sample_values': combined_values,
            'reconstructed': reconstructed}


def calculate_metrics(true_signal, reconstructed):
    valid = ~np.isnan(reconstructed)
    rms_error = np.sqrt(np.mean((true_signal[valid] - reconstructed[valid])**2))
    signal_rms = np.sqrt(np.mean(true_signal**2))
    nrms_error = rms_error / signal_rms
    return {'nrms_error': nrms_error, 'precision': 1/nrms_error if nrms_error > 0 else np.inf}


def plot_figure_6():
    """Generate Figure 6: Parallel fiber precision with n² scaling."""
    print("\n" + "="*60)
    print("GENERATING FIGURE 6: Parallel Network Precision")
    print("="*60)
    
    refractory_period = 0.1
    f_max = 50
    n_components = 12
    nyquist_n = 2 * f_max * refractory_period
    
    duration, dt = 2.0, 0.001
    t = np.arange(0, duration, dt)
    true_signal, frequencies = generate_bandlimited_signal(t, n_components, f_max)
    
    fiber_counts = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20])
    results = []
    for n in fiber_counts:
        sim = simulate_fiber_sampling(n, t, true_signal, refractory_period)
        metrics = calculate_metrics(true_signal, sim['reconstructed'])
        metrics['n'] = n
        results.append(metrics)
    
    fig = plt.figure(figsize=(14, 9))
    
    # Panel A: Signal
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.set_title(f"A. Test Signal (f_max = {f_max} Hz)")
    ax1.plot(t[:500] * 1000, true_signal[:500], color=COLORS['true_signal'], linewidth=1.2)
    ax1.set_xlabel('Time (ms)')
    ax1.set_ylabel('Amplitude')
    ax1.grid(alpha=0.3)
    
    # Panel B: Temporal multiplexing
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.set_title("B. Temporal Multiplexing")
    t_window = t[:300]
    sig_window = true_signal[:300]
    ax2.plot(t_window * 1000, sig_window, color=COLORS['true_signal'], linewidth=2, zorder=1)
    
    for n_ex, color_key, ms in [(1, 'n1', 120), (5, 'n5', 50), (15, 'n15', 20)]:
        sim = simulate_fiber_sampling(n_ex, t_window, sig_window, refractory_period)
        ax2.scatter(sim['sample_times'] * 1000, sim['sample_values'],
                   s=ms, c=COLORS[color_key], alpha=0.8, zorder=2, edgecolors='none')
    
    ax2.set_xlabel('Time (ms)')
    ax2.set_ylabel('Amplitude')
    ax2.grid(alpha=0.3)
    
    # Panel C: Reconstruction
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.set_title("C. Signal Reconstruction")
    t_window = t[:500]
    sig_window = true_signal[:500]
    ax3.plot(t_window * 1000, sig_window, color='#888888', linewidth=2.5, alpha=0.6, zorder=1)
    
    for n_ex, color_key, ls in [(2, 'n2', '--'), (5, 'n5', '-.'), (15, 'n15', '-')]:
        sim = simulate_fiber_sampling(n_ex, t_window, sig_window, refractory_period)
        ax3.plot(t_window * 1000, sim['reconstructed'], color=COLORS[color_key],
                linestyle=ls, linewidth=1.8, zorder=2)
    
    ax3.set_xlabel('Time (ms)')
    ax3.set_ylabel('Amplitude')
    ax3.grid(alpha=0.3)
    
    # Panel D: Precision vs fiber count
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.set_title(r"D. Precision vs Fiber Count")
    
    n_vals = np.array([r['n'] for r in results])
    precisions = np.array([r['precision'] for r in results])
    precision_norm = precisions / precisions[0]
    
    ax4.plot(n_vals, precision_norm, 'o-', color=COLORS['n15'], markersize=8, linewidth=2)
    
    n_theory = np.linspace(1, 22, 100)
    ax4.plot(n_theory, n_theory**2, '--', color=COLORS['theoretical'], linewidth=2, alpha=0.7)
    ax4.plot(n_theory, n_theory, ':', color=COLORS['linear_ref'], linewidth=2, alpha=0.7)
    ax4.axvline(x=nyquist_n, color=COLORS['nyquist'], linestyle=':', linewidth=2, alpha=0.8)
    
    ax4.set_xlabel('Number of Parallel Fibers (n)')
    ax4.set_ylabel('Relative Precision')
    ax4.grid(alpha=0.3)
    ax4.set_xlim(0, 22)
    ax4.set_ylim(0, 420)
    
    # Panel E: Error (log-log)
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.set_title("E. Reconstruction Error")
    
    errors = np.array([r['nrms_error'] for r in results])
    ax5.loglog(n_vals, errors, 'o-', color=COLORS['n15'], markersize=8, linewidth=2)
    ax5.loglog(n_theory, errors[0] / n_theory**2, '--', color=COLORS['theoretical'], linewidth=2, alpha=0.7)
    ax5.loglog(n_theory, errors[0] / n_theory, ':', color=COLORS['linear_ref'], linewidth=2, alpha=0.7)
    ax5.axvline(x=nyquist_n, color=COLORS['nyquist'], linestyle=':', linewidth=2, alpha=0.8)
    
    ax5.set_xlabel('Number of Parallel Fibers (n)')
    ax5.set_ylabel('Normalized RMS Error')
    ax5.grid(alpha=0.3, which='both')
    
    # Panel F: Legend
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.set_title("F. Legend")
    ax6.axis('off')
    
    y_start, y_step = 0.92, 0.09
    x_line, x_text = 0.08, 0.22
    
    def add_line(y, color, style, label):
        ax6.plot([x_line, x_line + 0.1], [y, y], color=color, linestyle=style,
                linewidth=2.5, transform=ax6.transAxes)
        ax6.text(x_text, y, label, fontsize=14, va="center", transform=ax6.transAxes)
    
    def add_scatter(y, color, size, label):
        ax6.scatter([x_line + 0.05], [y], color=color, s=size, transform=ax6.transAxes)
        ax6.text(x_text, y, label, fontsize=14, va="center", transform=ax6.transAxes)
    
    y = y_start
    add_line(y, COLORS['true_signal'], '-', 'True signal / Results'); y -= y_step
    add_scatter(y, COLORS['n1'], 80, 'n = 1 (10 Hz)'); y -= y_step
    add_scatter(y, COLORS['n5'], 60, 'n = 5 (50 Hz)'); y -= y_step
    add_scatter(y, COLORS['n15'], 50, 'n = 15 (150 Hz)'); y -= y_step
    y -= 0.02
    add_line(y, COLORS['theoretical'], '--', r'Theoretical n$^2$ / 1/n$^2$'); y -= y_step
    add_line(y, COLORS['linear_ref'], ':', 'Linear reference'); y -= y_step
    add_line(y, COLORS['nyquist'], ':', 'Nyquist threshold'); y -= y_step
    y -= 0.02
    ax6.text(0.05, y, 'Parameters:', fontsize=14, fontweight="bold", transform=ax6.transAxes)
    y -= 0.07
    ax6.text(0.05, y, f'f_max={f_max} Hz, refractory={int(refractory_period*1000)} ms', 
             fontsize=13, transform=ax6.transAxes)
    
    plt.tight_layout()
    plt.savefig('figure_6_final.png', dpi=300, bbox_inches='tight')
    print("Saved: figure_6_final.png")
    return fig


# =============================================================================
# FIGURE 8: DISTRIBUTED NETWORK INFORMATION CAPTURE (sin²θ)
# =============================================================================

def sin_squared_info_capture(angle_degrees, baseline_info):
    angle_rad = np.deg2rad(angle_degrees)
    additional_info = (100.0 - baseline_info) * np.sin(angle_rad)**2
    return baseline_info + additional_info


def plot_figure_8():
    """Generate Figure 8: Angular diversity and sin²θ information capture."""
    print("\n" + "="*60)
    print("GENERATING FIGURE 8: Distributed Network (sin²θ)")
    print("="*60)
    
    from mpl_toolkits.mplot3d import Axes3D
    
    fig = plt.figure(figsize=(15, 12))
    
    np.random.seed(42)
    eigenvalues_true = np.array([5.0, 3.0, 2.0])
    
    n_points = 300
    uncorrelated = np.random.randn(n_points, 3) * np.sqrt(eigenvalues_true)
    Q, _ = np.linalg.qr(np.random.randn(3, 3))
    data_3d = uncorrelated @ Q.T
    
    cov = np.cov(data_3d.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    var_pc1 = eigenvalues[0] / np.sum(eigenvalues) * 100
    var_pc2 = eigenvalues[1] / np.sum(eigenvalues) * 100
    var_pc3 = eigenvalues[2] / np.sum(eigenvalues) * 100
    
    # Panel A: Limited Angular Diversity
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.set_title("A. Limited Angular Diversity", fontsize=14)
    
    source = plt.Circle((-2, 0), 0.8, fc='#8fbcbb', ec='#5e81ac', alpha=0.7)
    ax1.add_patch(source)
    ax1.text(-2, 0, "Source", ha='center', va='center', fontsize=12, fontweight='bold')
    
    target = plt.Circle((2, 0), 0.8, fc='#ebcb8b', ec='#d08770', alpha=0.7)
    ax1.add_patch(target)
    ax1.text(2, 0, "Target", ha='center', va='center', fontsize=12, fontweight='bold')
    
    for i in range(8):
        y = -0.7 + i * 0.2
        ax1.plot([-1.2, 1.2], [y, y], color=COLORS['low_diversity'], lw=1.5, alpha=0.7)
        ax1.arrow(1.0, y, 0.15, 0, head_width=0.08, head_length=0.08,
                 fc=COLORS['low_diversity'], ec=COLORS['low_diversity'], alpha=0.7)
    
    ax1.text(0, -1.6, "Parallel fibers: One dimension", ha='center', fontsize=12,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    ax1.set_xlim(-3, 3); ax1.set_ylim(-2, 1.5)
    ax1.set_xticks([]); ax1.set_yticks([])
    for spine in ax1.spines.values(): spine.set_visible(False)
    
    # Panel B: High Angular Diversity
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.set_title("B. High Angular Diversity", fontsize=14)
    
    source = plt.Circle((-2, 0), 0.8, fc='#8fbcbb', ec='#5e81ac', alpha=0.7)
    ax2.add_patch(source)
    ax2.text(-2, 0, "Source", ha='center', va='center', fontsize=12, fontweight='bold')
    
    target = plt.Circle((2, 0), 0.8, fc='#ebcb8b', ec='#d08770', alpha=0.7)
    ax2.add_patch(target)
    ax2.text(2, 0, "Target", ha='center', va='center', fontsize=12, fontweight='bold')
    
    angles = np.linspace(-60, 60, 8)
    for i, angle in enumerate(angles):
        rad = np.deg2rad(angle)
        y1 = -0.7 + i * 0.2
        y2 = y1 + np.tan(rad) * 2.4
        ax2.plot([-1.2, 1.2], [y1, y2], color=COLORS['high_diversity'], lw=1.5, alpha=0.7)
    
    ax2.text(0, -1.6, "Distributed fibers: Multiple dimensions", ha='center', fontsize=12,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    ax2.set_xlim(-3, 3); ax2.set_ylim(-2, 1.5)
    ax2.set_xticks([]); ax2.set_yticks([])
    for spine in ax2.spines.values(): spine.set_visible(False)
    
    # Panel C: 3D data with PC1 only
    ax3 = fig.add_subplot(2, 3, 3, projection='3d')
    ax3.set_title(f"C. PC1 Only: {var_pc1:.0f}% Captured", fontsize=14)
    
    ax3.scatter(data_3d[:, 0], data_3d[:, 1], data_3d[:, 2], s=15, alpha=0.4, c='gray')
    
    scale = 4
    v1 = eigenvectors[:, 0] * scale
    ax3.quiver(0, 0, 0, v1[0], v1[1], v1[2], color=COLORS['pc1'], 
               arrow_length_ratio=0.1, linewidth=3)
    
    ax3.set_xlabel('X'); ax3.set_ylabel('Y'); ax3.set_zlabel('Z')
    ax3.set_xlim(-6, 6); ax3.set_ylim(-6, 6); ax3.set_zlim(-6, 6)
    
    # Panel D: 3D data with all PCs
    ax4 = fig.add_subplot(2, 3, 4, projection='3d')
    ax4.set_title(f"D. All PCs: 100% Captured", fontsize=14)
    
    ax4.scatter(data_3d[:, 0], data_3d[:, 1], data_3d[:, 2], s=15, alpha=0.4, c='gray')
    
    colors_pc = [COLORS['pc1'], COLORS['linear_ref'], COLORS['pc2']]
    
    for i in range(3):
        v = eigenvectors[:, i] * scale * (1 - 0.2*i)
        ax4.quiver(0, 0, 0, v[0], v[1], v[2], color=colors_pc[i],
                  arrow_length_ratio=0.1, linewidth=3-i*0.5)
    
    ax4.set_xlabel('X'); ax4.set_ylabel('Y'); ax4.set_zlabel('Z')
    ax4.set_xlim(-6, 6); ax4.set_ylim(-6, 6); ax4.set_zlim(-6, 6)
    
    # Panel E: sin²θ cumulative capture
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.set_title(r"E. Information Capture: sin$^2$($\theta$)", fontsize=14)
    
    angles_plot = np.linspace(0, 90, 100)
    info = [sin_squared_info_capture(a, var_pc1) for a in angles_plot]
    
    ax5.plot(angles_plot, info, '-', linewidth=3, color=COLORS['high_diversity'])
    ax5.axhline(y=var_pc1, color=COLORS['low_diversity'], linestyle='--', alpha=0.7, linewidth=2)
    ax5.axhline(y=100, color=COLORS['high_diversity'], linestyle='--', alpha=0.7, linewidth=2)
    
    key_angles = [10, 45, 90]
    key_colors = [COLORS['low_diversity'], COLORS['linear_ref'], COLORS['high_diversity']]
    for angle, color in zip(key_angles, key_colors):
        y_val = sin_squared_info_capture(angle, var_pc1)
        ax5.plot(angle, y_val, 'o', markersize=12, color=color)
    
    ax5.set_xlabel(r'Angular Diversity $\theta$ (degrees)')
    ax5.set_ylabel('Information Captured (%)')
    ax5.set_xlim(0, 95); ax5.set_ylim(var_pc1 - 5, 105)
    ax5.grid(alpha=0.3)
    
    # Cumulative bar chart inset
    ax5_inset = ax5.inset_axes([0.55, 0.15, 0.4, 0.35])
    x_pos = [0, 1, 2]
    pcs = ['PC1', '+PC2', '+PC3']
    cumulative = [var_pc1, var_pc1 + var_pc2, 100]
    bars = ax5_inset.bar(x_pos, cumulative, color=[COLORS['pc1'], COLORS['linear_ref'], COLORS['pc2']])
    ax5_inset.set_xticks(x_pos)
    ax5_inset.set_xticklabels(pcs)
    ax5_inset.set_ylabel('%', fontsize=10)
    ax5_inset.set_ylim(0, 110)
    ax5_inset.tick_params(labelsize=9)
    for bar, val in zip(bars, cumulative):
        ax5_inset.text(bar.get_x() + bar.get_width()/2, val + 2, f'{val:.0f}%', 
                      ha='center', fontsize=10)
    
    # Panel F: Legend
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.set_title("F. Legend", fontsize=14)
    ax6.axis('off')
    
    y_start, y_step = 0.92, 0.09
    x_line, x_text = 0.08, 0.25
    
    def add_line(y, color, style, label):
        ax6.plot([x_line, x_line + 0.12], [y, y], color=color, linestyle=style,
                linewidth=2.5, transform=ax6.transAxes)
        ax6.text(x_text, y, label, fontsize=14, va="center", transform=ax6.transAxes)
    
    def add_scatter(y, color, size, label):
        ax6.scatter([x_line + 0.06], [y], color=color, s=size, transform=ax6.transAxes)
        ax6.text(x_text, y, label, fontsize=14, va="center", transform=ax6.transAxes)
    
    y = y_start
    add_line(y, COLORS['pc1'], '-', f'PC1 ({var_pc1:.0f}% variance)'); y -= y_step
    add_line(y, COLORS['linear_ref'], '-', f'PC2 ({var_pc2:.0f}% variance)'); y -= y_step
    add_line(y, COLORS['pc2'], '-', f'PC3 ({var_pc3:.0f}% variance)'); y -= y_step
    y -= 0.02
    add_line(y, COLORS['low_diversity'], '--', f'Baseline (PC1 only)'); y -= y_step
    add_line(y, COLORS['high_diversity'], '--', 'Complete (100%)'); y -= y_step
    y -= 0.02
    add_scatter(y, COLORS['low_diversity'], 80, r'$\theta$ = 10°'); y -= y_step
    add_scatter(y, COLORS['linear_ref'], 80, r'$\theta$ = 45°'); y -= y_step
    add_scatter(y, COLORS['high_diversity'], 80, r'$\theta$ = 90°'); y -= y_step
    y -= 0.02
    ax6.text(0.05, y, 'Key insight:', fontsize=14, fontweight="bold", transform=ax6.transAxes)
    y -= 0.07
    ax6.text(0.05, y, f'PC1 alone misses {100-var_pc1:.0f}% of variance', 
             fontsize=13, transform=ax6.transAxes)
    
    plt.tight_layout()
    plt.savefig('figure_8_final.png', dpi=300, bbox_inches='tight')
    print("Saved: figure_8_final.png")
    return fig


# =============================================================================
# FIGURE 9: FUNCTIONAL CONNECTIVITY PARADOX
# =============================================================================

def plot_figure_9():
    """Generate Figure 9: The hyperconnectivity paradox."""
    print("\n" + "="*60)
    print("GENERATING FIGURE 9: Functional Connectivity Paradox")
    print("="*60)
    
    fig = plt.figure(figsize=(14, 9))
    n_samples = 1000
    
    # Panel A: Example signals
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.set_title("A. Signal Complexity Comparison", fontsize=14)
    
    t = np.linspace(0, 2, 200)
    
    np.random.seed(42)
    high_complex = np.zeros_like(t)
    for i in range(8):
        freq = 0.5 + i * 1.1 + np.random.uniform(-0.2, 0.2)
        phase = np.random.uniform(0, 2*np.pi)
        high_complex += np.sin(2*np.pi*freq*t + phase)
    high_complex += np.random.normal(0, 0.2, len(t))
    
    low_complex = np.sin(2*np.pi*1*t) + 0.3*np.sin(2*np.pi*2*t)
    
    ax1.plot(t, high_complex + 6, color=COLORS['high_complexity'], linewidth=1.2, label='High complexity')
    ax1.plot(t, low_complex, color=COLORS['low_complexity'], linewidth=1.2, label='Low complexity')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Amplitude (offset)')
    ax1.legend(loc='upper right')
    ax1.grid(alpha=0.3)
    
    # Panel B: FC vs complexity (matching Table 3 model)
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.set_title("B. Connectivity vs Complexity", fontsize=14)
    
    # Shared base oscillation
    t_sim = np.linspace(0, 10, n_samples)
    shared_base = np.sin(2*np.pi*1*t_sim)
    
    # Vary number of independent components from 0 to 8
    n_independent_range = np.linspace(0, 8, 15)
    connectivities = []
    
    np.random.seed(42)
    for n_indep in n_independent_range:
        n_indep_int = int(round(n_indep))
        
        region1 = shared_base.copy()
        region2 = shared_base.copy()
        
        for i in range(n_indep_int):
            freq = 2 + i * 0.7
            phase1 = np.random.uniform(0, 2*np.pi)
            phase2 = np.random.uniform(0, 2*np.pi)
            region1 += 0.5 * np.sin(2*np.pi*freq*t_sim + phase1)
            region2 += 0.5 * np.sin(2*np.pi*freq*t_sim + phase2)
        
        connectivities.append(np.corrcoef(region1, region2)[0, 1])
    
    # X-axis: normalize to 0-1 complexity scale
    complexity_levels = n_independent_range / 8.0
    
    ax2.plot(complexity_levels, connectivities, 'o-', color=COLORS['true_signal'], 
             markersize=8, linewidth=2)
    ax2.set_xlabel('Signal Complexity (# independent components / 8)')
    ax2.set_ylabel('Apparent Functional Connectivity')
    ax2.grid(alpha=0.3)
    
    ax2.annotate("Low complexity\n= HIGH FC", xy=(complexity_levels[1], connectivities[1]),
                xytext=(0.3, connectivities[1]-0.1), fontsize=11, color=COLORS['low_complexity'],
                arrowprops=dict(arrowstyle='->', color=COLORS['low_complexity']))
    ax2.annotate("High complexity\n= LOW FC", xy=(complexity_levels[-2], connectivities[-2]),
                xytext=(0.5, connectivities[-2]+0.15), fontsize=11, color=COLORS['high_complexity'],
                arrowprops=dict(arrowstyle='->', color=COLORS['high_complexity']))
    
    # Panel C: Correlation mechanism
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.set_title("C. Correlation Mechanism", fontsize=14)
    
    t = np.linspace(0, 5, 500)
    simple1 = np.sin(2*np.pi*1*t) + 0.1*np.random.randn(500)
    simple2 = np.sin(2*np.pi*1*t) + 0.1*np.random.randn(500)
    complex1 = np.sin(2*np.pi*1*t) + 0.5*np.sin(2*np.pi*2.3*t+1) + 0.3*np.sin(2*np.pi*3.7*t+2)
    complex2 = np.sin(2*np.pi*1*t) + 0.5*np.sin(2*np.pi*2.5*t+0.5) + 0.3*np.sin(2*np.pi*3.2*t+1.5)
    
    corr_simple = np.corrcoef(simple1, simple2)[0, 1]
    corr_complex = np.corrcoef(complex1, complex2)[0, 1]
    
    ax3.plot(t, simple1 + 4, color=COLORS['low_complexity'], linewidth=1, alpha=0.9)
    ax3.plot(t, simple2 + 4, color=COLORS['low_complexity'], linewidth=1, alpha=0.5, linestyle='--')
    ax3.plot(t, complex1, color=COLORS['high_complexity'], linewidth=1, alpha=0.9)
    ax3.plot(t, complex2, color=COLORS['high_complexity'], linewidth=1, alpha=0.5, linestyle='--')
    
    ax3.text(2.5, 2.5, f"Simple: r = {corr_simple:.2f}", fontsize=12, color=COLORS['low_complexity'],
             ha='center', fontweight='bold')
    ax3.text(2.5, -2, f"Complex: r = {corr_complex:.2f}", fontsize=12, color=COLORS['high_complexity'],
             ha='center', fontweight='bold')
    
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Signal (offset)')
    ax3.grid(alpha=0.3)
    
    # Panel D: Schematic
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.set_title("D. The Paradox Mechanism", fontsize=14)
    ax4.axis('off')
    
    box_props = dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black', linewidth=2)
    
    ax4.text(0.2, 0.85, "Reduced\nDistributed\nConnectivity", ha='center', va='center',
             fontsize=12, bbox=box_props, transform=ax4.transAxes)
    ax4.annotate('', xy=(0.2, 0.65), xytext=(0.2, 0.72), 
                arrowprops=dict(arrowstyle='->', lw=2), transform=ax4.transAxes)
    
    ax4.text(0.2, 0.50, "Fewer\nIndependent\nSources", ha='center', va='center',
             fontsize=12, bbox=box_props, transform=ax4.transAxes)
    ax4.annotate('', xy=(0.2, 0.30), xytext=(0.2, 0.37),
                arrowprops=dict(arrowstyle='->', lw=2), transform=ax4.transAxes)
    
    ax4.text(0.2, 0.15, "Lower Signal\nComplexity", ha='center', va='center',
             fontsize=12, bbox=box_props, transform=ax4.transAxes)
    ax4.annotate('', xy=(0.50, 0.15), xytext=(0.38, 0.15),
                arrowprops=dict(arrowstyle='->', lw=2), transform=ax4.transAxes)
    
    ax4.text(0.75, 0.15, "HIGHER\nApparent FC", ha='center', va='center',
             fontsize=14, fontweight="bold", color=COLORS['low_complexity'],
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#ffe0e0', edgecolor=COLORS['low_complexity'], linewidth=2),
             transform=ax4.transAxes)
    
    ax4.text(0.75, 0.70, "THE PARADOX:\nReduced integration\nlooks like\nhyperconnectivity", 
             ha='center', va='center', fontsize=12, style='italic',
             bbox=dict(boxstyle='round', facecolor='#fff8dc', edgecolor='#daa520', linewidth=1.5),
             transform=ax4.transAxes)
    
    # Panel E: Clinical implications
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.set_title("E. Clinical Implications", fontsize=14)
    ax5.axis('off')
    
    implications = """
• High correlation ≠ High integration

• "Hyperconnectivity" may indicate
  impoverished information processing

• Need complexity-aware connectivity
  measures for accurate interpretation

• Explains paradoxical findings in
  autism neuroimaging literature:
  
  - Increased FC in some measures
  - Reduced signal complexity
  - Dimensional compression
"""
    ax5.text(0.05, 0.95, implications, fontsize=12, va='top', ha='left',
             transform=ax5.transAxes, family='sans-serif')
    
    # Panel F: Legend
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.set_title("F. Legend", fontsize=14)
    ax6.axis('off')
    
    y_start, y_step = 0.90, 0.11
    x_line, x_text = 0.08, 0.25
    
    def add_line(y, color, style, label):
        ax6.plot([x_line, x_line + 0.12], [y, y], color=color, linestyle=style,
                linewidth=2.5, transform=ax6.transAxes)
        ax6.text(x_text, y, label, fontsize=14, va="center", transform=ax6.transAxes)
    
    y = y_start
    add_line(y, COLORS['high_complexity'], '-', 'High complexity signal'); y -= y_step
    add_line(y, COLORS['low_complexity'], '-', 'Low complexity signal'); y -= y_step
    add_line(y, COLORS['true_signal'], '-', 'FC measurement'); y -= y_step
    y -= 0.05
    ax6.text(0.05, y, 'Key Finding:', fontsize=14, fontweight="bold", transform=ax6.transAxes)
    y -= 0.10
    ax6.text(0.05, y, 'Complexity ↓  →  Apparent FC ↑', fontsize=12, transform=ax6.transAxes)
    y -= 0.10
    ax6.text(0.05, y, '(Inverse relationship)', fontsize=12, style='italic', transform=ax6.transAxes)
    
    plt.tight_layout()
    plt.savefig('figure_9_final.png', dpi=300, bbox_inches='tight')
    print("Saved: figure_9_final.png")
    return fig


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("L2R COMPLETE SIMULATION SUITE")
    print("Functional Properties of Focused vs. Distributed Edges")
    print("in Dynamic Topographic Informational Networks")
    print("=" * 70)
    
    # Generate Tables
    print("\n" + "="*70)
    print("PART 1: GENERATING TABLES")
    print("="*70)
    
    table1, slope, r2 = generate_table1()
    table2 = generate_table2()
    table3 = generate_table3()
    
    # Generate Figures
    print("\n" + "="*70)
    print("PART 2: GENERATING FIGURES")
    print("="*70)
    
    fig6 = plot_figure_6()
    fig8 = plot_figure_8()
    fig9 = plot_figure_9()
    
    # Summary
    print("\n" + "="*70)
    print("COMPLETE - ALL OUTPUTS GENERATED")
    print("="*70)
    print("\nTables (CSV):")
    print("  - table_1_sampling_density.csv")
    print("  - table_2_angular_diversity.csv")
    print("  - table_3_connectivity_paradox.csv")
    print("\nFigures (PNG):")
    print("  - figure_4_final.png")
    print("  - figure_5_final.png")
    print("  - figure_6_final.png")
    print("\nAll simulations use fixed random seeds for reproducibility.")
    
    plt.show()
