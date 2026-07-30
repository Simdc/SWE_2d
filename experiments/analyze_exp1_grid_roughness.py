import os
import sys
import glob
import json
import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import label, center_of_mass

# Set publication-quality plot style
plt.style.use('seaborn-v0_8-paper' if 'seaborn-v0_8-paper' in plt.style.available else 'default')
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.autolayout': True
})

# ==============================================================================
# 1. OKUBO-WEISS VORTEX IDENTIFICATION ALGORITHM
# ==============================================================================

def analyze_vortices_okubo_weiss(u0, v0, dx, dy, sigma_b=2.5, q_factor=0.2):
    """
    Identifies coherent vortices using the Okubo-Weiss Q-criterion:
    Q = Sn^2 + Ss^2 - zeta^2
    Vortex cores are identified where Q < -q_factor * std(Q).
    """
    # 1. Strain and Vorticity Tensors
    dudx, dudy = np.gradient(u0, dx, dy, axis=(0, 1))
    dvdx, dvdy = np.gradient(v0, dx, dy, axis=(0, 1))
    
    zeta = dvdx - dudy                  # Relative vorticity
    Sn = dudx - dvdy                    # Normal strain rate
    Ss = dvdx + dudy                    # Shear strain rate
    
    # 2. Compute Q-parameter
    Q = Sn**2 + Ss**2 - zeta**2
    
    # Thresholding for vortex core detection
    Q_std = np.std(Q)
    Q_threshold = -q_factor * Q_std
    vortex_mask = (Q < Q_threshold) & (np.abs(zeta) > 0.05)
    
    # 3. Label Connected Regions (Vortex Cores)
    labeled_array, num_features = label(vortex_mask)
    
    radii = []
    cell_area = dx * dy
    for i in range(1, num_features + 1):
        core_area = np.sum(labeled_array == i) * cell_area
        r_eq = np.sqrt(core_area / np.pi)
        radii.append(r_eq)
        
    avg_radius = np.mean(radii) if radii else 0.0
    return num_features, avg_radius, radii, zeta, Q


# ==============================================================================
# 2. DATASET READER & METRIC EXTRACTION
# ==============================================================================

def load_and_process_experiments(data_dir):
    """Iterates over all HDF5 files in data_dir and computes comparative metrics."""
    h5_files = glob.glob(os.path.join(data_dir, "*.h5"))
    if not h5_files:
        raise FileNotFoundError(f"No HDF5 dataset files found in {data_dir}")
        
    print(f"Found {len(h5_files)} dataset file(s) in '{data_dir}'. Processing...\n")
    
    results = {}

    for filepath in sorted(h5_files):
        with h5py.File(filepath, 'r') as f:
            # Metadata extraction
            Nx = int(f.attrs["Nx"])
            Ny = int(f.attrs["Ny"])
            r_rough = float(f.attrs["r"])
            Ab = float(f.attrs["Ab"])
            U0 = float(f.attrs["U0"])
            Lx = float(f.attrs["Lx"])
            Ly = float(f.attrs["Ly"])
            
            dx = Lx / Nx
            dy = Ly / Ny
            
            times = f["times"][:]
            E0 = f["E0"][:]
            E1 = f["E1"][:]
            E2 = f["E2"][:]
            enstrophy = f["enstrophy"][:]
            
            # Extract final snapshot for vortex spatial structure analysis
            snap_keys = sorted(list(f["snapshots"].keys()))
            last_snap_key = snap_keys[-1]
            last_snap = f["snapshots"][last_snap_key]
            
            u0_final = last_snap["u0"][:]
            v0_final = last_snap["v0"][:]
            h_final = last_snap["h"][:]
            
            # Perform Okubo-Weiss Vortex Analysis on final state
            n_vortices, avg_r, r_list, zeta_final, Q_final = analyze_vortices_okubo_weiss(
                u0_final, v0_final, dx, dy
            )
            
            # Normalize Enstrophy: Z_norm = Enstrophy / (U0^2 * Domain_Area)
            z_norm = enstrophy / ((U0**2) * Lx * Ly)
            
            key = (Nx, Ny, r_rough)
            results[key] = {
                "filepath": filepath,
                "Nx": Nx, "Ny": Ny, "r": r_rough, "Ab": Ab, "U0": U0,
                "Lx": Lx, "Ly": Ly, "dx": dx, "dy": dy,
                "times": times, "E0": E0, "E1": E1, "E2": E2,
                "enstrophy": enstrophy, "z_norm": z_norm,
                "u0_final": u0_final, "v0_final": v0_final, "h_final": h_final,
                "zeta_final": zeta_final, "Q_final": Q_final,
                "num_vortices": n_vortices, "avg_radius": avg_r, "radii_list": r_list
            }
            
            print(f"Loaded Run: Grid=[{Nx}x{Ny}] | r={r_rough:.2f} --> Vortices={n_vortices}, Avg Radius={avg_r:.3f}, Final Enstrophy={enstrophy[-1]:.4f}")

    return results


# ==============================================================================
# 3. PLOTTING & VISUALIZATION GENERATOR
# ==============================================================================

def plot_figure_1_vorticity_maps(results, plot_dir):
    """Generates Figure 1: Vorticity Contours across Grid Resolutions and Roughness."""
    resolutions = sorted(list(set((res[0], res[1]) for res in results.keys())))
    roughness_levels = sorted(list(set(res[2] for res in results.keys())))
    
    if len(resolutions) == 0 or len(roughness_levels) == 0:
        return

    fig, axes = plt.subplots(
        nrows=len(roughness_levels), 
        ncols=len(resolutions), 
        figsize=(4 * len(resolutions), 3 * len(roughness_levels)),
        sharex=True, sharey=True
    )
    
    # Handle single subplots indexing
    if len(roughness_levels) == 1:
        axes = np.expand_dims(axes, axis=0)
    if len(resolutions) == 1:
        axes = np.expand_dims(axes, axis=1)

    for i, r_val in enumerate(roughness_levels):
        for j, (Nx, Ny) in enumerate(resolutions):
            ax = axes[i, j]
            key = (Nx, Ny, r_val)
            
            if key in results:
                res = results[key]
                zeta = res["zeta_final"]
                Lx, Ly = res["Lx"], res["Ly"]
                x = np.linspace(-Lx/2, Lx/2, Nx)
                y = np.linspace(-Ly/2, Ly/2, Ny)
                X, Y = np.meshgrid(x, y, indexing='ij')
                
                # Plot Vorticity
                c = ax.contourf(X, Y, zeta, levels=30, cmap='RdBu_r', extend='both')
                
                # Overlay Q-criterion vortex core boundaries (Q < -threshold)
                Q = res["Q_final"]
                Q_std = np.std(Q)
                ax.contour(X, Y, Q, levels=[-0.2 * Q_std], colors='black', linewidths=0.8, linestyles='solid')
                
                ax.set_title(f"Grid: {Nx}x{Ny} | r={r_val:.1f}")
            else:
                ax.text(0.5, 0.5, "Data Missing", ha='center', va='center')

            if i == len(roughness_levels) - 1:
                ax.set_xlabel("x (km)")
            if j == 0:
                ax.set_ylabel(f"r = {r_val}\ny (km)")

    fig.tight_layout()
    output_path = os.path.join(plot_dir, "fig1_vorticity_maps_grid_vs_roughness.png")
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved: {output_path}")


def plot_figure_2_resolution_convergence(results, plot_dir):
    """Generates Figure 2: Vortex Count, Mean Radius, & Enstrophy vs. Grid Resolution."""
    roughness_levels = sorted(list(set(res[2] for res in results.keys())))
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    
    for r_val in roughness_levels:
        # Extract runs matching roughness r_val sorted by Nx
        matching_runs = [results[k] for k in results.keys() if k[2] == r_val]
        matching_runs.sort(key=lambda item: item["Nx"])
        
        N_x_vals = [res["Nx"] for res in matching_runs]
        n_vortices = [res["num_vortices"] for res in matching_runs]
        avg_radii = [res["avg_radius"] for res in matching_runs]
        final_enstrophy = [res["z_norm"][-1] for res in matching_runs]
        
        # Panel (a): Vortex Count vs Resolution
        axes[0].plot(N_x_vals, n_vortices, 'o--', label=f"r = {r_val:.1f}")
        # Panel (b): Mean Radius vs Resolution
        axes[1].plot(N_x_vals, avg_radii, 's--', label=f"r = {r_val:.1f}")
        # Panel (c): Enstrophy vs Resolution
        axes[2].plot(N_x_vals, final_enstrophy, '^--', label=f"r = {r_val:.1f}")
        
    axes[0].set_xlabel("Grid Resolution ($N_x$)")
    axes[0].set_ylabel("Vortex Count ($N_v$)")
    axes[0].set_title("(a) Vortex Count Convergence")
    axes[0].grid(True, linestyle=':')
    
    axes[1].set_xlabel("Grid Resolution ($N_x$)")
    axes[1].set_ylabel("Mean Vortex Radius $\\bar{R}_v$")
    axes[1].set_title("(b) Mean Vortex Radius")
    axes[1].grid(True, linestyle=':')
    
    axes[2].set_xlabel("Grid Resolution ($N_x$)")
    axes[2].set_ylabel("Normalized Enstrophy $Z_{\\text{norm}}$")
    axes[2].set_title("(c) Enstrophy Convergence")
    axes[2].grid(True, linestyle=':')
    axes[2].legend(loc='best')
    
    fig.tight_layout()
    output_path = os.path.join(plot_dir, "fig2_resolution_convergence_curves.png")
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved: {output_path}")


def print_summary_table(results):
    """Prints a formatted text summary table of all benchmarked runs."""
    print("\n" + "=" * 80)
    print(f"{'Grid (Nx)':<10} | {'Roughness (r)':<15} | {'Vortex Count':<12} | {'Avg Radius':<12} | {'Final Z_norm':<15}")
    print("=" * 80)
    
    sorted_keys = sorted(results.keys(), key=lambda k: (k[0], k[2]))
    for k in sorted_keys:
        res = results[k]
        print(f"{res['Nx']:<10} | {res['r']:<15.2f} | {res['num_vortices']:<12} | {res['avg_radius']:<12.4f} | {res['z_norm'][-1]:<15.4e}")
    print("=" * 80 + "\n")


# ==============================================================================
# MAIN EXECUTION ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_directory = os.path.join(base_dir, "data", "exp1_grid_roughness")
    plots_directory = os.path.join(base_dir, "plots", "exp1_analysis")
    
    os.makedirs(plots_directory, exist_ok=True)
    
    # 1. Load data and run metrics
    experiment_data = load_and_process_experiments(data_directory)
    
    # 2. Generate Summary Report
    print_summary_table(experiment_data)
    
    # 3. Produce Plots
    plot_figure_1_vorticity_maps(experiment_data, plots_directory)
    plot_figure_2_resolution_convergence(experiment_data, plots_directory)