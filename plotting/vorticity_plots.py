# plotting/vorticity_plots.py
import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

def plot_2d_heatmap_column(data_filepath, num_plots=5, zoom_x=None, zoom_y=None, use_local_scaling=True, save_path=None):
    """
    Plots stacked 2D vorticity column heatmap (stacked frames in time) 
    with individual colorbars per subplot. Zoom_x/zoom_y define the viewport limits.
    """
    if not os.path.exists(data_filepath):
        raise FileNotFoundError(f"Data file '{data_filepath}' not found.")

    # Load packed results archive
    data = np.load(data_filepath)
    X, Y, b = data['X'], data['Y'], data['b']
    snapshot_times = data['snapshot_times']
    w_history = data['vorticity_history']
    
    total_snapshots = len(snapshot_times)
    num_plots = min(num_plots, total_snapshots)
    indices = np.linspace(0, total_snapshots - 1, num_plots, dtype=int)

    # --- DEFINE SCALING LABELS ---
    scale_label = "Local Dynamic" if use_local_scaling else "Global Fixed"
    frame_type_label = f"Scaling Mode: {scale_label}"

    # 1. Prepare Figure
    fig, axes = plt.subplots(num_plots, 1, figsize=(9, 2.5 * num_plots), sharex=True, sharey=True)
    if num_plots == 1: 
        axes = [axes]
        
    print(f"Generating stacked 2D Vorticity heatmaps ({frame_type_label})...")

    global_w_max = np.max(np.abs(w_history))

    # 2. Time Loop over stacked frames
    for i, idx in enumerate(indices):
        ax = axes[i]
        t_curr = snapshot_times[idx]
        w_curr = w_history[idx]

        # Use dynamic local limits if requested, otherwise share global scale
        w_max = np.max(np.abs(w_curr)) if use_local_scaling else global_w_max
        w_max = max(w_max, 1e-6) # Prevents divide by zero

        # Topography Contours overlay
        ax.contour(X, Y, b, levels=4, colors='k', alpha=0.5, linewidths=0.9)
        
        # 2D Heatmap (Vorticity)
        im = ax.contourf(X, Y, w_curr, levels=30, cmap='RdBu_r', vmin=-w_max, vmax=w_max)
        
        ax.set_ylabel("y (m)", fontsize=9, fontweight='bold')
        ax.tick_params(axis='both', labelsize=8)

        # Time Stamp and Label Box
        ax.text(0.02, 0.75, f"t = {t_curr:.2f} s\nVorticity Scaling: {scale_label}", transform=ax.transAxes,
                fontsize=8, fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", lw=0.8))

        # --- INDIVIDUAL COLORBAR SETUP ---
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="2.5%", pad=0.12)
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label(r"$\omega_z$ (1/s)", fontsize=8, fontweight='bold')
        cbar.ax.tick_params(labelsize=7)

    # 3. Final Axis limits & labels
    axes[-1].set_xlabel("Streamwise Distance x (m)", fontsize=10, fontweight='bold')
    
    # Define zoom viewport if specified in run.py
    if zoom_x: axes[-1].set_xlim(zoom_x)
    if zoom_y: axes[-1].set_ylim(zoom_y)

    fig.suptitle("Stacked 2D Vorticity Field Evolution\nOver Topography", fontsize=12, fontweight='bold', y=0.998)
    plt.tight_layout()

    if save_path:
        out_dir = os.path.dirname(save_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"Saved vorticity figure to '{save_path}'")
    else:
        plt.show()



def plot_vorticity_contours(
    data_filepath,
    save_path=os.path.join("output_data", "vorticity_contours.png"),
    n_levels=20,
    snapshot_indices=None
):
    """
    Plots lines of constant vorticity (iso-vorticity contours) for selected simulation snapshots.
    """
    data = np.load(data_filepath)
    X, Y = data['X'], data['Y']
    times = data['snapshot_times']
    w_history = data['vorticity_history']  # Shape: (N_snapshots, Ny, Nx)

    n_snapshots = len(times)
    if snapshot_indices is None:
        # Default: pick up to 4 evenly spaced snapshots
        snapshot_indices = np.linspace(0, n_snapshots - 1, min(4, n_snapshots), dtype=int)

    fig, axes = plt.subplots(
        len(snapshot_indices), 1, 
        figsize=(8, 3.2 * len(snapshot_indices)), 
        sharex=True, sharey=True
    )
    if len(snapshot_indices) == 1:
        axes = [axes]

    for ax, idx in zip(axes, snapshot_indices):
        t = times[idx]
        w = w_history[idx]

        max_w = np.max(np.abs(w))
        if max_w < 1e-12:
            max_w = 1.0  # Avoid division issues for near-zero fields
        
        levels = np.linspace(-max_w, max_w, n_levels)

        # 1. Subtle filled contour background for context
        cf = ax.contourf(X, Y, w, levels=levels, cmap='coolwarm', alpha=0.4, extend='both')
        
        # 2. Black lines of constant vorticity
        cs = ax.contour(X, Y, w, levels=levels, colors='k', linewidths=0.8)
        
        # 3. Label contour levels on the lines
        ax.clabel(cs, inline=True, fontsize=7, fmt='%.2f')

        ax.set_title(f"Constant Vorticity Iso-lines (t = {t:.2f} s)", fontsize=11)
        ax.set_ylabel("y")
        ax.set_aspect('equal')

    axes[-1].set_xlabel("x")
    plt.tight_layout()

    dirname = os.path.dirname(save_path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)

    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved constant vorticity plot to '{save_path}'")