# plotting/stream_plots.py
import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

def plot_stacked_streamlines(data_filepath, num_plots=5, comoving_frame=True, density=1.3, zoom_x=None, zoom_y=None, save_path=None):
    """
    Plots stacked velocity streamlines.
    If comoving_frame=True, subtracts mean velocity to reveal closed vortex loops.
    """
    if not os.path.exists(data_filepath):
        raise FileNotFoundError(f"Data file '{data_filepath}' not found.")

    # Load results archive
    data = np.load(data_filepath)
    X, Y, b, x, y = data['X'], data['Y'], data['b'], data['x'], data['y']
    snapshot_times = data['snapshot_times']
    u_history, v_history = data['u_history'], data['v_history']
    
    total_snapshots = len(snapshot_times)
    num_plots = min(num_plots, total_snapshots)
    indices = np.linspace(0, total_snapshots - 1, num_plots, dtype=int)

    # Prepare Figure
    fig, axes = plt.subplots(num_plots, 1, figsize=(9, 2.5 * num_plots), sharex=True, sharey=True)
    if num_plots == 1: axes = [axes]
    print(f"Generating stacked streamlines (Co-moving frame = {comoving_frame})...")

    # Time Loop
    for i, idx in enumerate(indices):
        ax = axes[i]
        t_curr = snapshot_times[idx]
        u_sub = u_history[idx]
        v_sub = v_history[idx]

        # --- GALILEAN SHIFT / CO-MOVING FRAME TRANSFORM ---
        if comoving_frame:
            # Subtract spatial mean flow at this instant
            u_shift = np.mean(u_sub)
            v_shift = np.mean(v_sub)
            u_plot = u_sub - u_shift
            v_plot = v_sub - v_shift
            frame_label = f"Co-moving Frame (Subtracted U={u_shift:.2f} m/s)"
        else:
            u_plot = u_sub
            v_plot = v_sub
            frame_label = "Lab Frame (Absolute Velocity)"

        # Relative speed magnitude for coloring streamlines
        speed_rel = np.sqrt(u_plot**2 + v_plot**2)

        # Overlay Topography Contours ( subtle underlay )
        ax.contour(X, Y, b, levels=4, colors='k', alpha=0.3, linewidths=0.7)
        ax.contourf(X, Y, b, levels=10, cmap='YlOrBr', alpha=0.2) # Subtle brown tint

        # Draw Streamlines
        # streamplot needs 1D coords (x,y) but 2D fields (u,v)
        strm = ax.streamplot(x, y, u_plot, v_plot, color=speed_rel, 
                             cmap='plasma', density=density, linewidth=1.1, arrowsize=0.9)

        ax.set_ylabel("y (m)", fontsize=9, fontweight='bold')
        ax.tick_params(axis='both', labelsize=8)

        # Label Box
        ax.text(0.02, 0.75, f"t = {t_curr:.2f} s\n{frame_label}", transform=ax.transAxes,
                fontsize=8, fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", lw=0.8))

        # Individual Colorbar Setup
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="2.5%", pad=0.12)
        cbar = fig.colorbar(strm.lines, cax=cax)
        cbar.set_label("Speed (m/s)", fontsize=8, fontweight='bold')
        cbar.ax.tick_params(labelsize=7)

    # Final Axis limits & labels defined in run.py
    axes[-1].set_xlabel("Streamwise Distance x (m)", fontsize=10, fontweight='bold')
    if zoom_x: axes[-1].set_xlim(zoom_x)
    if zoom_y: axes[-1].set_ylim(zoom_y)

    title_label = "Co-Moving Velocity Streamlines (Closed Vortex Loops)" if comoving_frame else "Laboratory Frame Velocity Streamlines"
    fig.suptitle(f"{title_label}\nOver Submerged Topography", fontsize=12, fontweight='bold', y=0.998)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"Saved figure to '{save_path}'")
    else:
        plt.show()