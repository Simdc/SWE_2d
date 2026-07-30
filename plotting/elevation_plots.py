import os
import numpy as np
import matplotlib.pyplot as plt

def plot_water_stage_snapshots(
    data_filepath,
    save_path=os.path.join("output_data", "water_stage_snapshots.png"),
    n_snapshots=4,
    plot_type='2d',       # Options: '2d' (heatmap with contours) or '3d' (surface)
    cmap='coolwarm'
):
    """
    Plots total water surface elevation (h + b) across a series of time snapshots.

    Parameters:
    -----------
    data_filepath : str
        Path to the saved .npz simulation output file.
    save_path : str
        Path where the generated figure will be saved.
    n_snapshots : int
        Number of time snapshots to display (evenly spaced from t=0 to t_end).
    plot_type : str ('2d' or '3d')
        '2d': Displays 2D filled contour heatmaps of h + b.
        '3d': Displays 3D water surfaces (h + b) over bathymetry b.
    cmap : str
        Matplotlib colormap for the water surface elevation.
    """
    # 1. Load data archive with key safety
    data = np.load(data_filepath)
    X, Y = data['X'], data['Y']
    
    # Extract topography
    b = data['b'] if 'b' in data else data['b_topo']
    
    # Extract depth history
    h_history = data['h_history'] if 'h_history' in data else data['h']
    
    # Extract times
    times = data['snapshot_times'] if 'snapshot_times' in data else data['times']

    total_frames = len(times)
    
    # 2. Select snapshot indices evenly spaced over time
    snapshot_indices = np.linspace(0, total_frames - 1, min(n_snapshots, total_frames), dtype=int)
    num_plots = len(snapshot_indices)

    # 3. Calculate global color limits across selected snapshots for consistent scale
    eta_all = [h_history[idx] + b for idx in snapshot_indices]
    vmin, vmax = np.min(eta_all), np.max(eta_all)

    # 4. Render Plots
    if plot_type == '2d':
        cols = min(num_plots, 2)
        rows = (num_plots + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 4.5 * rows), sharex=True, sharey=True)
        axes = np.atleast_1d(axes).flatten()

        for i, idx in enumerate(snapshot_indices):
            ax = axes[i]
            t = times[idx]
            eta = h_history[idx] + b  # Total stage h + b

            # Heatmap of total water height
            im = ax.pcolormesh(X, Y, eta, cmap=cmap, vmin=vmin, vmax=vmax, shading='auto')
            
            # Contour overlay of topography peaks
            cs = ax.contour(X, Y, b, levels=5, colors='k', linewidths=0.6, alpha=0.6)
            ax.clabel(cs, inline=True, fontsize=7, fmt='b=%.2f')

            ax.set_title(f"Total Stage $h + b$ (t = {t:.2f} s)", fontsize=11, fontweight='bold')
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_aspect('equal')

        # Shared Colorbar
        fig.subplots_adjust(right=0.88)
        cbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.7])
        fig.colorbar(im, cax=cbar_ax, label='Total Stage $h + b$ [m]')

    elif plot_type == '3d':
        cols = min(num_plots, 2)
        rows = (num_plots + cols - 1) // cols
        fig = plt.figure(figsize=(6 * cols, 5 * rows))

        for i, idx in enumerate(snapshot_indices):
            ax = fig.add_subplot(rows, cols, i + 1, projection='3d')
            t = times[idx]
            eta = h_history[idx] + b  # Total stage h + b

            # Water surface mesh
            surf = ax.plot_surface(X, Y, eta, cmap=cmap, vmin=vmin, vmax=vmax, alpha=0.85, rcount=100, ccount=100)
            
            # Bottom topography wireframe/surface
            ax.plot_surface(X, Y, b, cmap='terrain', alpha=0.3, rcount=50, ccount=50)

            ax.set_title(f"Water Surface (t = {t:.2f} s)", fontsize=11, fontweight='bold')
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_zlabel("Elevation [m]")
            ax.view_init(elev=25, azim=-60)

        fig.subplots_adjust(right=0.88)
        cbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.7])
        fig.colorbar(surf, cax=cbar_ax, label='Total Stage $h + b$ [m]')

    else:
        raise ValueError("plot_type must be either '2d' or '3d'.")

    # 5. Save output
    dirname = os.path.dirname(save_path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved total water stage plot to '{save_path}'")