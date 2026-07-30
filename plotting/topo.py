import numpy as np

def generate_twin_gaussian_mountains(
    Lx=10.0, Ly=10.0, 
    Nx=200, Ny=200, 
    height=0.7, 
    gap=1.0, 
    sigma=1.0,
    orientation='y'
):
    """
    Generates a 2D spatial grid and topography array for two side-by-side Gaussian mountains.

    Parameters:
    -----------
    Lx, Ly : float
        Domain length in X and Y directions.
    Nx, Ny : int
        Grid resolution in X and Y directions.
    height : float
        Peak elevation of each mountain.
    gap : float
        Distance between the centers of the two mountains.
    sigma : float
        Standard deviation (width) of each Gaussian peak.
    orientation : str ('y' or 'x')
        'y': Mountains separated vertically along the Y-axis (creates an X-direction channel/gap).
        'x': Mountains separated horizontally along the X-axis.

    Returns:
    --------
    X, Y : 2D ndarrays
        Spatial meshgrid coordinate arrays.
    b : 2D ndarray
        Topography elevation array of shape (Ny, Nx).
    """
    x = np.linspace(0, Lx, Nx)
    y = np.linspace(0, Ly, Ny)
    X, Y = np.meshgrid(x, y)
    
    # Center of domain
    xc, yc = Lx / 2.0, Ly / 2.0

    # Calculate center coordinates for each mountain
    if orientation == 'y':
        x1, y1 = xc, yc - gap / 2.0
        x2, y2 = xc, yc + gap / 2.0
    else:  # 'x'
        x1, y1 = xc - gap / 2.0, yc
        x2, y2 = xc + gap / 2.0, yc

    # Superposition of two 2D Gaussian functions
    b1 = height * np.exp(-(((X - x1)**2 + (Y - y1)**2) / (2 * sigma**2)))
    b2 = height * np.exp(-(((X - x2)**2 + (Y - y2)**2) / (2 * sigma**2)))
    
    b = b1 + b2
    return X, Y, b


import os
import numpy as np
import matplotlib.pyplot as plt

def plot_topography_3d_multi_angle(
    X, Y, b, 
    angles=[(30, -60), (90, -90), (15, -120), (45, 45)], 
    cmap='terrain', 
    save_path=None
):
    """
    Plots a 3D surface representation of topography from multiple viewing angles.

    Parameters:
    -----------
    X, Y : 2D ndarrays
        Meshgrid spatial coordinates.
    b : 2D ndarray
        Topography elevation array of shape matching X and Y.
    angles : list of tuples [(elev1, azim1), (elev2, azim2), ...]
        List of (elevation, azimuth) pairs in degrees:
          - elev: Vertical elevation angle above the x-y plane.
          - azim: Azimuthal rotation angle around the z-axis.
    cmap : str
        Matplotlib colormap name (default: 'terrain').
    save_path : str, optional
        File path to save the generated figure (e.g., 'output_data/topography_3d.png').
    """
    n_angles = len(angles)
    
    # Calculate grid dimensions for subplots (up to 2 columns)
    cols = 2 if n_angles > 1 else 1
    rows = (n_angles + cols - 1) // cols

    fig = plt.figure(figsize=(6 * cols, 5 * rows))
    
    # Render surface for each viewing angle
    for i, (elev, azim) in enumerate(angles):
        ax = fig.add_subplot(rows, cols, i + 1, projection='3d')

        # 3D surface mesh
        surf = ax.plot_surface(
            X, Y, b, 
            cmap=cmap, 
            edgecolor='none', 
            rcount=120, ccount=120,  # Limits mesh density for fast rendering
            antialiased=True,
            alpha=0.95
        )

        # Set elevation and azimuth
        ax.view_init(elev=elev, azim=azim)

        # Custom labeling
        view_type = "Top-Down (Map)" if elev == 90 else f"Elev: {elev}°, Azim: {azim}°"
        ax.set_title(view_type, fontsize=11, fontweight='bold')
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("b(x,y)")
        ax.tick_params(labelsize=8)

    # Shared colorbar
    fig.subplots_adjust(right=0.88)
    cbar_ax = fig.add_axes([0.91, 0.2, 0.02, 0.6])
    fig.colorbar(surf, cax=cbar_ax, label='Elevation $b(x,y)$')

    if save_path:
        dirname = os.path.dirname(save_path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"3D Multi-angle plot saved to '{save_path}'")

    plt.show()


# =============================================================================
# Example Usage with Twin Gaussian Mountains
# =============================================================================
if __name__ == "__main__":
    # 1. Create spatial grid
    Lx, Ly = 10.0, 10.0
    Nx, Ny = 150, 150
    x = np.linspace(0, Lx, Nx)
    y = np.linspace(0, Ly, Ny)
    X, Y = np.meshgrid(x, y)

    # 2. Build Twin Mountain Topography
    xc, yc = 5.0, 5.0
    gap = 2.5
    sigma = 0.8
    height = 0.6

    b1 = height * np.exp(-(((X - xc)**2 + (Y - (yc - gap/2))**2) / (2 * sigma**2)))
    b2 = height * np.exp(-(((X - xc)**2 + (Y - (yc + gap/2))**2) / (2 * sigma**2)))
    b = b1 + b2

    # 3. Define 4 distinct viewing angles:
    #    (30, -60)  -> Standard perspective
    #    (90, -90)  -> Top-down map view
    #    (10, -120) -> Low-angle side view (highlights peak heights & gap profile)
    #    (45, 45)   -> Reverse oblique angle
    custom_angles = [
        (30, -60),
        (90, -90),
        (10, -120),
        (45, 45)
    ]

    # 4. Generate multi-angle plot
    plot_topography_3d_multi_angle(
        X, Y, b, 
        angles=custom_angles, 
        cmap='terrain',
        save_path=os.path.join("output_data", "topography_3d_views.png")
    )