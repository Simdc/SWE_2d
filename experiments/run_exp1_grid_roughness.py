import os
import numpy as np
import h5py
from pathlib import Path

# Configure matplotlib for headless execution (no GUI popups)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ==============================================================================
# Simulation Parameters & Domain Configuration
# ==============================================================================
G = 9.81           # Gravitational acceleration (m/s^2)
H0 = 1.0           # Mean background fluid depth (m)
L = 10.0           # Square domain length (m)
T_MAX = 10.0       # Total simulation runtime (s)
N_SNAPSHOTS = 10   # Number of snapshots saved per run
SAVE_TIMES = np.linspace(0, T_MAX, N_SNAPSHOTS)

# Output Directories Setup
DATA_DIR = Path("../data/exp1_grid_roughness")
PLOTS_DIR = Path("../plots/exp1_3d_checks")
DATA_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def generate_roughness(Nx, Ny, r, Ab, L):
    """Generates bottom topography b(x,y) combining smooth terrain and roughness scaled by r."""
    if r == 0.0:
        return np.zeros((Ny, Nx))

    x = np.linspace(0, L, Nx, endpoint=False)
    y = np.linspace(0, L, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y)

    kx = 2 * np.pi / L
    ky = 2 * np.pi / L

    # Base large-scale bathymetry
    b = Ab * np.sin(2 * kx * X) * np.cos(2 * ky * Y)

    # Multi-frequency terrain scaled by roughness parameter r
    np.random.seed(42)
    high_freq_modes = np.zeros((Ny, Nx))
    for mode in range(3, 8):
        px = np.random.uniform(0, 2 * np.pi)
        py = np.random.uniform(0, 2 * np.pi)
        high_freq_modes += (1.0 / mode) * np.sin(mode * kx * X + px) * np.cos(mode * ky * Y + py)

    b += Ab * r * high_freq_modes
    return b


def compute_spectral_derivatives(field, kx, ky):
    """Calculates spatial derivatives df/dx and df/dy using FFT."""
    f_hat = np.fft.fft2(field)
    df_dx = np.real(np.fft.ifft2(1j * kx * f_hat))
    df_dy = np.real(np.fft.ifft2(1j * ky * f_hat))
    return df_dx, df_dy


def compute_vorticity(u, v, kx, ky):
    """Calculates relative vorticity: omega = dv/dx - du/dy."""
    v_hat = np.fft.fft2(v)
    u_hat = np.fft.fft2(u)
    dv_dx = np.real(np.fft.ifft2(1j * kx * v_hat))
    du_dy = np.real(np.fft.ifft2(1j * ky * u_hat))
    return dv_dx - du_dy


def swe_rhs(h, u, v, b, kx, ky, nu=2e-4):
    """Right-Hand-Side function for 2D Shallow Water Equations."""
    dh_dx, dh_dy = compute_spectral_derivatives(h, kx, ky)
    du_dx, du_dy = compute_spectral_derivatives(u, kx, ky)
    dv_dx, dv_dy = compute_spectral_derivatives(v, kx, ky)
    db_dx, db_dy = compute_spectral_derivatives(b, kx, ky)

    # Spectral Laplacian for numerical viscosity
    k2 = kx**2 + ky**2
    lap_u = np.real(np.fft.ifft2(-k2 * np.fft.fft2(u)))
    lap_v = np.real(np.fft.ifft2(-k2 * np.fft.fft2(v)))
    lap_h = np.real(np.fft.ifft2(-k2 * np.fft.fft2(h)))

    # Continuum Shallow Water Equations
    dh_dt = -(u * dh_dx + h * du_dx + v * dh_dy + h * dv_dy) + nu * lap_h
    du_dt = -(u * du_dx + v * du_dy) - G * (dh_dx + db_dx) + nu * lap_u
    dv_dt = -(u * dv_dx + v * dv_dy) - G * (dh_dy + db_dy) + nu * lap_v

    return dh_dt, du_dt, dv_dt


def save_3d_diagnostic_plot(x, y, h, u, v, b, save_path, Nx, Ny, r):
    """Generates and saves a 3D surface plot of final height and velocity magnitude."""
    X, Y = np.meshgrid(x, y)
    eta = h + b  # Free surface elevation
    u_mag = np.sqrt(u**2 + v**2)

    # Adaptive stride to render high-res grids quickly without lagging
    stride = max(1, Nx // 128)
    X_sub = X[::stride, ::stride]
    Y_sub = Y[::stride, ::stride]
    eta_sub = eta[::stride, ::stride]
    b_sub = b[::stride, ::stride]
    u_mag_sub = u_mag[::stride, ::stride]

    fig = plt.figure(figsize=(15, 6))
    fig.suptitle(f"Final State Diagnostic [Grid: {Nx}x{Ny} | Roughness r={r:.2f}]", fontsize=14, fontweight='bold')

    # Subplot 1: Free Surface Height (eta) & Bed Elevation (b)
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    surf1 = ax1.plot_surface(X_sub, Y_sub, eta_sub, cmap='viridis', alpha=0.85, edgecolor='none')
    ax1.plot_surface(X_sub, Y_sub, b_sub, cmap='terrain', alpha=0.4, edgecolor='none')
    ax1.set_title("Free Surface Elevation η = h + b (m)")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Height (m)")
    fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=10, label="η (m)")

    # Subplot 2: Velocity Magnitude
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    surf2 = ax2.plot_surface(X_sub, Y_sub, u_mag_sub, cmap='plasma', alpha=0.9, edgecolor='none')
    ax2.set_title("Velocity Magnitude |U| (m/s)")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_zlabel("Speed (m/s)")
    fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=10, label="|U| (m/s)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def run_simulation(Nx, Ny, r, Ab, U0):
    dx = L / Nx
    dy = L / Ny

    # Wavenumber mesh
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)[:, None]

    # Grid mapping
    x = np.linspace(0, L, Nx, endpoint=False)
    y = np.linspace(0, L, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y)

    # Topography b(x, y)
    b = generate_roughness(Nx, Ny, r, Ab, L)

    # Initial Conditions
    perturbation = 0.1 * U0 * np.sin(4 * np.pi * Y / L) * np.cos(2 * np.pi * X / L)
    u = np.full((Ny, Nx), U0) + perturbation
    v = 0.05 * U0 * np.sin(2 * np.pi * X / L)
    h = H0 - b + 0.02 * np.cos(2 * np.pi * X / L)

    # CFL time step determination
    c_max = np.sqrt(G * H0) + U0
    dt = 0.15 * min(dx, dy) / c_max

    base_name = f"exp1_grid_{Nx}x{Ny}_r_{r:.2f}_Ab_{Ab:.2f}_U0_{U0:.2f}"
    h5_path = DATA_DIR / f"{base_name}.h5"
    png_path = PLOTS_DIR / f"{base_name}_3d.png"

    print(f"\n========================================================")
    print(f" Running Exp 1: Grid [{Nx}x{Ny}] | Roughness r={r:.1f} | Ab={Ab:.1f} | U0={U0:.1f}")
    print(f"========================================================")

    with h5py.File(h5_path, 'w') as f:
        f.create_dataset('x', data=x)
        f.create_dataset('y', data=y)
        f.create_dataset('b', data=b)

        grp_snapshots = f.create_group('snapshots')

        t = 0.0
        snap_idx = 0
        next_save_time = SAVE_TIMES[snap_idx]

        # Time Integration (RK4)
        while t <= T_MAX and snap_idx < N_SNAPSHOTS:
            if t >= next_save_time - 1e-7:
                vort = compute_vorticity(u, v, kx, ky)
                E0 = 0.5 * np.mean(h * (u**2 + v**2) + G * (h + b)**2)
                enstrophy = 0.5 * np.mean(vort**2)

                print(f" [t={t:5.2f} / {T_MAX:.1f}] Saved Snapshot #{snap_idx+1:03d} | E0={E0:7.4f} | Enstrophy={enstrophy:7.4f}")

                s_grp = grp_snapshots.create_group(f"snap_{snap_idx:03d}")
                s_grp.create_dataset('t', data=t)
                s_grp.create_dataset('h', data=h)
                s_grp.create_dataset('u', data=u)
                s_grp.create_dataset('v', data=v)
                s_grp.create_dataset('vorticity', data=vort)
                s_grp.create_dataset('enstrophy', data=enstrophy)
                s_grp.create_dataset('E0', data=E0)

                snap_idx += 1
                if snap_idx < N_SNAPSHOTS:
                    next_save_time = SAVE_TIMES[snap_idx]

            # RK4 Steps
            dh1, du1, dv1 = swe_rhs(h, u, v, b, kx, ky)
            dh2, du2, dv2 = swe_rhs(h + 0.5*dt*dh1, u + 0.5*dt*du1, v + 0.5*dt*dv1, b, kx, ky)
            dh3, du3, dv3 = swe_rhs(h + 0.5*dt*dh2, u + 0.5*dt*du2, v + 0.5*dt*dv2, b, kx, ky)
            dh4, du4, dv4 = swe_rhs(h + dt*dh3, u + dt*du3, v + dt*dv3, b, kx, ky)

            h += (dt / 6.0) * (dh1 + 2*dh2 + 2*dh3 + dh4)
            u += (dt / 6.0) * (du1 + 2*du2 + 2*du3 + du4)
            v += (dt / 6.0) * (dv1 + 2*dv2 + 2*dv3 + dv4)

            t += dt

    # Save final 3D diagnostic figure
    save_3d_diagnostic_plot(x, y, h, u, v, b, png_path, Nx, Ny, r)
    print(f"--> Completed Simulation.")
    print(f"    Data: {h5_path.resolve()}")
    print(f"    3D Plot: {png_path.resolve()}")


if __name__ == "__main__":
    grid_sizes = [(20, 20), (30, 30), (40, 40), (128, 128), (256, 256), (512, 512)]
    roughness_levels = [0.0, 0.2, 0.5, 0.8]
    Ab = 0.3
    U0 = 0.3

    for Nx, Ny in grid_sizes:
        for r in roughness_levels:
            run_simulation(Nx, Ny, r, Ab, U0)