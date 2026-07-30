import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Ensure the repository root is importable when running from the testcase directory.
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from solver.numerics import NumericalSetup
from solver.fft_numerics import FFTNumericalSetup


def create_single_gaussian_mountain(Lx, Ly, Nx, Ny, height=0.5, sigma=0.8, xc=None, yc=None):
    x = np.linspace(0, Lx, Nx, endpoint=False)
    y = np.linspace(-Ly / 2, Ly / 2, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y)

    xc = xc if xc is not None else Lx / 2.0
    yc = yc if yc is not None else 0.0

    b = height * np.exp(-(((X - xc) ** 2 + (Y - yc) ** 2) / (2.0 * sigma**2)))
    return X, Y, b


def build_initial_conditions(X, Y, b, H_background=1.0, u_base=0.2):
    h0 = np.maximum(H_background - b, 0.05)
    u0 = u_base * np.ones_like(X)
    v0 = np.zeros_like(X)
    return u0, v0, h0


def run_solver(solver_name, output_filepath, X, Y, b, h0, u0, v0):
    solver = None
    if solver_name == "hll_fv":
        solver = NumericalSetup(Nx=X.shape[1], Ny=X.shape[0], Lx=X.max() - X.min(), Ly=Y.max() - Y.min(), numerical_method="hll_fv", timestepping_method="rk4")
    elif solver_name == "fft":
        solver = FFTNumericalSetup(Nx=X.shape[1], Ny=X.shape[0], Lx=X.max() - X.min(), Ly=Y.max() - Y.min(), timestepping_method="rk4")
    else:
        raise ValueError("solver_name must be 'hll_fv' or 'fft'")

    solver.set_initial_state(u0, v0, h0, b)
    solver.set_output_params(t_end=2.0, snapshots_requested=8, dt_method="cfl", cfl_value=0.2, save_filepath=output_filepath)
    solver.run()
    return output_filepath


def compare_solution_snapshots(hll_file, fft_file, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    hll_data = np.load(hll_file)
    fft_data = np.load(fft_file)

    hll_times = hll_data["snapshot_times"]
    fft_times = fft_data["snapshot_times"]

    if len(hll_times) != len(fft_times) or not np.allclose(hll_times, fft_times, atol=1e-5, rtol=1e-4):
        print("Warning: snapshot times differ between HLL and FFT outputs. Matching nearest times for comparison.")

    reference_indices = [0, len(hll_times) // 2, len(hll_times) - 1]
    matched_indices = []
    for idx in reference_indices:
        ref_time = hll_times[idx]
        nearest_fft_idx = int(np.argmin(np.abs(fft_times - ref_time)))
        matched_indices.append((idx, nearest_fft_idx))

    X = hll_data["X"]
    Y = hll_data["Y"]
    b = hll_data["b"]

    # Height comparison: total stage (h + b)
    fig, axes = plt.subplots(len(matched_indices), 2, figsize=(12, 4 * len(matched_indices)), constrained_layout=True)
    for row, (idx, fft_idx) in enumerate(matched_indices):
        hll_stage = hll_data["h_history"][idx] + b
        fft_stage = fft_data["h_history"][fft_idx] + b
        title_time = hll_times[idx]
        vmin = min(hll_stage.min(), fft_stage.min())
        vmax = max(hll_stage.max(), fft_stage.max())

        for col, (stage, label) in enumerate([(hll_stage, "HLL"), (fft_stage, "FFT")]):
            ax = axes[row, col]
            im = ax.pcolormesh(X, Y, stage, cmap="viridis", shading="auto", vmin=vmin, vmax=vmax)
            ax.contour(X, Y, b, levels=6, colors="k", linewidths=0.6, alpha=0.5)
            ax.set_title(f"{label} Total Stage (t = {title_time:.2f}s)")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_aspect("equal")

    cbar = fig.colorbar(im, ax=axes, location="right", shrink=0.85)
    cbar.set_label("Total Stage $h + b$")
    fig.suptitle("Height Comparison: HLL vs FFT", fontsize=14, y=1.02)
    fig_path = os.path.join(save_dir, "height_comparison.png")
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved height comparison plot to {fig_path}")

    # Velocity comparison: speed magnitude
    fig, axes = plt.subplots(len(matched_indices), 2, figsize=(12, 4 * len(matched_indices)), constrained_layout=True)
    for row, (idx, fft_idx) in enumerate(matched_indices):
        u_hll = hll_data["u_history"][idx]
        v_hll = hll_data["v_history"][idx]
        u_fft = fft_data["u_history"][fft_idx]
        v_fft = fft_data["v_history"][fft_idx]

        title_time = hll_times[idx]
        speed_hll = np.sqrt(u_hll**2 + v_hll**2)
        speed_fft = np.sqrt(u_fft**2 + v_fft**2)
        vmin = min(speed_hll.min(), speed_fft.min())
        vmax = max(speed_hll.max(), speed_fft.max())

        for col, (speed, label) in enumerate([(speed_hll, "HLL"), (speed_fft, "FFT")]):
            ax = axes[row, col]
            im = ax.pcolormesh(X, Y, speed, cmap="plasma", shading="auto", vmin=vmin, vmax=vmax)
            ax.set_title(f"{label} Speed Magnitude (t = {title_time:.2f}s)")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_aspect("equal")

    cbar = fig.colorbar(im, ax=axes, location="right", shrink=0.85)
    cbar.set_label(r"Speed magnitude $\sqrt{u^2 + v^2}$")
    fig_path = os.path.join(save_dir, "velocity_comparison.png")
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved velocity comparison plot to {fig_path}")


def main():
    output_dir = os.path.join(os.path.dirname(__file__), "output_data")
    os.makedirs(output_dir, exist_ok=True)

    Lx, Ly = 10.0, 10.0
    Nx, Ny = 800, 800
    X, Y, b = create_single_gaussian_mountain(Lx, Ly, Nx, Ny, height=0.6, sigma=0.8)
    u0, v0, h0 = build_initial_conditions(X, Y, b, H_background=1.0, u_base=0.15)

    hll_file = os.path.join(output_dir, "hll_comparison.npz")
    fft_file = os.path.join(output_dir, "fft_comparison.npz")

    print("Running HLL finite-volume solver...")
    run_solver("hll_fv", hll_file, X, Y, b, h0, u0, v0)
    print("Running FFT spectral solver...")
    run_solver("fft", fft_file, X, Y, b, h0, u0, v0)

    compare_solution_snapshots(hll_file, fft_file, output_dir)


if __name__ == "__main__":
    main()
