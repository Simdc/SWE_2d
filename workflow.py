"""High-level workflow orchestration for the shallow-water simulation project."""

import os

import numpy as np

from plotting import topo
from plotting.elevation_plots import plot_water_stage_snapshots
from plotting import stream_plots, vorticity_plots
import solver as sw


def create_initial_conditions(solver_obj, *, H_background=1.0, u_base=0.1):
    """Create the initial velocity and water-depth fields for the solver."""
    X = solver_obj.X
    Y = solver_obj.Y

    xc, yc = 5.5, 0.0
    sigma_x, sigma_y = 1.2, 1.2
    B0 = 0.8 * H_background
    Ar = 0
    N_modes = 10
    lambda_x, lambda_y = 1.5, 1.5

    gaussian_base = B0 * np.exp(-(((X - xc) ** 2 / sigma_x**2) + ((Y - yc) ** 2 / sigma_y**2)))
    roughness = np.zeros_like(X)
    for m in range(1, N_modes + 1):
        phi_m, psi_m = np.random.uniform(0, 2 * np.pi, 2)
        roughness += (1.0 / m) * np.cos(2 * np.pi * m * X / lambda_x + phi_m) * np.cos(2 * np.pi * m * Y / lambda_y + psi_m)

    _, _, topography = topo.generate_twin_gaussian_mountains(
        Lx=10,
        Ly=10,
        Nx=200,
        Ny=200,
        height=0.8,
        gap=5,
        sigma=1,
        orientation="y",
    )
    topography = topography * (1.0 + Ar * roughness)
    topography = np.maximum(topography, 0.0)

    h_0 = np.maximum(H_background - topography, 0.05)
    u_0 = u_base * np.ones_like(X)
    v_0 = np.zeros_like(X)

    return u_0, v_0, h_0, topography


def build_solver(solver_type="hll_fv"):
    """Construct the numerical setup with domain and solver defaults."""
    if solver_type == "fft":
        return sw.fft_numerics.FFTNumericalSetup(
            Nx=200,
            Ny=200,
            Lx=10.0,
            Ly=10.0,
            timestepping_method="rk4",
        )

    return sw.numerics.NumericalSetup(
        Nx=200,
        Ny=200,
        Lx=10.0,
        Ly=10.0,
        numerical_method="hll_fv",
        timestepping_method="rk4",
    )


def run_simulation(solver_obj, output_path):
    """Run the simulation and save the requested output dataset."""
    solver_obj.set_output_params(
        t_end=2,
        snapshots_requested=10,
        dt_method="cfl",
        cfl_value=0.2,
        save_filepath=output_path,
    )
    solver_obj.run()
    return output_path


def generate_visualizations(output_path):
    """Generate the main visualization artifacts from the simulation output."""
    zoom_window_x = (2.0, 9.0)
    zoom_window_y = (-3.5, 3.5)

    vorticity_plots.plot_2d_heatmap_column(
        data_filepath=output_path,
        num_plots=10,
        zoom_x=zoom_window_x,
        zoom_y=zoom_window_y,
        use_local_scaling=True,
        save_path=os.path.join("output_data", "vorticity_heatmap.png"),
    )

    stream_plots.plot_stacked_streamlines(
        data_filepath=output_path,
        num_plots=10,
        comoving_frame=True,
        density=0.5,
        zoom_x=zoom_window_x,
        zoom_y=zoom_window_y,
        save_path=os.path.join("output_data", "streamlines.png"),
    )

    vorticity_plots.plot_vorticity_contours(
        data_filepath=output_path,
        save_path=os.path.join("output_data", "vorticity_contours.png"),
        n_levels=10,
    )

    plot_water_stage_snapshots(
        data_filepath=output_path,
        save_path=os.path.join("output_data", "water_stage_2d.png"),
        n_snapshots=4,
        plot_type="2d",
        cmap="Blues",
    )

    plot_water_stage_snapshots(
        data_filepath=output_path,
        save_path=os.path.join("output_data", "water_stage_3d.png"),
        n_snapshots=4,
        plot_type="3d",
        cmap="cividis",
    )


def run_pipeline(output_path=None, solver_type="hll_fv"):
    """Run the full simulation workflow from initialization to visualization."""
    solver_obj = build_solver(solver_type=solver_type)
    u0, v0, h0, b_topo = create_initial_conditions(solver_obj)
    solver_obj.set_initial_state(u0, v0, h0, b_topo)

    filename = "hll_flow.npz" if solver_type == "hll_fv" else "fft_flow.npz"
    output_path = output_path or os.path.join("output_data", filename)
    run_simulation(solver_obj, output_path)
    generate_visualizations(output_path)
    return output_path


if __name__ == "__main__":
    run_pipeline()
