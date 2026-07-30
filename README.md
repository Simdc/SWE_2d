# SWE_2D

A Python project for simulating 2D shallow-water flow over complex topography, saving time-resolved snapshots, and producing visualization outputs such as vorticity heatmaps, streamlines, and water-stage plots.

## Project Overview

The codebase is organized into four main components:

- `run.py`: application entry point for the default workflow.
- `workflow.py`: pipeline orchestration, initial condition generation, solver execution, and visualization.
- `solver/`: the numerical engine that advances the shallow-water equations and manages output storage.
- `plotting/`: visualization utilities that read NPZ output and create figures or animations.
- `testcase/`: comparison benchmark that runs both HLL and FFT solvers on a single Gaussian mountain.

## Installation

Use a Python virtual environment and install required packages:

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1  # Windows PowerShell
pip install -r requirements.txt
```

Required packages:

- `numpy`
- `matplotlib`
- `scipy`

## Running the Default Simulation

From the repository root:

```bash
python run.py --solver hll_fv
```

To run the FFT-based solver instead:

```bash
python run.py --solver fft
```

If no `--solver` option is provided, the default is `hll_fv`.

The default workflow writes simulation output to `output_data/hll_flow.npz` and saves generated plots into `output_data/`.

## Testcase Comparison

A dedicated comparison script is available at `testcase/run.py`.

It runs both methods on the same initial condition:
- a single Gaussian mountain topography,
- constant initial streamwise velocity,
- periodic boundary conditions.

Then it generates side-by-side comparison plots for:
- total stage (`h + b`),
- velocity magnitude (`sqrt(u^2 + v^2)`).

Run it with:

```bash
python testcase/run.py
```

Output is saved under `testcase/output_data/`.

## Project Structure

- `run.py`: minimal entry point invoking `workflow.run_pipeline()` with solver selection.
- `workflow.py`: pipeline orchestration, initial conditions, solver execution, and figure generation.
- `solver/numerics.py`: HLL finite-volume solver, CFL timestep, RK4 integrator, conservative state update.
- `solver/fft_numerics.py`: FFT-based spectral solver using periodic derivatives and RK4 integration.
- `solver/physics.py`: HLL flux evaluation, flux divergence, topography source terms, and RHS assembly.
- `solver/io_manager.py`: snapshot buffering, vorticity computation, and NPZ export.
- `plotting/`: visualization modules for elevation, streamlines, and vorticity.
- `testcase/run.py`: benchmark comparison between HLL and FFT solvers.

## Solver Details

The solver implements a 2D shallow-water system in conservative form. The primary state vector is:

- `h`: water depth
- `hu`: x-momentum (`h * u`)
- `hv`: y-momentum (`h * v`)

These variables are stored as a single 3D array `U` with shape `(3, Ny, Nx)`.

### Grid and State Initialization

The numerical setup is built in `solver/numerics.py` and `solver/fft_numerics.py`:

```python
self.x = np.linspace(0, Lx, Nx, endpoint=False)
self.y = np.linspace(-Ly/2, Ly/2, Ny, endpoint=False)
self.X, self.Y = np.meshgrid(self.x, self.y)
self.dx = Lx / Nx
self.dy = Ly / Ny
```

Initial conditions are assigned using:

```python
self.u = np.copy(u0)
self.v = np.copy(v0)
self.h = np.copy(h0)
self.b = np.copy(b_topo)
```

A conservative state array is constructed before time integration:

```python
U = np.zeros((3, self.Ny, self.Nx))
U[0] = self.h
U[1] = self.h * self.u
U[2] = self.h * self.v
```

### Time Integration and CFL Condition

Both solvers use a Courant–Friedrichs–Lewy (CFL) criterion to adapt the timestep based on the fastest shallow-water wave speed:

```python
c_max = np.max(np.sqrt(self.g * np.maximum(self.h, 1e-5)))
u_max = np.max(np.sqrt(self.u**2 + self.v**2))
max_speed = max(c_max + u_max, 1e-5)
return self.cfl_value * min(self.dx, self.dy) / max_speed
```

The integration loop is a fourth-order Runge-Kutta scheme:

```python
k1 = compute_rhs(U, self.b, self.dx, self.dy, self.g)
k2 = compute_rhs(U + 0.5 * dt * k1, self.b, self.dx, self.dy, self.g)
k3 = compute_rhs(U + 0.5 * dt * k2, self.b, self.dx, self.dy, self.g)
k4 = compute_rhs(U + dt * k3, self.b, self.dx, self.dy, self.g)
U = U + (dt / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)
```

### Snapshot Output

Snapshots are collected at regular intervals and stored by `solver/io_manager.py`.

At each save point, the solver extracts primitive velocities and writes them later to disk:

```python
u_curr = U[1] / h_safe
v_curr = U[2] / h_safe
self.io_manager.save_snapshot(t_curr, u_curr, v_curr, U[0], self.b, self.X, self.Y)
```

The I/O manager keeps time series arrays and finalizes them into a compressed NPZ archive.

## Physics and Numerical Fluxes

`solver/physics.py` defines the right-hand side for the 2D shallow-water equations with an HLL finite-volume discretization.

### HLL Riemann Solver

The HLL flux is computed separately for x and y directions. For the x-direction:

```python
SL = np.minimum(u_L - cL, u_roe - c_roe)
SR = np.maximum(u_R + cR, u_roe + c_roe)
F_star = (SR * F_L - SL * F_R + SL * SR * (U_R - U_L)) / denom
F_hll = np.where(mask_L, F_L, np.where(mask_R, F_R, F_star))
```

This creates an approximate Riemann fan between left and right states.

### Flux Divergence and Source Terms

The numerical flux divergence is used to compute the conservative update:

```python
U_R_x = np.roll(U, -1, axis=2)
F_plus = compute_hll_flux_x(U, U_R_x, g=g)
F_minus = np.roll(F_plus, 1, axis=2)

U_R_y = np.roll(U, -1, axis=1)
G_plus = compute_hll_flux_y(U, U_R_y, g=g)
G_minus = np.roll(G_plus, 1, axis=1)

dF_dx = (F_plus - F_minus) / dx
dG_dy = (G_plus - G_minus) / dy
```

Bed topography enters as a source term for momentum:

```python
db_dx = (np.roll(b, -1, axis=1) - np.roll(b, 1, axis=1)) / (2 * dx)
db_dy = (np.roll(b, -1, axis=0) - np.roll(b, 1, axis=0)) / (2 * dy)
S[1] = -g * h * db_dx
S[2] = -g * h * db_dy
```

### Right-Hand Side Assembly

The final PDE right-hand side is assembled as:

```python
return -dF_dx - dG_dy + S
```

This returns a `(3, Ny, Nx)` array containing the time derivatives of `[h, hu, hv]`.

## I/O and Post-processing

`solver/io_manager.py` buffers snapshot fields and computes vorticity before writing output.

The vorticity is calculated using spatial gradients:

```python
dv_dx = np.gradient(v_snap, dx, axis=1)
du_dy = np.gradient(u_snap, dy, axis=0)
omega = dv_dx - du_dy
```

All fields are written to a compressed `.npz` file with aliases for easy plotting.

## Visualization

The `plotting/` package loads the saved NPZ archive and generates figures such as:

- vorticity heatmaps and contour plots
- stacked streamlines in a comoving frame
- 2D and 3D water stage snapshots
- comparative HLL vs FFT figures from `testcase/run.py`

## Extending the Solver

The solver is designed to be extensible:

- change `NumericalSetup` grid resolution or domain size
- adjust `cfl_value` and `t_end` in `workflow.py`
- introduce new flux functions by extending `solver/physics.py`
- add new diagnostics and snapshot variables in `solver/io_manager.py`

## Notes

- The simulation uses a nondimensional gravitational constant `g = 1.0` by default in the solver.
- Boundary conditions are currently implemented with periodic operations in both x and y directions.
- The HLL solver is robust for shallow-water flows and handles wet/dry transitions via depth regularization.
