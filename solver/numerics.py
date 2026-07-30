import time
import numpy as np

from .physics import compute_rhs
from .io_manager import IOManager

class NumericalSetup:
    """
    Main numerical engine and controller for 2D Shallow Water Equations.
    Supports HLL Finite Volume and Finite Difference formulations.
    """
    def __init__(self, Nx=128, Ny=128, Lx=10.0, Ly=10.0, numerical_method='hll_fv', timestepping_method='rk4'):
        self.Nx = Nx
        self.Ny = Ny
        self.Lx = Lx
        self.Ly = Ly
        self.g = 1
        
        # Grid definition
        self.x = np.linspace(0, Lx, Nx, endpoint=False)
        self.y = np.linspace(-Ly/2, Ly/2, Ny, endpoint=False)
        self.X, self.Y = np.meshgrid(self.x, self.y)
        
        self.dx = Lx / Nx
        self.dy = Ly / Ny
        
        self.numerical_method = numerical_method
        self.timestepping_method = timestepping_method
        
        # State Arrays
        self.u = np.zeros((Ny, Nx))
        self.v = np.zeros((Ny, Nx))
        self.h = np.ones((Ny, Nx))
        self.b = np.zeros((Ny, Nx))

    def set_initial_state(self, u0, v0, h0, b_topo):
        """Sets initial physical fields."""
        self.u = np.copy(u0)
        self.v = np.copy(v0)
        self.h = np.copy(h0)
        self.b = np.copy(b_topo)

    def set_output_params(self, t_end=6.0, snapshots_requested=10, dt_method='cfl', cfl_value=0.2, save_filepath="output.npz"):
        """Configures time integration and I/O settings."""
        self.t_end = t_end
        self.snapshots_requested = snapshots_requested
        self.cfl_value = cfl_value
        self.save_filepath = save_filepath
        self.io_manager = IOManager(save_filepath, snapshots_requested, self.Ny, self.Nx)

    def _get_cfl_dt(self):
        """Calculates dynamic time step based on Shallow Water wave speeds."""
        c_max = np.max(np.sqrt(self.g * np.maximum(self.h, 1e-5)))
        u_max = np.max(np.sqrt(self.u**2 + self.v**2))
        max_speed = max(c_max + u_max, 1e-5)
        return self.cfl_value * min(self.dx, self.dy) / max_speed

    def run(self):
        """Main time integration loop using RK4."""
        t_curr = 0.0
        dt_save = self.t_end / max(self.snapshots_requested - 1, 1)
        next_save_time = 0.0
        
        # Build Conservative State Vector U = [h, hu, hv]
        U = np.zeros((3, self.Ny, self.Nx))
        U[0] = self.h
        U[1] = self.h * self.u
        U[2] = self.h * self.v

        start_time = time.time()
        step = 0
        last_print_percent = -10.0

        print(f"\n--- Starting {self.numerical_method.upper()} Simulation ({self.Nx}x{self.Ny} grid, end t={self.t_end:.1f}s) ---")

        while t_curr < self.t_end - 1e-12:
            # 1. Compute CFL timestep limit
            dt = self._get_cfl_dt()
            
            # Check if this step hits the next snapshot target
            save_frame = False
            if next_save_time <= self.t_end and (t_curr + dt >= next_save_time - 1e-12):
                dt = max(next_save_time - t_curr, 1e-8)
                save_frame = True

            # Ensure we do not overshoot final time
            if t_curr + dt > self.t_end:
                dt = self.t_end - t_curr

            # 2. Live progress feedback (printed every 10% progress)
            percent = (t_curr / self.t_end) * 100.0
            if percent - last_print_percent >= 10.0 or step == 0:
                print(f"  > Progress: {percent:5.1f}% | t = {t_curr:.2f}s / {self.t_end:.1f}s | dt = {dt:.5f}s")
                last_print_percent = percent

            # 3. Save snapshot if target reached
            if save_frame:
                h_safe = np.maximum(U[0], 1e-6)
                u_curr = U[1] / h_safe
                v_curr = U[2] / h_safe
                self.io_manager.save_snapshot(t_curr, u_curr, v_curr, U[0], self.b, self.X, self.Y)
                next_save_time += dt_save

            # 4. RK4 Time Stepping Integrator
            k1 = compute_rhs(U, self.b, self.dx, self.dy, self.g)
            k2 = compute_rhs(U + 0.5 * dt * k1, self.b, self.dx, self.dy, self.g)
            k3 = compute_rhs(U + 0.5 * dt * k2, self.b, self.dx, self.dy, self.g)
            k4 = compute_rhs(U + dt * k3, self.b, self.dx, self.dy, self.g)
            
            U = U + (dt / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)
            t_curr += dt
            step += 1

            # Update primitive variables for CFL calculation on next step
            self.h = np.maximum(U[0], 1e-6)
            self.u = U[1] / self.h
            self.v = U[2] / self.h

        # Save final snapshot at t_end if not already saved
        if next_save_time <= self.t_end + 1e-12:
            self.io_manager.save_snapshot(t_curr, self.u, self.v, self.h, self.b, self.X, self.Y)

        self.io_manager.finalize()
        elapsed_time = time.time() - start_time
        print(f"--- Simulation Complete in {elapsed_time:.2f} seconds ({step} total time steps) ---\n")