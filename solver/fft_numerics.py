import time
import numpy as np

from .physics import compute_swe_rhs
from .io_manager import IOManager


class FFTNumericalSetup:
    """Spectral FFT-based solver for the 2D shallow-water system."""

    def __init__(self, Nx=128, Ny=128, Lx=10.0, Ly=10.0, timestepping_method="rk4"):
        self.Nx = Nx
        self.Ny = Ny
        self.Lx = Lx
        self.Ly = Ly
        self.g = 1.0

        self.x = np.linspace(0, Lx, Nx, endpoint=False)
        self.y = np.linspace(-Ly / 2, Ly / 2, Ny, endpoint=False)
        self.X, self.Y = np.meshgrid(self.x, self.y)

        self.dx = Lx / Nx
        self.dy = Ly / Ny
        self.timestepping_method = timestepping_method

        self._set_differentiation_ops()

        self.u = np.zeros((Ny, Nx))
        self.v = np.zeros((Ny, Nx))
        self.h = np.ones((Ny, Nx))
        self.b = np.zeros((Ny, Nx))

    def _set_differentiation_ops(self):
        self.diff_ops = {
            "ddx": self._fft_ddx,
            "ddy": self._fft_ddy,
        }

    def _fft_ddx(self, f):
        kx = 2.0 * np.pi * np.fft.fftfreq(self.Nx, self.dx)
        return np.real(np.fft.ifft(1j * kx * np.fft.fft(f, axis=1), axis=1))

    def _fft_ddy(self, f):
        ky = 2.0 * np.pi * np.fft.fftfreq(self.Ny, self.dy)
        return np.real(np.fft.ifft(1j * ky * np.fft.fft(f, axis=0), axis=0))

    def set_initial_state(self, u0, v0, h0, b_topo):
        self.u = np.copy(u0)
        self.v = np.copy(v0)
        self.h = np.copy(h0)
        self.b = np.copy(b_topo)
        self.hu = self.h * self.u
        self.hv = self.h * self.v

    def set_output_params(self, t_end=6.0, snapshots_requested=10, dt_method="cfl", cfl_value=0.2, save_filepath="output.npz"):
        self.t_end = t_end
        self.snapshots_requested = snapshots_requested
        self.cfl_value = cfl_value
        self.save_filepath = save_filepath
        self.io_manager = IOManager(save_filepath, snapshots_requested, self.Ny, self.Nx)

    def _get_cfl_dt(self):
        c_max = np.max(np.sqrt(self.g * np.maximum(self.h, 1e-5)))
        u_max = np.max(np.sqrt(self.u**2 + self.v**2))
        max_speed = max(c_max + u_max, 1e-5)
        return self.cfl_value * min(self.dx, self.dy) / max_speed

    def _get_rhs(self, u, v, h):
        return compute_swe_rhs(u, v, h, self.b, self.dx, self.dy, self.diff_ops, self.g)

    def run(self):
        t_curr = 0.0
        dt_save = self.t_end / max(self.snapshots_requested - 1, 1)
        next_save_time = 0.0

        start_time = time.time()
        step = 0
        last_print_percent = -10.0

        print(f"\n--- Starting FFT Solver Simulation ({self.Nx}x{self.Ny} grid, end t={self.t_end:.1f}s) ---")

        while t_curr < self.t_end - 1e-12:
            dt = self._get_cfl_dt()
            save_frame = False

            if next_save_time <= self.t_end and (t_curr + dt >= next_save_time - 1e-12):
                dt = max(next_save_time - t_curr, 1e-8)
                save_frame = True

            if t_curr + dt > self.t_end:
                dt = self.t_end - t_curr

            percent = (t_curr / self.t_end) * 100.0
            if percent - last_print_percent >= 10.0 or step == 0:
                print(f"  > Progress: {percent:5.1f}% | t = {t_curr:.2f}s / {self.t_end:.1f}s | dt = {dt:.5f}s")
                last_print_percent = percent

            if save_frame:
                self.io_manager.save_snapshot(t_curr, self.u, self.v, self.h, self.b, self.X, self.Y)
                next_save_time += dt_save

            k1_hu, k1_hv, k1_h = self._get_rhs(self.u, self.v, self.h)
            k2_hu, k2_hv, k2_h = self._get_rhs(
                (self.hu + 0.5 * dt * k1_hu) / np.maximum(self.h + 0.5 * dt * k1_h, 1e-8),
                (self.hv + 0.5 * dt * k1_hv) / np.maximum(self.h + 0.5 * dt * k1_h, 1e-8),
                self.h + 0.5 * dt * k1_h,
            )
            k3_hu, k3_hv, k3_h = self._get_rhs(
                (self.hu + 0.5 * dt * k2_hu) / np.maximum(self.h + 0.5 * dt * k2_h, 1e-8),
                (self.hv + 0.5 * dt * k2_hv) / np.maximum(self.h + 0.5 * dt * k2_h, 1e-8),
                self.h + 0.5 * dt * k2_h,
            )
            k4_hu, k4_hv, k4_h = self._get_rhs(
                (self.hu + dt * k3_hu) / np.maximum(self.h + dt * k3_h, 1e-8),
                (self.hv + dt * k3_hv) / np.maximum(self.h + dt * k3_h, 1e-8),
                self.h + dt * k3_h,
            )

            self.hu += (dt / 6.0) * (k1_hu + 2.0 * k2_hu + 2.0 * k3_hu + k4_hu)
            self.hv += (dt / 6.0) * (k1_hv + 2.0 * k2_hv + 2.0 * k3_hv + k4_hv)
            self.h += (dt / 6.0) * (k1_h + 2.0 * k2_h + 2.0 * k3_h + k4_h)

            self.h = np.maximum(self.h, 1e-6)
            self.u = self.hu / self.h
            self.v = self.hv / self.h
            t_curr += dt
            step += 1

        if next_save_time <= self.t_end + 1e-12:
            self.io_manager.save_snapshot(t_curr, self.u, self.v, self.h, self.b, self.X, self.Y)

        self.io_manager.finalize()
        elapsed_time = time.time() - start_time
        print(f"--- FFT Solver Complete in {elapsed_time:.2f} seconds ({step} total time steps) ---\n")
