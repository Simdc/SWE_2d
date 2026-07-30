# solver/io_manager.py
import os
import numpy as np

class IOManager:
    """Handles snapshot accumulation in memory, vorticity computation, and file I/O."""
    def __init__(self, save_filepath, snapshots_requested, Ny, Nx):
        self.filepath = save_filepath
        self.snapshots_requested = snapshots_requested
        self.Ny = Ny
        self.Nx = Nx
        
        # Ensure target output directory exists
        dirname = os.path.dirname(self.filepath)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
            
        self.times = []
        self.u_list = []
        self.v_list = []
        self.h_list = []
        self.b = None
        self.X = None
        self.Y = None

    def save_snapshot(self, t, u, v, h, b, X, Y):
        """Stores a single snapshot frame in memory."""
        self.times.append(t)
        self.u_list.append(np.copy(u))
        self.v_list.append(np.copy(v))
        self.h_list.append(np.copy(h))
        
        if self.b is None:
            self.b = np.copy(b)
            self.X = np.copy(X)
            self.Y = np.copy(Y)

    def finalize(self):
        """Computes vorticity (dv/dx - du/dy) and writes all fields to disk."""
        times_arr = np.array(self.times)
        u_arr = np.array(self.u_list)  # Shape: (N_snapshots, Ny, Nx)
        v_arr = np.array(self.v_list)  # Shape: (N_snapshots, Ny, Nx)
        h_arr = np.array(self.h_list)

        # Extract 1D spatial axes from 2D meshgrids
        x_1d = self.X[0, :] if self.X is not None else np.arange(self.Nx)
        y_1d = self.Y[:, 0] if self.Y is not None else np.arange(self.Ny)

        # Infer spatial grid spacing
        dx = float(self.X[0, 1] - self.X[0, 0]) if self.Nx > 1 else 1.0
        dy = float(self.Y[1, 0] - self.Y[0, 0]) if self.Ny > 1 else 1.0

        # Calculate vorticity history: omega = dv/dx - du/dy
        w_list = []
        for u_snap, v_snap in zip(u_arr, v_arr):
            dv_dx = np.gradient(v_snap, dx, axis=1)
            du_dy = np.gradient(u_snap, dy, axis=0)
            omega = dv_dx - du_dy
            w_list.append(omega)
        
        w_arr = np.array(w_list)

        np.savez_compressed(
            self.filepath,
            # Time key aliases
            snapshot_times=times_arr,
            times=times_arr,
            t=times_arr,
            # Flow primitive fields & history aliases
            u=u_arr,
            v=v_arr,
            h=h_arr,
            u_history=u_arr,
            v_history=v_arr,
            h_history=h_arr,
            # Precomputed vorticity fields
            vorticity_history=w_arr,
            vorticity=w_arr,
            w=w_arr,
            # Grid & Coordinate aliases
            b=self.b,
            b_topo=self.b,
            topography=self.b,
            X=self.X,
            Y=self.Y,
            x=x_1d,
            y=y_1d
        )
        print(f"Data successfully saved to {self.filepath}")