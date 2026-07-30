import os
import json
import h5py
import numpy as np


class SimulationDataWriter:
    """
    Manages structured HDF5 dataset creation, snapshot writing, 
    and experiment metadata tracking.
    """
    def __init__(self, output_filepath: str, metadata: dict):
        self.filepath = output_filepath
        os.makedirs(os.path.dirname(output_filepath), exist_ok=True)
        self.metadata = metadata
        
        # Initialize file and setup structure
        with h5py.File(self.filepath, 'w') as f:
            # Store metadata attributes
            for k, v in metadata.items():
                try:
                    if isinstance(v, (int, float, str, bool)):
                        f.attrs[k] = v
                    else:
                        f.attrs[k] = json.dumps(v)
                except Exception:
                    # Fallback for non-serializable metadata
                    f.attrs[k] = str(v)
            
            # Create static grid group
            grid_grp = f.create_group("grid")
            if "x" in metadata:
                grid_grp.create_dataset("x", data=metadata["x"])
            if "y" in metadata:
                grid_grp.create_dataset("y", data=metadata["y"])
            if "b_total" in metadata:
                grid_grp.create_dataset("b_total", data=metadata["b_total"], compression="gzip")
            
            # Create dynamic time-series datasets
            f.create_dataset("times", shape=(0,), maxshape=(None,), dtype=np.float64)
            f.create_dataset("E0", shape=(0,), maxshape=(None,), dtype=np.float64)
            f.create_dataset("E1", shape=(0,), maxshape=(None,), dtype=np.float64)
            f.create_dataset("E2", shape=(0,), maxshape=(None,), dtype=np.float64)
            f.create_dataset("enstrophy", shape=(0,), maxshape=(None,), dtype=np.float64)
            
            # Create group for full spatial state snapshots (u0, v0, h, alpha1, alpha2)
            f.create_group("snapshots")
            
        self.snapshot_count = 0

    def append_time_step_scalars(self, t: float, e0: float, e1: float, e2: float, enstrophy: float):
        """Appends global integrated diagnostics at high frequency."""
        with h5py.File(self.filepath, 'a') as f:
            for name, val in zip(["times", "E0", "E1", "E2", "enstrophy"], [t, e0, e1, e2, enstrophy]):
                dset = f[name]
                curr_len = dset.shape[0]
                dset.resize((curr_len + 1,))
                dset[curr_len] = val

    def save_full_snapshot(self, t: float, state_dict: dict):
        """Saves full 2D spatial field arrays for post-processing."""
        with h5py.File(self.filepath, 'a') as f:
            snap_grp = f["snapshots"].create_group(f"snap_{self.snapshot_count:05d}")
            snap_grp.attrs["time"] = t
            
            for var_name, field_array in state_dict.items():
                snap_grp.create_dataset(
                    var_name, 
                    data=np.asarray(field_array, dtype=np.float32), 
                    compression="gzip", 
                    compression_opts=4
                )
        self.snapshot_count += 1
