# plotting/stream_video.py
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from mpl_toolkits.axes_grid1 import make_axes_locatable


def generate_streamline_animation(
    data_filepath="output_data/dipole_interact.npz",
    output_path="output_data/comoving_streamlines.gif",
    fps=8,
    comoving_frame=True,
    density=1.3,
    zoom_x=(2.5, 7.5),
    zoom_y=(-2.0, 2.0),
):
    """Generates an animated video (GIF or MP4) of velocity streamlines

    over topography.

    Parameters:
    -----------
    data_filepath : str
        Path to the saved simulation .npz dataset.
    output_path : str
        Output file path (ends with .gif or .mp4).
    fps : int
        Frames per second for the animation.
    comoving_frame : bool
        If True, subtracts instantaneous mean flow (U_mean, V_mean) to expose
        closed vortex loop streamlines.
    density : float
        Streamline density in streamplot.
    zoom_x : tuple or None
        (min_x, max_x) bounds for display.
    zoom_y : tuple or None
        (min_y, max_y) bounds for display.
    """
    if not os.path.exists(data_filepath):
        raise FileNotFoundError(
            f"Data file '{data_filepath}' not found. Please run 'python run.py' first."
        )

    # 1. Load simulation dataset
    data = np.load(data_filepath)
    X, Y, b, x, y = data["X"], data["Y"], data["b"], data["x"], data["y"]
    snapshot_times = data["snapshot_times"]
    u_history = data["u_history"]
    v_history = data["v_history"]

    num_frames = len(snapshot_times)
    print(
        f"Preparing animation ({num_frames} frames, Co-moving frame = {comoving_frame})..."
    )

    # 2. Compute Global Speed Limits (Fixes colormap flickering across frames)
    speed_max_global = 0.0
    for i in range(num_frames):
        u_curr = u_history[i]
        v_curr = v_history[i]
        if comoving_frame:
            u_curr = u_curr - np.mean(u_curr)
            v_curr = v_curr - np.mean(v_curr)
        speed = np.sqrt(u_curr**2 + v_curr**2)
        speed_max_global = max(speed_max_global, np.max(speed))

    # 3. Setup Figure and Static Axis Layout
    fig, ax = plt.subplots(figsize=(9, 4))
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="2.5%", pad=0.15)

    # Function called for every video frame
    def update(frame_idx):
        ax.clear()
        cax.clear()

        t_curr = snapshot_times[frame_idx]
        u_curr = u_history[frame_idx]
        v_curr = v_history[frame_idx]

        # Galilean Frame Shift
        if comoving_frame:
            u_shift = np.mean(u_curr)
            v_shift = np.mean(v_curr)
            u_plot = u_curr - u_shift
            v_plot = v_curr - v_shift
            frame_label = f"Co-moving Frame (Subtracted U={u_shift:.2f} m/s)"
        else:
            u_plot = u_curr
            v_plot = v_curr
            frame_label = "Lab Frame (Absolute Velocity)"

        speed = np.sqrt(u_plot**2 + v_plot**2)

        # Draw Topography Underlay
        ax.contour(X, Y, b, levels=4, colors="k", alpha=0.3, linewidths=0.7)
        ax.contourf(X, Y, b, levels=10, cmap="YlOrBr", alpha=0.2)

        # Draw Streamlines
        strm = ax.streamplot(
            x,
            y,
            u_plot,
            v_plot,
            color=speed,
            cmap="plasma",
            norm=plt.Normalize(vmin=0, vmax=speed_max_global),
            density=density,
            linewidth=1.1,
            arrowsize=0.9,
        )

        # Axis styling
        ax.set_title(
            f"Velocity Streamlines Evolution (t = {t_curr:.2f} s)\n{frame_label}",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("Streamwise Distance x (m)", fontsize=9, fontweight="bold")
        ax.set_ylabel("y (m)", fontsize=9, fontweight="bold")

        if zoom_x:
            ax.set_xlim(zoom_x)
        if zoom_y:
            ax.set_ylim(zoom_y)

        # Dynamic Colorbar Update
        cbar = fig.colorbar(strm.lines, cax=cax)
        cbar.set_label("Speed (m/s)", fontsize=8, fontweight="bold")
        cbar.ax.tick_params(labelsize=7)

        return (ax,)

    # 4. Create Animation Object
    anim = FuncAnimation(
        fig, update, frames=num_frames, interval=1000 // fps, blit=False
    )

    # 5. Ensure Output Directory Exists and Save Video File
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print(f"Rendering video to '{output_path}' ...")

    if output_path.endswith(".gif"):
        writer = PillowWriter(fps=fps)
        anim.save(output_path, writer=writer)
    elif output_path.endswith(".mp4"):
        writer = FFMpegWriter(fps=fps, extra_args=["-vcodec", "libx264"])
        anim.save(output_path, writer=writer)
    else:
        # Default to gif if format unspecified
        output_path += ".gif"
        writer = PillowWriter(fps=fps)
        anim.save(output_path, writer=writer)

    plt.close(fig)
    print(f"Animation saved successfully to '{output_path}'")


# =============================================================================
# INDEPENDENT CLI / EXECUTION ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    # Custom paths can be passed as arguments or run with default targets
    data_file = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "output_data/dipole_interact.npz"
    )
    video_file = (
        sys.argv[2]
        if len(sys.argv) > 2
        else "output_data/comoving_streamlines.gif"
    )

    generate_streamline_animation(
        data_filepath=data_file,
        output_path=video_file,
        fps=2,
        comoving_frame=True,
        density=10,
        zoom_x=(2.5, 7.5),
        zoom_y=(-2.0, 2.0),
    )