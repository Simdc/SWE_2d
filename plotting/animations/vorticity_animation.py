# create_vorticity_video.py
import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


def animate_vorticity(
    data_filepath,
    save_path="output_data/vorticity_animation.mp4",
    fps=1,
    cmap="coolwarm",
    dpi=200,
    vmin=-2.0,  # <--- Minimum bound for the colormap (default: -1.0)
    vmax=2.0,   # Maximum bound for the colormap (default: 1.0)
    min_threshold=None,  # Optional cutoff: zero out |w| < min_threshold
):
    """Loads simulation data, normalizes it, sets minimum bounds/thresholds, and exports animation."""
    if not os.path.exists(data_filepath):
        print(f"Error: Target data file '{data_filepath}' does not exist.")
        sys.exit(1)

    print(f"Loading simulation dataset from '{data_filepath}'...")
    data = np.load(data_filepath)

    # 1. Coordinate grids
    X, Y = data["X"], data["Y"]

    # 2. Extract vorticity history
    if "vorticity_history" in data:
        w_history = data["vorticity_history"]
    elif "vorticity" in data:
        w_history = data["vorticity"]
    elif "w" in data:
        w_history = data["w"]
    else:
        raise KeyError("Could not find vorticity data in archive.")

    # 3. Data Normalization
    max_abs_w = np.max(np.abs(w_history))
    if max_abs_w > 1e-12:
        print(f"Normalizing vorticity data by max absolute value: {max_abs_w:.4e}")
        w_history = w_history / max_abs_w
    else:
        print("Warning: Max vorticity is near zero. Skipping normalization.")

    # 4. Optional: Apply a minimum noise threshold (cut off weak vorticity)
    if min_threshold is not None:
        print(f"Applying minimum noise threshold cutoff: |w| < {min_threshold} -> 0")
        w_history[np.abs(w_history) < min_threshold] = 0.0

    # 5. Extract timestamps
    times = data.get("snapshot_times", data.get("times", data.get("t")))

    # 6. Extract topography
    b = data.get("b", data.get("b_topo", data.get("topography", None)))

    n_frames = len(times)
    print(f"Processing {n_frames} frames at {fps} FPS...")

    # Setup Plot with explicit vmin / vmax
    fig, ax = plt.subplots(figsize=(7, 6))

    quad = ax.pcolormesh(
        X, Y, w_history[0], cmap=cmap, vmin=vmin, vmax=vmax, shading="auto"
    )

    cbar = fig.colorbar(quad, ax=ax, label="Normalized Vorticity")

    # Overlay bathymetry contours
    if b is not None and np.max(b) > 0:
        cs = ax.contour(X, Y, b, levels=6, colors="k", linewidths=0.7, alpha=0.5)
        ax.clabel(cs, inline=True, fontsize=7, fmt="b=%.2f")

    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    title_text = ax.set_title(
        f"Normalized Vorticity (t = {times[0]:.2f} s)", fontsize=11, fontweight="bold"
    )
    plt.tight_layout()

    # Frame update routine
    def update(frame):
        quad.set_array(w_history[frame].ravel())
        title_text.set_text(f"Normalized Vorticity (t = {times[frame]:.2f} s)")
        return quad, title_text

    anim = animation.FuncAnimation(
        fig, update, frames=n_frames, interval=100 / fps, blit=False
    )

    dirname = os.path.dirname(save_path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)

    ext = os.path.splitext(save_path)[1].lower()

    if ext == ".gif":
        writer = animation.PillowWriter(fps=fps)
        anim.save(save_path, writer=writer, dpi=dpi)
        print(f"Successfully saved GIF video to '{save_path}'")
    else:
        try:
            writer = animation.FFMpegWriter(fps=fps, extra_args=["-vcodec", "libx264"])
            anim.save(save_path, writer=writer, dpi=dpi)
            print(f"Successfully saved MP4 video to '{save_path}'")
        except Exception as err:
            fallback_path = save_path.rsplit(".", 1)[0] + ".gif"
            print(f"FFmpeg not found ({err}). Falling back to GIF output: '{fallback_path}'")
            writer = animation.PillowWriter(fps=fps)
            anim.save(fallback_path, writer=writer, dpi=dpi)
            print(f"Successfully saved fallback GIF video to '{fallback_path}'")

    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate a normalized 2D Vorticity animation with minimum control."
    )
    parser.add_argument(
        "-i",
        "--input",
        default=os.path.join("output_data", "hll_flow.npz"),
        help="Path to saved simulation .npz file",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=os.path.join("output_data", "vorticity_animation.mp4"),
        help="Path for output video file (.mp4 or .gif)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=8,
        help="Playback speed in frames per second (default: 8)",
    )
    parser.add_argument(
        "--cmap",
        type=str,
        default="coolwarm",
        help="Matplotlib colormap (default: coolwarm)",
    )
    parser.add_argument(
        "--vmin",
        type=float,
        default=-1.0,
        help="Minimum value for the colormap range (default: -1.0)",
    )
    parser.add_argument(
        "--vmax",
        type=float,
        default=1.0,
        help="Maximum value for the colormap range (default: 1.0)",
    )
    parser.add_argument(
        "--min-threshold",
        type=float,
        default=None,
        help="Optional minimum threshold magnitude to filter out noise (e.g., 0.05)",
    )

    args = parser.parse_args()

    animate_vorticity(
        data_filepath=args.input,
        save_path=args.output,
        fps=args.fps,
        cmap=args.cmap,
        vmin=args.vmin,
        vmax=args.vmax,
        min_threshold=args.min_threshold,
    )