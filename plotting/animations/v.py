# create_vorticity_video.py
import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


def animate_vortices(
    data_filepath,
    save_path="output_data/vorticity_animation.mp4",
    fps=1,
    cmap="coolwarm",
    dpi=200,
    vmin=-2.0,
    vmax=2.0,
    min_threshold=None,
    show_arrows=False,
    use_okubo_weiss=False,
    autoscale_per_frame=False,
):
    """Loads simulation dataset, processes vorticity/Okubo-Weiss fields,

    applies normalization and threshold filters, and exports an animation.
    """
    if not os.path.exists(data_filepath):
        print(f"Error: Target data file '{data_filepath}' does not exist.")
        sys.exit(1)

    print(f"Loading simulation dataset from '{data_filepath}'...")
    data = np.load(data_filepath)

    # 1. Coordinate grids
    X, Y = data["X"], data["Y"]

    # 2. Extract timestamps
    times = data.get("snapshot_times", data.get("times", data.get("t")))

    # 3. Extract topography
    b = data.get("b", data.get("b_topo", data.get("topography", None)))

    # 4. Extract velocity fields (required for arrows and Okubo-Weiss)
    u_hist = data["u_history"] if "u_history" in data else data.get("u", None)
    v_hist = data["v_history"] if "v_history" in data else data.get("v", None)

    # ---------------------------------------------------------
    # COMPUTE FIELD (VORTICITY OR OKUBO-WEISS)
    # ---------------------------------------------------------
    if use_okubo_weiss:
        if u_hist is None or v_hist is None:
            raise KeyError("Okubo-Weiss parameter requires 'u' and 'v' velocity fields in dataset.")
        
        print("Calculating Okubo-Weiss parameter (W) to isolate true vortex cores...")
        dx = float(X[0, 1] - X[0, 0]) if X.shape[1] > 1 else 1.0
        dy = float(Y[1, 0] - Y[0, 0]) if Y.shape[0] > 1 else 1.0

        plot_field = []
        for u_snap, v_snap in zip(u_hist, v_hist):
            du_dy, du_dx = np.gradient(u_snap, dy, dx)
            dv_dy, dv_dx = np.gradient(v_snap, dy, dx)

            sn = du_dx - dv_dy  # Normal strain rate
            ss = dv_dx + du_dy  # Shear strain rate
            w = dv_dx - du_dy   # Vorticity

            # W = strain^2 - vorticity^2
            W = (sn**2 + ss**2) - w**2

            # Isolate rotation-dominated areas (W < 0)
            W_vortex_only = np.where(W < 0, W, 0.0)
            plot_field.append(W_vortex_only)

        plot_field = np.array(plot_field)
        cbar_label = "Normalized Okubo-Weiss (W < 0)"
        title_prefix = "Okubo-Weiss Vortex Cores"
        cmap = "Blues_r" if cmap == "coolwarm" else cmap
    else:
        print("Using Relative Vorticity field...")
        if "vorticity_history" in data:
            plot_field = data["vorticity_history"]
        elif "vorticity" in data:
            plot_field = data["vorticity"]
        elif "w" in data:
            plot_field = data["w"]
        else:
            raise KeyError("Could not find vorticity data in archive.")
        cbar_label = "Normalized Vorticity"
        title_prefix = "Normalized Vorticity"

    # ---------------------------------------------------------
    # NORMALIZATION STEP
    # ---------------------------------------------------------
    max_abs_val = np.max(np.abs(plot_field))
    if max_abs_val > 1e-12:
        print(f"Normalizing field data by max absolute value: {max_abs_val:.4e}")
        plot_field = plot_field / max_abs_val
    else:
        print("Warning: Field maximum is near zero. Skipping normalization.")

    # ---------------------------------------------------------
    # NOISE THRESHOLD CUTOFF STEP
    # ---------------------------------------------------------
    if min_threshold is not None:
        print(f"Applying minimum noise threshold cutoff: |value| < {min_threshold} -> 0")
        plot_field[np.abs(plot_field) < min_threshold] = 0.0

    n_frames = len(times)
    print(f"Processing {n_frames} frames at {fps} FPS...")

    # ---------------------------------------------------------
    # SETUP MATPLOTLIB FIGURE
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 6))

    quad = ax.pcolormesh(
        X, Y, plot_field[0], cmap=cmap, vmin=vmin, vmax=vmax, shading="auto"
    )

    cbar = fig.colorbar(quad, ax=ax, label=cbar_label)

    # Overlay bathymetry contours if present
    if b is not None and np.max(b) > 0:
        cs = ax.contour(X, Y, b, levels=6, colors="k", linewidths=0.7, alpha=0.5)
        ax.clabel(cs, inline=True, fontsize=7, fmt="b=%.2f")

    # Optional Quiver overlay (Velocity arrows)
    Q = None
    if show_arrows:
        if u_hist is None or v_hist is None:
            print("Warning: Cannot draw velocity arrows; 'u' or 'v' fields missing in dataset.")
        else:
            # Subsample grid so arrows aren't overcrowded
            step = max(1, X.shape[0] // 25)
            Q = ax.quiver(
                X[::step, ::step],
                Y[::step, ::step],
                u_hist[0][::step, ::step],
                v_hist[0][::step, ::step],
                color="black",
                alpha=0.6,
                pivot="mid",
            )

    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    title_text = ax.set_title(
        f"{title_prefix} (t = {times[0]:.2f} s)", fontsize=11, fontweight="bold"
    )
    plt.tight_layout()

    # ---------------------------------------------------------
    # ANIMATION UPDATE ROUTINE
    # ---------------------------------------------------------
    def update(frame):
        quad.set_array(plot_field[frame].ravel())

        if autoscale_per_frame:
            quad.autoscale()

        if Q is not None:
            step = max(1, X.shape[0] // 25)
            Q.set_UVC(u_hist[frame][::step, ::step], v_hist[frame][::step, ::step])

        title_text.set_text(f"{title_prefix} (t = {times[frame]:.2f} s)")
        
        artists = [quad, title_text]
        if Q is not None:
            artists.append(Q)
        return artists

    anim = animation.FuncAnimation(
        fig, update, frames=n_frames, interval=1000 / fps, blit=False
    )

    # ---------------------------------------------------------
    # SAFE SAVE LOGIC WITH FFMPEG FALLBACK
    # ---------------------------------------------------------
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
        except (FileNotFoundError, Exception) as err:
            fallback_path = save_path.rsplit(".", 1)[0] + ".gif"
            print(f"\n[Warning] FFmpeg writer failed ({err}).")
            print(f"Falling back to Pillow GIF writer: '{fallback_path}'...\n")
            writer = animation.PillowWriter(fps=fps)
            anim.save(fallback_path, writer=writer, dpi=dpi)
            print(f"Successfully saved fallback GIF video to '{fallback_path}'")

    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate a normalized 2D Vorticity / Okubo-Weiss animation video."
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
    parser.add_argument(
        "--arrows",
        action="store_true",
        help="Overlay velocity vectors (arrows/quiver plot)",
    )
    parser.add_argument(
        "--okubo",
        action="store_true",
        help="Use Okubo-Weiss parameter instead of standard Vorticity",
    )
    parser.add_argument(
        "--autoscale-per-frame",
        action="store_true",
        help="Allow colorbar to rescale limits dynamically on every frame",
    )

    args = parser.parse_args()

    animate_vortices(
        data_filepath=args.input,
        save_path=args.output,
        fps=args.fps,
        cmap=args.cmap,
        vmin=args.vmin,
        vmax=args.vmax,
        min_threshold=args.min_threshold,
        show_arrows=args.arrows,
        use_okubo_weiss=args.okubo,
        autoscale_per_frame=args.autoscale_per_frame,
    )