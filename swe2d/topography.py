import numpy as np


def generate_mountain_topography(
    Lx: float,
    Ly: float,
    Nx: int,
    Ny: int,
    Ab: float,
    r: float,
    sigma_b: float = 2.5,
    num_modes: int = 12,
    seed: int = 42
) -> dict:
    """
    Generates a single mountain obstacle with smooth envelope + second-order roughness.

    b(x,y) = Ab * exp(-(x^2+y^2)/sigma_b^2) 
             + r * Ab^2 * exp(-(x^2+y^2)/(1.2*sigma_b)^2) * sum_mn cos(k_m x + l_n y + phi_mn)
    """
    x = np.linspace(-Lx / 2.0, Lx / 2.0, Nx)
    y = np.linspace(-Ly / 2.0, Ly / 2.0, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # 1. Smooth Base Topography O(A_b)
    r_sq = X**2 + Y**2
    b_smooth = Ab * np.exp(-r_sq / (sigma_b**2))

    # 2. Roughness Modulation Term O(A_b^2)
    b_rough = np.zeros_like(X)
    if r > 0.0 and Ab > 0.0:
        rng = np.random.default_rng(seed)
        # High wavenumbers relative to mountain scale sigma_b
        k_min, k_max = 2.0 * np.pi / (sigma_b * 0.5), 2.0 * np.pi / (sigma_b * 0.05)

        k_modes = rng.uniform(k_min, k_max, num_modes)
        l_modes = rng.uniform(k_min, k_max, num_modes)
        phases = rng.uniform(0.0, 2.0 * np.pi, num_modes)

        # Spatial envelope localizing roughness to mountain region
        roughness_envelope = np.exp(-r_sq / ((1.2 * sigma_b)**2))

        wave_sum = np.zeros_like(X)
        for km, lm, phi in zip(k_modes, l_modes, phases):
            wave_sum += np.cos(km * X + lm * Y + phi)

        # Normalize wave sum amplitude to unit order before scaling by r * Ab^2
        wave_sum /= np.sqrt(num_modes)
        b_rough = r * (Ab**2) * roughness_envelope * wave_sum

    b_total = b_smooth + b_rough

    return {
        "x": x,
        "y": y,
        "X": X,
        "Y": Y,
        "b_smooth": b_smooth,
        "b_rough": b_rough,
        "b_total": b_total,
        "params": {
            "Lx": Lx, "Ly": Ly, "Nx": Nx, "Ny": Ny,
            "Ab": Ab, "r": r, "sigma_b": sigma_b, "seed": seed
        }
    }
