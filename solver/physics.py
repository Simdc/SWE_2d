# solver/physics.py
import numpy as np

def compute_swe_rhs(u, v, h, b_topo, dx, dy, numerical_method, g=1.0):
    """
    Conservative shallow-water RHS for spectral FFT-based solver.
    Uses spectral derivative operators injected through numerical_method.
    Returns d(hu)/dt, d(hv)/dt, dh/dt in conserved form.
    """
    ddx = numerical_method['ddx']
    ddy = numerical_method['ddy']

    h_safe = np.maximum(h, 1e-8)
    hu = h_safe * u
    hv = h_safe * v

    dhdt = -ddx(hu) - ddy(hv)

    F_hu = hu * u + 0.5 * g * h_safe**2
    G_hu = hu * v
    F_hv = hu * v
    G_hv = hv * v + 0.5 * g * h_safe**2

    dhu_dt = -ddx(F_hu) - ddy(G_hu) - g * h_safe * ddx(b_topo)
    dhv_dt = -ddx(F_hv) - ddy(G_hv) - g * h_safe * ddy(b_topo)

    return dhu_dt, dhv_dt, dhdt


def compute_hll_flux_x(U_L, U_R, g=9.81):
    """
    Computes inter-cell numerical flux F_{i+1/2} using HLL Riemann solver in X-direction.
    U_L, U_R shape: (3, Ny, Nx) corresponding to [h, qx, qy].
    """
    eps = 1e-10
    h_L, qx_L, qy_L = U_L[0], U_L[1], U_L[2]
    h_R, qx_R, qy_R = U_R[0], U_R[1], U_R[2]
    
    h_L_safe = np.maximum(h_L, eps)
    h_R_safe = np.maximum(h_R, eps)
    
    u_L, u_R = qx_L / h_L_safe, qx_R / h_R_safe
    cL, cR = np.sqrt(g * h_L_safe), np.sqrt(g * h_R_safe)
    
    # Roe-averaged wave speeds (Einfeldt bounds)
    sqrt_hL, sqrt_hR = np.sqrt(h_L_safe), np.sqrt(h_R_safe)
    u_roe = (u_L * sqrt_hL + u_R * sqrt_hR) / (sqrt_hL + sqrt_hR)
    c_roe = np.sqrt(g * 0.5 * (h_L_safe + h_R_safe))
    
    SL = np.minimum(u_L - cL, u_roe - c_roe)
    SR = np.maximum(u_R + cR, u_roe + c_roe)
    
    # Physical flux evaluations
    F_L = np.array([
        qx_L,
        (qx_L**2) / h_L_safe + 0.5 * g * h_L**2,
        (qx_L * qy_L) / h_L_safe
    ])
    
    F_R = np.array([
        qx_R,
        (qx_R**2) / h_R_safe + 0.5 * g * h_R**2,
        (qx_R * qy_R) / h_R_safe
    ])
    
    # HLL intermediate state
    denom = np.maximum(SR - SL, 1e-12)
    F_star = (SR * F_L - SL * F_R + SL * SR * (U_R - U_L)) / denom
    
    # Branching mask
    mask_L = (SL >= 0)
    mask_R = (SR <= 0)
    
    F_hll = np.where(mask_L, F_L, np.where(mask_R, F_R, F_star))
    return F_hll

def compute_hll_flux_y(U_L, U_R, g=9.81):
    """
    Computes inter-cell numerical flux G_{j+1/2} using HLL Riemann solver in Y-direction.
    """
    eps = 1e-10
    h_L, qx_L, qy_L = U_L[0], U_L[1], U_L[2]
    h_R, qx_R, qy_R = U_R[0], U_R[1], U_R[2]
    
    h_L_safe = np.maximum(h_L, eps)
    h_R_safe = np.maximum(h_R, eps)
    
    v_L, v_R = qy_L / h_L_safe, qy_R / h_R_safe
    cL, cR = np.sqrt(g * h_L_safe), np.sqrt(g * h_R_safe)
    
    sqrt_hL, sqrt_hR = np.sqrt(h_L_safe), np.sqrt(h_R_safe)
    v_roe = (v_L * sqrt_hL + v_R * sqrt_hR) / (sqrt_hL + sqrt_hR)
    c_roe = np.sqrt(g * 0.5 * (h_L_safe + h_R_safe))
    
    SL = np.minimum(v_L - cL, v_roe - c_roe)
    SR = np.maximum(v_R + cR, v_roe + c_roe)
    
    G_L = np.array([
        qy_L,
        (qx_L * qy_L) / h_L_safe,
        (qy_L**2) / h_L_safe + 0.5 * g * h_L**2
    ])
    
    G_R = np.array([
        qy_R,
        (qx_R * qy_R) / h_R_safe,
        (qy_R**2) / h_R_safe + 0.5 * g * h_R**2
    ])
    
    denom = np.maximum(SR - SL, 1e-12)
    G_star = (SR * G_L - SL * G_R + SL * SR * (U_R - U_L)) / denom
    
    mask_L = (SL >= 0)
    mask_R = (SR <= 0)
    
    G_hll = np.where(mask_L, G_L, np.where(mask_R, G_R, G_star))
    return G_hll

def compute_rhs(U, b, dx, dy, g=9.81):
    """
    Evaluates Right-Hand Side dU/dt using 2D Finite Volume HLL flux differences.
    """
    # X-direction interface reconstructions (periodic boundaries via np.roll)
    U_R_x = np.roll(U, -1, axis=2)
    F_plus = compute_hll_flux_x(U, U_R_x, g=g)
    F_minus = np.roll(F_plus, 1, axis=2)
    
    # Y-direction interface reconstructions
    U_R_y = np.roll(U, -1, axis=1)
    G_plus = compute_hll_flux_y(U, U_R_y, g=g)
    G_minus = np.roll(G_plus, 1, axis=1)
    
    # Flux divergence
    dF_dx = (F_plus - F_minus) / dx
    dG_dy = (G_plus - G_minus) / dy
    
    # Bed topography source terms
    db_dx = (np.roll(b, -1, axis=1) - np.roll(b, 1, axis=1)) / (2 * dx)
    db_dy = (np.roll(b, -1, axis=0) - np.roll(b, 1, axis=0)) / (2 * dy)
    
    h = np.maximum(U[0], 1e-10)
    S = np.zeros_like(U)
    S[1] = -g * h * db_dx
    S[2] = -g * h * db_dy
    
    return -dF_dx - dG_dy + S