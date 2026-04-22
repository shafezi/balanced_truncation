"""
1D damped wave equation benchmark for second-order small-space ROM.

    utt = c^2 uxx - d ut + b(x) u_in(t)
    u(0, t) = u(1, t) = 0,   y(t) = integral of C(x) u(x, t) dx

Discretization on n interior grid points:
    M qdd + D qd + K q = B u_in(t)
    y = C q

with M = I (lumped), K = c^2 * T (T = 1D Laplacian, SPD),
D = d * I (constant viscosity), localized Gaussian B and C.
"""

import numpy as np
from scipy import sparse


def build_damped_wave_1d_problem(grid_size=100, c=1.0, d=0.1,
                                   B_center=0.3, C_center=0.7,
                                   B_width=0.05, C_width=0.05,
                                   damping_profile=None):
    """
    Build 1D damped wave problem in second-order form.

    Returns
    -------
    M : sparse csc (n, n), SPD (identity in V1).
    D : sparse csc (n, n), PSD (scaled identity).
    K : sparse csc (n, n), SPD (1D Laplacian stencil).
    B : ndarray (n, 1), localized Gaussian input weight.
    C : ndarray (1, n), localized Gaussian output weight.
    grid : ndarray (n,), interior grid points.
    """
    n = grid_size
    h = 1.0 / (n + 1)
    e = np.ones(n)

    T = sparse.diags([-e[:-1], 2.0 * e, -e[:-1]],
                       [-1, 0, 1], shape=(n, n), format="csc") / (h * h)

    K = (c * c) * T
    M = sparse.eye(n, format="csc")
    grid_tmp = (np.arange(n) + 1) * h
    if damping_profile is None:
        D = d * sparse.eye(n, format="csc")
    else:
        # damping_profile: callable of x, returns nonneg scalar
        d_diag = d * np.array([damping_profile(x) for x in grid_tmp])
        d_diag = np.maximum(d_diag, 0.0)
        D = sparse.diags(d_diag, 0, format="csc")

    grid = (np.arange(n) + 1) * h
    B = np.exp(-((grid - B_center) ** 2) / (2 * B_width ** 2)).reshape(n, 1)
    C = np.exp(-((grid - C_center) ** 2) / (2 * C_width ** 2)).reshape(1, n)

    return M, D, K, B, C, grid
