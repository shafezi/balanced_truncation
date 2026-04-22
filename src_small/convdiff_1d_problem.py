"""
1D convection-diffusion benchmark on [0, 1] with Dirichlet BCs.

    du/dt = epsilon * u_xx - c * u_x + B u_in(t)
    y(t) = C u(t)

Discretized with central FD for diffusion and first-order upwind for
convection. Upwind makes A nonsymmetric even at c != 0.

Interface matches build_convdiff_problem: returns (A, B, C).
"""

import numpy as np
from scipy import sparse


def build_convdiff_1d_problem(grid_size=100, epsilon=0.005, c=1.0,
                               B_centers=(0.2,), C_centers=(0.7,),
                               B_width=0.05, C_width=0.05,
                               B_amp=1.0, C_amp=1.0):
    """
    1D convection-diffusion on [0, 1], Dirichlet BCs.

    Parameters
    ----------
    grid_size : int
        Number of interior grid points (n = grid_size).
    epsilon : float
        Diffusion coefficient.
    c : float
        Convection velocity (can be negative).
    B_centers, C_centers : tuple of floats in (0, 1)
        Locations of localized Gaussian input / output weights.
    B_width, C_width : float
        Gaussian widths.

    Returns
    -------
    A : sparse csc (n, n), Hurwitz, nonsymmetric for c != 0.
    B : ndarray (n, m).
    C : ndarray (p, n).
    grid : ndarray (n,), interior grid points.
    """
    n = grid_size
    h = 1.0 / (n + 1)
    e = np.ones(n)

    # Central-difference 1D Laplacian
    T_diff = sparse.diags(
        [-e[:-1], 2.0 * e, -e[:-1]],
        [-1, 0, 1], shape=(n, n), format="csc",
    ) * (epsilon / (h * h))

    # First-order upwind convection
    if c >= 0:
        D_conv = sparse.diags(
            [-e[:-1], e],
            [-1, 0], shape=(n, n), format="csc",
        ) * (c / h)
    else:
        D_conv = sparse.diags(
            [-e, e[:-1]],
            [0, 1], shape=(n, n), format="csc",
        ) * (c / h)

    # A = -diffusion - convection (note: convection term is written with a
    # minus sign in the PDE, and +D_conv is the upwind discretization of
    # +u_x, so -D_conv here matches PDE)
    A = (-T_diff - D_conv).tocsc()

    # Interior grid points
    grid = (np.arange(n) + 1) * h

    # Localized Gaussian B
    m = len(B_centers)
    B = np.zeros((n, m))
    for k, cx in enumerate(B_centers):
        B[:, k] = B_amp * np.exp(-((grid - cx) ** 2) / (2 * B_width ** 2))

    # Localized Gaussian C
    p = len(C_centers)
    C = np.zeros((p, n))
    for k, cx in enumerate(C_centers):
        C[k, :] = C_amp * np.exp(-((grid - cx) ** 2) / (2 * C_width ** 2))

    return A, B, C, grid
