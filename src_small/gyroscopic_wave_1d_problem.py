"""
1D damped wave equation with a gyroscopic coupling term.

    M qdd + (D + Omega * G) qd + K q = B u_in(t)
    y = C q

with:
  M = I (lumped), K = c^2 T (SPD 1D Laplacian), D = d I (symmetric PSD),
  G = 0.5 (D_upwind - D_upwind^T) — skew, centered-difference first derivative,
  Omega controls gyroscopic strength.  Omega=0 recovers V1's damped wave.

The skew G preserves G = -G^T by construction. Under Galerkin projection
U^T G U stays skew automatically.
"""

import numpy as np
from scipy import sparse


def build_gyroscopic_wave_1d_problem(grid_size=100, c=1.0, d=0.1, Omega=1.0,
                                       B_center=0.3, C_center=0.7,
                                       B_width=0.05, C_width=0.05):
    """
    Build 1D damped wave with gyroscopic coupling.

    Returns (M, D, K, G, B, C, grid).  G is skew-symmetric.
    """
    n = grid_size
    h = 1.0 / (n + 1)
    e = np.ones(n)

    # 1D Laplacian (SPD)
    T = sparse.diags([-e[:-1], 2.0 * e, -e[:-1]],
                       [-1, 0, 1], shape=(n, n), format="csc") / (h * h)
    K = (c * c) * T
    M = sparse.eye(n, format="csc")
    D = d * sparse.eye(n, format="csc")

    # Centered-difference first derivative (skew): (1/2h) tridiag(-1, 0, 1)
    G_mat = sparse.diags([-e[:-1], np.zeros(n), e[:-1]],
                           [-1, 0, 1], shape=(n, n), format="csc") / (2.0 * h)
    # Skew by construction: G + G^T = 0 since diagonals are zero and
    # sub- and super-diagonals cancel.  Scale by Omega.
    G_skew = Omega * G_mat

    grid = (np.arange(n) + 1) * h
    B = np.exp(-((grid - B_center) ** 2) / (2 * B_width ** 2)).reshape(n, 1)
    C = np.exp(-((grid - C_center) ** 2) / (2 * C_width ** 2)).reshape(1, n)

    return M, D, K, G_skew, B, C, grid
