"""
2D convection-diffusion benchmark on a unit square with Dirichlet BCs.

    du/dt = epsilon * Laplacian(u) + c1 * du/dx + c2 * du/dy + B * inputs

Discretized with central differences for diffusion and first-order upwind
for convection. The resulting A is stable (Hurwitz) but nonsymmetric when
c1 or c2 are nonzero.

Interface matches build_fdm1_problem: returns (A, B, C).
"""

import numpy as np
from scipy import sparse


def build_convdiff_problem(grid_size=30, epsilon=0.01, c1=1.0, c2=0.5,
                           m=5, p=5, seed_B=0, seed_C=1):
    """
    Build a 2D convection-diffusion test problem.

    Parameters
    ----------
    grid_size : int
        Interior grid points per dimension. n = grid_size^2.
    epsilon : float
        Diffusion coefficient. Smaller = more convection-dominated.
    c1, c2 : float
        Convection velocity components in x and y directions.
    m : int
        Number of inputs.
    p : int
        Number of outputs.
    seed_B, seed_C : int
        RNG seeds for B and C.

    Returns
    -------
    A : sparse csc (n, n), Hurwitz.
    B : ndarray (n, m).
    C : ndarray (p, n).
    """
    h = 1.0 / (grid_size + 1)
    n1 = grid_size
    e = np.ones(n1)

    # Diffusion: central differences for Laplacian
    T_diff = sparse.diags(
        [-e[:-1], 2.0 * e, -e[:-1]],
        [-1, 0, 1], shape=(n1, n1), format="csc"
    ) * (epsilon / (h * h))

    I = sparse.eye(n1, format="csc")
    Lap = sparse.kron(I, T_diff) + sparse.kron(T_diff, I)

    # Convection: first-order upwind
    # du/dx ~ (u_i - u_{i-1})/h for c1 > 0
    # du/dx ~ (u_{i+1} - u_i)/h for c1 < 0
    if c1 >= 0:
        Dx = sparse.diags(
            [-e[:-1], e],
            [-1, 0], shape=(n1, n1), format="csc"
        ) * (c1 / h)
    else:
        Dx = sparse.diags(
            [-e, e[:-1]],
            [0, 1], shape=(n1, n1), format="csc"
        ) * (c1 / h)

    if c2 >= 0:
        Dy = sparse.diags(
            [-e[:-1], e],
            [-1, 0], shape=(n1, n1), format="csc"
        ) * (c2 / h)
    else:
        Dy = sparse.diags(
            [-e, e[:-1]],
            [0, 1], shape=(n1, n1), format="csc"
        ) * (c2 / h)

    Conv_x = sparse.kron(I, Dx)
    Conv_y = sparse.kron(Dy, I)

    # A = -Lap + Conv (note: -Lap for diffusion makes eigenvalues negative;
    # convection adds nonsymmetric terms)
    A = (-Lap - Conv_x - Conv_y).tocsc()

    n = n1 * n1
    rng_B = np.random.default_rng(seed_B)
    B = rng_B.standard_normal((n, m))
    rng_C = np.random.default_rng(seed_C)
    C = rng_C.standard_normal((p, n))

    return A, B, C
