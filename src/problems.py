"""Test problem builders for balanced truncation benchmarks."""

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla


def build_fdm1_problem(grid_size=60, m=5, p=5, seed_B=0, seed_C=1):
    """
    Build the FDM1 test problem: 2D Laplacian on a grid with random B and C.

    Parameters
    ----------
    grid_size : int
        Number of interior grid points per dimension. n = grid_size^2.
    m : int
        Number of inputs (columns of B).
    p : int
        Number of outputs (rows of C).
    seed_B : int
        RNG seed for B.
    seed_C : int
        RNG seed for C.

    Returns
    -------
    A : sparse csc matrix, (n, n), Hurwitz (negative definite).
    B : ndarray, (n, m).
    C : ndarray, (p, n).
    """
    h = 1.0 / (grid_size + 1)
    e = np.ones(grid_size)
    T = sparse.diags(
        diagonals=[-e[:-1], 2.0 * e, -e[:-1]],
        offsets=[-1, 0, 1],
        shape=(grid_size, grid_size),
        format="csc",
    ) / (h * h)

    I = sparse.eye(grid_size, format="csc")
    A = -(sparse.kron(I, T, format="csc") + sparse.kron(T, I, format="csc")).tocsc()

    n = grid_size * grid_size
    rng_B = np.random.default_rng(seed_B)
    B = rng_B.standard_normal((n, m))

    rng_C = np.random.default_rng(seed_C)
    C = rng_C.standard_normal((p, n))

    return A, B, C
