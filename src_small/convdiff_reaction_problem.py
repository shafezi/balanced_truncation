"""
2D convection-diffusion-reaction benchmark on a unit square with Dirichlet BCs.

    du/dt = epsilon * Laplacian(u) + c1 * du/dx + c2 * du/dy - sigma * u + B * inputs

Same as convdiff_problem but with an additional reaction/damping term -sigma * u.
This adds -sigma * I to the system matrix A.
"""

import numpy as np
from scipy import sparse
from src_small.convdiff_problem import build_convdiff_problem


def build_convdiff_reaction_problem(grid_size=30, epsilon=0.01, c1=1.0, c2=0.5,
                                     sigma=0.0, m=5, p=5, seed_B=0, seed_C=1):
    """
    Build a 2D convection-diffusion-reaction test problem.

    Parameters
    ----------
    grid_size, epsilon, c1, c2, m, p, seed_B, seed_C :
        Same as build_convdiff_problem.
    sigma : float >= 0
        Reaction/damping coefficient. Adds -sigma * I to A.

    Returns
    -------
    A : sparse csc (n, n), Hurwitz.
    B : ndarray (n, m).
    C : ndarray (p, n).
    """
    A, B, C = build_convdiff_problem(
        grid_size=grid_size, epsilon=epsilon, c1=c1, c2=c2,
        m=m, p=p, seed_B=seed_B, seed_C=seed_C,
    )
    if sigma != 0:
        n = A.shape[0]
        A = A - sigma * sparse.eye(n, format="csc")
    return A, B, C
