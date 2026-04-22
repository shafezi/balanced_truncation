"""
Exact H2 error via the error-system Lyapunov equation (for moderate n).

The error system is
    A_e = diag(A, A_r),   B_e = [B; -B_r],   C_e = [C, -C_r]

We solve
    A_e P_e + P_e A_e^T + B_e B_e^T = 0
and compute
    ||G - G_r||_H2^2 = tr(C_e P_e C_e^T).

Block form: if P_e = [[P, X_c], [X_c^T, P_r]], the blocks satisfy
    A P + P A^T + B B^T = 0                    (FOM Gramian, constant)
    A X_c + X_c A_r^T - B B_r^T = 0            (Sylvester)
    A_r P_r + P_r A_r^T + B_r B_r^T = 0        (ROM Gramian, small, cheap)

Then  ||G - G_r||_H2^2 = tr(C P C^T) - 2 tr(C X_c C_r^T) + tr(C_r P_r C_r^T).

We solve everything densely — only appropriate for moderate n (say n <= 2000).
"""

import numpy as np
from scipy import linalg as la
from scipy import sparse as sp


def true_h2_error_sq(A, B, C, A_r, B_r, C_r):
    """
    Exact ||G - G_r||_H2^2 via block-wise solution of the error-system
    Lyapunov equation.

    Returns
    -------
    err_sq : float, ||G - G_r||_H2^2
    norm_sq_G : float, ||G||_H2^2
    rel : float, err_sq / norm_sq_G  (relative H2 error squared)
    """
    if sp.issparse(A):
        A_dense = A.toarray()
    else:
        A_dense = np.asarray(A)
    B = np.asarray(B)
    C = np.asarray(C)

    # FOM Gramian (will use for both ||G||^2 and implicitly via X_c).
    P = la.solve_continuous_lyapunov(A_dense, -(B @ B.T))
    P = 0.5 * (P + P.T)

    # ROM Gramian (small, cheap).
    P_r = la.solve_continuous_lyapunov(A_r, -(B_r @ B_r.T))
    P_r = 0.5 * (P_r + P_r.T)

    # Sylvester equation:  A X_c + X_c A_r^T = B B_r^T
    X_c = la.solve_sylvester(A_dense, A_r.T, B @ B_r.T)

    # H2 quantities.
    norm_sq_G = float(np.trace(C @ P @ C.T))
    cross = float(np.trace(C @ X_c @ C_r.T))
    norm_sq_Gr = float(np.trace(C_r @ P_r @ C_r.T))

    err_sq = norm_sq_G - 2.0 * cross + norm_sq_Gr
    err_sq = max(err_sq, 0.0)   # guard against tiny negative from rounding

    rel = err_sq / max(norm_sq_G, 1e-30)
    return err_sq, norm_sq_G, rel
