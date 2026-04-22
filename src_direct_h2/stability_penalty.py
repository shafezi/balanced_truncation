"""
Direct spectral-abscissa stability penalty, self-contained.

Based on the V2a correction:
    f_stab(A_r; delta) = sum_i max(0, Re lambda_i(A_r) + delta)^2

Uses first-order eigenvalue perturbation formula for simple eigenvalues.
Skip gradient contribution where |v_i^T u_i| is too small (near-defective).

For first-order systems only (A_r is r x r real).
"""

import numpy as np
from scipy import linalg as la


def eval_stability_penalty(A_r, delta, repeated_tol=1e-6, return_diag=False):
    """
    Direct spectral-abscissa penalty.

        f = sum_i max(0, Re lambda_i(A_r) + delta)^2

    Parameters
    ----------
    A_r : (r, r) real matrix.
    delta : float, stability margin target.
    repeated_tol : float, threshold on |v^T u| to trust the
        perturbation formula (skip gradient for smaller values).
    return_diag : bool

    Returns
    -------
    f : float
    grad_A : (r, r) real matrix, partial f / partial A_r
    diag (optional) : dict with alpha (spectral abscissa), min_vtu, etc.
    """
    eigs, V_left_H, U_right = la.eig(A_r, left=True, right=True)
    # scipy returns vl in Hermitian convention; left in transpose conv is conj.
    V_left = V_left_H.conj()

    vtu = np.einsum('ij,ij->j', V_left, U_right)
    min_abs_vtu = float(np.min(np.abs(vtu)))

    real_lam = eigs.real
    shifted = real_lam + delta
    viol = shifted > 0

    if not np.any(viol):
        grad_A = np.zeros_like(A_r)
        if return_diag:
            return 0.0, grad_A, {
                'alpha': float(max(real_lam)),
                'min_vtu': min_abs_vtu,
                'violating_count': 0,
            }
        return 0.0, grad_A

    f = float(np.sum(shifted[viol] ** 2))

    safe = np.abs(vtu) > repeated_tol
    inv_vtu = np.where(safe, 1.0 / vtu, 0.0)

    grad_A = np.zeros_like(A_r)
    for i in np.where(viol)[0]:
        if not safe[i]:
            continue
        coeff = 2.0 * shifted[i] * inv_vtu[i]
        outer = np.outer(V_left[:, i], U_right[:, i])
        grad_A += np.real(coeff * outer)

    if return_diag:
        return f, grad_A, {
            'alpha': float(max(real_lam)),
            'min_vtu': min_abs_vtu,
            'violating_count': int(np.sum(viol)),
        }
    return f, grad_A


def eval_stability_penalty_XY(A_small, X, Y, delta, return_diag=False):
    """
    Stability penalty chained through A_r = X^T A_small Y, returning
    gradients w.r.t. X and Y.
    """
    A_r = X.T @ A_small @ Y
    if return_diag:
        f, gA, diag = eval_stability_penalty(A_r, delta, return_diag=True)
    else:
        f, gA = eval_stability_penalty(A_r, delta)

    # d/dX: A_small Y G_A^T
    gX = A_small @ Y @ gA.T
    # d/dY: A_small^T X G_A
    gY = A_small.T @ X @ gA

    if return_diag:
        return f, gX, gY, diag
    return f, gX, gY
