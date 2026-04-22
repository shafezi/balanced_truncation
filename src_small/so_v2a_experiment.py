"""
V2a: minimal V1 redesign using the direct spectral-abscissa penalty.

Replaces the sym-proxy penalty with
  f_stab_V2a = sum_i max(0, Re lambda_i(A_r^FO) + delta)^2

where A_r^FO is the full companion including gyroscopic coupling.

Same Gramian, same Galerkin parametrization, same PGG baseline as V1.
The optimizer code is a thin wrapper that calls the new penalty.
"""

import numpy as np
from scipy import linalg as la
from scipy.optimize import minimize as sp_minimize

from src_small.so_stability_experiment import (
    _as_dense, eval_fsmall_so,
)


# ---------------------------------------------------------------------------
# Companion including gyroscopic G
# ---------------------------------------------------------------------------

def companion_so_full(M_r, D_r, K_r, G_r):
    r = M_r.shape[0]
    A_fo = np.zeros((2 * r, 2 * r))
    A_fo[:r, r:] = np.eye(r)
    MinvK = la.solve(M_r, K_r)
    Minv_DpG = la.solve(M_r, D_r + G_r)
    A_fo[r:, :r] = -MinvK
    A_fo[r:, r:] = -Minv_DpG
    return A_fo


# ---------------------------------------------------------------------------
# V2a penalty: direct spectral abscissa
# ---------------------------------------------------------------------------

def eval_fstab_v2a(M_r, D_r, K_r, G_r, delta,
                    repeated_tol=1e-6, return_diag=False):
    """
    V2a stability penalty:  sum_i max(0, Re lambda_i(A_fo) + delta)^2.

    Uses the first-order simple-eigenvalue perturbation formula
    d lambda_i = v_i^T (dA) u_i  with  v_i^T u_i = 1.

    Parameters
    ----------
    M_r, D_r, K_r, G_r : (r, r) reduced matrices.
    delta : float, stability margin.
    repeated_tol : float, warn if min |v_i^T u_i| < tol (near-defective).

    Returns
    -------
    f : float
    grad_M, grad_D, grad_K, grad_G : (r, r) gradients
    diag : dict with 'alpha', 'min_vtu', 'violating_count' (if return_diag)
    """
    r = M_r.shape[0]
    A_fo = companion_so_full(M_r, D_r, K_r, G_r)

    # scipy convention (real A):
    #   A u_i = w_i u_i                    (right eigenvector: U_right[:, i])
    #   vl[:, i].conj().T A = w_i vl[:, i].conj().T   (Hermitian left)
    # We want v_i with v_i^T A = w_i v_i^T (transpose convention), so
    #   v_i = vl[:, i].conj()   for the SAME eigenvalue w_i.
    eigs, V_left_H, U_right = la.eig(A_fo, left=True, right=True)
    V_left = V_left_H.conj()   # transpose-convention left eigenvectors

    # Normalization: v_i^T u_i per pair.
    vtu = np.einsum('ij,ij->j', V_left, U_right)
    min_abs_vtu = float(np.min(np.abs(vtu)))

    # Set gradient contribution to zero where vtu is too small (defective).
    safe = np.abs(vtu) > repeated_tol
    # Where not safe, set vtu to inf so 1/vtu -> 0.  We still keep lambda but
    # drop the eigenvector-based gradient.
    inv_vtu = np.where(safe, 1.0 / vtu, 0.0)

    real_lam = eigs.real
    shifted = real_lam + delta
    violating = shifted > 0
    f = float(np.sum(shifted[violating] ** 2))

    if not np.any(violating):
        zero = np.zeros_like(M_r)
        if return_diag:
            return 0.0, zero, zero, zero, zero, {
                'alpha': float(max(real_lam)),
                'min_vtu': min_abs_vtu,
                'violating_count': 0,
                'eigs': eigs,
            }
        return 0.0, zero, zero, zero, zero

    # Gradient wrt A: sum over violating i of 2 s_i * Re(u_i v_i^T / v_i^T u_i)
    # (v_i u_i^T is the rank-1 term in the formula; use u_i v_i^T because we
    # want df/dA, and the entry-wise derivative dlambda/dA_jk = v_i,j u_i,k
    # means the matrix df/dA has (df/dA)_jk = sum_i coeff * v_i,j u_i,k,
    # i.e. = sum_i coeff * (v_i u_i^T)_jk).
    GA = np.zeros_like(A_fo)
    for i in np.where(violating)[0]:
        if not safe[i]:
            continue
        coeff = 2.0 * shifted[i] * inv_vtu[i]
        outer = np.outer(V_left[:, i], U_right[:, i])  # v_i u_i^T
        GA += np.real(coeff * outer)

    # Block split
    G21 = GA[r:, :r]
    G22 = GA[r:, r:]

    Minv = la.solve(M_r, np.eye(r))
    Minv_G21 = Minv @ G21
    Minv_G22 = Minv @ G22

    grad_K = -Minv_G21
    grad_D = -Minv_G22
    grad_G = -Minv_G22
    grad_M = (Minv_G21 @ K_r @ Minv
              + Minv_G22 @ (D_r - G_r) @ Minv)

    diag = {
        'alpha': float(max(real_lam)),
        'min_vtu': min_abs_vtu,
        'violating_count': int(np.sum(violating)),
        'eigs': eigs,
    }
    if return_diag:
        return f, grad_M, grad_D, grad_K, grad_G, diag
    return f, grad_M, grad_D, grad_K, grad_G


# ---------------------------------------------------------------------------
# Full objective and gradient
# ---------------------------------------------------------------------------

def eval_objective_v2a(Y_q, R_q, G_R,
                        M_mat, D_mat, K_mat, G_mat,
                        mu, nu, delta):
    """
    J = mu * f_small_SO + nu * f_stab_V2a
    Returns scalar J and grad w.r.t. Y_q.
    """
    Md = _as_dense(M_mat)
    Dd = _as_dense(D_mat)
    Kd = _as_dense(K_mat)
    Gd = _as_dense(G_mat)

    U_q = R_q @ Y_q

    # f_small
    f_sm, g_sm = eval_fsmall_so(G_R, Y_q)

    # Reduced operators
    M_r = U_q.T @ (Md @ U_q)
    D_r = U_q.T @ (Dd @ U_q)
    K_r = U_q.T @ (Kd @ U_q)
    G_r = U_q.T @ (Gd @ U_q)

    f_st, gM, gD, gK, gG, diag_st = eval_fstab_v2a(
        M_r, D_r, K_r, G_r, delta, return_diag=True,
    )

    # Chain rule through U_q.  For symmetric M, D, K: (gX + gX^T).
    # For skew G: (gG - gG^T).
    MU = Md @ U_q
    DU = Dd @ U_q
    KU = Kd @ U_q
    GU = Gd @ U_q
    gU = (MU @ (gM + gM.T)
          + DU @ (gD + gD.T)
          + KU @ (gK + gK.T)
          + GU @ (gG.T - gG))   # skew chain rule: X U (grad^T - grad)
    g_st_Y = R_q.T @ gU

    J = mu * f_sm + nu * f_st
    grad_Y = mu * g_sm + nu * g_st_Y

    return J, grad_Y, {
        'f_small': f_sm,
        'f_stab': f_st,
        'alpha': diag_st['alpha'],
        'min_vtu': diag_st['min_vtu'],
        'violating_count': diag_st['violating_count'],
    }


def check_gradients_v2a_fd(R_q, M_mat, D_mat, K_mat, G_mat, Y,
                             mu, nu, delta, eps=1e-6):
    """Centered finite-difference gradient check."""
    G_R = R_q.T @ R_q
    f0, g0, _ = eval_objective_v2a(Y, R_q, G_R, M_mat, D_mat, K_mat, G_mat,
                                      mu, nu, delta)
    g_fd = np.zeros_like(Y)
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Yp = Y.copy(); Yp[i, j] += eps
            fp, _, _ = eval_objective_v2a(Yp, R_q, G_R, M_mat, D_mat, K_mat,
                                             G_mat, mu, nu, delta)
            Ym = Y.copy(); Ym[i, j] -= eps
            fm, _, _ = eval_objective_v2a(Ym, R_q, G_R, M_mat, D_mat, K_mat,
                                             G_mat, mu, nu, delta)
            g_fd[i, j] = (fp - fm) / (2 * eps)
    rel_err = la.norm(g_fd - g0) / max(la.norm(g0), 1e-30)
    return rel_err, g0, g_fd


# ---------------------------------------------------------------------------
# V2a optimizer
# ---------------------------------------------------------------------------

def optimize_Yq_v2a(R_q, M_mat, D_mat, K_mat, G_mat, Y0,
                     mu=1.0, nu=1.0, delta=0.0,
                     lbfgs_m=10, maxiter=500,
                     grad_clip_max=None):
    """
    Optimize Y_q for V2a objective on gyroscopic second-order system.
    """
    shape = Y0.shape
    G_R = R_q.T @ R_q

    history = {'J': [], 'f_small': [], 'f_stab': [],
                'alpha': [], 'min_vtu': []}
    call = [0]

    def fg(y_flat):
        Y = y_flat.reshape(shape)
        J, gY, diag = eval_objective_v2a(
            Y, R_q, G_R, M_mat, D_mat, K_mat, G_mat, mu, nu, delta,
        )
        if grad_clip_max is not None:
            ng = np.linalg.norm(gY)
            if ng > grad_clip_max:
                gY = gY * (grad_clip_max / ng)
        if call[0] % 10 == 0:
            history['J'].append(float(J))
            history['f_small'].append(diag['f_small'])
            history['f_stab'].append(diag['f_stab'])
            history['alpha'].append(diag['alpha'])
            history['min_vtu'].append(diag['min_vtu'])
        call[0] += 1
        return float(J), gY.ravel()

    res = sp_minimize(fg, Y0.ravel(), method='L-BFGS-B', jac=True,
                       options={'maxiter': maxiter, 'maxcor': lbfgs_m,
                                 'ftol': 1e-30, 'gtol': 1e-30, 'disp': False})
    Y_opt = res.x.reshape(shape)

    # Final evaluation
    Md = _as_dense(M_mat); Dd = _as_dense(D_mat)
    Kd = _as_dense(K_mat); Gd = _as_dense(G_mat)
    U_opt = R_q @ Y_opt
    M_r = U_opt.T @ (Md @ U_opt)
    D_r = U_opt.T @ (Dd @ U_opt)
    K_r = U_opt.T @ (Kd @ U_opt)
    G_r = U_opt.T @ (Gd @ U_opt)
    A_fo = companion_so_full(M_r, D_r, K_r, G_r)
    eig_Ar = np.linalg.eigvals(A_fo)
    alpha = float(max(eig_Ar.real))

    return {
        'Y': Y_opt, 'U_q': U_opt,
        'M_r': M_r, 'D_r': D_r, 'K_r': K_r, 'G_r': G_r,
        'A_fo': A_fo, 'eig_Ar': eig_Ar,
        'alpha': alpha, 'margin': -alpha,
        'stable': bool(all(eig_Ar.real < 0)),
        'nfev': res.nfev, 'history': history,
    }
