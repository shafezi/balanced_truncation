"""
Stability-margin experiment for the small-space balanced penalty framework.

Uses a convection-diffusion benchmark where standard BT at low rank (k=5, r=5)
produces an UNSTABLE reduced model. The stability penalty drives A_r toward
Hurwitz while the balancing term maintains BT structural fidelity.

Stability penalty: f_stab = sum_i max(0, lambda_i(sym(A_r)) + delta)^2
where sym(A_r) = (A_r + A_r^T)/2 and delta >= 0 is a stability margin.

When delta=0, this penalizes any positive eigenvalue of sym(A_r).
When delta>0, it enforces a stability margin (all eigenvalues of sym(A_r) < -delta).
"""

import numpy as np
from scipy.optimize import minimize as sp_minimize

from src_small.penalty_small import (
    eval_small_balance, build_small_bt_warm_start_from_adi,
    _fro2, _off_diag,
)


def eval_stability_margin_penalty(A_small, X, Y, delta=0.0):
    """
    Stability-margin penalty on the reduced system matrix.

    f_stab = sum_i max(0, lambda_i(sym(A_r)) + delta)^2

    where sym(A_r) = (A_r + A_r^T)/2.

    If sym(A_r) has all eigenvalues < -delta, then f_stab = 0.
    The gradient uses the eigendecomposition of sym(A_r).

    Parameters
    ----------
    A_small : ndarray (ko, kc)
        Precomputed S^T @ A @ R.
    X : ndarray (ko, r)
    Y : ndarray (kc, r)
    delta : float >= 0
        Stability margin. delta=0 penalizes instability only.
        delta>0 enforces eigenvalues of sym(A_r) < -delta.

    Returns
    -------
    f_stab : float
    grad_X : ndarray (ko, r)
    grad_Y : ndarray (kc, r)
    A_r : ndarray (r, r)
    eig_sym : ndarray (r,), eigenvalues of sym(A_r)
    """
    A_r = X.T @ A_small @ Y
    sym_Ar = 0.5 * (A_r + A_r.T)
    eigvals, eigvecs = np.linalg.eigh(sym_Ar)

    shifted = eigvals + delta
    violating = shifted > 0

    if not np.any(violating):
        return 0.0, np.zeros_like(X), np.zeros_like(Y), A_r, eigvals

    f_stab = float(np.sum(shifted[violating] ** 2))

    # Gradient of f_stab w.r.t. sym(A_r):
    # d(f_stab) = sum_i 2*(lam_i + delta) * d(lam_i) for violating i
    # d(lam_i) = v_i^T d(sym_Ar) v_i
    # => grad_sym = 2 * V_viol @ diag(shifted_viol) @ V_viol^T
    V_v = eigvecs[:, violating]
    s_v = shifted[violating]
    grad_sym = 2.0 * V_v @ np.diag(s_v) @ V_v.T

    # Chain rule: sym(A_r) = (A_r + A_r^T)/2
    # <grad_sym, d(sym_Ar)> = <grad_sym, (dA_r + dA_r^T)/2>
    # = <grad_sym, dA_r>  (since grad_sym is symmetric)
    grad_Ar = grad_sym

    # A_r = X^T A_small Y
    # dA_r/dX: dA_r = dX^T A_small Y => grad_X = A_small Y grad_Ar^T
    # dA_r/dY: dA_r = X^T A_small dY => grad_Y = A_small^T X grad_Ar
    grad_X = A_small @ Y @ grad_Ar.T
    grad_Y = A_small.T @ X @ grad_Ar

    return f_stab, grad_X, grad_Y, A_r, eigvals


def check_stability_gradients_fd(A_small, X, Y, delta=0.0, eps=1e-5):
    """Finite-difference gradient check for eval_stability_margin_penalty."""
    f0, gX0, gY0, _, _ = eval_stability_margin_penalty(A_small, X, Y, delta)
    results = {}

    fd_gX = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            X_p = X.copy()
            X_p[i, j] += eps
            fp, _, _, _, _ = eval_stability_margin_penalty(A_small, X_p, Y, delta)
            fd_gX[i, j] = (fp - f0) / eps

    err_X = np.linalg.norm(fd_gX - gX0) / max(np.linalg.norm(gX0), 1e-30)
    results["grad_X_rel_error"] = err_X

    fd_gY = np.zeros_like(Y)
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y_p = Y.copy()
            Y_p[i, j] += eps
            fp, _, _, _, _ = eval_stability_margin_penalty(A_small, X, Y_p, delta)
            fd_gY[i, j] = (fp - f0) / eps

    err_Y = np.linalg.norm(fd_gY - gY0) / max(np.linalg.norm(gY0), 1e-30)
    results["grad_Y_rel_error"] = err_Y

    return results


def optimize_XY_stability(
    R, S, A, B, C,
    X0, Y0,
    mu=1.0, nu=1.0, delta=0.0,
    lbfgs_m=10, maxiter=500,
    grad_clip_max=None,
):
    """
    Optimize X, Y for f_small + nu * f_stab with R, S fixed.

    Parameters
    ----------
    R, S : fixed Gramian factors.
    A, B, C : system matrices.
    X0, Y0 : initial small-space coefficients.
    mu : weight on f_small (balancing).
    nu : weight on f_stab (stability margin).
    delta : stability margin parameter.
    """
    ko, r = X0.shape
    kc = Y0.shape[0]

    H = S.T @ R
    M_mat = H @ H.T
    N_mat = H.T @ H
    A_small = S.T @ (A @ R)
    B_small = S.T @ B
    C_small = C @ R

    idx_X = ko * r

    history = {
        "f_total": [], "f_small": [], "f_stab": [],
        "f_diag_P": [], "f_diag_Q": [], "f_match": [], "f_biorth": [],
        "max_eig_sym": [], "max_eig_Ar": [],
    }

    eval_count = [0]

    def _fun_grad(x_xy):
        X_ = x_xy[:idx_X].reshape(ko, r)
        Y_ = x_xy[idx_X:].reshape(kc, r)

        f_sm, terms, gX_sm, gY_sm = eval_small_balance(M_mat, N_mat, H, X_, Y_)
        f_st, gX_st, gY_st, A_r_, eig_sym = eval_stability_margin_penalty(
            A_small, X_, Y_, delta
        )

        J = mu * f_sm + nu * f_st
        gradX = mu * gX_sm + nu * gX_st
        gradY = mu * gY_sm + nu * gY_st

        if grad_clip_max is not None:
            for g in [gradX, gradY]:
                ng = np.linalg.norm(g)
                if ng > grad_clip_max:
                    g *= grad_clip_max / ng

        if eval_count[0] % 10 == 0:
            eig_Ar = np.linalg.eigvals(A_r_)
            history["f_total"].append(float(J))
            history["f_small"].append(float(f_sm))
            history["f_stab"].append(float(f_st))
            history["f_diag_P"].append(terms["f_diag_P"])
            history["f_diag_Q"].append(terms["f_diag_Q"])
            history["f_match"].append(terms["f_match"])
            history["f_biorth"].append(terms["f_biorth"])
            history["max_eig_sym"].append(float(max(eig_sym)))
            history["max_eig_Ar"].append(float(max(eig_Ar.real)))

        eval_count[0] += 1

        g = np.concatenate([gradX.ravel(), gradY.ravel()])
        return float(J), g.astype(np.float64)

    x0 = np.concatenate([X0.ravel(), Y0.ravel()])
    opts = {"maxiter": maxiter, "maxcor": lbfgs_m, "disp": False,
            "ftol": 1e-30, "gtol": 1e-30}

    res = sp_minimize(_fun_grad, x0, method="L-BFGS-B", jac=True, options=opts)

    X_opt = res.x[:idx_X].reshape(ko, r)
    Y_opt = res.x[idx_X:].reshape(kc, r)

    U_opt = R @ Y_opt
    W_opt = S @ X_opt

    A_r = X_opt.T @ A_small @ Y_opt
    B_r = X_opt.T @ B_small
    C_r = C_small @ Y_opt
    D_r = np.zeros((C.shape[0], B.shape[1]))

    f_sm_final, sm_terms, _, _ = eval_small_balance(M_mat, N_mat, H, X_opt, Y_opt)
    _, _, _, _, eig_sym_final = eval_stability_margin_penalty(A_small, X_opt, Y_opt, delta)
    eig_Ar = np.linalg.eigvals(A_r)

    return {
        "X": X_opt, "Y": Y_opt,
        "U": U_opt, "W": W_opt,
        "A_r": A_r, "B_r": B_r, "C_r": C_r, "D_r": D_r,
        "f_small": float(f_sm_final),
        "f_stab": float(np.sum(np.maximum(0, eig_sym_final + delta) ** 2)),
        "small_terms": sm_terms,
        "eig_Ar": eig_Ar,
        "eig_sym_Ar": eig_sym_final,
        "max_eig_Ar_real": float(max(eig_Ar.real)),
        "stable": bool(all(eig_Ar.real < 0)),
        "stability_margin": float(-max(eig_Ar.real)),
        "mu": mu, "nu": nu, "delta": delta,
        "nfev": res.nfev,
        "history": history,
    }
