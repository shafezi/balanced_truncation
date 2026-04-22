"""
Small-space balanced penalty solver for low-rank balanced truncation.

Jointly optimizes:
  - R (n x kc): controllability Gramian factor, P ~ RR^T
  - S (n x ko): observability Gramian factor, Q ~ SS^T
  - X (ko x r): small observability projection coefficients
  - Y (kc x r): small controllability projection coefficients

The full ROM bases are recovered as U = R @ Y, W = S @ X.

Objective (alternating optimization):
  Sub-problem 1 (R, S):
    J_RS = (rhoP/2)||R_P(R)||_F^2 + (rhoQ/2)||R_Q(S)||_F^2

  Sub-problem 2 (X, Y):
    J_XY = mu * f_small(X, Y; H) [+ nu * f_stab(X, Y; A_small)]

where H = S^T R and the small balancing objective enforces BT structural
conditions in the small coordinate space:

  f_small = ||offdiag(X^T HH^T X)||^2 + ||offdiag(Y^T H^T H Y)||^2
          + ||X^T HH^T X - Y^T H^T H Y||^2 + ||X^T H Y - I_r||^2
"""

import time

import numpy as np
from scipy.optimize import minimize as sp_minimize

from src.utils import (
    spectral_norm_gram,
    lyap_residual_spectral_norm_from_factor,
    truncate_factor,
)


def _fro2(M):
    return np.sum(M * M)


def _off_diag(M):
    return M - np.diag(np.diag(M))


def eval_residual_norms(Y_R, Y_S, R, S, B, C, G_RR, G_SS, c_BB, c_CC):
    """Exact Lyapunov etaP^2 and etaQ^2 without forming n x n residuals."""
    RtYR = R.T @ Y_R
    BtYR = B.T @ Y_R
    BtR = B.T @ R
    etaP2 = (
        2 * np.trace(Y_R.T @ Y_R @ G_RR)
        + 2 * np.trace(RtYR @ RtYR)
        + 4 * np.trace(BtYR @ BtR.T)
        + c_BB
    )

    StYS = S.T @ Y_S
    CYS = C @ Y_S
    CS = C @ S
    etaQ2 = (
        2 * np.trace(Y_S.T @ Y_S @ G_SS)
        + 2 * np.trace(StYS @ StYS)
        + 4 * np.trace(CYS @ CS.T)
        + c_CC
    )

    return etaP2, etaQ2


# ---------------------------------------------------------------------------
# Small-space balancing objective and gradients
# ---------------------------------------------------------------------------

def eval_small_balance(M, N, H, X, Y):
    """
    Compute f_small and gradients w.r.t. X, Y in the small coordinate space.

    With U = RY, W = SX, and H = S^T R:
      G_P = X^T H H^T X,  G_Q = Y^T H^T H Y,  biorth = X^T H Y.

    Parameters
    ----------
    M : ndarray (ko, ko)
        Precomputed M = H @ H.T.
    N : ndarray (kc, kc)
        Precomputed N = H.T @ H.
    H : ndarray (ko, kc)
        Cross-Gramian H = S^T @ R.
    X : ndarray (ko, r)
        Small observability projection coefficients.
    Y : ndarray (kc, r)
        Small controllability projection coefficients.

    Returns
    -------
    f_small : float
    terms : dict
    grad_X : ndarray (ko, r)
    grad_Y : ndarray (kc, r)
    """
    r = X.shape[1]

    G_P = X.T @ M @ X
    G_Q = Y.T @ N @ Y
    biorth = X.T @ H @ Y

    D_P = _off_diag(G_P)
    D_Q = _off_diag(G_Q)
    Delta = G_P - G_Q
    E = biorth - np.eye(r)

    f_diag_P = _fro2(D_P)
    f_diag_Q = _fro2(D_Q)
    f_match = _fro2(Delta)
    f_biorth = _fro2(E)
    f_small = f_diag_P + f_diag_Q + f_match + f_biorth

    terms = {
        "f_diag_P": float(f_diag_P),
        "f_diag_Q": float(f_diag_Q),
        "f_match": float(f_match),
        "f_biorth": float(f_biorth),
    }

    DP_plus_Delta = D_P + Delta
    DQ_minus_Delta = D_Q - Delta

    grad_X = 4.0 * M @ X @ DP_plus_Delta + 2.0 * H @ Y @ E.T
    grad_Y = 4.0 * N @ Y @ DQ_minus_Delta + 2.0 * H.T @ X @ E

    return f_small, terms, grad_X, grad_Y


# ---------------------------------------------------------------------------
# Optional stability penalty on A_r
# ---------------------------------------------------------------------------

def eval_stability_penalty(A_small, H, X, Y):
    """
    Stability penalty on the reduced system matrix A_r = X^T A_small Y.

    Penalizes positive eigenvalues of sym(A_r) = (A_r + A_r^T)/2.
    If sym(A_r) is negative semidefinite, A_r is Hurwitz.

    Parameters
    ----------
    A_small : ndarray (ko, kc)
        Precomputed A_small = S^T @ A @ R.
    H : ndarray (ko, kc)
        Cross-Gramian H = S^T @ R.
    X : ndarray (ko, r)
    Y : ndarray (kc, r)

    Returns
    -------
    f_stab : float
    grad_X_stab : ndarray (ko, r)
    grad_Y_stab : ndarray (kc, r)
    """
    A_r = X.T @ A_small @ Y
    sym_Ar = 0.5 * (A_r + A_r.T)
    eigvals, eigvecs = np.linalg.eigh(sym_Ar)
    positive_mask = eigvals > 0

    if not np.any(positive_mask):
        return 0.0, np.zeros_like(X), np.zeros_like(Y)

    f_stab = float(np.sum(eigvals[positive_mask] ** 2))

    V_pos = eigvecs[:, positive_mask]
    lam_pos = eigvals[positive_mask]
    grad_sym = 2.0 * V_pos @ np.diag(lam_pos) @ V_pos.T

    grad_X_stab = A_small @ Y @ grad_sym.T
    grad_Y_stab = A_small.T @ X @ grad_sym

    return f_stab, grad_X_stab, grad_Y_stab


# ---------------------------------------------------------------------------
# Finite-difference gradient check
# ---------------------------------------------------------------------------

def check_gradients_fd(A, B, C, R, S, X, Y, mu=1.0, nu=0.0, eps=1e-5):
    """
    Finite-difference gradient check for eval_small_balance (and optionally
    eval_stability_penalty).

    Checks gradients w.r.t. X and Y with R, S fixed.

    Returns
    -------
    results : dict with relative errors for each variable.
    """
    H = S.T @ R
    M = H @ H.T
    N = H.T @ H

    f0, _, gX0, gY0 = eval_small_balance(M, N, H, X, Y)
    total_gX = mu * gX0
    total_gY = mu * gY0
    f_total_0 = mu * f0

    if nu > 0:
        from scipy import sparse as sp
        A_dense = A.toarray() if sp.issparse(A) else np.asarray(A)
        A_small = S.T @ A_dense @ R
        fs0, gsX0, gsY0 = eval_stability_penalty(A_small, H, X, Y)
        total_gX += nu * gsX0
        total_gY += nu * gsY0
        f_total_0 += nu * fs0
    else:
        from scipy import sparse as sp
        A_dense = A.toarray() if sp.issparse(A) else np.asarray(A)
        A_small = S.T @ A_dense @ R

    results = {}

    fd_gX = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            X_p = X.copy()
            X_p[i, j] += eps
            fp, _, _, _ = eval_small_balance(M, N, H, X_p, Y)
            val = mu * fp
            if nu > 0:
                fsp, _, _ = eval_stability_penalty(A_small, H, X_p, Y)
                val += nu * fsp
            fd_gX[i, j] = (val - f_total_0) / eps

    err_X = np.linalg.norm(fd_gX - total_gX) / max(np.linalg.norm(total_gX), 1e-30)
    results["grad_X_rel_error"] = err_X
    results["grad_X_analytic_norm"] = np.linalg.norm(total_gX)
    results["grad_X_fd_norm"] = np.linalg.norm(fd_gX)

    fd_gY = np.zeros_like(Y)
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y_p = Y.copy()
            Y_p[i, j] += eps
            fp, _, _, _ = eval_small_balance(M, N, H, X, Y_p)
            val = mu * fp
            if nu > 0:
                fsp, _, _ = eval_stability_penalty(A_small, H, X, Y_p)
                val += nu * fsp
            fd_gY[i, j] = (val - f_total_0) / eps

    err_Y = np.linalg.norm(fd_gY - total_gY) / max(np.linalg.norm(total_gY), 1e-30)
    results["grad_Y_rel_error"] = err_Y
    results["grad_Y_analytic_norm"] = np.linalg.norm(total_gY)
    results["grad_Y_fd_norm"] = np.linalg.norm(fd_gY)

    return results


# ---------------------------------------------------------------------------
# Warm start construction
# ---------------------------------------------------------------------------

def build_small_bt_warm_start_from_adi(Z_P, Z_Q=None, k_P=None, k_Q=None,
                                        rel_tol=None, r=10):
    """
    Build (R0, S0, X0, Y0) warm start from LR-ADI factors.

    R0, S0: truncated ADI factors.
    X0, Y0: initialized via the small-space BT SVD of H = S0^T R0.

    Parameters
    ----------
    Z_P : ndarray (n, k_P_full)
        Controllability Gramian factor from LR-ADI.
    Z_Q : ndarray (n, k_Q_full) or None
        Observability Gramian factor. If None, uses Z_P.
    k_P, k_Q : int or None
        Truncation ranks. If None, use rel_tol.
    rel_tol : float or None
        Relative tolerance for truncation.
    r : int
        ROM order.

    Returns
    -------
    R0, S0, X0, Y0 : ndarrays
    """
    R0 = truncate_factor(Z_P, k=k_P, rel_tol=rel_tol)
    if Z_Q is not None:
        S0 = truncate_factor(Z_Q, k=k_Q if k_Q is not None else k_P,
                             rel_tol=rel_tol)
    else:
        S0 = R0.copy()

    kc = R0.shape[1]
    ko = S0.shape[1]

    H = S0.T @ R0
    U_H, sig_H, VT_H = np.linalg.svd(H, full_matrices=False)

    r_use = min(r, int(np.sum(sig_H > sig_H[0] * 1e-14)))
    r_use = max(r_use, 1)

    sig_inv_sqrt = 1.0 / np.sqrt(sig_H[:r_use])
    Y0 = VT_H[:r_use, :].T * sig_inv_sqrt
    X0 = U_H[:, :r_use] * sig_inv_sqrt

    if r_use < r:
        X0 = np.hstack([X0, np.zeros((ko, r - r_use))])
        Y0 = np.hstack([Y0, np.zeros((kc, r - r_use))])

    return R0, S0, X0, Y0


def build_random_warm_start(n, kc, ko, r, seed=0):
    """
    Build random (R0, S0, X0, Y0) warm start.

    Returns
    -------
    R0, S0, X0, Y0 : ndarrays
    """
    rng = np.random.RandomState(seed)
    R0 = rng.randn(n, kc)
    S0 = rng.randn(n, ko)
    X0 = rng.randn(ko, r) * 0.01
    Y0 = rng.randn(kc, r) * 0.01
    return R0, S0, X0, Y0


# ---------------------------------------------------------------------------
# Main solver (alternating optimization)
# ---------------------------------------------------------------------------

def lyapunov_penalty_small_solve(
    A, B, C, R0, S0, X0, Y0,
    rhoP0=1.0, rhoQ0=1.0, mu0=1.0,
    nu0=0.0,
    K=200, M=20, gamma=1.5,
    mu_gamma=1.0, nu_gamma=1.0,
    lbfgs_m=10,
    epsP=1e-6, epsQ=1e-6,
    grad_clip_max=None,
    rho_max=None, mu_max=None,
    grad_tol=None,
    M_XY=50,
    reinit_XY=False,
):
    """
    Small-space balanced penalty solver with alternating optimization.

    Parameters
    ----------
    A : sparse (n, n), Hurwitz.
    B : ndarray (n, m).
    C : ndarray (p, n).
    R0 : ndarray (n, kc), initial controllability factor.
    S0 : ndarray (n, ko), initial observability factor.
    X0 : ndarray (ko, r), initial small observability coefficients.
    Y0 : ndarray (kc, r), initial small controllability coefficients.
    rhoP0, rhoQ0 : float, initial Lyapunov penalty weights.
    mu0 : float, balancing weight.
    nu0 : float, stability penalty weight (0 = off).
    K : int, max outer iterations.
    M : int, L-BFGS iterations per R,S sub-problem.
    gamma : float, rho growth factor.
    mu_gamma, nu_gamma : float, growth factors for mu, nu.
    lbfgs_m : int, L-BFGS memory.
    epsP, epsQ : float, Lyapunov residual tolerances.
    grad_clip_max : float or None, gradient clipping threshold.
    rho_max, mu_max : float or None, max penalty weights.
    grad_tol : float or None, gradient norm tolerance for early stop.
    M_XY : int, L-BFGS iterations per X,Y sub-problem.
    reinit_XY : bool, if True re-initialize X,Y from SVD(H) each outer iter.

    Returns
    -------
    R, S, X, Y, history
    """
    n, kc = R0.shape
    _, ko = S0.shape
    r = X0.shape[1]

    R = R0.copy()
    S = S0.copy()
    X = X0.copy()
    Y = Y0.copy()

    rhoP = rhoP0
    rhoQ = rhoQ0
    mu = mu0
    nu = nu0

    c_BB = _fro2(B.T @ B)
    c_CC = _fro2(C @ C.T)

    idx_R = n * kc

    history = {
        "J": [], "f_small": [],
        "f_diag_P": [], "f_diag_Q": [],
        "f_match": [], "f_biorth": [],
        "f_stab": [],
        "etaP": [], "etaQ": [],
        "rhoP": [], "rhoQ": [], "mu": [], "nu": [],
        "gradR_norm": [], "gradS_norm": [],
        "gradX_norm": [], "gradY_norm": [],
    }

    lbfgs_opts_rs = {"maxiter": M, "maxcor": lbfgs_m, "disp": False,
                     "ftol": 1e-30, "gtol": 1e-30}
    lbfgs_opts_xy = {"maxiter": M_XY, "maxcor": lbfgs_m, "disp": False,
                     "ftol": 1e-30, "gtol": 1e-30}

    def _fun_grad_RS(x_rs):
        R_ = x_rs[:idx_R].reshape(n, kc)
        S_ = x_rs[idx_R:].reshape(n, ko)

        Y_R = A @ R_
        Y_S = A.T @ S_
        G_RR = R_.T @ R_
        G_SS = S_.T @ S_

        etaP2, etaQ2 = eval_residual_norms(
            Y_R, Y_S, R_, S_, B, C, G_RR, G_SS, c_BB, c_CC
        )
        J = 0.5 * rhoP * etaP2 + 0.5 * rhoQ * etaQ2

        gradR = 2.0 * rhoP * (
            A.T @ (Y_R @ G_RR + R_ @ (Y_R.T @ R_) + B @ (B.T @ R_))
            + Y_R @ (R_.T @ Y_R) + R_ @ (Y_R.T @ Y_R) + B @ (B.T @ Y_R)
        )
        gradS = 2.0 * rhoQ * (
            A @ (Y_S @ G_SS + S_ @ (Y_S.T @ S_) + C.T @ (C @ S_))
            + Y_S @ (S_.T @ Y_S) + S_ @ (Y_S.T @ Y_S) + C.T @ (C @ Y_S)
        )

        if grad_clip_max is not None:
            for g in [gradR, gradS]:
                ng = np.linalg.norm(g)
                if ng > grad_clip_max:
                    g *= grad_clip_max / ng

        g = np.concatenate([gradR.ravel(), gradS.ravel()])
        return float(J), g.astype(np.float64)

    for outer in range(K):
        # --- Step 1: optimize R, S (Lyapunov feasibility) ---
        x_rs = np.concatenate([R.ravel(), S.ravel()])
        res_rs = sp_minimize(
            _fun_grad_RS, x_rs,
            method="L-BFGS-B", jac=True, options=lbfgs_opts_rs,
        )
        R = res_rs.x[:idx_R].reshape(n, kc)
        S = res_rs.x[idx_R:].reshape(n, ko)

        # --- Step 2: precompute coupling matrices ---
        H = S.T @ R
        M_mat = H @ H.T
        N_mat = H.T @ H

        A_small = None
        if nu > 0:
            AR = A @ R
            A_small = S.T @ AR

        # --- Optionally re-initialize X, Y from SVD of new H ---
        if reinit_XY:
            U_H, sig_H, VT_H = np.linalg.svd(H, full_matrices=False)
            r_use = min(r, int(np.sum(sig_H > sig_H[0] * 1e-14)))
            r_use = max(r_use, 1)
            sig_isq = 1.0 / np.sqrt(sig_H[:r_use])
            X = np.zeros((ko, r))
            Y = np.zeros((kc, r))
            X[:, :r_use] = U_H[:, :r_use] * sig_isq
            Y[:, :r_use] = VT_H[:r_use, :].T * sig_isq

        # --- Step 3: optimize X, Y (small-space balancing) ---
        idx_X = ko * r

        def _fun_grad_XY(x_xy):
            X_ = x_xy[:idx_X].reshape(ko, r)
            Y_ = x_xy[idx_X:].reshape(kc, r)

            f_sm, terms, gX, gY = eval_small_balance(M_mat, N_mat, H, X_, Y_)
            J_xy = mu * f_sm
            gradX = mu * gX
            gradY = mu * gY

            if nu > 0 and A_small is not None:
                fs, gsX, gsY = eval_stability_penalty(A_small, H, X_, Y_)
                J_xy += nu * fs
                gradX += nu * gsX
                gradY += nu * gsY

            if grad_clip_max is not None:
                for g in [gradX, gradY]:
                    ng = np.linalg.norm(g)
                    if ng > grad_clip_max:
                        g *= grad_clip_max / ng

            g = np.concatenate([gradX.ravel(), gradY.ravel()])
            return float(J_xy), g.astype(np.float64)

        x_xy = np.concatenate([X.ravel(), Y.ravel()])
        res_xy = sp_minimize(
            _fun_grad_XY, x_xy,
            method="L-BFGS-B", jac=True, options=lbfgs_opts_xy,
        )
        X = res_xy.x[:idx_X].reshape(ko, r)
        Y = res_xy.x[idx_X:].reshape(kc, r)

        # --- Step 4: log diagnostics ---
        Y_R = A @ R
        Y_S = A.T @ S
        G_RR = R.T @ R
        G_SS = S.T @ S
        etaP2, etaQ2 = eval_residual_norms(
            Y_R, Y_S, R, S, B, C, G_RR, G_SS, c_BB, c_CC
        )
        etaP_val = np.sqrt(max(etaP2, 0.0))
        etaQ_val = np.sqrt(max(etaQ2, 0.0))

        H = S.T @ R
        M_mat = H @ H.T
        N_mat = H.T @ H
        f_sm, sm_terms, gX_log, gY_log = eval_small_balance(M_mat, N_mat, H, X, Y)

        f_stab_val = 0.0
        if nu > 0:
            if A_small is None:
                A_small = S.T @ (A @ R)
            f_stab_val, _, _ = eval_stability_penalty(A_small, H, X, Y)

        J_total = (0.5 * rhoP * etaP2 + 0.5 * rhoQ * etaQ2
                   + mu * f_sm + nu * f_stab_val)

        history["J"].append(float(J_total))
        history["f_small"].append(float(f_sm))
        history["f_diag_P"].append(sm_terms["f_diag_P"])
        history["f_diag_Q"].append(sm_terms["f_diag_Q"])
        history["f_match"].append(sm_terms["f_match"])
        history["f_biorth"].append(sm_terms["f_biorth"])
        history["f_stab"].append(float(f_stab_val))
        history["etaP"].append(float(etaP_val))
        history["etaQ"].append(float(etaQ_val))
        history["rhoP"].append(float(rhoP))
        history["rhoQ"].append(float(rhoQ))
        history["mu"].append(float(mu))
        history["nu"].append(float(nu))
        history["gradX_norm"].append(float(np.linalg.norm(gX_log)))
        history["gradY_norm"].append(float(np.linalg.norm(gY_log)))

        gradR_norm = float(np.linalg.norm(res_rs.jac[:idx_R]))
        gradS_norm = float(np.linalg.norm(res_rs.jac[idx_R:]))
        history["gradR_norm"].append(gradR_norm)
        history["gradS_norm"].append(gradS_norm)

        # --- Step 5: convergence check ---
        if etaP_val <= epsP and etaQ_val <= epsQ:
            break

        if grad_tol is not None:
            if (gradR_norm < grad_tol and gradS_norm < grad_tol
                    and np.linalg.norm(gX_log) < grad_tol
                    and np.linalg.norm(gY_log) < grad_tol):
                break

        # --- Step 6: increase penalties ---
        rhoP = min(rhoP * gamma, rho_max) if rho_max else rhoP * gamma
        rhoQ = min(rhoQ * gamma, rho_max) if rho_max else rhoQ * gamma
        if mu_gamma != 1.0:
            mu = min(mu * mu_gamma, mu_max) if mu_max else mu * mu_gamma
        if nu_gamma != 1.0:
            nu = nu * nu_gamma

    return R, S, X, Y, history


# ---------------------------------------------------------------------------
# High-level runner with warm start
# ---------------------------------------------------------------------------

def run_small_bt_method(
    A, B, C,
    kc=40, ko=40, r=10,
    K=300, M=50, gamma=1.02,
    mu0=1.0, mu_gamma=1.0,
    nu0=0.0, nu_gamma=1.0,
    rhoP0=1.0, rhoQ0=1.0,
    lbfgs_m=10,
    epsP=1e-6, epsQ=1e-6,
    grad_clip_max=5e3,
    rho_max=None, mu_max=None,
    grad_tol=None,
    M_XY=50,
    reinit_XY=False,
    warm_start_method=None,
    warm_start_jmax=250,
    warm_start_tau=1e-10,
    warm_start_k=None,
    R0=None, S0=None, X0=None, Y0=None,
    seed=0,
):
    """
    Small-space balanced penalty method with optional LR-ADI warm start.

    Parameters
    ----------
    A, B, C : system matrices.
    kc, ko : int, Gramian factor ranks.
    r : int, ROM order.
    K, M, gamma : outer loop params.
    mu0 : float, balancing weight.
    nu0 : float, stability penalty weight (0 = off).
    warm_start_method : str or None
        LR-ADI shift strategy name (e.g. "W-shift"). If None, random init.
    R0, S0, X0, Y0 : explicit warm start (overrides ADI warm start).

    Returns
    -------
    result : dict with keys R, S, X, Y, U, W, history, etaP, etaQ, etc.
    """
    from src.lr_adi import run_strategy

    t0 = time.time()
    n = A.shape[0]
    adi_result = None
    warm_start_used = "none"

    if R0 is not None and S0 is not None and X0 is not None and Y0 is not None:
        warm_start_used = "explicit"
    elif warm_start_method is not None:
        adi_P = run_strategy(warm_start_method, A, B,
                             tau=warm_start_tau, jmax=warm_start_jmax)
        adi_Q = run_strategy(warm_start_method, A.T.tocsc(), C.T,
                             tau=warm_start_tau, jmax=warm_start_jmax)
        adi_result = {"P": adi_P, "Q": adi_Q}

        ws_k = warm_start_k if warm_start_k is not None else kc
        R0, S0, X0, Y0 = build_small_bt_warm_start_from_adi(
            adi_P["Z"], adi_Q["Z"], k_P=kc, k_Q=ko, r=r,
        )
        warm_start_used = warm_start_method
    else:
        R0, S0, X0, Y0 = build_random_warm_start(n, kc, ko, r, seed=seed)
        warm_start_used = "random"

    R, S, X, Y, hist = lyapunov_penalty_small_solve(
        A, B, C, R0, S0, X0, Y0,
        rhoP0=rhoP0, rhoQ0=rhoQ0, mu0=mu0, nu0=nu0,
        K=K, M=M, gamma=gamma,
        mu_gamma=mu_gamma, nu_gamma=nu_gamma,
        lbfgs_m=lbfgs_m,
        epsP=epsP, epsQ=epsQ,
        grad_clip_max=grad_clip_max,
        rho_max=rho_max, mu_max=mu_max,
        grad_tol=grad_tol,
        M_XY=M_XY,
        reinit_XY=reinit_XY,
    )

    U = R @ Y
    W = S @ X

    elapsed = time.time() - t0

    etaP_final = hist["etaP"][-1] if hist["etaP"] else float("inf")
    etaQ_final = hist["etaQ"][-1] if hist["etaQ"] else float("inf")
    f_small_final = hist["f_small"][-1] if hist["f_small"] else float("inf")

    BB_spec = spectral_norm_gram(B)
    CC_spec = spectral_norm_gram(C.T)
    res_P = lyap_residual_spectral_norm_from_factor(A, R, B)
    res_Q = lyap_residual_spectral_norm_from_factor(A.T, S, C.T)
    res_spec_scaled = max(res_P / BB_spec, res_Q / CC_spec)

    H_final = S.T @ R
    hsv = np.linalg.svd(H_final, compute_uv=False)

    small_terms_final = {}
    if hist["f_diag_P"]:
        small_terms_final = {
            "f_diag_P": hist["f_diag_P"][-1],
            "f_diag_Q": hist["f_diag_Q"][-1],
            "f_match": hist["f_match"][-1],
            "f_biorth": hist["f_biorth"][-1],
        }

    result = {
        "R": R, "S": S, "X": X, "Y": Y,
        "U": U, "W": W,
        "ttotal": float(elapsed),
        "jiter": int(len(hist["J"])),
        "etaP": float(etaP_final),
        "etaQ": float(etaQ_final),
        "f_small": float(f_small_final),
        "small_terms": small_terms_final,
        "residual_spec_scaled": float(res_spec_scaled),
        "hsv": hsv,
        "warm_start_used": warm_start_used,
        "adi_result": adi_result,
        "history": hist,
    }
    return result


# ---------------------------------------------------------------------------
# Symmetry penalty for structure-preserving BT
# ---------------------------------------------------------------------------

def eval_symmetry_penalty(A_small, X, Y):
    """
    Symmetry penalty: f_sym = ||A_r - A_r^T||_F^2.

    Penalizes the antisymmetric part of the reduced system matrix
    A_r = X^T A_small Y. When A is symmetric, BT generically produces
    a non-symmetric A_r; this penalty drives it toward symmetry.

    Parameters
    ----------
    A_small : ndarray (ko, kc)
        Precomputed S^T @ A @ R.
    X : ndarray (ko, r)
    Y : ndarray (kc, r)

    Returns
    -------
    f_sym : float
    grad_X_sym : ndarray (ko, r)
    grad_Y_sym : ndarray (kc, r)
    A_r : ndarray (r, r)
    """
    A_r = X.T @ A_small @ Y
    S_k = A_r - A_r.T
    f_sym = float(np.sum(S_k * S_k))

    grad_X_sym = -4.0 * A_small @ Y @ S_k
    grad_Y_sym = 4.0 * A_small.T @ X @ S_k

    return f_sym, grad_X_sym, grad_Y_sym, A_r


def check_symmetry_gradients_fd(A_small, X, Y, eps=1e-5):
    """Finite-difference gradient check for eval_symmetry_penalty."""
    f0, gX0, gY0, _ = eval_symmetry_penalty(A_small, X, Y)
    results = {}

    fd_gX = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            X_p = X.copy()
            X_p[i, j] += eps
            fp, _, _, _ = eval_symmetry_penalty(A_small, X_p, Y)
            fd_gX[i, j] = (fp - f0) / eps

    err_X = np.linalg.norm(fd_gX - gX0) / max(np.linalg.norm(gX0), 1e-30)
    results["grad_X_rel_error"] = err_X

    fd_gY = np.zeros_like(Y)
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y_p = Y.copy()
            Y_p[i, j] += eps
            fp, _, _, _ = eval_symmetry_penalty(A_small, X, Y_p)
            fd_gY[i, j] = (fp - f0) / eps

    err_Y = np.linalg.norm(fd_gY - gY0) / max(np.linalg.norm(gY0), 1e-30)
    results["grad_Y_rel_error"] = err_Y

    return results


def optimize_XY_structure(
    R, S, A, B, C,
    X0, Y0,
    mu=1.0, nu=1.0,
    lbfgs_m=10, maxiter=500,
    grad_clip_max=None,
):
    """
    Optimize X, Y for f_small + nu * f_sym with R, S fixed.

    Parameters
    ----------
    R : ndarray (n, kc), fixed controllability factor.
    S : ndarray (n, ko), fixed observability factor.
    A : sparse (n, n).
    B : ndarray (n, m).
    C : ndarray (p, n).
    X0 : ndarray (ko, r), initial small observability coefficients.
    Y0 : ndarray (kc, r), initial small controllability coefficients.
    mu : float, weight on f_small (balancing).
    nu : float, weight on f_sym (symmetry).
    lbfgs_m : int, L-BFGS memory.
    maxiter : int, max L-BFGS iterations.
    grad_clip_max : float or None.

    Returns
    -------
    result : dict with X, Y, U, W, A_r, B_r, C_r,
             f_small, f_sym, sym_violation, eig_Ar, history.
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
        "f_total": [], "f_small": [], "f_sym": [],
        "f_diag_P": [], "f_diag_Q": [], "f_match": [], "f_biorth": [],
        "sym_violation": [],
    }

    eval_count = [0]

    def _fun_grad(x_xy):
        X_ = x_xy[:idx_X].reshape(ko, r)
        Y_ = x_xy[idx_X:].reshape(kc, r)

        f_sm, terms, gX_sm, gY_sm = eval_small_balance(M_mat, N_mat, H, X_, Y_)
        f_sy, gX_sy, gY_sy, A_r_ = eval_symmetry_penalty(A_small, X_, Y_)

        J = mu * f_sm + nu * f_sy
        gradX = mu * gX_sm + nu * gX_sy
        gradY = mu * gY_sm + nu * gY_sy

        if grad_clip_max is not None:
            for g in [gradX, gradY]:
                ng = np.linalg.norm(g)
                if ng > grad_clip_max:
                    g *= grad_clip_max / ng

        sym_viol = np.linalg.norm(A_r_ - A_r_.T, 'fro')

        if eval_count[0] % 10 == 0:
            history["f_total"].append(float(J))
            history["f_small"].append(float(f_sm))
            history["f_sym"].append(float(f_sy))
            history["f_diag_P"].append(terms["f_diag_P"])
            history["f_diag_Q"].append(terms["f_diag_Q"])
            history["f_match"].append(terms["f_match"])
            history["f_biorth"].append(terms["f_biorth"])
            history["sym_violation"].append(float(sym_viol))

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
    f_sy_final = float(np.sum((A_r - A_r.T) ** 2))
    sym_viol_final = np.linalg.norm(A_r - A_r.T, 'fro')
    eig_Ar = np.linalg.eigvals(A_r)

    return {
        "X": X_opt, "Y": Y_opt,
        "U": U_opt, "W": W_opt,
        "A_r": A_r, "B_r": B_r, "C_r": C_r, "D_r": D_r,
        "f_small": float(f_sm_final),
        "f_sym": float(f_sy_final),
        "sym_violation": float(sym_viol_final),
        "small_terms": sm_terms,
        "eig_Ar": eig_Ar,
        "mu": mu, "nu": nu,
        "nfev": res.nfev,
        "history": history,
    }
