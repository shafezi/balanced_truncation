"""
Penalty-based solver for low-rank Gramian factors and ROM bases.

Jointly optimizes:
  - R (n x kc): controllability Gramian factor, P ~ RR^T
  - S (n x ko): observability Gramian factor, Q ~ SS^T
  - U (n x r):  trial basis for the ROM (solved in closed form)
  - W (n x r):  test basis for the ROM  (solved in closed form)

Objective:
  J = ||UW^T - R(R^T S)S^T||_F^2
      + (rhoP/2)||R_P(R)||_F^2
      + (rhoQ/2)||R_Q(S)||_F^2

where U, W are eliminated analytically at each step (closed-form rank-r
approximation of PQ = R(R^T S)S^T), reducing optimization to R, S only.
"""

import time

import numpy as np
from scipy.optimize import minimize as sp_minimize

from .utils import (
    spectral_norm_gram,
    lyap_residual_spectral_norm_from_factor,
    truncate_factor,
)


# ---------------------------------------------------------------------------
# Core math helpers
# ---------------------------------------------------------------------------

def _fro2(M):
    """Squared Frobenius norm."""
    return np.sum(M * M)


def eval_residual_norms(Y_R, Y_S, R, S, B, C, G_RR, G_SS, c_BB, c_CC):
    """Exact Lyapunov etaP^2 and etaQ^2 without forming n x n residuals."""
    YRtYR = Y_R.T @ Y_R
    RtYR = R.T @ Y_R
    BtYR = B.T @ Y_R
    BtR = B.T @ R
    etaP2 = (
        2 * np.trace(YRtYR @ G_RR)
        + 2 * np.trace(RtYR @ RtYR)
        + 4 * np.trace(BtYR @ BtR.T)
        + c_BB
    )

    YStYS = Y_S.T @ Y_S
    StYS = S.T @ Y_S
    CYS = C @ Y_S
    CS = C @ S
    etaQ2 = (
        2 * np.trace(YStYS @ G_SS)
        + 2 * np.trace(StYS @ StYS)
        + 4 * np.trace(CYS @ CS.T)
        + c_CC
    )

    return etaP2, etaQ2


def eval_fit(G_UU, G_WW, G_RR, G_SS, G_RS, G_UR, G_SW):
    """f_fit = ||U W^T - R(R^T S)S^T||_F^2 using only small matrices."""
    term1 = np.trace(G_UU @ G_WW)
    term2 = -2 * np.trace(G_UR @ G_RS @ G_SW)
    term3 = np.trace(G_SS @ G_RS.T @ G_RR @ G_RS)
    return term1 + term2 + term3


def solve_UW_closed_form(R, S, r):
    """
    Return U, W (each n x r) minimising ||UW^T - R(R^T S)S^T||_F^2 exactly.

    Uses economy QR on the two n x ko thin factors then SVD on the ko x ko
    inner matrix, so cost is O(n * ko^2) with no n x n matrix formed.
    """
    G_RS = R.T @ S          # kc x ko
    F = R @ G_RS            # n x ko  (left thin factor of M)
    H = S                   # n x ko  (right thin factor of M)

    QF, RF = np.linalg.qr(F)
    QH, RH = np.linalg.qr(H)

    P, sig, VT = np.linalg.svd(RF @ RH.T, full_matrices=False)

    r_use = min(r, int(np.sum(sig > 0)))
    if r_use == 0:
        n = R.shape[0]
        return np.zeros((n, r)), np.zeros((n, r))

    sq = np.sqrt(np.maximum(sig[:r_use], 0.0))
    U_new = QF @ (P[:, :r_use] * sq)
    W_new = QH @ (VT[:r_use, :].T * sq)

    if r_use < r:
        n = R.shape[0]
        U_new = np.hstack([U_new, np.zeros((n, r - r_use))])
        W_new = np.hstack([W_new, np.zeros((n, r - r_use))])
    return U_new, W_new


# ---------------------------------------------------------------------------
# Main solver
# ---------------------------------------------------------------------------

def build_penalty_warm_start_from_adi(Z_P, Z_Q=None, k_P=None, k_Q=None, rel_tol=None, r=None):
    """
    Build (R0, S0, U0, W0) warm start from LR-ADI factors.

    Parameters
    ----------
    Z_P : ndarray
        P-Gramian factor from LR-ADI (A P + P A^T + B B^T = 0).
    Z_Q : ndarray or None
        Q-Gramian factor from LR-ADI (A^T Q + Q A + C^T C = 0).
        If None, falls back to S0 = R0.copy() (not recommended).
    k_P : int or None
        Truncation rank for R0. If None, no truncation.
    k_Q : int or None
        Truncation rank for S0. If None, uses k_P.
    r : int or None
        ROM order for U0, W0 (closed-form solve).
    """
    R0 = truncate_factor(Z_P, k=k_P, rel_tol=rel_tol)

    if Z_Q is not None:
        S0 = truncate_factor(Z_Q, k=k_Q if k_Q is not None else k_P, rel_tol=rel_tol)
    else:
        S0 = R0.copy()

    if r is not None:
        U0, W0 = solve_UW_closed_form(R0, S0, r)
    else:
        G = R0.T @ S0
        U0 = R0.copy()
        W0 = S0 @ G.T
    return R0, S0, U0, W0


def lyapunov_penalty_solve(
    A, B, C, R0, S0, U0, W0,
    rhoP0=1.0, rhoQ0=1.0,
    K=200, M=20, gamma=1.5,
    lbfgs_m=10,
    epsP=1e-6, epsQ=1e-6,
    grad_clip_max=None,
    rho_max=None,
    grad_tol=None,
    continuous=True,
):
    """
    Penalty Lyapunov solver with closed-form U, W updates.

    Parameters
    ----------
    continuous : bool
        If True (default), run a single continuous L-BFGS with rho smoothly
        increasing every M function evaluations inside the objective.
        L-BFGS keeps its curvature approximation across rho updates.
        If False, restart L-BFGS at each penalty level (legacy behavior).

    Returns
    -------
    R, S, U, W : ndarrays
    history : dict
    """
    c_BB = _fro2(B.T @ B)
    c_CC = _fro2(C @ C.T)

    n, kc = R0.shape
    ko = S0.shape[1]
    r = U0.shape[1]
    R, S = R0.copy(), S0.copy()

    # Use a mutable container so the nested function can update rho
    state = {
        "rhoP": rhoP0, "rhoQ": rhoQ0,
        "eval_count": 0,
        "converged": False,
    }

    history = {
        "J": [], "f_fit": [],
        "etaP": [], "etaQ": [],
        "rhoP": [], "rhoQ": [],
        "gradR_norm": [], "gradS_norm": [],
    }

    def _fun_grad(x):
        R_ = x[: n * kc].reshape(n, kc)
        S_ = x[n * kc :].reshape(n, ko)

        # Smooth rho update every M evaluations (continuous mode)
        if continuous and state["eval_count"] > 0 and state["eval_count"] % M == 0:
            if rho_max is not None:
                state["rhoP"] = min(state["rhoP"] * gamma, rho_max)
                state["rhoQ"] = min(state["rhoQ"] * gamma, rho_max)
            else:
                state["rhoP"] *= gamma
                state["rhoQ"] *= gamma

        rhoP = state["rhoP"]
        rhoQ = state["rhoQ"]
        state["eval_count"] += 1

        U_, W_ = solve_UW_closed_form(R_, S_, r)
        Y_R = A @ R_
        Y_S = A.T @ S_
        G_UU = U_.T @ U_
        G_WW = W_.T @ W_
        G_RR = R_.T @ R_
        G_SS = S_.T @ S_
        G_RS = R_.T @ S_
        G_UR = U_.T @ R_
        G_SW = S_.T @ W_

        etaP2, etaQ2 = eval_residual_norms(
            Y_R, Y_S, R_, S_, B, C, G_RR, G_SS, c_BB, c_CC
        )
        f_fit = eval_fit(G_UU, G_WW, G_RR, G_SS, G_RS, G_UR, G_SW)

        J = 0.5 * rhoP * etaP2 + 0.5 * rhoQ * etaQ2

        gradR = 2 * rhoP * (
            A.T @ (Y_R @ G_RR + R_ @ (Y_R.T @ R_) + B @ (B.T @ R_))
            + Y_R @ (R_.T @ Y_R)
            + R_ @ (Y_R.T @ Y_R)
            + B @ (B.T @ Y_R)
        )
        gradS = 2 * rhoQ * (
            A @ (Y_S @ G_SS + S_ @ (Y_S.T @ S_) + C.T @ (C @ S_))
            + Y_S @ (S_.T @ Y_S)
            + S_ @ (Y_S.T @ Y_S)
            + C.T @ (C @ Y_S)
        )

        if grad_clip_max is not None:
            nr = np.linalg.norm(gradR)
            if nr > grad_clip_max:
                gradR = gradR * (grad_clip_max / nr)
            ns = np.linalg.norm(gradS)
            if ns > grad_clip_max:
                gradS = gradS * (grad_clip_max / ns)

        etaP_val = float(np.sqrt(max(0.0, float(etaP2))))
        etaQ_val = float(np.sqrt(max(0.0, float(etaQ2))))

        history["J"].append(float(J))
        history["f_fit"].append(float(f_fit))
        history["etaP"].append(etaP_val)
        history["etaQ"].append(etaQ_val)
        history["rhoP"].append(float(rhoP))
        history["rhoQ"].append(float(rhoQ))
        history["gradR_norm"].append(float(np.linalg.norm(gradR)))
        history["gradS_norm"].append(float(np.linalg.norm(gradS)))

        if etaP_val <= epsP and etaQ_val <= epsQ:
            state["converged"] = True

        g = np.concatenate([gradR.ravel(), gradS.ravel()])
        return float(J), g.astype(np.float64)

    if continuous:
        # Single continuous L-BFGS run — rho increases smoothly inside _fun_grad
        x0 = np.concatenate([R.ravel(), S.ravel()])
        res = sp_minimize(
            _fun_grad, x0, method="L-BFGS-B", jac=True,
            options={
                "maxiter": K,
                "maxfun": 20 * K,
                "ftol": 0.0,
                "gtol": grad_tol if grad_tol is not None else 0.0,
                "maxcor": lbfgs_m,
                "iprint": -1,
            },
        )
        R = res.x[: n * kc].reshape(n, kc)
        S = res.x[n * kc :].reshape(n, ko)
    else:
        # Legacy: restart L-BFGS at each penalty level
        n_levels = max(1, K // M)
        for _ in range(n_levels):
            if state["converged"]:
                break

            x0 = np.concatenate([R.ravel(), S.ravel()])
            res = sp_minimize(
                _fun_grad, x0, method="L-BFGS-B", jac=True,
                options={
                    "maxiter": M,
                    "maxfun": 20 * M,
                    "ftol": 0.0,
                    "gtol": grad_tol if grad_tol is not None else 0.0,
                    "maxcor": lbfgs_m,
                    "iprint": -1,
                },
            )
            R = res.x[: n * kc].reshape(n, kc)
            S = res.x[n * kc :].reshape(n, ko)

            if rho_max is not None:
                state["rhoP"] = min(state["rhoP"] * gamma, rho_max)
                state["rhoQ"] = min(state["rhoQ"] * gamma, rho_max)
            else:
                state["rhoP"] *= gamma
                state["rhoQ"] *= gamma

    U, W = solve_UW_closed_form(R, S, r)
    return R, S, U, W, history


# ---------------------------------------------------------------------------
# High-level runner (matches the interface of lr_adi.run_strategy)
# ---------------------------------------------------------------------------

def run_penalty_method(
    A, B, C,
    kc=40, ko=40, r=10,
    K=300, M=50, gamma=1.02,
    rhoP0=1.0, rhoQ0=1.0,
    lbfgs_m=10,
    epsP=1e-6, epsQ=1e-6,
    grad_clip_max=5e3,
    rho_max=None, grad_tol=None,
    continuous=True,
    # Warm start from ADI
    warm_start_method=None,
    warm_start_jmax=250,
    warm_start_tau=1e-10,
    warm_start_k=None,
    # Or explicit warm start
    R0=None, S0=None, U0=None, W0=None,
    seed=0,
):
    """
    Run the penalty method for low-rank Gramian factors + ROM bases.

    Parameters
    ----------
    A : sparse matrix (n, n), Hurwitz.
    B : ndarray (n, m).
    C : ndarray (p, n).
    warm_start_method : str or None
        If set (e.g. "W-shift"), runs LR-ADI first and warm-starts from its factors.
    warm_start_jmax : int
        Max ADI iterations for warm start.
    warm_start_k : int or None
        Truncation rank for warm start. If None, uses kc.
    R0, S0, U0, W0 : ndarrays or None
        Explicit warm start (overrides warm_start_method).

    Returns
    -------
    result : dict with keys "R", "S", "U", "W", "history", timing, residuals.
    """
    n = A.shape[0]
    warm_start_used = False
    adi_result = None

    if all(x is not None for x in (R0, S0, U0, W0)):
        warm_start_used = True
    elif warm_start_method is not None:
        from .lr_adi import run_strategy

        # P-Gramian: A P + P A^T + B B^T = 0
        adi_result_P = run_strategy(warm_start_method, A, B,
                                    tau=warm_start_tau, jmax=warm_start_jmax)
        Z_P = adi_result_P["Z"]

        # Q-Gramian: A^T Q + Q A + C^T C = 0  =>  same form with A -> A^T, B -> C^T
        adi_result_Q = run_strategy(warm_start_method, A.T.tocsc(), C.T,
                                    tau=warm_start_tau, jmax=warm_start_jmax)
        Z_Q = adi_result_Q["Z"]

        adi_result = {"P": adi_result_P, "Q": adi_result_Q}

        k = warm_start_k if warm_start_k is not None else kc
        R0, S0, U0, W0 = build_penalty_warm_start_from_adi(
            Z_P, Z_Q=Z_Q, k_P=k, k_Q=k, r=r
        )
        warm_start_used = True

    if not warm_start_used:
        rng = np.random.default_rng(seed)
        R0 = rng.standard_normal((n, kc)) * 0.1
        S0 = rng.standard_normal((n, ko)) * 0.1
        U0 = rng.standard_normal((n, r)) * 0.1
        W0 = rng.standard_normal((n, r)) * 0.1

    t0 = time.perf_counter()
    R, S, U, W, hist = lyapunov_penalty_solve(
        A, B, C, R0, S0, U0, W0,
        rhoP0=rhoP0, rhoQ0=rhoQ0,
        K=K, M=M, gamma=gamma,
        lbfgs_m=lbfgs_m,
        epsP=epsP, epsQ=epsQ,
        grad_clip_max=grad_clip_max,
        rho_max=rho_max, grad_tol=grad_tol,
        continuous=continuous,
    )
    elapsed = time.perf_counter() - t0

    # Final residual metrics
    Y_R = A @ R
    G_RR = R.T @ R
    c_BB = _fro2(B.T @ B)
    BB_spec = spectral_norm_gram(B)

    etaP2, etaQ2 = eval_residual_norms(
        Y_R, A.T @ S, R, S, B, C, G_RR, S.T @ S, c_BB, _fro2(C @ C.T)
    )
    etaP = float(np.sqrt(max(0.0, etaP2)))
    etaQ = float(np.sqrt(max(0.0, etaQ2)))

    try:
        residual_spec = lyap_residual_spectral_norm_from_factor(A, R, B)
        residual_spec_scaled = residual_spec / BB_spec
    except Exception:
        residual_spec_scaled = np.nan

    result = {
        "R": R, "S": S, "U": U, "W": W,
        "ttotal": float(elapsed),
        "jiter": int(len(hist["J"])),
        "etaP": etaP, "etaQ": etaQ,
        "residual_spec_scaled": residual_spec_scaled,
        "warm_start_used": warm_start_used,
        "adi_result": adi_result,
        "history": hist,
    }
    return result
