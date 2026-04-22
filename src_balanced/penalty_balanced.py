"""
Balanced penalty solver for low-rank Gramian factors and ROM bases.

Jointly optimizes all four variables:
  - R (n x kc): controllability Gramian factor, P ~ RR^T
  - S (n x ko): observability Gramian factor, Q ~ SS^T
  - U (n x r):  trial basis for the ROM
  - W (n x r):  test basis for the ROM

Objective:
  J = (rhoP/2)||R_P(R)||_F^2
      + (rhoQ/2)||R_Q(S)||_F^2
      + mu * f_balance(R, S, U, W)

where the balancing objective enforces the BT structural conditions:
  f_balance = ||off_diag(G_P)||_F^2   (projected controllability Gramian diagonal)
            + ||off_diag(G_Q)||_F^2   (projected observability Gramian diagonal)
            + ||G_P - G_Q||_F^2       (both projected Gramians equal)
            + ||W^T U - I||_F^2       (biorthogonality)

with G_P = W^T(RR^T)W, G_Q = U^T(SS^T)U.
"""

import time

import numpy as np
from scipy.optimize import minimize as sp_minimize

from src.utils import (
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


def _off_diag(M):
    """Return M with diagonal zeroed out."""
    return M - np.diag(np.diag(M))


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


def eval_balance(R, S, U, W):
    """
    Compute f_balance and its gradients w.r.t. R, S, U, W.

    f_balance = ||off_diag(G_P)||_F^2 + ||off_diag(G_Q)||_F^2
              + ||G_P - G_Q||_F^2     + ||W^T U - I||_F^2

    where G_P = H_W^T H_W  (H_W = R^T W),
          G_Q = H_U^T H_U  (H_U = S^T U).

    Returns
    -------
    f_bal : float
        Total balancing objective value.
    terms : dict
        Individual term values for diagnostics.
    grad_R, grad_S, grad_U, grad_W : ndarrays
        Gradients w.r.t. each variable.
    """
    r = U.shape[1]

    H_W = R.T @ W          # kc x r
    H_U = S.T @ U          # ko x r
    G_P = H_W.T @ H_W      # r x r  (= W^T R R^T W)
    G_Q = H_U.T @ H_U      # r x r  (= U^T S S^T U)

    D_P = _off_diag(G_P)
    D_Q = _off_diag(G_Q)
    Delta = G_P - G_Q
    E = W.T @ U - np.eye(r)

    f_diag_P = _fro2(D_P)
    f_diag_Q = _fro2(D_Q)
    f_match = _fro2(Delta)
    f_biorth = _fro2(E)
    f_bal = f_diag_P + f_diag_Q + f_match + f_biorth

    terms = {
        "f_diag_P": float(f_diag_P),
        "f_diag_Q": float(f_diag_Q),
        "f_match": float(f_match),
        "f_biorth": float(f_biorth),
    }

    # Combined auxiliary matrices for gradients
    DP_plus_Delta = D_P + Delta
    DQ_minus_Delta = D_Q - Delta

    # Gradients
    grad_R = 4 * W @ DP_plus_Delta @ H_W.T      # n x kc
    grad_S = 4 * U @ DQ_minus_Delta @ H_U.T      # n x ko
    grad_W = 4 * R @ H_W @ DP_plus_Delta + 2 * U @ E.T   # n x r
    grad_U = 4 * S @ H_U @ DQ_minus_Delta + 2 * W @ E     # n x r

    return f_bal, terms, grad_R, grad_S, grad_U, grad_W


def check_gradients_fd(A, B, C, R, S, U, W, rhoP=1.0, rhoQ=1.0, mu=1.0, eps=1e-5):
    """
    Finite-difference check of the analytical gradients.

    Checks the balance gradients (f_balance only) for all four variables,
    and the full objective gradient for R and S. The full objective is not
    checked for U/W because the Lyapunov terms (which don't depend on U/W)
    can be orders of magnitude larger than the balance terms, causing
    catastrophic floating-point cancellation in the FD subtraction.
    """
    c_BB = _fro2(B.T @ B)
    c_CC = _fro2(C @ C.T)

    def obj_full(R, S, U, W):
        Y_R = A @ R
        Y_S = A.T @ S
        G_RR = R.T @ R
        G_SS = S.T @ S
        etaP2, etaQ2 = eval_residual_norms(
            Y_R, Y_S, R, S, B, C, G_RR, G_SS, c_BB, c_CC
        )
        f_bal, _, _, _, _, _ = eval_balance(R, S, U, W)
        return 0.5 * rhoP * etaP2 + 0.5 * rhoQ * etaQ2 + mu * f_bal

    def obj_bal(R, S, U, W):
        f_bal, _, _, _, _, _ = eval_balance(R, S, U, W)
        return mu * f_bal

    # Analytical gradients
    Y_R = A @ R
    Y_S = A.T @ S
    G_RR = R.T @ R
    G_SS = S.T @ S
    f_bal, _, gbal_R, gbal_S, gbal_U, gbal_W = eval_balance(R, S, U, W)

    gradR_lyap = 2 * rhoP * (
        A.T @ (Y_R @ G_RR + R @ (Y_R.T @ R) + B @ (B.T @ R))
        + Y_R @ (R.T @ Y_R) + R @ (Y_R.T @ Y_R) + B @ (B.T @ Y_R)
    )
    gradS_lyap = 2 * rhoQ * (
        A @ (Y_S @ G_SS + S @ (Y_S.T @ S) + C.T @ (C @ S))
        + Y_S @ (S.T @ Y_S) + S @ (Y_S.T @ Y_S) + C.T @ (C @ Y_S)
    )

    # For R,S: check full objective (Lyapunov + balance)
    # For U,W: check balance-only (avoids catastrophic cancellation)
    checks = {
        "R": (gradR_lyap + mu * gbal_R, obj_full),
        "S": (gradS_lyap + mu * gbal_S, obj_full),
        "U": (mu * gbal_U, obj_bal),
        "W": (mu * gbal_W, obj_bal),
    }
    mats = {"R": R, "S": S, "U": U, "W": W}

    print("Gradient check (centered finite differences, eps={:.1e}):".format(eps))
    rng = np.random.default_rng(42)
    for name in ["R", "S", "U", "W"]:
        M = mats[name]
        g_an, obj_fn = checks[name]
        n_check = min(10, M.size)
        indices = rng.choice(M.size, size=n_check, replace=False)
        tag = "full" if obj_fn is obj_full else "f_bal"

        max_rel_err = 0.0
        for idx in indices:
            ij = np.unravel_index(idx, M.shape)
            M_plus = M.copy()
            M_plus[ij] += eps
            M_minus = M.copy()
            M_minus[ij] -= eps

            kw_plus = dict(mats)
            kw_plus[name] = M_plus
            kw_minus = dict(mats)
            kw_minus[name] = M_minus

            fd = (obj_fn(**kw_plus) - obj_fn(**kw_minus)) / (2 * eps)
            an = g_an[ij]
            denom = max(abs(fd), abs(an), 1e-12)
            rel_err = abs(fd - an) / denom
            max_rel_err = max(max_rel_err, rel_err)

        status = "OK" if max_rel_err < 1e-4 else "FAIL"
        print(f"  grad_{name} ({tag:>5s}): max_rel_err = {max_rel_err:.2e}  [{status}]")


# ---------------------------------------------------------------------------
# Warm start
# ---------------------------------------------------------------------------

def build_balanced_warm_start_from_adi(Z_P, Z_Q=None, k_P=None, k_Q=None,
                                        rel_tol=None, r=None):
    """
    Build (R0, S0, U0, W0) warm start from LR-ADI factors.

    U0, W0 are initialized via the BT cross-Gramian SVD so that
    W0^T U0 = I and the projected Gramians are approximately diagonal.

    Parameters
    ----------
    Z_P : ndarray
        P-Gramian factor from LR-ADI.
    Z_Q : ndarray or None
        Q-Gramian factor from LR-ADI.
    k_P, k_Q : int or None
        Truncation ranks.
    r : int or None
        ROM order for U0, W0.
    """
    R0 = truncate_factor(Z_P, k=k_P, rel_tol=rel_tol)

    if Z_Q is not None:
        S0 = truncate_factor(Z_Q, k=k_Q if k_Q is not None else k_P,
                              rel_tol=rel_tol)
    else:
        S0 = R0.copy()

    if r is not None and r > 0:
        # BT cross-Gramian SVD for U0, W0
        H = S0.T @ R0                                       # ko x kc
        U_H, sig_H, VT_H = np.linalg.svd(H, full_matrices=False)
        r_use = min(r, int(np.sum(sig_H > 1e-14)))
        if r_use > 0:
            sig_inv_sqrt = 1.0 / np.sqrt(sig_H[:r_use])
            U0 = R0 @ (VT_H[:r_use].T * sig_inv_sqrt)       # n x r_use
            W0 = S0 @ (U_H[:, :r_use] * sig_inv_sqrt)       # n x r_use
        else:
            n = R0.shape[0]
            U0 = np.zeros((n, r))
            W0 = np.zeros((n, r))

        if r_use < r:
            n = R0.shape[0]
            U0 = np.hstack([U0, np.zeros((n, r - r_use))])
            W0 = np.hstack([W0, np.zeros((n, r - r_use))])
    else:
        n = R0.shape[0]
        r = r or R0.shape[1]
        U0 = np.zeros((n, r))
        W0 = np.zeros((n, r))

    return R0, S0, U0, W0


# ---------------------------------------------------------------------------
# Main solver
# ---------------------------------------------------------------------------

def lyapunov_penalty_balanced_solve(
    A, B, C, R0, S0, U0, W0,
    rhoP0=1.0, rhoQ0=1.0, mu0=1.0,
    K=200, M=20, gamma=1.5, mu_gamma=1.0,
    lbfgs_m=10,
    epsP=1e-6, epsQ=1e-6,
    grad_clip_max=None,
    rho_max=None, mu_max=None,
    grad_tol=None,
    continuous=True,
    M_UW=50,
):
    """
    Balanced penalty Lyapunov solver using alternating optimization.

    Each outer iteration:
      1. Fix U, W — optimize R, S for Lyapunov feasibility (M L-BFGS iters)
      2. Fix R, S — optimize U, W for balancing (M_UW L-BFGS iters)
      3. Increase rho (and optionally mu)

    This avoids gradient inconsistency: each sub-problem has consistent
    objective and gradient, so L-BFGS line search works correctly.

    Parameters
    ----------
    mu0 : float
        Weight for the balancing objective f_balance.
    mu_gamma : float
        Multiplicative growth factor for mu each outer iteration.
    M : int
        L-BFGS iterations per R,S sub-problem.
    M_UW : int
        L-BFGS iterations per U,W sub-problem.
    K : int
        Total number of outer iterations.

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
    U, W = U0.copy(), W0.copy()

    idx_R = n * kc   # boundary in R,S vector
    idx_U = n * r    # boundary in U,W vector

    rhoP = rhoP0
    rhoQ = rhoQ0
    mu = mu0

    history = {
        "J": [], "f_balance": [],
        "f_diag_P": [], "f_diag_Q": [],
        "f_match": [], "f_biorth": [],
        "etaP": [], "etaQ": [],
        "rhoP": [], "rhoQ": [], "mu": [],
        "gradR_norm": [], "gradS_norm": [],
        "gradU_norm": [], "gradW_norm": [],
    }

    def _log(R_, S_, U_, W_, rhoP_, rhoQ_, mu_, gradR_n, gradS_n, gradU_n, gradW_n):
        Y_R = A @ R_
        Y_S = A.T @ S_
        etaP2, etaQ2 = eval_residual_norms(
            Y_R, Y_S, R_, S_, B, C, R_.T @ R_, S_.T @ S_, c_BB, c_CC
        )
        f_bal, bal_terms, _, _, _, _ = eval_balance(R_, S_, U_, W_)
        J = 0.5 * rhoP_ * etaP2 + 0.5 * rhoQ_ * etaQ2 + mu_ * f_bal
        history["J"].append(float(J))
        history["f_balance"].append(float(f_bal))
        history["f_diag_P"].append(bal_terms["f_diag_P"])
        history["f_diag_Q"].append(bal_terms["f_diag_Q"])
        history["f_match"].append(bal_terms["f_match"])
        history["f_biorth"].append(bal_terms["f_biorth"])
        history["etaP"].append(float(np.sqrt(max(0.0, float(etaP2)))))
        history["etaQ"].append(float(np.sqrt(max(0.0, float(etaQ2)))))
        history["rhoP"].append(float(rhoP_))
        history["rhoQ"].append(float(rhoQ_))
        history["mu"].append(float(mu_))
        history["gradR_norm"].append(float(gradR_n))
        history["gradS_norm"].append(float(gradS_n))
        history["gradU_norm"].append(float(gradU_n))
        history["gradW_norm"].append(float(gradW_n))

    # --- Sub-problem 1: R,S for Lyapunov ---
    def _fun_grad_RS(x_rs, U_fixed, W_fixed, rhoP_, rhoQ_):
        R_ = x_rs[:idx_R].reshape(n, kc)
        S_ = x_rs[idx_R:].reshape(n, ko)
        Y_R = A @ R_
        Y_S = A.T @ S_
        G_RR = R_.T @ R_
        G_SS = S_.T @ S_

        etaP2, etaQ2 = eval_residual_norms(
            Y_R, Y_S, R_, S_, B, C, G_RR, G_SS, c_BB, c_CC
        )
        J = 0.5 * rhoP_ * etaP2 + 0.5 * rhoQ_ * etaQ2

        gradR = 2 * rhoP_ * (
            A.T @ (Y_R @ G_RR + R_ @ (Y_R.T @ R_) + B @ (B.T @ R_))
            + Y_R @ (R_.T @ Y_R) + R_ @ (Y_R.T @ Y_R) + B @ (B.T @ Y_R)
        )
        gradS = 2 * rhoQ_ * (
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

    # --- Sub-problem 2: U,W for balancing ---
    def _fun_grad_UW(x_uw, R_fixed, S_fixed, mu_):
        U_ = x_uw[:idx_U].reshape(n, r)
        W_ = x_uw[idx_U:].reshape(n, r)

        f_bal, _, _, _, gbal_U, gbal_W = eval_balance(R_fixed, S_fixed, U_, W_)

        J = mu_ * f_bal

        gradU = mu_ * gbal_U
        gradW = mu_ * gbal_W

        if grad_clip_max is not None:
            for g in [gradU, gradW]:
                ng = np.linalg.norm(g)
                if ng > grad_clip_max:
                    g *= grad_clip_max / ng

        g = np.concatenate([gradU.ravel(), gradW.ravel()])
        return float(J), g.astype(np.float64)

    lbfgs_opts = lambda maxiter: {
        "maxiter": maxiter,
        "maxfun": 20 * maxiter,
        "ftol": 0.0,
        "gtol": grad_tol if grad_tol is not None else 0.0,
        "maxcor": lbfgs_m,
        "iprint": -1,
    }

    for outer in range(K):
        # Step 1: optimize R,S (Lyapunov)
        x_rs = np.concatenate([R.ravel(), S.ravel()])
        res_rs = sp_minimize(
            _fun_grad_RS, x_rs, args=(U, W, rhoP, rhoQ),
            method="L-BFGS-B", jac=True, options=lbfgs_opts(M),
        )
        R = res_rs.x[:idx_R].reshape(n, kc)
        S = res_rs.x[idx_R:].reshape(n, ko)

        # Step 2: optimize U,W (balancing)
        x_uw = np.concatenate([U.ravel(), W.ravel()])
        res_uw = sp_minimize(
            _fun_grad_UW, x_uw, args=(R, S, mu),
            method="L-BFGS-B", jac=True, options=lbfgs_opts(M_UW),
        )
        U = res_uw.x[:idx_U].reshape(n, r)
        W = res_uw.x[idx_U:].reshape(n, r)

        # Log after both sub-problems
        _log(R, S, U, W, rhoP, rhoQ, mu,
             np.linalg.norm(res_rs.jac[:idx_R]),
             np.linalg.norm(res_rs.jac[idx_R:]),
             np.linalg.norm(res_uw.jac[:idx_U]),
             np.linalg.norm(res_uw.jac[idx_U:]))

        # Check convergence
        etaP_val = history["etaP"][-1]
        etaQ_val = history["etaQ"][-1]
        if etaP_val <= epsP and etaQ_val <= epsQ:
            break

        # Increase penalties
        if rho_max is not None:
            rhoP = min(rhoP * gamma, rho_max)
            rhoQ = min(rhoQ * gamma, rho_max)
        else:
            rhoP *= gamma
            rhoQ *= gamma

        if mu_gamma != 1.0:
            if mu_max is not None:
                mu = min(mu * mu_gamma, mu_max)
            else:
                mu *= mu_gamma

    return R, S, U, W, history


# ---------------------------------------------------------------------------
# High-level runner
# ---------------------------------------------------------------------------

def run_balanced_penalty_method(
    A, B, C,
    kc=40, ko=40, r=10,
    K=300, M=50, gamma=1.02,
    mu0=1.0, mu_gamma=1.0,
    rhoP0=1.0, rhoQ0=1.0,
    lbfgs_m=10,
    epsP=1e-6, epsQ=1e-6,
    grad_clip_max=5e3,
    rho_max=None, mu_max=None, grad_tol=None,
    continuous=True,
    M_UW=50,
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
    Run the balanced penalty method for low-rank Gramian factors + ROM bases.

    Parameters
    ----------
    A : sparse matrix (n, n), Hurwitz.
    B : ndarray (n, m).
    C : ndarray (p, n).
    mu0 : float
        Initial weight for balancing objective.
    mu_gamma : float
        Growth factor for mu (default 1.0 = fixed).
    warm_start_method : str or None
        If set (e.g. "W-shift"), runs LR-ADI first and warm-starts.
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
        from src.lr_adi import run_strategy

        # P-Gramian: A P + P A^T + B B^T = 0
        adi_result_P = run_strategy(warm_start_method, A, B,
                                    tau=warm_start_tau, jmax=warm_start_jmax)
        Z_P = adi_result_P["Z"]

        # Q-Gramian: A^T Q + Q A + C^T C = 0
        adi_result_Q = run_strategy(warm_start_method, A.T.tocsc(), C.T,
                                    tau=warm_start_tau, jmax=warm_start_jmax)
        Z_Q = adi_result_Q["Z"]

        adi_result = {"P": adi_result_P, "Q": adi_result_Q}

        k = warm_start_k if warm_start_k is not None else kc
        R0, S0, U0, W0 = build_balanced_warm_start_from_adi(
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
    R, S, U, W, hist = lyapunov_penalty_balanced_solve(
        A, B, C, R0, S0, U0, W0,
        rhoP0=rhoP0, rhoQ0=rhoQ0, mu0=mu0,
        K=K, M=M, gamma=gamma, mu_gamma=mu_gamma,
        lbfgs_m=lbfgs_m,
        epsP=epsP, epsQ=epsQ,
        grad_clip_max=grad_clip_max,
        rho_max=rho_max, mu_max=mu_max, grad_tol=grad_tol,
        continuous=continuous,
        M_UW=M_UW,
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

    # Final balance metrics
    f_bal_final, bal_terms_final, _, _, _, _ = eval_balance(R, S, U, W)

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
        "f_balance": float(f_bal_final),
        "bal_terms": bal_terms_final,
        "residual_spec_scaled": residual_spec_scaled,
        "warm_start_used": warm_start_used,
        "adi_result": adi_result,
        "history": hist,
    }
    return result
