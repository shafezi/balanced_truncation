"""
Direct H2 + stability optimizer for small-space BT refinement.

Objective:
    J(X, Y) = || G - G_r(X, Y) ||_{H2, sampled}^2 + kappa * f_stab(A_r; delta)

Variables: X (ko, r), Y (kc, r).  Factor spaces R, S and the small-space
operators (A_small, B_small, C_small) are precomputed and passed in.
"""

import time
import numpy as np
from scipy.optimize import minimize as sp_minimize
from scipy import linalg as la

from src_direct_h2.h2_objective import (
    compute_fom_tf, trapezoid_weights, eval_h2_sampled,
)
from src_direct_h2.stability_penalty import eval_stability_penalty_XY


# ---------------------------------------------------------------------------
# Precomputation helpers
# ---------------------------------------------------------------------------

def precompute_small_ops(A, B, C, R, S):
    """Compute A_small = S^T A R, B_small = S^T B, C_small = C R."""
    A_small = S.T @ (A @ R)   # ko x kc
    B_small = S.T @ B          # ko x m
    C_small = C @ R            # p x kc
    return (np.asarray(A_small), np.asarray(B_small), np.asarray(C_small))


def bt_warm_start(R, S, r):
    """
    Standard BT warm start: X = U_H Sigma^{-1/2}, Y = V_H Sigma^{-1/2}
    where H = S^T R = U_H Sigma V_H^T.
    """
    H = S.T @ R
    U_H, sig, VT_H = np.linalg.svd(H, full_matrices=False)
    r_use = min(r, int(np.sum(sig > sig[0] * 1e-14)))
    sig_isq = 1.0 / np.sqrt(sig[:r_use])
    X0 = U_H[:, :r_use] * sig_isq
    Y0 = VT_H[:r_use, :].T * sig_isq
    ko, kc = S.shape[1], R.shape[1]
    if r_use < r:
        X0 = np.hstack([X0, np.zeros((ko, r - r_use))])
        Y0 = np.hstack([Y0, np.zeros((kc, r - r_use))])
    return X0, Y0


# ---------------------------------------------------------------------------
# Objective assembly
# ---------------------------------------------------------------------------

def eval_direct_h2_objective(X, Y,
                               A_small, B_small, C_small,
                               freqs, G_fom_cache, weights,
                               kappa, delta):
    """Full direct-H2 + stability objective and gradient."""
    f_h2, gX_h2, gY_h2 = eval_h2_sampled(
        A_small, B_small, C_small, X, Y, freqs, G_fom_cache, weights,
    )
    f_stab, gX_stab, gY_stab, diag = eval_stability_penalty_XY(
        A_small, X, Y, delta, return_diag=True,
    )
    J = f_h2 + kappa * f_stab
    gX = gX_h2 + kappa * gX_stab
    gY = gY_h2 + kappa * gY_stab
    return J, gX, gY, {
        'f_h2': f_h2,
        'f_stab': f_stab,
        'alpha': diag['alpha'],
        'min_vtu': diag['min_vtu'],
    }


def check_gradient_fd(X, Y, A_small, B_small, C_small, freqs, G_fom_cache,
                       weights, kappa, delta, eps=1e-6):
    """Finite-difference gradient check."""
    J0, gX0, gY0, _ = eval_direct_h2_objective(
        X, Y, A_small, B_small, C_small, freqs, G_fom_cache, weights,
        kappa, delta,
    )
    gX_fd = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Xp = X.copy(); Xp[i, j] += eps
            Jp, _, _, _ = eval_direct_h2_objective(
                Xp, Y, A_small, B_small, C_small, freqs, G_fom_cache, weights,
                kappa, delta,
            )
            Xm = X.copy(); Xm[i, j] -= eps
            Jm, _, _, _ = eval_direct_h2_objective(
                Xm, Y, A_small, B_small, C_small, freqs, G_fom_cache, weights,
                kappa, delta,
            )
            gX_fd[i, j] = (Jp - Jm) / (2 * eps)
    err_X = la.norm(gX_fd - gX0) / max(la.norm(gX0), 1e-30)

    gY_fd = np.zeros_like(Y)
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Yp = Y.copy(); Yp[i, j] += eps
            Jp, _, _, _ = eval_direct_h2_objective(
                X, Yp, A_small, B_small, C_small, freqs, G_fom_cache, weights,
                kappa, delta,
            )
            Ym = Y.copy(); Ym[i, j] -= eps
            Jm, _, _, _ = eval_direct_h2_objective(
                X, Ym, A_small, B_small, C_small, freqs, G_fom_cache, weights,
                kappa, delta,
            )
            gY_fd[i, j] = (Jp - Jm) / (2 * eps)
    err_Y = la.norm(gY_fd - gY0) / max(la.norm(gY0), 1e-30)

    return err_X, err_Y


# ---------------------------------------------------------------------------
# Optimizer wrapper
# ---------------------------------------------------------------------------

def optimize_direct_h2(A, B, C, R, S, r, freqs,
                        kappa=1.0, delta=0.0,
                        D=None, X0=None, Y0=None,
                        maxiter=500, lbfgs_m=10,
                        verbose=False, grad_clip_max=None):
    """
    Run the direct-H2 + stability optimizer.

    Parameters
    ----------
    A, B, C, D : system matrices (D optional, zeros by default).
    R, S : fixed factor spaces (typically from LR-ADI, truncated).
    r : ROM order.
    freqs : frequency grid for the H2 sampled objective.
    kappa, delta : stability penalty weight and margin.
    X0, Y0 : initialization (default = BT warm start).
    maxiter, lbfgs_m : optimizer params.
    grad_clip_max : optional clip.

    Returns
    -------
    result : dict
    """
    t0 = time.time()
    ko, kc = S.shape[1], R.shape[1]
    if D is None:
        D = np.zeros((C.shape[0], B.shape[1]))

    if X0 is None or Y0 is None:
        X0, Y0 = bt_warm_start(R, S, r)

    A_small, B_small, C_small = precompute_small_ops(A, B, C, R, S)
    G_fom_cache = compute_fom_tf(A, B, C, D, freqs)
    weights = trapezoid_weights(freqs)

    shape = X0.shape
    shape_Y = Y0.shape
    idx = shape[0] * shape[1]

    history = {'J': [], 'f_h2': [], 'f_stab': [], 'alpha': [], 'min_vtu': []}
    call = [0]

    def fg(z):
        X_ = z[:idx].reshape(shape)
        Y_ = z[idx:].reshape(shape_Y)
        J, gX, gY, diag = eval_direct_h2_objective(
            X_, Y_, A_small, B_small, C_small,
            freqs, G_fom_cache, weights, kappa, delta,
        )
        if grad_clip_max is not None:
            ng = la.norm(gX) + la.norm(gY)
            if ng > grad_clip_max:
                gX = gX * (grad_clip_max / ng)
                gY = gY * (grad_clip_max / ng)
        if call[0] % 10 == 0:
            history['J'].append(float(J))
            history['f_h2'].append(diag['f_h2'])
            history['f_stab'].append(diag['f_stab'])
            history['alpha'].append(diag['alpha'])
            history['min_vtu'].append(diag['min_vtu'])
        call[0] += 1
        g = np.concatenate([gX.ravel(), gY.ravel()])
        return float(J), g

    z0 = np.concatenate([X0.ravel(), Y0.ravel()])
    res = sp_minimize(
        fg, z0, method='L-BFGS-B', jac=True,
        options={'maxiter': maxiter, 'maxcor': lbfgs_m, 'disp': verbose,
                  'ftol': 1e-30, 'gtol': 1e-30},
    )
    X_opt = res.x[:idx].reshape(shape)
    Y_opt = res.x[idx:].reshape(shape_Y)

    # Final diagnostics
    A_r = X_opt.T @ A_small @ Y_opt
    B_r = X_opt.T @ B_small
    C_r = C_small @ Y_opt
    U_opt = R @ Y_opt
    W_opt = S @ X_opt
    eig_Ar = np.linalg.eigvals(A_r)
    alpha = float(max(eig_Ar.real))

    elapsed = time.time() - t0
    return {
        'X': X_opt, 'Y': Y_opt, 'U': U_opt, 'W': W_opt,
        'A_r': A_r, 'B_r': B_r, 'C_r': C_r, 'D_r': D,
        'A_small': A_small, 'B_small': B_small, 'C_small': C_small,
        'G_fom_cache': G_fom_cache, 'freqs': freqs, 'weights': weights,
        'alpha': alpha, 'margin': -alpha,
        'stable': bool(all(eig_Ar.real < 0)),
        'eig_Ar': eig_Ar,
        'J_final': float(res.fun),
        'nfev': res.nfev,
        'elapsed': elapsed,
        'history': history,
    }
