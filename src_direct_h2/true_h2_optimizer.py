"""
Top-level optimizer using the TRUE H2 objective (Lyapunov-based) plus
stability penalty.

Same small-space parametrization as before: U = R Y, W = S X,
A_r = X^T S^T A R Y, etc.  Only the H2 objective is different (true vs
sampled).
"""

import time
import numpy as np
from scipy.optimize import minimize as sp_minimize
from scipy import linalg as la

from src_direct_h2.true_h2_objective import FOMH2Context, eval_true_h2_XY
from src_direct_h2.stability_penalty import eval_stability_penalty_XY
from src_direct_h2.direct_optimizer import precompute_small_ops, bt_warm_start


def optimize_direct_true_h2(A, B, C, R, S, r,
                              kappa=1.0, delta=0.0,
                              X0=None, Y0=None,
                              maxiter=500, lbfgs_m=10,
                              verbose=False, grad_clip_max=None,
                              normalize_by_fom=True):
    """
    Minimize  f_H2(X, Y) + kappa * f_stab(A_r; delta)

    where f_H2 is the TRUE H2 error squared computed via the error-system
    Lyapunov equation.

    If normalize_by_fom, we divide f_H2 by ||G||_H2^2 so the scale is
    comparable to the stability penalty.

    Returns a dict with the optimized ROM and diagnostics.
    """
    t0 = time.time()
    ko, kc = S.shape[1], R.shape[1]

    if X0 is None or Y0 is None:
        X0, Y0 = bt_warm_start(R, S, r)

    ctx = FOMH2Context(A, B, C)
    A_small, B_small, C_small = precompute_small_ops(A, B, C, R, S)

    scale = ctx.norm_sq_G if normalize_by_fom else 1.0

    shape_X, shape_Y = X0.shape, Y0.shape
    idx = shape_X[0] * shape_X[1]

    history = {'J': [], 'f_h2': [], 'f_stab': [], 'alpha': []}
    call = [0]

    def fg(z):
        X_ = z[:idx].reshape(shape_X)
        Y_ = z[idx:].reshape(shape_Y)

        f_h2, gX_h2, gY_h2, info = eval_true_h2_XY(
            ctx, A_small, B_small, C_small, X_, Y_,
        )
        f_st, gX_st, gY_st, diag = eval_stability_penalty_XY(
            A_small, X_, Y_, delta, return_diag=True,
        )

        J = f_h2 / scale + kappa * f_st
        gX = gX_h2 / scale + kappa * gX_st
        gY = gY_h2 / scale + kappa * gY_st

        if grad_clip_max is not None:
            ng = la.norm(gX) + la.norm(gY)
            if ng > grad_clip_max:
                gX = gX * (grad_clip_max / ng)
                gY = gY * (grad_clip_max / ng)

        if call[0] % 5 == 0:
            history['J'].append(float(J))
            history['f_h2'].append(float(f_h2 / scale))
            history['f_stab'].append(float(f_st))
            history['alpha'].append(float(diag['alpha']))
        call[0] += 1

        g = np.concatenate([gX.ravel(), gY.ravel()])
        return float(J), g

    z0 = np.concatenate([X0.ravel(), Y0.ravel()])
    res = sp_minimize(
        fg, z0, method='L-BFGS-B', jac=True,
        options={'maxiter': maxiter, 'maxcor': lbfgs_m, 'disp': verbose,
                  'ftol': 1e-30, 'gtol': 1e-30},
    )
    X_opt = res.x[:idx].reshape(shape_X)
    Y_opt = res.x[idx:].reshape(shape_Y)

    A_r = X_opt.T @ A_small @ Y_opt
    B_r = X_opt.T @ B_small
    C_r = C_small @ Y_opt
    eig_Ar = np.linalg.eigvals(A_r)
    alpha = float(max(eig_Ar.real))

    # Final true H2 for reporting
    f_h2_final, _, _, info = eval_true_h2_XY(
        ctx, A_small, B_small, C_small, X_opt, Y_opt,
    )

    elapsed = time.time() - t0
    return {
        'X': X_opt, 'Y': Y_opt,
        'U': R @ Y_opt, 'W': S @ X_opt,
        'A_r': A_r, 'B_r': B_r, 'C_r': C_r,
        'A_small': A_small, 'B_small': B_small, 'C_small': C_small,
        'ctx': ctx,
        'true_h2_sq': float(f_h2_final),
        'true_h2_rel_sq': float(f_h2_final / ctx.norm_sq_G),
        'margin': -alpha, 'alpha': alpha,
        'stable': bool(all(eig_Ar.real < 0)),
        'J_final': float(res.fun),
        'nfev': res.nfev,
        'elapsed': elapsed,
        'history': history,
    }
