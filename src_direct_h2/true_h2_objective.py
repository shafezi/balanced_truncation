"""
True H2 objective via the error-system Lyapunov equation, with
adjoint-based gradient.

Error system: A_e = diag(A, A_r), B_e = [B; -B_r], C_e = [C, -C_r].
Then ||G - G_r||_H2^2 = tr(C_e P_e C_e^T) where A_e P_e + P_e A_e^T + B_e B_e^T = 0.

Block form:
  A P + P A^T + B B^T = 0                   -> P (FOM Gramian, constant)
  A X_c + X_c A_r^T - B B_r^T = 0           -> X_c (Sylvester)
  A_r P_r + P_r A_r^T + B_r B_r^T = 0       -> P_r (ROM Gramian, small)

f = tr(C P C^T) - 2 tr(C X_c C_r^T) + tr(C_r P_r C_r^T)

Gradients via adjoint (Y_c solves A^T Y_c + Y_c A_r = C^T C_r) and
standard ROM-norm derivatives (Q_r solves A_r^T Q_r + Q_r A_r + C_r^T C_r = 0):

  df/dA_r = 2 Y_c^T X_c + 2 Q_r P_r
  df/dB_r = -2 Y_c^T B + 2 Q_r B_r
  df/dC_r = -2 C X_c + 2 C_r P_r

These are chained through A_r = X^T A_small Y, B_r = X^T B_small, C_r = C_small Y
to produce gradients in (X, Y).

Cost per objective+gradient evaluation:
  - 2 small (r x r) Lyapunov solves       O(r^3)
  - 2 full-scale Sylvester solves         O(n^3) first call (Schur cache), O(n^2 r) after
  - Several O(n^2) matrix-matrix products
For n up to a few thousand this is tractable.
"""

import numpy as np
from scipy import linalg as la
from scipy import sparse as sp


# ---------------------------------------------------------------------------
# FOM precomputation — done once per system, reused across iterations
# ---------------------------------------------------------------------------

class FOMH2Context:
    """Cache of FOM quantities needed for true H2 error computation.

    We precompute:
      - Dense A (Schur-compatible form for scipy.linalg.solve_sylvester).
      - P: FOM controllability Gramian (dense Lyapunov).
      - norm_sq_G = tr(C P C^T) = ||G||_H2^2.

    These are constants throughout the optimization.
    """

    def __init__(self, A, B, C):
        self.A = A.toarray() if sp.issparse(A) else np.asarray(A)
        self.B = np.asarray(B)
        self.C = np.asarray(C)
        self.n = self.A.shape[0]
        self.m = self.B.shape[1]
        self.p = self.C.shape[0]

        # FOM Gramian
        self.P = la.solve_continuous_lyapunov(self.A, -(self.B @ self.B.T))
        self.P = 0.5 * (self.P + self.P.T)

        self.norm_sq_G = float(np.trace(self.C @ self.P @ self.C.T))
        # Precompute BB^T form once (used in Sylvester right-hand-side)
        # Actually the Sylvester RHS depends on B_r so we cannot precompute it.


# ---------------------------------------------------------------------------
# True H2 objective + gradient (in A_r, B_r, C_r coordinates)
# ---------------------------------------------------------------------------

def eval_true_h2_and_grad(ctx, A_r, B_r, C_r):
    """
    Compute f = ||G - G_r||_H2^2 and gradients wrt (A_r, B_r, C_r).

    Returns
    -------
    f : float
    gA : (r, r) gradient wrt A_r
    gB : (r, m) gradient wrt B_r
    gC : (p, r) gradient wrt C_r
    info : dict with auxiliary quantities (P_r, Q_r, X_c, Y_c norms, etc.)
    """
    A = ctx.A
    B = ctx.B
    C = ctx.C
    P = ctx.P

    # ROM Gramians (small, cheap)
    P_r = la.solve_continuous_lyapunov(A_r, -(B_r @ B_r.T))
    P_r = 0.5 * (P_r + P_r.T)
    Q_r = la.solve_continuous_lyapunov(A_r.T, -(C_r.T @ C_r))
    Q_r = 0.5 * (Q_r + Q_r.T)

    # Sylvester equations  A X_c + X_c A_r^T = B B_r^T
    #                      A^T Y_c + Y_c A_r = C^T C_r
    X_c = la.solve_sylvester(A, A_r.T, B @ B_r.T)
    Y_c = la.solve_sylvester(A.T, A_r, C.T @ C_r)

    # Objective
    norm_sq_G = ctx.norm_sq_G
    cross = float(np.trace(C @ X_c @ C_r.T))
    norm_sq_Gr = float(np.trace(C_r @ P_r @ C_r.T))
    f = norm_sq_G - 2.0 * cross + norm_sq_Gr
    # Guard against rounding — the true value is non-negative
    f = max(f, 0.0)

    # Gradients
    gA = 2.0 * (Y_c.T @ X_c) + 2.0 * (Q_r @ P_r)
    gB = -2.0 * (Y_c.T @ B) + 2.0 * (Q_r @ B_r)
    gC = -2.0 * (C @ X_c) + 2.0 * (C_r @ P_r)

    info = {
        'P_r_norm': float(la.norm(P_r)),
        'Q_r_norm': float(la.norm(Q_r)),
        'X_c_norm': float(la.norm(X_c)),
        'Y_c_norm': float(la.norm(Y_c)),
        'norm_sq_G': norm_sq_G,
        'norm_sq_Gr': norm_sq_Gr,
        'cross': cross,
    }
    return f, gA, gB, gC, info


# ---------------------------------------------------------------------------
# Chain to small-space (X, Y) coordinates
# ---------------------------------------------------------------------------

def eval_true_h2_XY(ctx, A_small, B_small, C_small, X, Y):
    """
    True H2 objective as a function of (X, Y) with fixed small-space operators.

      A_r = X^T A_small Y
      B_r = X^T B_small
      C_r = C_small Y

    Returns
    -------
    f : float
    gX : (ko, r) gradient wrt X
    gY : (kc, r) gradient wrt Y
    info : dict
    """
    A_r = X.T @ A_small @ Y
    B_r = X.T @ B_small
    C_r = C_small @ Y

    f, gA, gB, gC, info = eval_true_h2_and_grad(ctx, A_r, B_r, C_r)

    # Chain rule:
    # A_r = X^T A_small Y
    #   dA_r/dX: dA_r = dX^T A_small Y  ->  gX contribution: A_small Y gA^T
    #   dA_r/dY: dA_r = X^T A_small dY  ->  gY contribution: A_small^T X gA
    # B_r = X^T B_small
    #   dB_r/dX:                         ->  gX: B_small gB^T
    # C_r = C_small Y
    #   dC_r/dY:                         ->  gY: C_small^T gC
    gX = A_small @ Y @ gA.T + B_small @ gB.T
    gY = A_small.T @ X @ gA + C_small.T @ gC
    return f, gX, gY, info


# ---------------------------------------------------------------------------
# FD check for true H2 gradient
# ---------------------------------------------------------------------------

def check_true_h2_gradient_fd(ctx, A_small, B_small, C_small, X, Y, eps=1e-6):
    f0, gX0, gY0, _ = eval_true_h2_XY(ctx, A_small, B_small, C_small, X, Y)
    gX_fd = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Xp = X.copy(); Xp[i, j] += eps
            fp, _, _, _ = eval_true_h2_XY(ctx, A_small, B_small, C_small, Xp, Y)
            Xm = X.copy(); Xm[i, j] -= eps
            fm, _, _, _ = eval_true_h2_XY(ctx, A_small, B_small, C_small, Xm, Y)
            gX_fd[i, j] = (fp - fm) / (2 * eps)
    err_X = la.norm(gX_fd - gX0) / max(la.norm(gX0), 1e-30)

    gY_fd = np.zeros_like(Y)
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Yp = Y.copy(); Yp[i, j] += eps
            fp, _, _, _ = eval_true_h2_XY(ctx, A_small, B_small, C_small, X, Yp)
            Ym = Y.copy(); Ym[i, j] -= eps
            fm, _, _, _ = eval_true_h2_XY(ctx, A_small, B_small, C_small, X, Ym)
            gY_fd[i, j] = (fp - fm) / (2 * eps)
    err_Y = la.norm(gY_fd - gY0) / max(la.norm(gY0), 1e-30)

    return err_X, err_Y
