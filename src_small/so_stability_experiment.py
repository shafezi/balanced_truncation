"""
V1 second-order structure-preserving small-space postprocessing.

Components:
  1. Position controllability Gramian via standard-Lyapunov transformation
     of the generalized first-order Lyapunov equation.
  2. PGG baseline (Position-Gramian Galerkin): dominant r_p eigenvectors of P_pp.
  3. V1 optimizer over Y_q for  f_small_SO + nu * f_stab_SO  with Galerkin.

Assumes M, K SPD and D PSD.
"""

import numpy as np
from scipy import linalg as la
from scipy import sparse as sp
from scipy.optimize import minimize as sp_minimize


# ---------------------------------------------------------------------------
# 1. Position Gramian computation
# ---------------------------------------------------------------------------

def _as_dense(X):
    if sp.issparse(X):
        return X.toarray()
    return np.asarray(X)


def compute_position_gramian(M, D, K, B, tol=1e-10, k_q_max=None,
                              verify=True):
    """
    Compute the position controllability Gramian P_pp and its low-rank
    factor R_q via the standard-Lyapunov transformation of the generalized
    first-order Lyapunov equation.

    See plan section 2 for the derivation.

    Parameters
    ----------
    M, D, K : (n, n) matrices (sparse or dense).
    B : (n, m) ndarray.
    tol : float, relative-eigenvalue truncation tolerance.
    k_q_max : int or None, cap on truncation rank.
    verify : bool, if True check the generalized Lyapunov residual.

    Returns
    -------
    R_q : ndarray (n, k_q), P_pp ~ R_q R_q^T.
    P_pp : ndarray (n, n), the full position Gramian.
    info : dict with diagnostic info (ranks, residuals).
    """
    Md = _as_dense(M)
    Dd = _as_dense(D)
    Kd = _as_dense(K)
    Bd = np.asarray(B)
    n = Md.shape[0]
    m = Bd.shape[1]

    # Cholesky of M.  If M == I, skip.
    is_identity_M = np.allclose(Md, np.eye(n))
    if is_identity_M:
        LM = None
        LMinv = None
    else:
        LM = la.cholesky(Md, lower=True)
        LMinv = la.solve_triangular(LM, np.eye(n), lower=True)

    # Build tilde_A, tilde_B in block form.
    tA = np.zeros((2 * n, 2 * n))
    if is_identity_M:
        tA[:n, n:] = np.eye(n)
        tA[n:, :n] = -Kd
        tA[n:, n:] = -Dd
    else:
        # tilde_A = [[0, L_M^-T],
        #           [-L_M^-1 K, -L_M^-1 D L_M^-T]]
        tA[:n, n:] = LMinv.T
        tA[n:, :n] = -LMinv @ Kd
        tA[n:, n:] = -LMinv @ Dd @ LMinv.T

    tB = np.zeros((2 * n, m))
    if is_identity_M:
        tB[n:, :] = Bd
    else:
        tB[n:, :] = LMinv @ Bd

    # Solve standard continuous-time Lyapunov:
    #   tilde_A tilde_P + tilde_P tilde_A^T + tilde_B tilde_B^T = 0
    # scipy signature: solve_continuous_lyapunov(A, Q) solves A X + X A^T = Q.
    # We want ... = -tilde_B tilde_B^T, so Q = -tilde_B tilde_B^T.
    tP = la.solve_continuous_lyapunov(tA, -(tB @ tB.T))

    # Symmetrize for numerical safety.
    tP = 0.5 * (tP + tP.T)

    # Extract P_pp = top-left n x n block (unchanged under back-transformation
    # because L_E^-T and L_E^-1 are identity on the first n indices).
    P_pp = tP[:n, :n]
    P_pp = 0.5 * (P_pp + P_pp.T)

    # Truncated eigendecomposition.
    eigvals, eigvecs = la.eigh(P_pp)
    order = np.argsort(-eigvals)
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    # Clip tiny / slightly-negative numerical noise.
    eigvals = np.maximum(eigvals, 0.0)
    max_eig = eigvals[0] if eigvals[0] > 0 else 1.0
    keep = eigvals > tol * max_eig
    k_q = int(np.sum(keep))
    if k_q_max is not None:
        k_q = min(k_q, k_q_max)

    R_q = eigvecs[:, :k_q] * np.sqrt(eigvals[:k_q])

    info = {
        'n': n,
        'k_q': k_q,
        'eigvals_all': eigvals,
        'is_identity_M': is_identity_M,
    }

    if verify:
        # Reconstruct full P from tilde_P via back-transformation,
        # then check generalized Lyapunov residual.
        if is_identity_M:
            P_full = tP.copy()
            hat_A = tA
            hat_B = tB
            E = np.eye(2 * n)
        else:
            # P = L_E^-T tilde_P L_E^-1
            # L_E = diag(I, L_M),  L_E^-1 = diag(I, L_M^-1)
            # Assemble:
            P_full = tP.copy()
            P_full[:, n:] = P_full[:, n:] @ LMinv
            P_full[n:, :] = LMinv.T @ P_full[n:, :]
            hat_A = np.zeros((2 * n, 2 * n))
            hat_A[:n, n:] = np.eye(n)
            hat_A[n:, :n] = -Kd
            hat_A[n:, n:] = -Dd
            hat_B = np.zeros((2 * n, m))
            hat_B[n:, :] = Bd
            E = np.block([[np.eye(n), np.zeros((n, n))],
                           [np.zeros((n, n)), Md]])

        resid = hat_A @ P_full @ E.T + E @ P_full @ hat_A.T + hat_B @ hat_B.T
        rel_resid = la.norm(resid, 'fro') / max(la.norm(hat_B @ hat_B.T, 'fro'), 1e-30)
        info['gen_lyap_rel_residual'] = rel_resid

    return R_q, P_pp, info


# ---------------------------------------------------------------------------
# 2. PGG baseline
# ---------------------------------------------------------------------------

def pgg_basis(R_q, P_pp, r_p):
    """
    Position-Gramian Galerkin baseline.

    Returns U_q_PGG (n x r_p) = dominant r_p eigenvectors of P_pp,
    and the corresponding Y_q_PGG (k_q x r_p) in small coordinates.
    """
    eigvals, eigvecs = la.eigh(P_pp)
    order = np.argsort(-eigvals)
    Phi_r = eigvecs[:, order][:, :r_p]

    # Solve R_q Y_q = Phi_r for Y_q (least-squares).
    Y_q, *_ = la.lstsq(R_q, Phi_r)
    # Quality check: U = R_q @ Y_q should equal Phi_r up to numerical error.
    return Y_q, Phi_r


# ---------------------------------------------------------------------------
# 3. V1 Galerkin small-space optimizer
# ---------------------------------------------------------------------------

def build_reduced_so(M, D, K, B, C, U_q):
    """Galerkin projection to second-order ROM."""
    Md = _as_dense(M)
    Dd = _as_dense(D)
    Kd = _as_dense(K)
    Bd = np.asarray(B)
    Cd = np.asarray(C)

    M_r = U_q.T @ (Md @ U_q)
    D_r = U_q.T @ (Dd @ U_q)
    K_r = U_q.T @ (Kd @ U_q)
    B_r = U_q.T @ Bd
    C_r = Cd @ U_q
    return M_r, D_r, K_r, B_r, C_r


def companion_so(M_r, D_r, K_r):
    """First-order companion of the reduced QEP."""
    r = M_r.shape[0]
    A_fo = np.zeros((2 * r, 2 * r))
    A_fo[:r, r:] = np.eye(r)
    MinvK = la.solve(M_r, K_r)
    MinvD = la.solve(M_r, D_r)
    A_fo[r:, :r] = -MinvK
    A_fo[r:, r:] = -MinvD
    return A_fo


def eval_fsmall_so(G_R, Y_q):
    """
    f_small_SO = ||Y_q^T G_R Y_q - I||_F^2.
    Gradient: 4 G_R Y_q (Y_q^T G_R Y_q - I).
    """
    r_p = Y_q.shape[1]
    GY = G_R @ Y_q
    YtGY = Y_q.T @ GY
    E = YtGY - np.eye(r_p)
    f = float(np.sum(E * E))
    grad = 4.0 * GY @ E
    return f, grad


def eval_fstab_so(M_r, D_r, K_r, delta):
    """
    f_stab_SO = sum_i max(0, lambda_i(sym(A_fo)) + delta)^2

    Returns f_stab and its gradient w.r.t. (M_r, D_r, K_r).
    """
    A_fo = companion_so(M_r, D_r, K_r)
    sym_A = 0.5 * (A_fo + A_fo.T)
    eigvals, eigvecs = la.eigh(sym_A)
    shifted = eigvals + delta
    viol = shifted > 0
    if not np.any(viol):
        r = M_r.shape[0]
        return 0.0, np.zeros_like(M_r), np.zeros_like(D_r), np.zeros_like(K_r)

    f = float(np.sum(shifted[viol] ** 2))

    V = eigvecs[:, viol]
    s = shifted[viol]
    # grad_sym_A = 2 V diag(s) V^T
    grad_sym = 2.0 * V @ np.diag(s) @ V.T

    # grad_A_fo = grad_sym (since sym(A) = 0.5(A + A^T) means
    # grad_A from grad_sym_A is 0.5 * (grad_sym_A + grad_sym_A^T) = grad_sym_A
    # because grad_sym_A is symmetric).
    grad_A_fo = grad_sym

    # A_fo = [[0, I], [-Minv K, -Minv D]]
    # Only the bottom-row blocks depend on (M_r, D_r, K_r).
    r = M_r.shape[0]
    G21 = grad_A_fo[r:, :r]   # sensitivity to A_fo[r:, :r] = -Minv K
    G22 = grad_A_fo[r:, r:]   # sensitivity to A_fo[r:, r:] = -Minv D

    # Let P = -Minv K = -M^-1 K.  dP/dK = -Minv, dP/dM = Minv K Minv (chain rule).
    # <G21, dP> = <G21, -Minv dK> - <G21, dMinv K>
    # dMinv = -Minv dM Minv, so dP/dM contributes <G21, Minv dM Minv K>
    # = <Minv^T G21 K^T Minv^T, dM>
    # But wait — differentiating M_r^{-1}: if X = M^{-1} Y (here Y = K or D),
    # then dX = -M^{-1} (dM) M^{-1} Y + M^{-1} dY = -M^{-1} (dM) X + M^{-1} dY.
    # So <G, dX> = -<G, M^{-1} (dM) X> + <G, M^{-1} dY>
    # = -<M^{-T} G X^T, dM> + <M^{-T} G, dY>

    # For G21 with X_21 = Minv K:
    # grad_K from G21: -M^{-T} G21  (note the minus sign because X_21 = -Minv K, not +Minv K)
    # Actually X_21 = -Minv K.  dX_21 = -(-Minv dM Minv K + Minv dK) = Minv dM Minv K - Minv dK
    # So <G21, dX_21> = <G21, Minv dM Minv K> - <G21, Minv dK>
    # = <M^{-T} G21 (Minv K)^T, dM> - <M^{-T} G21, dK>
    # = <M^{-T} G21 K^T M^{-T}, dM> - <M^{-T} G21, dK>

    Minv_G21 = la.solve(M_r, G21)
    Minv_G22 = la.solve(M_r, G22)

    # dK contribution from G21:
    grad_K = -Minv_G21

    # dD contribution from G22 (analogous, X_22 = -Minv D):
    grad_D = -Minv_G22

    # dM contribution from G21 and G22:
    # dM from G21: M^{-T} G21 K^T M^{-T}
    # dM from G22: M^{-T} G22 D^T M^{-T}
    # Note: K and D are symmetric (SPD / PSD), so K^T = K, D^T = D.
    grad_M = (Minv_G21 @ K_r @ la.solve(M_r.T, np.eye(r))
               + Minv_G22 @ D_r @ la.solve(M_r.T, np.eye(r)))

    return f, grad_M, grad_D, grad_K


def eval_objective_and_grad(Y_q, R_q, G_R,
                              M_mat, D_mat, K_mat,
                              mu, nu, delta):
    """
    Compute J = mu f_small_SO + nu f_stab_SO and gradient w.r.t. Y_q.
    """
    Md = _as_dense(M_mat)
    Dd = _as_dense(D_mat)
    Kd = _as_dense(K_mat)

    U_q = R_q @ Y_q

    # f_small part (depends on Y_q directly via G_R = R_q^T R_q)
    f_sm, g_sm = eval_fsmall_so(G_R, Y_q)

    # f_stab part
    M_r = U_q.T @ (Md @ U_q)
    D_r = U_q.T @ (Dd @ U_q)
    K_r = U_q.T @ (Kd @ U_q)

    f_st, gM, gD, gK = eval_fstab_so(M_r, D_r, K_r, delta)

    # Chain rule: M_r = U_q^T M U_q, so
    # dM_r = dU_q^T M U_q + U_q^T M dU_q,
    # <gM, dM_r> = <gM, dU_q^T M U_q> + <gM, U_q^T M dU_q>
    # = <M U_q gM^T, dU_q> + <M^T U_q gM, dU_q>
    # = <(M U_q gM^T + M^T U_q gM), dU_q>  [since M is symmetric, M^T = M]
    # = <M U_q (gM + gM^T), dU_q>
    MU = Md @ U_q
    DU = Dd @ U_q
    KU = Kd @ U_q

    gU = (MU @ (gM + gM.T)
           + DU @ (gD + gD.T)
           + KU @ (gK + gK.T))

    # U_q = R_q Y_q, so dU_q = R_q dY_q, and <gU, dU_q> = <R_q^T gU, dY_q>.
    g_st_Y = R_q.T @ gU

    J = mu * f_sm + nu * f_st
    grad_Y = mu * g_sm + nu * g_st_Y

    return J, grad_Y, {'f_small': f_sm, 'f_stab': f_st}


def optimize_Yq_SO(R_q, M_mat, D_mat, K_mat, Y0,
                    mu=1.0, nu=1.0, delta=0.0,
                    lbfgs_m=10, maxiter=500,
                    grad_clip_max=None):
    """
    V1 optimizer: minimize mu * f_small_SO + nu * f_stab_SO over Y_q.
    """
    k_q, r_p = Y0.shape
    G_R = R_q.T @ R_q

    shape = Y0.shape

    history = {'J': [], 'f_small': [], 'f_stab': [],
                'max_eig_sym': [], 'max_eig_Ar': []}

    eval_count = [0]

    def fun_grad(y_flat):
        Y = y_flat.reshape(shape)
        J, gY, diags = eval_objective_and_grad(
            Y, R_q, G_R, M_mat, D_mat, K_mat, mu, nu, delta,
        )
        if grad_clip_max is not None:
            ng = np.linalg.norm(gY)
            if ng > grad_clip_max:
                gY = gY * (grad_clip_max / ng)

        if eval_count[0] % 10 == 0:
            Md = _as_dense(M_mat)
            Dd = _as_dense(D_mat)
            Kd = _as_dense(K_mat)
            U = R_q @ Y
            M_r = U.T @ (Md @ U)
            D_r = U.T @ (Dd @ U)
            K_r = U.T @ (Kd @ U)
            A_fo = companion_so(M_r, D_r, K_r)
            eig_sym = la.eigvalsh(0.5 * (A_fo + A_fo.T))
            eig_Ar = np.linalg.eigvals(A_fo)
            history['J'].append(float(J))
            history['f_small'].append(diags['f_small'])
            history['f_stab'].append(diags['f_stab'])
            history['max_eig_sym'].append(float(max(eig_sym)))
            history['max_eig_Ar'].append(float(max(eig_Ar.real)))
        eval_count[0] += 1

        return float(J), gY.ravel()

    res = sp_minimize(fun_grad, Y0.ravel(), method='L-BFGS-B', jac=True,
                       options={'maxiter': maxiter, 'maxcor': lbfgs_m,
                                 'ftol': 1e-30, 'gtol': 1e-30, 'disp': False})
    Y_opt = res.x.reshape(shape)

    # Final evaluation
    U_opt = R_q @ Y_opt
    M_r, D_r, K_r, B_r_dummy, C_r_dummy = (None, None, None, None, None)
    Md = _as_dense(M_mat)
    Dd = _as_dense(D_mat)
    Kd = _as_dense(K_mat)
    M_r = U_opt.T @ (Md @ U_opt)
    D_r = U_opt.T @ (Dd @ U_opt)
    K_r = U_opt.T @ (Kd @ U_opt)
    A_fo = companion_so(M_r, D_r, K_r)
    eig_Ar = np.linalg.eigvals(A_fo)
    eig_sym = la.eigvalsh(0.5 * (A_fo + A_fo.T))
    M_r_sym_err = float(la.norm(M_r - M_r.T, 'fro') / max(la.norm(M_r, 'fro'), 1e-30))
    K_r_sym_err = float(la.norm(K_r - K_r.T, 'fro') / max(la.norm(K_r, 'fro'), 1e-30))
    M_r_min_eig = float(la.eigvalsh(0.5 * (M_r + M_r.T)).min())
    K_r_min_eig = float(la.eigvalsh(0.5 * (K_r + K_r.T)).min())

    return {
        'Y': Y_opt, 'U_q': U_opt,
        'M_r': M_r, 'D_r': D_r, 'K_r': K_r,
        'A_fo': A_fo,
        'eig_Ar': eig_Ar,
        'eig_sym_Ar': eig_sym,
        'margin': float(-max(eig_Ar.real)),
        'stable': bool(all(eig_Ar.real < 0)),
        'M_r_sym_err': M_r_sym_err,
        'K_r_sym_err': K_r_sym_err,
        'M_r_min_eig': M_r_min_eig,
        'K_r_min_eig': K_r_min_eig,
        'nfev': res.nfev,
        'history': history,
    }


def check_gradients_fd(R_q, M_mat, D_mat, K_mat, Y, mu, nu, delta, eps=1e-6):
    """Finite-difference gradient check."""
    G_R = R_q.T @ R_q
    f0, g0, _ = eval_objective_and_grad(Y, R_q, G_R,
                                           M_mat, D_mat, K_mat, mu, nu, delta)
    g_fd = np.zeros_like(Y)
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Yp = Y.copy()
            Yp[i, j] += eps
            fp, _, _ = eval_objective_and_grad(Yp, R_q, G_R,
                                                  M_mat, D_mat, K_mat,
                                                  mu, nu, delta)
            Ym = Y.copy()
            Ym[i, j] -= eps
            fm, _, _ = eval_objective_and_grad(Ym, R_q, G_R,
                                                  M_mat, D_mat, K_mat,
                                                  mu, nu, delta)
            g_fd[i, j] = (fp - fm) / (2 * eps)
    rel_err = la.norm(g_fd - g0) / max(la.norm(g0), 1e-30)
    return rel_err, g0, g_fd


# ---------------------------------------------------------------------------
# 4. Structural residuals for FO-BT comparison
# ---------------------------------------------------------------------------

def structural_residuals(A_r, r_p):
    """
    Given a first-order reduced operator A_r of dimension 2*r_p,
    measure how far it is from the block form [[0, I], [*, *]].
    """
    rho1 = float(la.norm(A_r[:r_p, :r_p], 'fro'))
    rho2 = float(la.norm(A_r[:r_p, r_p:] - np.eye(r_p), 'fro'))
    return rho1, rho2
