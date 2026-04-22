"""Shared utilities: spectral norms, basis computation, residual estimation."""

import numpy as np
from scipy import linalg as la
from scipy.sparse import linalg as spla


def spectral_norm_gram(W):
    """Compute ||W^T W||_2 for tall/skinny W."""
    G = W.T @ W
    G = 0.5 * (G + G.T)
    ev = np.linalg.eigvalsh(G)
    return float(np.max(ev))


def matrix_2norm(M):
    return float(np.linalg.norm(M, 2))


def orth_basis(M, tol=1e-12):
    """MATLAB orth-like basis with rank truncation."""
    M = np.asarray(M)
    n = M.shape[0]
    if M.size == 0:
        return np.zeros((n, 0), dtype=M.dtype)

    Q, R, _ = la.qr(M, mode="economic", pivoting=True)
    if R.size == 0:
        return Q[:, :0]

    diag = np.abs(np.diag(R))
    if diag.size == 0:
        return Q[:, :0]

    ref = max(diag[0], 1e-16)
    rank = int(np.sum(diag > tol * ref))
    return Q[:, :rank]


def sanitize_shift_list(values, imag_tol=1e-12):
    """
    Keep only stable shifts (Re < 0), with real-ADI compatible convention:
    - real shifts kept as real numbers,
    - only one representative from each complex-conjugate pair (Im > 0).
    """
    vals = np.asarray(values, dtype=np.complex128).ravel()
    out = []
    for z in vals:
        if not np.isfinite(z):
            continue
        if np.real(z) >= -1e-14:
            continue
        if abs(np.imag(z)) < imag_tol:
            out.append(complex(float(np.real(z)), 0.0))
        elif np.imag(z) > 0:
            out.append(complex(z))

    uniq = []
    seen = set()
    for z in out:
        key = (round(float(np.real(z)), 12), round(float(np.imag(z)), 12))
        if key not in seen:
            uniq.append(z)
            seen.add(key)

    uniq.sort(key=lambda x: (np.real(x), np.imag(x)))
    return uniq


def ensure_nonempty_shift_set(shifts, lam_most_negative, lam_closest_to_zero, count=8):
    if len(shifts) > 0:
        return shifts
    lo = max(abs(lam_closest_to_zero), 1e-6)
    hi = max(abs(lam_most_negative), lo * 10)
    vals = -np.exp(np.linspace(np.log(lo), np.log(hi), count))
    return [complex(v, 0.0) for v in vals]


def lyap_residual_spectral_norm_from_factor(A, R, B, eig_tol=1e-6):
    """
    Estimate ||A R R^T + R R^T A^T + B B^T||_2 with matrix-free eigsh.
    Residual is symmetric, so spectral norm = max(|lambda_min|, |lambda_max|).
    """
    n = R.shape[0]
    Y = A @ R

    def mv(v):
        v = np.asarray(v)
        return Y @ (R.T @ v) + R @ (Y.T @ v) + B @ (B.T @ v)

    Lop = spla.LinearOperator((n, n), matvec=mv, rmatvec=mv, dtype=np.float64)
    lam_max = float(spla.eigsh(Lop, k=1, which="LA", tol=eig_tol, return_eigenvectors=False)[0])
    lam_min = float(spla.eigsh(Lop, k=1, which="SA", tol=eig_tol, return_eigenvectors=False)[0])
    return max(abs(lam_max), abs(lam_min))


def scaled_spec_residual_from_factor(A, R, B, eig_tol=1e-8):
    """Scaled spectral residual ||L||_2 / ||BB^T||_2 for X = R R^T."""
    denom = spectral_norm_gram(B)
    if denom == 0.0:
        return float("nan")
    return float(lyap_residual_spectral_norm_from_factor(A, R, B, eig_tol=eig_tol) / denom)


def truncate_factor(Z, k=None, rel_tol=None):
    """Return Rk so that Rk @ Rk.T approximates Z @ Z.T."""
    if k is None and rel_tol is None:
        return Z

    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    if s.size == 0:
        return Z[:, :0].copy()

    if k is not None:
        kk = max(0, min(int(k), s.size))
    else:
        if rel_tol < 0:
            raise ValueError("rel_tol must be nonnegative.")
        if s[0] == 0.0:
            kk = s.size
        else:
            kk = int(np.sum((s / s[0]) >= rel_tol))

    return U[:, :kk] @ np.diag(s[:kk])


def estimate_real_spectral_interval(A):
    lam_min = float(spla.eigsh(A, k=1, which="SA", return_eigenvectors=False)[0])
    lam_max = float(spla.eigsh(A, k=1, which="LA", return_eigenvectors=False)[0])
    if lam_max >= 0:
        lam_max = -1e-8
    return lam_min, lam_max
