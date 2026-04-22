"""
ROM construction and evaluation for balanced truncation.

Provides:
  - Biorthogonalization of trial/test bases (U, W)
  - ROM operator construction from bases or from ADI factors
  - Dense (exact) balanced truncation for reference
  - Transfer function evaluation and comparison
"""

import numpy as np
from scipy import linalg as la


# ---------------------------------------------------------------------------
# Biorthogonalization
# ---------------------------------------------------------------------------

def biorthogonalize(U, W):
    """
    Post-process U, W so that W^T U = I_r.

    Given arbitrary full-rank U, W in R^{n x r}, returns U_new, W_new
    such that W_new^T @ U_new = I_r.

    Uses the SVD of the r x r matrix M = W^T U.
    """
    M = W.T @ U  # r x r
    P, sig, VT = np.linalg.svd(M)
    sig_inv_sqrt = 1.0 / np.sqrt(sig)
    U_new = U @ (VT.T * sig_inv_sqrt)
    W_new = W @ (P * sig_inv_sqrt)
    return U_new, W_new


# ---------------------------------------------------------------------------
# ROM construction
# ---------------------------------------------------------------------------

def build_rom(A, B, C, D, U, W):
    """
    Build ROM operators via Petrov-Galerkin projection.

    Assumes W^T U = I_r (call biorthogonalize first if needed).

    Parameters
    ----------
    A : (n, n) matrix (sparse or dense).
    B : (n, m) ndarray.
    C : (p, n) ndarray.
    D : (p, m) ndarray or None.
    U : (n, r) trial basis.
    W : (n, r) test basis.

    Returns
    -------
    A_r, B_r, C_r, D_r : ROM operators.
    """
    A_r = W.T @ (A @ U)
    B_r = W.T @ B
    C_r = C @ U
    D_r = D if D is not None else np.zeros((C.shape[0], B.shape[1]))
    return A_r, B_r, C_r, D_r


def build_rom_from_adi(A, B, C, D, Z_P, Z_Q, r):
    """
    Standard balanced truncation ROM from LR-ADI factors.

    Pipeline: H = Z_Q^T Z_P -> SVD -> bases -> project.

    Parameters
    ----------
    Z_P : (n, k_P) factor such that P ~ Z_P Z_P^T.
    Z_Q : (n, k_Q) factor such that Q ~ Z_Q Z_Q^T.
    r : ROM order.

    Returns
    -------
    A_r, B_r, C_r, D_r : ROM operators.
    hsv : Hankel singular values (all of them, not just top r).
    """
    H = Z_Q.T @ Z_P  # k_Q x k_P
    U_H, sig_H, VT_H = np.linalg.svd(H, full_matrices=False)

    r_use = min(r, len(sig_H))
    sig_r = sig_H[:r_use]
    sig_inv_sqrt = 1.0 / np.sqrt(sig_r)

    # BT bases: V_r = Z_P V_{H,r} Sigma_r^{-1/2}, W_r = Z_Q U_{H,r} Sigma_r^{-1/2}
    V_r = Z_P @ (VT_H[:r_use, :].T * sig_inv_sqrt)
    W_r = Z_Q @ (U_H[:, :r_use] * sig_inv_sqrt)

    A_r, B_r, C_r, D_r = build_rom(A, B, C, D, V_r, W_r)
    return A_r, B_r, C_r, D_r, sig_H


def build_rom_dense(A, B, C, D, r):
    """
    Exact balanced truncation ROM via dense Lyapunov solve (reference solution).

    Only feasible for moderate n (up to ~5000).

    Parameters
    ----------
    A : (n, n) dense or sparse matrix.
    B : (n, m) ndarray.
    C : (p, n) ndarray.
    D : (p, m) ndarray or None.
    r : ROM order.

    Returns
    -------
    A_r, B_r, C_r, D_r : ROM operators.
    hsv : all n Hankel singular values.
    """
    from scipy import sparse as sp

    A_dense = A.toarray() if sp.issparse(A) else np.asarray(A)

    # Solve Lyapunov equations: A P + P A^T + B B^T = 0, A^T Q + Q A + C^T C = 0
    P = la.solve_continuous_lyapunov(A_dense, -B @ B.T)
    Q = la.solve_continuous_lyapunov(A_dense.T, -C.T @ C)

    # SVD-based square-root factors (handles semidefinite case)
    Up, sp, _ = la.svd(P, full_matrices=False)
    mask_p = sp > sp[0] * 1e-14
    R = Up[:, mask_p] * np.sqrt(sp[mask_p])  # P ~ R R^T

    Uq, sq, _ = la.svd(Q, full_matrices=False)
    mask_q = sq > sq[0] * 1e-14
    S = Uq[:, mask_q] * np.sqrt(sq[mask_q])  # Q ~ S S^T

    # Coupling matrix
    H = S.T @ R
    U_H, sig_H, VT_H = la.svd(H, full_matrices=False)

    r_use = min(r, len(sig_H))
    sig_r = sig_H[:r_use]
    sig_inv_sqrt = 1.0 / np.sqrt(sig_r)

    V_r = R @ (VT_H[:r_use, :].T * sig_inv_sqrt)
    W_r = S @ (U_H[:, :r_use] * sig_inv_sqrt)

    A_r, B_r, C_r, D_r = build_rom(A, B, C, D, V_r, W_r)
    return A_r, B_r, C_r, D_r, sig_H


# ---------------------------------------------------------------------------
# Transfer function evaluation
# ---------------------------------------------------------------------------

def transfer_function(A_r, B_r, C_r, D_r, s_values):
    """
    Evaluate G_r(s) = C_r (sI - A_r)^{-1} B_r + D_r at given s values.

    Parameters
    ----------
    s_values : array of complex frequencies.

    Returns
    -------
    G : list of (p, m) complex matrices, one per s value.
    """
    r = A_r.shape[0]
    I_r = np.eye(r)
    G = []
    for s in s_values:
        G_s = C_r @ la.solve(s * I_r - A_r, B_r) + D_r
        G.append(G_s)
    return G


def transfer_function_error(A, B, C, D, A_r, B_r, C_r, D_r, freqs,
                            G_full_cache=None):
    """
    Compute ||G(jw) - G_r(jw)||_2 at each frequency.

    Parameters
    ----------
    A : (n, n) sparse or dense.
    B : (n, m).
    C : (p, n).
    D : (p, m) or None.
    A_r, B_r, C_r, D_r : ROM operators.
    freqs : 1D array of angular frequencies omega.
    G_full_cache : list of (p, m) arrays or None
        If provided, reuse precomputed full-system transfer function values.
        If None, compute them (and return via the cache).

    Returns
    -------
    errors : array of ||G(jw) - G_r(jw)||_2 at each frequency.
    """
    from scipy import sparse as sp
    from scipy.sparse import linalg as spla

    use_sparse = sp.issparse(A)
    r = A_r.shape[0]
    I_r = np.eye(r)

    if D is None:
        D = np.zeros((C.shape[0], B.shape[1]))

    compute_full = G_full_cache is None
    if compute_full:
        G_full_cache = []

    errors = np.zeros(len(freqs))
    for i, w in enumerate(freqs):
        s = 1j * w

        if compute_full:
            if use_sparse:
                n = A.shape[0]
                M = (s * sp.eye(n, format="csc") - A).tocsc()
                lu = spla.splu(M)
                X = lu.solve(np.asarray(B, dtype=np.complex128))
            else:
                A_dense = np.asarray(A)
                n = A_dense.shape[0]
                X = la.solve(s * np.eye(n) - A_dense, B)
            G_f = C @ X + D
            G_full_cache.append(G_f)
        else:
            G_f = G_full_cache[i]

        G_rom = C_r @ la.solve(s * I_r - A_r, B_r) + D_r
        errors[i] = la.norm(G_f - G_rom, 2)

    return errors, G_full_cache


def sigma_max_plot_data(A, B, C, D, freqs, G_cache=None):
    """
    Compute sigma_max(G(jw)) at each frequency (for Bode-like magnitude plot).

    Parameters
    ----------
    G_cache : list of (p, m) arrays or None
        Precomputed transfer function values to avoid recomputation.

    Returns
    -------
    sigma_max : array of max singular values at each frequency.
    """
    from scipy import sparse as sp
    from scipy.sparse import linalg as spla

    use_sparse = sp.issparse(A)
    if D is None:
        D = np.zeros((C.shape[0], B.shape[1]))

    compute = G_cache is None
    if compute:
        G_cache = []

    sigma_max = np.zeros(len(freqs))
    for i, w in enumerate(freqs):
        if compute:
            s = 1j * w
            if use_sparse:
                n = A.shape[0]
                M = (s * sp.eye(n, format="csc") - A).tocsc()
                lu = spla.splu(M)
                X = lu.solve(np.asarray(B, dtype=np.complex128))
            else:
                A_dense = np.asarray(A)
                n = A_dense.shape[0]
                X = la.solve(s * np.eye(n) - A_dense, B)
            G_s = C @ X + D
            G_cache.append(G_s)
        else:
            G_s = G_cache[i]
        sigma_max[i] = la.svdvals(G_s)[0]

    return sigma_max, G_cache


def hankel_singular_values_from_factors(Z_P, Z_Q):
    """Compute Hankel singular values from low-rank factors."""
    H = Z_Q.T @ Z_P
    return la.svdvals(H)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_transfer_function_error(freqs, errors_dict, title="Transfer function error"):
    """
    Plot ||G(jw) - G_r(jw)||_2 for multiple methods.

    Parameters
    ----------
    freqs : 1D array of angular frequencies.
    errors_dict : dict mapping method_name -> error array.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, err in errors_dict.items():
        ax.loglog(freqs, err, label=label)
    ax.set_xlabel("Angular frequency $\\omega$")
    ax.set_ylabel("$\\|G(j\\omega) - G_r(j\\omega)\\|_2$")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    return fig, ax


def plot_sigma_max(freqs, sigma_dict, title="Bode magnitude (max singular value)"):
    """
    Bode-like plot of sigma_max(G(jw)) for full system and ROMs.

    Parameters
    ----------
    sigma_dict : dict mapping label -> sigma_max array.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, sig in sigma_dict.items():
        ax.loglog(freqs, sig, label=label)
    ax.set_xlabel("Angular frequency $\\omega$")
    ax.set_ylabel("$\\sigma_{\\max}(G(j\\omega))$")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    return fig, ax


def plot_hankel_singular_values(hsv_dict, title="Hankel singular values"):
    """
    Compare HSV decay across methods.

    Parameters
    ----------
    hsv_dict : dict mapping label -> array of singular values.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, hsv in hsv_dict.items():
        ax.semilogy(np.arange(1, len(hsv) + 1), hsv, "o-", markersize=3, label=label)
    ax.set_xlabel("Index")
    ax.set_ylabel("Hankel singular value")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    return fig, ax
