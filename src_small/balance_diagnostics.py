"""
Subspace-invariant balance diagnostics for post-rebalance evaluation.

Computes intrinsic BT structural metrics from the n-dimensional
projection bases U, W and Gramian factors R, S.

These diagnostics are independent of the small-space parametrization
(X, Y) and measure the actual structural properties of the ROM.
"""

import numpy as np


def compute_balance_diagnostics(U, W, R, S):
    """
    Compute all post-rebalance balance diagnostics.

    Parameters
    ----------
    U : ndarray (n, r), trial basis (U = R @ Y after rebalance).
    W : ndarray (n, r), test basis (W = S @ X after rebalance).
    R : ndarray (n, kc), controllability Gramian factor.
    S : ndarray (n, ko), observability Gramian factor.

    Returns
    -------
    diag : dict with all diagnostic values.
    """
    r = U.shape[1]

    # Tier 1: biorthogonality
    WtU = W.T @ U
    biorth_abs = float(np.linalg.norm(WtU - np.eye(r), 'fro'))

    # Projected Gramians
    G_P = W.T @ R @ (R.T @ W)  # = W^T P W, r x r
    G_Q = U.T @ S @ (S.T @ U)  # = U^T Q U, r x r

    # Tier 3: BT structural proximity (normalized)
    offdiag_GP = G_P - np.diag(np.diag(G_P))
    offdiag_GQ = G_Q - np.diag(np.diag(G_Q))

    norm_GP = max(np.linalg.norm(G_P, 'fro'), 1e-30)
    norm_GQ = max(np.linalg.norm(G_Q, 'fro'), 1e-30)

    diag_P_rel = float(np.linalg.norm(offdiag_GP, 'fro') / norm_GP)
    diag_Q_rel = float(np.linalg.norm(offdiag_GQ, 'fro') / norm_GQ)
    match_rel = float(np.linalg.norm(G_P - G_Q, 'fro') / norm_GP)

    effective_hsv = np.diag(G_P).copy()

    return {
        # Tier 1
        "biorth": biorth_abs,
        # Tier 3 (normalized)
        "diag_P_rel": diag_P_rel,
        "diag_Q_rel": diag_Q_rel,
        "match_rel": match_rel,
        # Raw values for inspection
        "G_P": G_P,
        "G_Q": G_Q,
        "WtU": WtU,
        "effective_hsv": effective_hsv,
    }


def format_diagnostics(d, label=""):
    """Format diagnostics as a readable string."""
    lines = []
    if label:
        lines.append(f"  {label}:")
    lines.append(f"    Biorthogonality ||W^T U - I||_F = {d['biorth']:.2e}")
    lines.append(f"    Gramian P diag departure (rel)  = {d['diag_P_rel']:.4f}")
    lines.append(f"    Gramian Q diag departure (rel)  = {d['diag_Q_rel']:.4f}")
    lines.append(f"    Gramian matching (rel)           = {d['match_rel']:.4f}")
    lines.append(f"    Effective HSVs: {d['effective_hsv']}")
    return "\n".join(lines)


def compare_diagnostics(points, R, S):
    """
    Compare diagnostics across multiple (label, U, W) triples.

    Parameters
    ----------
    points : list of (label, U, W) tuples.
    R, S : Gramian factors.

    Returns
    -------
    Printed comparison table.
    """
    header = (f"{'Label':>25} {'||WtU-I||':>10} {'diag_P':>8} {'diag_Q':>8} "
              f"{'match':>8} {'HSV range':>15}")
    print(header)
    print("-" * len(header))

    for label, U, W in points:
        d = compute_balance_diagnostics(U, W, R, S)
        hsv = d['effective_hsv']
        hsv_range = f"[{min(hsv):.2e}, {max(hsv):.2e}]"
        print(f"{label:>25} {d['biorth']:10.2e} {d['diag_P_rel']:8.4f} "
              f"{d['diag_Q_rel']:8.4f} {d['match_rel']:8.4f} {hsv_range:>15}")
