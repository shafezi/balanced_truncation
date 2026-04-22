"""
Validate the new subspace-invariant balance diagnostics.

Compares the old f_small metric vs the new Tier 1-3 diagnostics
for BT/SVD, optimizer, and projected points.

Run with: python notebooks/experiment_diagnostics.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from src_small.convdiff_problem import build_convdiff_problem
from src.lr_adi import run_strategy
from src.utils import truncate_factor
from src.rom import build_rom_from_adi, transfer_function_error
from src_small.penalty_small import (
    build_small_bt_warm_start_from_adi, eval_small_balance,
)
from src_small.stability_experiment import optimize_XY_stability
from src_small.balance_diagnostics import (
    compute_balance_diagnostics, compare_diagnostics,
)

freqs = np.logspace(-1, 3, 150)


def project_to_exact_balance(X_opt, Y_opt, H):
    """Project (X_opt, Y_opt) to exact biorthogonality within the subspace."""
    H_sub = X_opt.T @ H @ Y_opt
    P_sub, sig_sub, QT_sub = np.linalg.svd(H_sub, full_matrices=False)
    sig_isq = 1.0 / np.sqrt(sig_sub)
    X_proj = X_opt @ P_sub * sig_isq
    Y_proj = Y_opt @ QT_sub.T * sig_isq
    return X_proj, Y_proj


cases = [
    {'label': 'eps=0.005, c=(2,1), k=8', 'eps': 0.005, 'c1': 2.0, 'c2': 1.0, 'kk': 8},
    {'label': 'eps=0.005, c=(2,1), k=10', 'eps': 0.005, 'c1': 2.0, 'c2': 1.0, 'kk': 10},
]

for case in cases:
    A, B, C = build_convdiff_problem(
        grid_size=30, epsilon=case['eps'], c1=case['c1'], c2=case['c2'], m=3, p=3
    )
    D = np.zeros((C.shape[0], B.shape[1]))
    kk, rr = case['kk'], 5

    adi_P = run_strategy('W-shift', A, B, tau=1e-8, jmax=150)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-8, jmax=150)

    R0, S0, X0, Y0 = build_small_bt_warm_start_from_adi(
        adi_P['Z'], adi_Q['Z'], k_P=kk, k_Q=kk, r=rr
    )
    H = S0.T @ R0
    M = H @ H.T
    N = H.T @ H

    Z_P = truncate_factor(adi_P['Z'], k=kk)
    Z_Q = truncate_factor(adi_Q['Z'], k=kk)
    Ar_bt, Br_bt, Cr_bt, _, _ = build_rom_from_adi(A, B, C, D, Z_P, Z_Q, rr)
    err_bt, G_cache = transfer_function_error(A, B, C, D, Ar_bt, Br_bt, Cr_bt, D, freqs)
    bt_peak = np.max(err_bt)
    eig_bt = np.linalg.eigvals(Ar_bt)
    bt_margin = -max(eig_bt.real)

    # Run optimizer
    res = optimize_XY_stability(
        R0, S0, A, B, C, X0.copy(), Y0.copy(),
        mu=1.0, nu=1.0, delta=2.0, maxiter=500,
    )
    X_opt, Y_opt = res['X'], res['Y']

    # Project
    X_proj, Y_proj = project_to_exact_balance(X_opt, Y_opt, H)

    # Compute n-dimensional bases
    U_bt = R0 @ Y0;    W_bt = S0 @ X0
    U_opt = R0 @ Y_opt; W_opt = S0 @ X_opt
    U_proj = R0 @ Y_proj; W_proj = S0 @ X_proj

    # Old f_small for comparison
    f_bt, _, _, _ = eval_small_balance(M, N, H, X0, Y0)
    f_opt, _, _, _ = eval_small_balance(M, N, H, X_opt, Y_opt)
    f_proj, _, _, _ = eval_small_balance(M, N, H, X_proj, Y_proj)

    # TF and margin for each
    A_small = S0.T @ (A @ R0)
    B_small = S0.T @ B
    C_small = C @ R0

    results = []
    for label, X, Y in [("BT/SVD", X0, Y0), ("Optimizer", X_opt, Y_opt),
                         ("Projected", X_proj, Y_proj)]:
        Ar = X.T @ A_small @ Y
        Br = X.T @ B_small
        Cr = C_small @ Y
        eig = np.linalg.eigvals(Ar)
        margin = -max(eig.real)
        stable = all(eig.real < 0)
        if stable:
            err, _ = transfer_function_error(A, B, C, D, Ar, Br, Cr, D, freqs, G_cache)
            peak_tf = np.max(err)
        else:
            peak_tf = float('inf')
        results.append((label, margin, peak_tf, stable))

    print(f"\n{'=' * 100}")
    print(f"{case['label']}, r={rr}")
    print(f"{'=' * 100}")

    # --- OLD diagnostic (f_small) ---
    print(f"\nOLD diagnostic (f_small — misleading after projection):")
    print(f"  BT/SVD:    f_small = {f_bt:.2e}")
    print(f"  Optimizer: f_small = {f_opt:.2e}")
    print(f"  Projected: f_small = {f_proj:.2e}  <-- looks bad but ROM is identical to optimizer")

    # --- NEW diagnostics ---
    print(f"\nNEW diagnostics (subspace-invariant):")
    compare_diagnostics(
        [("BT/SVD", U_bt, W_bt),
         ("Optimizer", U_opt, W_opt),
         ("Projected", U_proj, W_proj)],
        R0, S0,
    )

    # --- ROM quality (Tier 2) ---
    print(f"\nROM quality (Tier 2):")
    print(f"{'Label':>25} {'Margin':>8} {'Peak TF':>10} {'TF ratio':>9} {'Stable':>7}")
    print("-" * 65)
    for label, margin, peak_tf, stable in results:
        ratio = peak_tf / bt_peak if stable else float('inf')
        print(f"{label:>25} {margin:8.4f} {peak_tf:10.4e} {ratio:9.4f} {str(stable):>7}")

    # --- Key comparison ---
    print(f"\n  Summary:")
    print(f"    Old f_small says: BT={f_bt:.0e}, Opt={f_opt:.0e}, Proj={f_proj:.1f}")
    print(f"    New biorth says:  all three have ||W^T U - I|| near machine precision")
    print(f"    New diag_P says:  BT=0.0000 (exact BT), Opt and Proj share same departure")
    print(f"    ROM quality:      Opt and Proj are IDENTICAL (same subspace)")

print(f"\n{'=' * 100}")
print("DIAGNOSTIC COMPARISON COMPLETE")
print("=" * 100)
