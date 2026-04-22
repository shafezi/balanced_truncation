"""
Projection experiment: does the optimizer's gain survive projection
back to exact BT balance?

Method: take (X*, Y*) from the optimizer, extract the subspace it spans,
and reconstruct exact BT bases within that subspace via the cross-Gramian SVD.

Concretely:
  1. From optimized U* = R @ Y*, W* = S @ X*, form the cross-Gramian
     H_opt = W*^T @ (col space of R) and H_opt = X*^T @ H @ Y*  (r x r).
  2. Compute SVD of H_opt = P @ Sigma @ Q^T.
  3. Set Y_proj = Y* @ Q @ Sigma^{-1/2}, X_proj = X* @ P @ Sigma^{-1/2}.
  4. This gives exact biorthogonality X_proj^T H Y_proj = I_r and
     diagonal projected Gramians, i.e., exact BT conditions within the
     subspace spanned by Y* and X*.

This is the natural projection: it takes the optimizer's chosen subspace
(which may not align with any r-subset of singular vectors) and applies
the standard BT pipeline WITHIN that subspace. If the gains survive,
it's the subspace that matters, not the relaxation.

Run with: python notebooks/experiment_projection.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from src_small.convdiff_problem import build_convdiff_problem
from src.lr_adi import run_strategy
from src.utils import truncate_factor
from src.rom import build_rom_from_adi, transfer_function_error
from src_small.penalty_small import build_small_bt_warm_start_from_adi, eval_small_balance
from src_small.stability_experiment import optimize_XY_stability

freqs = np.logspace(-1, 3, 150)


def project_to_exact_balance(X_opt, Y_opt, H):
    """
    Project (X_opt, Y_opt) to the nearest exactly balanced point
    within the subspaces spanned by X_opt and Y_opt.

    Method: compute the cross-Gramian of the optimizer's subspace,
    H_sub = X_opt^T @ H @ Y_opt  (r x r),
    then apply the standard BT SVD within that subspace.

    Returns X_proj, Y_proj satisfying:
      X_proj^T H Y_proj = I_r  (exact biorthogonality)
      X_proj^T (HH^T) X_proj = diag  (diagonal projected Gramian P)
      Y_proj^T (H^TH) Y_proj = diag  (diagonal projected Gramian Q)
      both diagonals equal  (matching)
    """
    H_sub = X_opt.T @ H @ Y_opt  # r x r
    P_sub, sig_sub, QT_sub = np.linalg.svd(H_sub, full_matrices=False)

    sig_isq = 1.0 / np.sqrt(sig_sub)

    X_proj = X_opt @ P_sub * sig_isq   # ko x r
    Y_proj = Y_opt @ QT_sub.T * sig_isq  # kc x r

    return X_proj, Y_proj, sig_sub


def evaluate_point(label, X, Y, H, M, N, A_small, B_small, C_small,
                   A, B, C, D, freqs, G_cache):
    """Evaluate a single (X, Y) point and return metrics."""
    f_sm, terms, _, _ = eval_small_balance(M, N, H, X, Y)

    A_r = X.T @ A_small @ Y
    B_r = X.T @ B_small
    C_r = C_small @ Y

    eig_Ar = np.linalg.eigvals(A_r)
    max_re = float(max(eig_Ar.real))
    stable = bool(all(eig_Ar.real < 0))
    margin = -max_re

    if stable:
        err, _ = transfer_function_error(A, B, C, D, A_r, B_r, C_r, D, freqs, G_cache)
        peak_tf = float(np.max(err))
    else:
        peak_tf = float('inf')

    return {
        'label': label,
        'margin': margin,
        'max_re': max_re,
        'stable': stable,
        'peak_tf': peak_tf,
        'f_small': float(f_sm),
        'f_diag_P': terms['f_diag_P'],
        'f_diag_Q': terms['f_diag_Q'],
        'f_match': terms['f_match'],
        'f_biorth': terms['f_biorth'],
        'A_r': A_r,
        'X': X, 'Y': Y,
    }


def run_projection_experiment(case_label, eps, c1, c2, kk=8, rr=5,
                               nu_values=None):
    if nu_values is None:
        nu_values = [1e-10, 1e-6, 1.0]

    A, B, C = build_convdiff_problem(
        grid_size=30, epsilon=eps, c1=c1, c2=c2, m=3, p=3
    )
    D = np.zeros((C.shape[0], B.shape[1]))

    adi_P = run_strategy('W-shift', A, B, tau=1e-8, jmax=150)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-8, jmax=150)

    R0, S0, X0, Y0 = build_small_bt_warm_start_from_adi(
        adi_P['Z'], adi_Q['Z'], k_P=kk, k_Q=kk, r=rr
    )

    H = S0.T @ R0
    M = H @ H.T
    N = H.T @ H
    A_small = S0.T @ (A @ R0)
    B_small = S0.T @ B
    C_small = C @ R0

    # BT baseline TF cache
    Z_P = truncate_factor(adi_P['Z'], k=kk)
    Z_Q = truncate_factor(adi_Q['Z'], k=kk)
    Ar_bt, Br_bt, Cr_bt, _, _ = build_rom_from_adi(A, B, C, D, Z_P, Z_Q, rr)
    err_bt, G_cache = transfer_function_error(A, B, C, D, Ar_bt, Br_bt, Cr_bt, D, freqs)
    bt_peak = np.max(err_bt)

    print(f"\n{'=' * 110}")
    print(f"{case_label}, k={kk}, r={rr}")
    print(f"{'=' * 110}")

    # Evaluate BT/SVD point
    bt = evaluate_point("BT/SVD", X0, Y0, H, M, N, A_small, B_small, C_small,
                        A, B, C, D, freqs, G_cache)

    for nu_val in nu_values:
        # Run optimizer
        res = optimize_XY_stability(
            R0, S0, A, B, C, X0.copy(), Y0.copy(),
            mu=1.0, nu=nu_val, delta=2.0, maxiter=500,
        )
        X_opt, Y_opt = res['X'], res['Y']

        # Evaluate optimizer point
        opt = evaluate_point(f"Optimizer nu={nu_val:.0e}", X_opt, Y_opt,
                             H, M, N, A_small, B_small, C_small,
                             A, B, C, D, freqs, G_cache)

        # Project back to exact balance
        X_proj, Y_proj, sig_proj = project_to_exact_balance(X_opt, Y_opt, H)

        proj = evaluate_point(f"Projected nu={nu_val:.0e}", X_proj, Y_proj,
                              H, M, N, A_small, B_small, C_small,
                              A, B, C, D, freqs, G_cache)

        # Distances
        dist_opt_bt = np.linalg.norm(opt['A_r'] - bt['A_r'], 'fro')
        dist_proj_opt = np.linalg.norm(proj['A_r'] - opt['A_r'], 'fro')
        dist_proj_bt = np.linalg.norm(proj['A_r'] - bt['A_r'], 'fro')

        print(f"\n--- nu = {nu_val:.0e}, delta = 2.0 ---")
        print(f"{'Point':>22} {'Margin':>8} {'Peak TF':>10} {'TF ratio':>9} "
              f"{'f_small':>10} {'f_biorth':>10} {'f_diag_P':>10} {'Stable':>7}")
        print("-" * 100)

        for p in [bt, opt, proj]:
            tf_ratio = p['peak_tf'] / bt_peak if p['stable'] else float('inf')
            print(f"{p['label']:>22} {p['margin']:8.4f} "
                  f"{p['peak_tf']:10.4e} {tf_ratio:9.4f} "
                  f"{p['f_small']:10.2e} {p['f_biorth']:10.2e} "
                  f"{p['f_diag_P']:10.2e} {str(p['stable']):>7}")

        print(f"\n  Distances in A_r space:")
        print(f"    ||A_r(opt) - A_r(BT)||    = {dist_opt_bt:.4e}")
        print(f"    ||A_r(proj) - A_r(opt)||   = {dist_proj_opt:.4e}")
        print(f"    ||A_r(proj) - A_r(BT)||    = {dist_proj_bt:.4e}")

        print(f"\n  Projected subspace HSVs: {sig_proj}")

        # Key comparison: does projection preserve or destroy the gains?
        if opt['stable'] and proj['stable']:
            margin_retained = (proj['margin'] - bt['margin']) / max(opt['margin'] - bt['margin'], 1e-30) * 100
            tf_change_opt = (opt['peak_tf'] - bt['peak_tf']) / bt['peak_tf'] * 100
            tf_change_proj = (proj['peak_tf'] - bt['peak_tf']) / bt['peak_tf'] * 100
            print(f"\n  Margin gain retained after projection: {margin_retained:.1f}%")
            print(f"  TF change: optimizer {tf_change_opt:+.1f}%, projected {tf_change_proj:+.1f}%")
        elif opt['stable'] and not proj['stable']:
            print(f"\n  *** Projection DESTROYED stability ***")
        elif not opt['stable']:
            print(f"\n  Optimizer not stable, skip comparison.")


# ============================================================================
# MAIN
# ============================================================================

print("PROJECTION EXPERIMENT")
print("Method: take optimizer's (X*, Y*), apply BT SVD within its subspace,")
print("check if gains survive exact balancing.")

run_projection_experiment(
    "Case 1: eps=0.005, c=(2,1)",
    eps=0.005, c1=2.0, c2=1.0, kk=8, rr=5,
    nu_values=[1e-10, 1e-6, 1.0],
)

run_projection_experiment(
    "Case 2: eps=0.002, c=(2,1)",
    eps=0.002, c1=2.0, c2=1.0, kk=8, rr=5,
    nu_values=[1e-10, 1e-6, 1.0],
)

# Also test k=10 where the gains were larger
run_projection_experiment(
    "Case 3: eps=0.005, c=(2,1), k=10",
    eps=0.005, c1=2.0, c2=1.0, kk=10, rr=5,
    nu_values=[1e-10, 1e-6, 1.0],
)

print("\n" + "=" * 110)
print("PROJECTION EXPERIMENT COMPLETE")
print("=" * 110)
