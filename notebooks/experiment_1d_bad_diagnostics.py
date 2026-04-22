"""
Diagnose the bad 1D cases: does the optimizer stay BT-balanced (and just
pick a worse subspace) or does it violate BT structure?

For each chosen 1D unfavorable case, compute the subspace-invariant
balance diagnostics on three points: BT/SVD, optimizer, projected
(rebalanced within optimizer's subspace).

Run with: python notebooks/experiment_1d_bad_diagnostics.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np

from src.lr_adi import run_strategy
from src.utils import truncate_factor
from src.rom import transfer_function_error
from src_small.convdiff_1d_problem import build_convdiff_1d_problem
from src_small.penalty_small import build_small_bt_warm_start_from_adi
from src_small.stability_experiment import optimize_XY_stability
from src_small.balance_diagnostics import compute_balance_diagnostics


freqs = np.logspace(-1, 3, 200)


def build_bt(A, B, C, Z_P, Z_Q, kk, rr):
    Z_P_t = truncate_factor(Z_P, k=kk)
    Z_Q_t = truncate_factor(Z_Q, k=kk)
    H = Z_Q_t.T @ Z_P_t
    U_H, sig_H, VT_H = np.linalg.svd(H, full_matrices=False)
    r_use = min(rr, int(np.sum(sig_H > sig_H[0] * 1e-14)))
    sig_isq = 1.0 / np.sqrt(sig_H[:r_use])
    V_r = Z_P_t @ (VT_H[:r_use, :].T * sig_isq)
    W_r = Z_Q_t @ (U_H[:, :r_use] * sig_isq)
    A_r = W_r.T @ (A @ V_r)
    B_r = W_r.T @ B
    C_r = C @ V_r
    eig = np.linalg.eigvals(A_r)
    return {'A_r': A_r, 'B_r': B_r, 'C_r': C_r, 'V': V_r, 'W': W_r,
            'margin': float(-max(eig.real)),
            'stable': bool(all(eig.real < 0)),
            'Z_P': Z_P_t, 'Z_Q': Z_Q_t}


def project_exact(X_opt, Y_opt, H):
    """Rebalance (X, Y) within their own subspace via internal SVD."""
    H_sub = X_opt.T @ H @ Y_opt
    P_s, sig_s, QT_s = np.linalg.svd(H_sub, full_matrices=False)
    isq = 1.0 / np.sqrt(sig_s)
    X_p = X_opt @ P_s * isq
    Y_p = Y_opt @ QT_s.T * isq
    return X_p, Y_p


cases = [
    {'label': 'eps=0.005, c=2.0, k=10, r=5, delta=2',
     'eps': 0.005, 'c': 2.0, 'kk': 10, 'rr': 5, 'delta': 2.0},
    {'label': 'eps=0.005, c=2.0, k=10, r=5, delta=0.5',
     'eps': 0.005, 'c': 2.0, 'kk': 10, 'rr': 5, 'delta': 0.5},
    {'label': 'eps=0.01,  c=1.0, k=6,  r=5, delta=2',
     'eps': 0.01,  'c': 1.0, 'kk': 6,  'rr': 5, 'delta': 2.0},
    {'label': 'eps=0.005, c=2.0, k=6,  r=5, delta=2',
     'eps': 0.005, 'c': 2.0, 'kk': 6,  'rr': 5, 'delta': 2.0},
]

print("1D bad-case balance diagnostics")
print("=" * 110)

for case in cases:
    print(f"\n--- {case['label']} ---")

    A, B, C, _ = build_convdiff_1d_problem(grid_size=100, epsilon=case['eps'], c=case['c'])
    D = np.zeros((C.shape[0], B.shape[1]))

    adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)

    kk, rr = case['kk'], case['rr']
    bt = build_bt(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr)

    # TF baseline
    err_bt, G_cache = transfer_function_error(A, B, C, D, bt['A_r'],
                                                bt['B_r'], bt['C_r'], D, freqs)
    bt_peak = np.max(err_bt)

    # Run optimizer
    R0, S0, X0, Y0 = build_small_bt_warm_start_from_adi(
        adi_P['Z'], adi_Q['Z'], k_P=kk, k_Q=kk, r=rr
    )
    H = S0.T @ R0
    res = optimize_XY_stability(R0, S0, A, B, C, X0.copy(), Y0.copy(),
                                  mu=1.0, nu=1.0, delta=case['delta'],
                                  maxiter=500)
    X_opt, Y_opt = res['X'], res['Y']
    err_opt, _ = transfer_function_error(A, B, C, D, res['A_r'],
                                           res['B_r'], res['C_r'], D,
                                           freqs, G_cache)
    opt_peak = np.max(err_opt)

    # Projected point
    X_proj, Y_proj = project_exact(X_opt, Y_opt, H)
    U_proj = R0 @ Y_proj
    W_proj = S0 @ X_proj
    A_r_proj = X_proj.T @ (S0.T @ (A @ R0)) @ Y_proj
    B_r_proj = X_proj.T @ (S0.T @ B)
    C_r_proj = (C @ R0) @ Y_proj
    err_proj, _ = transfer_function_error(A, B, C, D, A_r_proj, B_r_proj,
                                            C_r_proj, D, freqs, G_cache)
    proj_peak = np.max(err_proj)
    proj_eig = np.linalg.eigvals(A_r_proj)
    proj_margin = -max(proj_eig.real)

    # n-dimensional U, W for each point
    U_bt, W_bt = bt['V'], bt['W']
    U_opt_n = R0 @ Y_opt
    W_opt_n = S0 @ X_opt

    # Diagnostics
    d_bt = compute_balance_diagnostics(U_bt, W_bt, R0, S0)
    d_opt = compute_balance_diagnostics(U_opt_n, W_opt_n, R0, S0)
    d_proj = compute_balance_diagnostics(U_proj, W_proj, R0, S0)

    print(f"  BT:       margin={bt['margin']:.4f}, peak TF={bt_peak:.4e}, TF ratio=1.00")
    print(f"  Optimizer: margin={res['stability_margin']:.4f}, peak TF={opt_peak:.4e}, "
          f"TF ratio={opt_peak/bt_peak:.2f}")
    print(f"  Projected: margin={proj_margin:.4f}, peak TF={proj_peak:.4e}, "
          f"TF ratio={proj_peak/bt_peak:.2f}")

    print(f"\n  Balance diagnostics (subspace-invariant):")
    header = f"    {'point':>10} {'||WtU-I||':>12} {'diag_P_rel':>12} "
    header += f"{'diag_Q_rel':>12} {'match_rel':>12}"
    print(header)
    print('    ' + '-' * (len(header) - 4))
    for label, d in [('BT', d_bt), ('Optimizer', d_opt), ('Projected', d_proj)]:
        print(f"    {label:>10} {d['biorth']:12.2e} "
              f"{d['diag_P_rel']:12.4f} {d['diag_Q_rel']:12.4f} "
              f"{d['match_rel']:12.4f}")

    # Distance between optimizer and BT in A_r space
    dist_opt_bt = np.linalg.norm(res['A_r'] - bt['A_r'], 'fro')
    dist_proj_bt = np.linalg.norm(A_r_proj - bt['A_r'], 'fro')

    print(f"\n  ||A_r(opt)  - A_r(BT)||_F = {dist_opt_bt:.4e}")
    print(f"  ||A_r(proj) - A_r(BT)||_F = {dist_proj_bt:.4e}")

    # Interpret
    structural_violation = max(d_opt['biorth'], d_opt['diag_P_rel'],
                                 d_opt['diag_Q_rel'], d_opt['match_rel'])
    gain_retained = (proj_peak / bt_peak) / (opt_peak / bt_peak)

    if structural_violation < 0.05:
        print(f"\n  Interpretation: Optimizer stayed essentially BT-balanced "
              f"(max violation = {structural_violation:.3f})."
              f"\n  The TF degradation comes from picking a DIFFERENT balanced subspace, "
              f"not from violating BT structure.")
    else:
        print(f"\n  Interpretation: Optimizer partially violated BT structure "
              f"(max violation = {structural_violation:.3f}).")
        if gain_retained >= 0.98:
            print(f"  But projection back to exact balance preserves the TF "
                  f"(ratio {gain_retained:.2f}), so the subspace is what matters.")
        else:
            print(f"  Projection changes TF by factor {gain_retained:.2f}, "
                  f"so structural violation contributes too.")

print("\n" + "=" * 110)
print("DONE")
