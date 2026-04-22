"""
V1 Milestone-1 verification on three benchmark regimes.

Runs:
  1. Build three 1D damped-wave benchmarks: proportional, localized, boundary-layer.
  2. Compute position Gramian and verify generalized-Lyapunov residual.
  3. FO-BT baseline - show structure is destroyed (rho1, rho2 large).
  4. PGG baseline - structure preserved at machine precision.
  5. Gradient FD check for the V1 objective.
  6. Sanity: V1 at nu=0 reproduces PGG exactly.
  7. Pareto sweep over delta for each regime.
  8. Plot.

Run: python notebooks/experiment_so_v1_verify.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg as la

from src.rom import transfer_function_error

from src_small.damped_wave_1d_problem import build_damped_wave_1d_problem
from src_small.so_stability_experiment import (
    compute_position_gramian, pgg_basis, build_reduced_so,
    companion_so, structural_residuals,
    check_gradients_fd, optimize_Yq_SO,
)


freqs = np.logspace(-1, 3, 150)


def build_firstorder_rom(M_r, D_r, K_r, B_r, C_r):
    r = M_r.shape[0]
    A_fo = np.zeros((2 * r, 2 * r))
    A_fo[:r, r:] = np.eye(r)
    A_fo[r:, :r] = -la.solve(M_r, K_r)
    A_fo[r:, r:] = -la.solve(M_r, D_r)
    B_fo = np.vstack([np.zeros((r, B_r.shape[1])), la.solve(M_r, B_r)])
    C_fo = np.hstack([C_r, np.zeros((C_r.shape[0], r))])
    return A_fo, B_fo, C_fo


def run_regime(label, M, D, K, B, C, r_p=5, delta_values=None, verbose=True):
    """Evaluate FO-BT, PGG, and V1-optimized on one benchmark instance."""
    if delta_values is None:
        delta_values = [0, 10, 100, 500, 1000]

    n = M.shape[0]
    Md, Dd, Kd = M.toarray(), D.toarray(), K.toarray()
    Bd, Cd = np.asarray(B), np.asarray(C)

    hat_A = np.block([[np.zeros((n, n)), np.eye(n)], [-Kd, -Dd]])
    hat_B = np.vstack([np.zeros((n, Bd.shape[1])), Bd])
    hat_C = np.hstack([Cd, np.zeros((Cd.shape[0], n))])
    D_full = np.zeros((Cd.shape[0], Bd.shape[1]))

    # Position Gramian
    R_q, P_pp, info = compute_position_gramian(M, D, K, B, verify=True)

    if verbose:
        print(f"\n{'=' * 90}")
        print(f"Regime: {label}   (n={n}, k_q={info['k_q']}, r_p={r_p})")
        print(f"{'=' * 90}")
        print(f"  Gen-Lyap rel residual: {info['gen_lyap_rel_residual']:.2e}")
        print(f"  Top 5 P_pp eigvals: {info['eigvals_all'][:5]}")

    # FO-BT baseline (via dense Lyapunov, same size)
    tP = la.solve_continuous_lyapunov(hat_A, -(hat_B @ hat_B.T))
    tQ = la.solve_continuous_lyapunov(hat_A.T, -(hat_C.T @ hat_C))
    tP = 0.5 * (tP + tP.T); tQ = 0.5 * (tQ + tQ.T)
    eigvalsP, eigvecsP = la.eigh(tP); eigvalsP = np.maximum(eigvalsP, 0)
    ord_P = np.argsort(-eigvalsP)
    Z_P = eigvecsP[:, ord_P] * np.sqrt(eigvalsP[ord_P])
    eigvalsQ, eigvecsQ = la.eigh(tQ); eigvalsQ = np.maximum(eigvalsQ, 0)
    ord_Q = np.argsort(-eigvalsQ)
    Z_Q = eigvecsQ[:, ord_Q] * np.sqrt(eigvalsQ[ord_Q])
    r = 2 * r_p
    H_mat = Z_Q.T @ Z_P
    U_H, sig_H, VT_H = la.svd(H_mat, full_matrices=False)
    sig_isq = 1.0 / np.sqrt(sig_H[:r])
    V_r = Z_P @ (VT_H[:r, :].T * sig_isq)
    W_r = Z_Q @ (U_H[:, :r] * sig_isq)
    A_BT = W_r.T @ hat_A @ V_r
    B_BT = W_r.T @ hat_B
    C_BT = hat_C @ V_r
    rho1_BT, rho2_BT = structural_residuals(A_BT, r_p)
    err_BT, G_cache = transfer_function_error(
        hat_A, hat_B, hat_C, D_full, A_BT, B_BT, C_BT, D_full, freqs
    )
    tf_BT = np.max(err_BT)
    eig_BT = np.linalg.eigvals(A_BT)
    margin_BT = -max(eig_BT.real)
    if verbose:
        print(f"\n  FO-BT:  rho1={rho1_BT:.3e}, rho2={rho2_BT:.3e}, "
              f"margin={margin_BT:.4f}, TF={tf_BT:.3e}")

    # PGG baseline
    Y_PGG, _ = pgg_basis(R_q, P_pp, r_p)
    U_PGG = R_q @ Y_PGG
    M_r, Dr, K_r, Br, Cr = build_reduced_so(M, D, K, B, C, U_PGG)
    A_PGG = companion_so(M_r, Dr, K_r)
    rho1_PGG, rho2_PGG = structural_residuals(A_PGG, r_p)
    afR, bfR, cfR = build_firstorder_rom(M_r, Dr, K_r, Br, Cr)
    err_PGG, _ = transfer_function_error(
        hat_A, hat_B, hat_C, D_full, afR, bfR, cfR, D_full, freqs, G_cache
    )
    tf_PGG = np.max(err_PGG)
    eig_PGG = np.linalg.eigvals(A_PGG)
    margin_PGG = -max(eig_PGG.real)
    if verbose:
        print(f"  PGG:    rho1={rho1_PGG:.3e}, rho2={rho2_PGG:.3e}, "
              f"margin={margin_PGG:.4f}, TF={tf_PGG:.3e}")

    # V1 sweep
    sweep = []
    if verbose:
        print(f"\n  V1 sweep (nu=1.0):")
        print(f"  {'delta':>6} {'margin':>8} {'gain%':>7} {'TF_ratio':>9} "
              f"{'rho1':>10} {'rho2':>10} {'M_sym':>10} {'K_sym':>10}")
        print('  ' + '-' * 80)
    for delta in delta_values:
        res = optimize_Yq_SO(R_q, M, D, K, Y_PGG.copy(),
                               mu=1.0, nu=1.0, delta=delta, maxiter=2000)
        _, _, _, Br_new, Cr_new = build_reduced_so(M, D, K, B, C, res['U_q'])
        af, bf, cf = build_firstorder_rom(res['M_r'], res['D_r'], res['K_r'],
                                              Br_new, Cr_new)
        err, _ = transfer_function_error(
            hat_A, hat_B, hat_C, D_full, af, bf, cf, D_full, freqs, G_cache
        )
        tf = float(np.max(err))
        ratio = tf / tf_PGG
        gain = (res['margin'] / margin_PGG - 1) * 100
        rho1, rho2 = structural_residuals(res['A_fo'], r_p)
        sweep.append({
            'delta': delta, 'margin': res['margin'], 'gain_pct': gain,
            'peak_tf': tf, 'tf_ratio': ratio, 'rho1': rho1, 'rho2': rho2,
            'M_sym_err': res['M_r_sym_err'], 'K_sym_err': res['K_r_sym_err'],
            'stable': res['stable'],
        })
        if verbose:
            print(f"  {delta:6.1f} {res['margin']:8.4f} {gain:+6.0f}% "
                  f"{ratio:9.2f} {rho1:10.2e} {rho2:10.2e} "
                  f"{res['M_r_sym_err']:10.2e} {res['K_r_sym_err']:10.2e}")

    return {
        'label': label,
        'R_q': R_q, 'Y_PGG': Y_PGG,
        'rho_BT': (rho1_BT, rho2_BT), 'tf_BT': tf_BT, 'margin_BT': margin_BT,
        'rho_PGG': (rho1_PGG, rho2_PGG), 'tf_PGG': tf_PGG,
        'margin_PGG': margin_PGG,
        'sweep': sweep,
    }


# ----------------------------------------------------------------
# Set up three regimes
# ----------------------------------------------------------------

r_p_used = 5

regimes = [
    {
        'label': 'Proportional damping (d = 0.1 * I)',
        'build': lambda: build_damped_wave_1d_problem(grid_size=100, c=1.0, d=0.1),
    },
    {
        'label': 'Non-proportional (localized damping near x=0.5)',
        'build': lambda: build_damped_wave_1d_problem(
            grid_size=100, c=1.0, d=0.5,
            damping_profile=lambda x: 1.0 + 3.0 * np.exp(-((x - 0.5) ** 2) / 0.02),
        ),
    },
    {
        'label': 'Boundary-layer damping (strong near x=0.15, x=0.85)',
        'build': lambda: build_damped_wave_1d_problem(
            grid_size=100, c=1.0, d=0.2,
            damping_profile=lambda x: 1.0 + 10.0 * (
                np.exp(-((x - 0.15) ** 2) / 0.002)
                + np.exp(-((x - 0.85) ** 2) / 0.002)
            ),
        ),
    },
]

# One-time gradient check on the first regime
print("Running Milestone-1 verification...\n")
M0, D0, K0, B0, C0, _ = regimes[0]['build']()
R_q0, P_pp0, _ = compute_position_gramian(M0, D0, K0, B0, verify=False)
Y_PGG0, _ = pgg_basis(R_q0, P_pp0, r_p_used)
rng = np.random.RandomState(0)
Y_test = Y_PGG0 + 0.01 * rng.randn(*Y_PGG0.shape)
rel_err, _, _ = check_gradients_fd(R_q0, M0, D0, K0, Y_test,
                                      mu=1.0, nu=1.0, delta=1.0, eps=1e-6)
print(f"Gradient FD check: rel err = {rel_err:.2e}  "
      f"{'[PASS]' if rel_err < 1e-4 else '[FAIL]'}")

# Sanity: V1 nu=0 reproduces PGG
res0 = optimize_Yq_SO(R_q0, M0, D0, K0, Y_PGG0.copy(),
                       mu=1.0, nu=0.0, delta=0.0, maxiter=200)
PGG_margin0 = None
M_r0, D_r0, K_r0, _, _ = build_reduced_so(M0, D0, K0, B0, C0, R_q0 @ Y_PGG0)
eig0 = np.linalg.eigvals(companion_so(M_r0, D_r0, K_r0))
PGG_margin0 = -max(eig0.real)
sanity_ok = abs(res0['margin'] - PGG_margin0) < 1e-6
print(f"Sanity (V1 nu=0 = PGG): margin diff = "
      f"{abs(res0['margin'] - PGG_margin0):.2e}  "
      f"{'[PASS]' if sanity_ok else '[FAIL]'}\n")

# Run the three regimes
results = []
for reg in regimes:
    M, D, K, B, C, _ = reg['build']()
    r = run_regime(reg['label'], M, D, K, B, C, r_p=r_p_used,
                     delta_values=[0, 10, 100, 500, 1000])
    results.append(r)


# ----------------------------------------------------------------
# Pareto plot
# ----------------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
for ax, r in zip(axes, results):
    margins = [s['margin'] for s in r['sweep']]
    ratios = [s['tf_ratio'] for s in r['sweep']]
    deltas = [s['delta'] for s in r['sweep']]

    ax.plot(margins, ratios, 'o-', color='tab:blue', markersize=7,
             label='V1 (δ-sweep)')
    ax.plot([r['margin_PGG']], [1.0], 's', color='tab:green', markersize=11,
             label=f'PGG (margin={r["margin_PGG"]:.3f})')
    for m, t, d in zip(margins, ratios, deltas):
        if d > 0:
            ax.annotate(f'δ={d}', (m, t), textcoords='offset points',
                         xytext=(4, 4), fontsize=7, color='tab:blue')

    ax.axhline(1.0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Stability margin')
    ax.set_title(r['label'], fontsize=10)
    ax.set_yscale('log')
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(True, alpha=0.3, which='both')

axes[0].set_ylabel('Peak TF error ratio vs PGG')
fig.suptitle(f'V1 on 1D damped wave, r_p = {r_p_used}', fontsize=13, y=1.03)
plt.tight_layout()
plt.savefig('notebooks/so_v1_pareto.png', dpi=110, bbox_inches='tight')
plt.close(fig)
print("\nPlot saved: notebooks/so_v1_pareto.png")


# ----------------------------------------------------------------
# Milestone summary
# ----------------------------------------------------------------

print("\n" + "=" * 90)
print("MILESTONE 1 SUMMARY")
print("=" * 90)

# (1)
print(f"  (1) Gradient FD check: {rel_err:.2e}  "
      f"{'[PASS]' if rel_err < 1e-4 else '[FAIL]'}")

# (2): FO-BT large, PGG small
all_ok2 = all(r['rho_BT'][0] > 1 and r['rho_BT'][1] > 1
                and r['rho_PGG'][0] < 1e-9 and r['rho_PGG'][1] < 1e-9
                for r in results)
print(f"  (2) Structural residuals (FO-BT >> 1, PGG ≈ 0 across all regimes): "
      f"{'[PASS]' if all_ok2 else '[FAIL]'}")

# (3): V1 nu=0 = PGG
print(f"  (3) V1(nu=0) reproduces PGG: "
      f"{'[PASS]' if sanity_ok else '[FAIL]'}")

# (4): any stable, structure-preserved, improved-margin ROM at TF ratio <= 2
favorable_points = []
for r in results:
    for s in r['sweep']:
        if (s['stable'] and s['gain_pct'] > 0 and s['tf_ratio'] <= 2.0
            and s['rho1'] < 1e-9 and s['rho2'] < 1e-9):
            favorable_points.append((r['label'], s))
c4 = len(favorable_points) > 0
print(f"  (4) Stable, structure-preserved, margin-improved ROM at TF ratio ≤ 2: "
      f"{len(favorable_points)} points  {'[PASS]' if c4 else '[FAIL]'}")

if favorable_points:
    print("\n  Favorable points:")
    for label, s in favorable_points:
        print(f"    {label}: delta={s['delta']}, gain={s['gain_pct']:+.1f}%, "
              f"TF ratio={s['tf_ratio']:.2f}")

print("\nDONE")
