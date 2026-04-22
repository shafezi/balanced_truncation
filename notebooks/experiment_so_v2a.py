"""
V2a experiment: minimal penalty redesign test on gyroscopic benchmark.

Steps:
  1. FD gradient check for V2a objective.
  2. (Omega, delta) sweep comparing PGG vs V2a.
  3. Report: does V2a improve true margin? Does TF gain at Omega=1 persist?

Run: python notebooks/experiment_so_v2a.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg as la

from src.rom import transfer_function_error

from src_small.gyroscopic_wave_1d_problem import build_gyroscopic_wave_1d_problem
from src_small.so_stability_experiment import (
    compute_position_gramian, pgg_basis, structural_residuals,
)
from src_small.so_v2a_experiment import (
    companion_so_full, eval_fstab_v2a, check_gradients_v2a_fd,
    optimize_Yq_v2a,
)


freqs = np.logspace(-1, 3, 150)


def build_fo_rom(M_r, D_r, K_r, G_r, B_r, C_r):
    r = M_r.shape[0]
    A_fo = companion_so_full(M_r, D_r, K_r, G_r)
    B_fo = np.vstack([np.zeros((r, B_r.shape[1])), la.solve(M_r, B_r)])
    C_fo = np.hstack([C_r, np.zeros((C_r.shape[0], r))])
    return A_fo, B_fo, C_fo


# ============================================================================
# STEP 1: FD gradient check
# ============================================================================

print("=" * 90)
print("STEP 1: Finite-difference gradient check for V2a objective")
print("=" * 90)

M, D, K, G, B, C, _ = build_gyroscopic_wave_1d_problem(
    grid_size=100, c=1.0, d=0.1, Omega=1.0
)
n = M.shape[0]
D_eff = (D + G).tocsc()

R_q, P_pp, info = compute_position_gramian(M, D_eff, K, B, verify=False)
print(f"  k_q = {info['k_q']}")

r_p = 5
Y_PGG, _ = pgg_basis(R_q, P_pp, r_p)
rng = np.random.RandomState(0)
Y_test = Y_PGG + 0.01 * rng.randn(*Y_PGG.shape)

for delta_test in [0.01, 0.1, 1.0]:
    rel_err, g_an, g_fd = check_gradients_v2a_fd(
        R_q, M, D, K, G, Y_test, mu=1.0, nu=1.0, delta=delta_test,
    )
    print(f"  delta={delta_test}: rel error = {rel_err:.2e}  "
          f"{'[PASS]' if rel_err < 1e-4 else '[FAIL]'}")


# ============================================================================
# STEP 2: (Omega, delta) sweep
# ============================================================================

print("\n" + "=" * 90)
print("STEP 2: (Omega, delta) sweep — PGG vs V2a")
print("=" * 90)

Omegas = [0.0, 1.0, 2.0, 5.0, 10.0]
deltas = [0.0, 0.01, 0.05, 0.2, 1.0]

print(f"\n{'Omega':>6} {'delta':>6} {'alpha_PGG':>10} {'alpha_V2a':>10} "
      f"{'gain%':>7} {'TF_PGG':>10} {'TF_V2a':>10} {'TF_ratio':>9} "
      f"{'min_vtu':>9} {'rho':>8} {'G_skew':>9}")
print('-' * 110)

results = []
for Om in Omegas:
    M, D, K, G_mat, B, C, _ = build_gyroscopic_wave_1d_problem(
        grid_size=100, c=1.0, d=0.1, Omega=Om,
    )
    n = M.shape[0]
    Md, Dd, Kd, Gd = M.toarray(), D.toarray(), K.toarray(), G_mat.toarray()
    D_eff = (D + G_mat).tocsc()
    D_full_io = np.zeros((C.shape[0], B.shape[1]))

    # Full-system first-order form (for TF evaluation)
    hat_A_full = np.block([[np.zeros((n, n)), np.eye(n)],
                             [-Kd, -(Dd + Gd)]])
    hat_B_full = np.vstack([np.zeros((n, B.shape[1])), B])
    hat_C_full = np.hstack([C, np.zeros((C.shape[0], n))])

    # PGG baseline
    R_q, P_pp, _ = compute_position_gramian(M, D_eff, K, B, verify=False)
    Y_PGG, _ = pgg_basis(R_q, P_pp, r_p)
    U_PGG = R_q @ Y_PGG
    M_r = U_PGG.T @ (Md @ U_PGG)
    D_r = U_PGG.T @ (Dd @ U_PGG)
    K_r = U_PGG.T @ (Kd @ U_PGG)
    G_r = U_PGG.T @ (Gd @ U_PGG)
    B_r = U_PGG.T @ B
    C_r = C @ U_PGG
    A_fo_P = companion_so_full(M_r, D_r, K_r, G_r)
    eig_P = np.linalg.eigvals(A_fo_P)
    alpha_PGG = float(max(eig_P.real))
    margin_PGG = -alpha_PGG
    A_fo_rom, B_fo_rom, C_fo_rom = build_fo_rom(M_r, D_r, K_r, G_r, B_r, C_r)
    err_PGG, G_cache = transfer_function_error(
        hat_A_full, hat_B_full, hat_C_full, D_full_io,
        A_fo_rom, B_fo_rom, C_fo_rom, D_full_io, freqs,
    )
    tf_PGG = float(np.max(err_PGG))

    for delta in deltas:
        res = optimize_Yq_v2a(R_q, M, D, K, G_mat, Y_PGG.copy(),
                                mu=1.0, nu=1.0, delta=delta, maxiter=2000)

        U_opt = res['U_q']
        B_new = U_opt.T @ B
        C_new = C @ U_opt
        A_fo_rom2, B_fo_rom2, C_fo_rom2 = build_fo_rom(
            res['M_r'], res['D_r'], res['K_r'], res['G_r'], B_new, C_new,
        )
        err_opt, _ = transfer_function_error(
            hat_A_full, hat_B_full, hat_C_full, D_full_io,
            A_fo_rom2, B_fo_rom2, C_fo_rom2, D_full_io, freqs, G_cache,
        )
        tf_opt = float(np.max(err_opt))
        tf_ratio = tf_opt / tf_PGG
        alpha_opt = res['alpha']
        margin_opt = -alpha_opt
        gain = (margin_opt / margin_PGG - 1) * 100 if margin_PGG > 0 else float('nan')

        rho1, rho2 = structural_residuals(res['A_fo'], r_p)
        rho = rho1 + rho2
        G_skew_err = float(la.norm(res['G_r'] + res['G_r'].T, 'fro'))

        min_vtu = res['history']['min_vtu'][-1] if res['history']['min_vtu'] else float('nan')

        results.append({
            'Omega': Om, 'delta': delta,
            'alpha_PGG': alpha_PGG, 'alpha_V2a': alpha_opt,
            'margin_PGG': margin_PGG, 'margin_V2a': margin_opt,
            'gain_pct': gain,
            'tf_PGG': tf_PGG, 'tf_V2a': tf_opt, 'tf_ratio': tf_ratio,
            'rho_total': rho, 'G_skew_err': G_skew_err,
            'min_vtu': min_vtu,
            'stable': res['stable'],
        })
        print(f"{Om:6.1f} {delta:6.2f} {alpha_PGG:10.4e} {alpha_opt:10.4e} "
              f"{gain:+6.0f}% {tf_PGG:10.3e} {tf_opt:10.3e} {tf_ratio:9.2f} "
              f"{min_vtu:9.2e} {rho:8.1e} {G_skew_err:9.1e}")


# ============================================================================
# STEP 3: Honest interpretation
# ============================================================================

print("\n" + "=" * 90)
print("STEP 3: Interpretation")
print("=" * 90)

# Does V2a improve true margin at any (Omega, delta) with Omega > 0?
margin_improved = [r for r in results
                    if r['Omega'] > 0 and r['gain_pct'] > 5
                    and r['stable'] and r['rho_total'] < 1e-9]
tf_improved = [r for r in results
                if r['Omega'] > 0 and r['tf_ratio'] < 0.8
                and r['stable'] and r['rho_total'] < 1e-9]
both_improved = [r for r in results
                  if r['Omega'] > 0 and r['gain_pct'] > 5
                  and r['tf_ratio'] <= 1.2
                  and r['stable'] and r['rho_total'] < 1e-9]

print(f"\n  Points with margin gain >= 5%, Omega > 0, structure preserved: "
      f"{len(margin_improved)}")
for r in margin_improved:
    print(f"    Omega={r['Omega']}, delta={r['delta']}: gain {r['gain_pct']:+.1f}%, "
          f"TF ratio {r['tf_ratio']:.2f}")

print(f"\n  Points with TF ratio < 0.8, Omega > 0, structure preserved: "
      f"{len(tf_improved)}")
for r in tf_improved:
    print(f"    Omega={r['Omega']}, delta={r['delta']}: "
          f"gain {r['gain_pct']:+.1f}%, TF ratio {r['tf_ratio']:.2f}")

print(f"\n  Fully favorable points (gain >= 5%, TF ratio <= 1.2): "
      f"{len(both_improved)}")
for r in both_improved:
    print(f"    Omega={r['Omega']}, delta={r['delta']}: "
          f"gain {r['gain_pct']:+.1f}%, TF ratio {r['tf_ratio']:.2f}")

# Check that V1 TF gain at Omega=1 persists
om1_points = [r for r in results if r['Omega'] == 1.0]
om1_best_tf = min(om1_points, key=lambda r: r['tf_ratio']) if om1_points else None
print(f"\n  V1's TF-gain at Omega=1 (previously 0.37) persistence check:")
if om1_best_tf:
    print(f"    Best V2a at Omega=1: delta={om1_best_tf['delta']}, "
          f"margin gain={om1_best_tf['gain_pct']:+.1f}%, "
          f"TF ratio={om1_best_tf['tf_ratio']:.2f}")

# Eigenvalue conditioning
all_vtu = [r['min_vtu'] for r in results if not np.isnan(r['min_vtu'])]
print(f"\n  Eigenvalue conditioning:  min |v^T u| range = "
      f"[{min(all_vtu):.2e}, {max(all_vtu):.2e}]  "
      f"(values below 1e-6 indicate near-defective modes)")


# ============================================================================
# Pareto plot
# ============================================================================

fig, ax = plt.subplots(figsize=(9, 5.5))
for Om in Omegas:
    if Om == 0:
        continue
    rows = [r for r in results if r['Omega'] == Om]
    margins = [r['margin_V2a'] for r in rows]
    ratios = [r['tf_ratio'] for r in rows]
    ax.plot(margins, ratios, 'o-', markersize=7, label=f'Ω={Om}')
    ax.plot([rows[0]['margin_PGG']], [1.0], 's', markersize=10,
             markerfacecolor='none', markeredgewidth=2)
    for r in rows:
        ax.annotate(f"δ={r['delta']}", (r['margin_V2a'], r['tf_ratio']),
                     textcoords='offset points', xytext=(4, 4), fontsize=7)

ax.axhline(1.0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax.axhline(1.2, color='green', linestyle=':', linewidth=1, alpha=0.6,
           label='favorable cutoff')
ax.set_yscale('log')
ax.set_xlabel('Stability margin (V2a)')
ax.set_ylabel('TF ratio vs PGG (log)')
ax.set_title('V2a Pareto on gyroscopic damped wave (open squares = PGG)')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, which='both')
plt.tight_layout()
plt.savefig('notebooks/so_v2a_pareto.png', dpi=110, bbox_inches='tight')
plt.close(fig)
print("\nPareto plot saved: notebooks/so_v2a_pareto.png")

print("\nDONE")
