"""
V2 Milestone 0: feasibility study on gyroscopic second-order systems.

Part A (pre-check):
  For PGG baseline, sweep Omega and report:
    - alpha(A_r^FO)        = max Re lambda(A_r^FO)   (true spectral abscissa)
    - lambda_max(sym(A_r^FO))                          (V1's stability proxy)
    - min modal damping ratio                          (extra modal quantity)
  Check if Omega changes the dynamics while leaving the V1 proxy nearly fixed.

Part B (feasibility sweep):
  For each Omega > 0, run V1's small-space optimizer over a delta sweep.
  Check whether V1's code finds ROMs that beat PGG on both margin and TF error.

Run: python notebooks/experiment_so_v2_milestone0.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg as la

from src.rom import transfer_function_error

from src_small.gyroscopic_wave_1d_problem import build_gyroscopic_wave_1d_problem
from src_small.so_stability_experiment import (
    compute_position_gramian, pgg_basis, build_reduced_so,
    companion_so, structural_residuals, optimize_Yq_SO,
)


freqs = np.logspace(-1, 3, 150)


def companion_so_with_gyro(M_r, D_r, K_r, G_r):
    """Companion with effective damping D_r + G_r."""
    r = M_r.shape[0]
    A_fo = np.zeros((2 * r, 2 * r))
    A_fo[:r, r:] = np.eye(r)
    A_fo[r:, :r] = -la.solve(M_r, K_r)
    A_fo[r:, r:] = -la.solve(M_r, D_r + G_r)
    return A_fo


def build_fo_rom(M_r, D_r, K_r, G_r, B_r, C_r):
    r = M_r.shape[0]
    A_fo = companion_so_with_gyro(M_r, D_r, K_r, G_r)
    B_fo = np.vstack([np.zeros((r, B_r.shape[1])), la.solve(M_r, B_r)])
    C_fo = np.hstack([C_r, np.zeros((C_r.shape[0], r))])
    return A_fo, B_fo, C_fo


def modal_damping_ratio(A_fo):
    """Compute minimum modal damping ratio of A_fo.

    For complex eigenvalue lambda = sigma + i omega,
      zeta = -sigma / sqrt(sigma^2 + omega^2)
    Returns min zeta over all modes (real eigenvalues excluded).
    """
    eigs = np.linalg.eigvals(A_fo)
    complex_eigs = eigs[np.abs(eigs.imag) > 1e-12]
    if len(complex_eigs) == 0:
        return float('nan')
    sig = complex_eigs.real
    om = complex_eigs.imag
    zeta = -sig / np.sqrt(sig ** 2 + om ** 2)
    return float(np.min(zeta))


# ============================================================================
# Pre-check: PGG dynamics vs Omega
# ============================================================================

print("=" * 90)
print("PART A: PRE-CHECK  —  is V1 sym-penalty sensitive to gyroscopic coupling?")
print("=" * 90)

r_p = 5
Omega_values = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]

# Collect PGG data vs Omega
precheck = []
print(f"\n{'Omega':>6} {'alpha(A_fo)':>14} {'max eig(sym)':>15} "
      f"{'min zeta':>10} {'PGG margin':>12} {'PGG TF':>12}")
print('-' * 80)

for Om in Omega_values:
    M, D, K, G, B, C, _ = build_gyroscopic_wave_1d_problem(
        grid_size=100, c=1.0, d=0.1, Omega=Om
    )
    # Combine D + G for the Gramian and the stability analysis
    D_eff = (D + G).tocsc()
    n = M.shape[0]
    D_full_io = np.zeros((C.shape[0], B.shape[1]))

    # Position Gramian using D_eff as the effective damping in the companion
    R_q, P_pp, info = compute_position_gramian(M, D_eff, K, B, verify=False)
    Y_PGG, _ = pgg_basis(R_q, P_pp, r_p)
    U_PGG = R_q @ Y_PGG

    M_r = U_PGG.T @ (M.toarray() @ U_PGG)
    D_r = U_PGG.T @ (D.toarray() @ U_PGG)
    K_r = U_PGG.T @ (K.toarray() @ U_PGG)
    G_r = U_PGG.T @ (G.toarray() @ U_PGG)
    B_r = U_PGG.T @ B
    C_r = C @ U_PGG

    A_fo = companion_so_with_gyro(M_r, D_r, K_r, G_r)
    alpha = float(max(np.linalg.eigvals(A_fo).real))
    max_sym = float(la.eigvalsh(0.5 * (A_fo + A_fo.T)).max())
    zeta_min = modal_damping_ratio(A_fo)

    # TF error of PGG
    Md, Dd, Kd, Gd = M.toarray(), D.toarray(), K.toarray(), G.toarray()
    hat_A_full = np.block([[np.zeros((n, n)), np.eye(n)],
                             [-Kd, -(Dd + Gd)]])
    hat_B_full = np.vstack([np.zeros((n, B.shape[1])), B])
    hat_C_full = np.hstack([C, np.zeros((C.shape[0], n))])
    A_fo_rom, B_fo_rom, C_fo_rom = build_fo_rom(M_r, D_r, K_r, G_r, B_r, C_r)
    err_PGG, _ = transfer_function_error(
        hat_A_full, hat_B_full, hat_C_full, D_full_io,
        A_fo_rom, B_fo_rom, C_fo_rom, D_full_io, freqs,
    )
    tf_PGG = float(np.max(err_PGG))

    precheck.append({
        'Omega': Om, 'alpha': alpha, 'max_sym': max_sym,
        'min_zeta': zeta_min, 'margin': -alpha,
        'tf_PGG': tf_PGG,
    })
    print(f"{Om:6.1f} {alpha:14.4e} {max_sym:15.4e} "
          f"{zeta_min:10.4f} {-alpha:12.4f} {tf_PGG:12.4e}")


# Pre-check interpretation
print("\nPre-check interpretation:")
sym_range = (max(p['max_sym'] for p in precheck)
              - min(p['max_sym'] for p in precheck))
alpha_range = (max(p['alpha'] for p in precheck)
                - min(p['alpha'] for p in precheck))
zeta_range = (max(p['min_zeta'] for p in precheck if not np.isnan(p['min_zeta']))
               - min(p['min_zeta'] for p in precheck
                     if not np.isnan(p['min_zeta'])))

sym_rel = abs(sym_range) / max(abs(precheck[0]['max_sym']), 1e-30)
print(f"  max_sym varies over Omega: range = {sym_range:.3e} "
      f"(relative to Omega=0: {sym_rel:.2%})")
print(f"  alpha varies over Omega:   range = {alpha_range:.3e}")
print(f"  min_zeta varies over Omega: range = {zeta_range:.3e}")

if sym_rel < 0.05 and abs(zeta_range) > 0.01:
    print("  ==> V1 sym-penalty is NEARLY BLIND to gyroscopic coupling.")
    print("      Real dynamics change (zeta varies) but V1's proxy barely moves.")
elif sym_rel > 0.1:
    print("  ==> V1 sym-penalty does respond to gyroscopic coupling (may be useful).")
else:
    print("  ==> Intermediate - inconclusive from pre-check alone.")


# Pre-check plot
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
Oms = [p['Omega'] for p in precheck]
axes[0].plot(Oms, [-p['alpha'] for p in precheck], 'o-', color='tab:blue')
axes[0].set_xlabel(r'$\Omega$')
axes[0].set_ylabel(r'margin $= -\alpha(A_r^{FO})$')
axes[0].set_title('True spectral margin')
axes[0].grid(True, alpha=0.3)

axes[1].plot(Oms, [p['max_sym'] for p in precheck], 'o-', color='tab:red')
axes[1].set_xlabel(r'$\Omega$')
axes[1].set_ylabel(r'$\lambda_{\max}(\mathrm{sym}(A_r^{FO}))$')
axes[1].set_title('V1 stability proxy')
axes[1].grid(True, alpha=0.3)

axes[2].plot(Oms, [p['min_zeta'] for p in precheck], 'o-', color='tab:green')
axes[2].set_xlabel(r'$\Omega$')
axes[2].set_ylabel('min modal damping ratio')
axes[2].set_title('Min modal damping ratio')
axes[2].grid(True, alpha=0.3)

plt.suptitle('Part A pre-check: PGG dynamics vs gyroscopic strength', y=1.02)
plt.tight_layout()
plt.savefig('notebooks/so_v2_precheck.png', dpi=110, bbox_inches='tight')
plt.close(fig)
print("\nPre-check plot saved: notebooks/so_v2_precheck.png")


# ============================================================================
# Part B: Milestone 0 feasibility sweep
# ============================================================================

print("\n" + "=" * 90)
print("PART B: MILESTONE 0  —  (Omega, delta) feasibility sweep")
print("=" * 90)

Omegas_sweep = [0.0, 1.0, 5.0, 20.0]
deltas_sweep = [0, 1, 10, 100, 1000]

print(f"\n{'Omega':>6} {'delta':>6} {'PGG_margin':>10} {'pen_margin':>10} "
      f"{'gain%':>7} {'PGG_TF':>10} {'pen_TF':>10} {'TF_ratio':>9} "
      f"{'rho':>8} {'G_skew':>9}")
print('-' * 100)

results = []
for Om in Omegas_sweep:
    M, D, K, G, B, C, _ = build_gyroscopic_wave_1d_problem(
        grid_size=100, c=1.0, d=0.1, Omega=Om
    )
    D_eff = (D + G).tocsc()
    n = M.shape[0]
    D_full_io = np.zeros((C.shape[0], B.shape[1]))

    R_q, P_pp, _ = compute_position_gramian(M, D_eff, K, B, verify=False)
    Y_PGG, _ = pgg_basis(R_q, P_pp, r_p)
    U_PGG = R_q @ Y_PGG

    M_r = U_PGG.T @ (M.toarray() @ U_PGG)
    D_r = U_PGG.T @ (D.toarray() @ U_PGG)
    K_r = U_PGG.T @ (K.toarray() @ U_PGG)
    G_r = U_PGG.T @ (G.toarray() @ U_PGG)
    B_r = U_PGG.T @ B
    C_r = C @ U_PGG

    A_fo_PGG = companion_so_with_gyro(M_r, D_r, K_r, G_r)
    margin_PGG = -float(max(np.linalg.eigvals(A_fo_PGG).real))

    Md, Dd, Kd, Gd = M.toarray(), D.toarray(), K.toarray(), G.toarray()
    hat_A_full = np.block([[np.zeros((n, n)), np.eye(n)],
                             [-Kd, -(Dd + Gd)]])
    hat_B_full = np.vstack([np.zeros((n, B.shape[1])), B])
    hat_C_full = np.hstack([C, np.zeros((C.shape[0], n))])
    A_fo_rom_PGG, B_fo_rom_PGG, C_fo_rom_PGG = build_fo_rom(
        M_r, D_r, K_r, G_r, B_r, C_r
    )
    err_PGG, G_cache = transfer_function_error(
        hat_A_full, hat_B_full, hat_C_full, D_full_io,
        A_fo_rom_PGG, B_fo_rom_PGG, C_fo_rom_PGG, D_full_io, freqs,
    )
    tf_PGG = float(np.max(err_PGG))

    for delta in deltas_sweep:
        # V1's optimizer: uses D_eff = D + G as the "D" block in companion
        res = optimize_Yq_SO(R_q, M, D_eff, K, Y_PGG.copy(),
                               mu=1.0, nu=1.0, delta=delta, maxiter=2000)
        U_opt = res['U_q']
        M_rp = U_opt.T @ (Md @ U_opt)
        D_rp = U_opt.T @ (Dd @ U_opt)
        K_rp = U_opt.T @ (Kd @ U_opt)
        G_rp = U_opt.T @ (Gd @ U_opt)
        B_rp = U_opt.T @ B
        C_rp = C @ U_opt
        A_fo_opt = companion_so_with_gyro(M_rp, D_rp, K_rp, G_rp)
        margin_opt = -float(max(np.linalg.eigvals(A_fo_opt).real))

        A_fo_rom, B_fo_rom, C_fo_rom = build_fo_rom(
            M_rp, D_rp, K_rp, G_rp, B_rp, C_rp
        )
        err_opt, _ = transfer_function_error(
            hat_A_full, hat_B_full, hat_C_full, D_full_io,
            A_fo_rom, B_fo_rom, C_fo_rom, D_full_io, freqs, G_cache,
        )
        tf_opt = float(np.max(err_opt))
        ratio = tf_opt / tf_PGG
        gain = (margin_opt / margin_PGG - 1) * 100 if margin_PGG > 0 else float('nan')

        rho1, rho2 = structural_residuals(A_fo_opt, r_p)
        rho_total = rho1 + rho2
        G_skew_err = float(la.norm(G_rp + G_rp.T, 'fro'))

        results.append({
            'Omega': Om, 'delta': delta, 'margin_PGG': margin_PGG,
            'margin_opt': margin_opt, 'gain_pct': gain,
            'tf_PGG': tf_PGG, 'tf_opt': tf_opt, 'tf_ratio': ratio,
            'rho_total': rho_total, 'G_skew_err': G_skew_err,
        })
        print(f"{Om:6.1f} {delta:6.1f} {margin_PGG:10.4f} {margin_opt:10.4f} "
              f"{gain:+6.0f}% {tf_PGG:10.3e} {tf_opt:10.3e} {ratio:9.2f} "
              f"{rho_total:8.1e} {G_skew_err:9.1e}")


# ============================================================================
# Interpretation
# ============================================================================

print("\n" + "=" * 90)
print("INTERPRETATION")
print("=" * 90)

# Count favorable points (margin gain >= 10%, TF ratio <= 1.2, structure preserved)
favorable = [r for r in results
              if r['gain_pct'] >= 10 and r['tf_ratio'] <= 1.2
              and r['rho_total'] < 1e-9 and r['Omega'] > 0]

moderate = [r for r in results
             if r['gain_pct'] >= 5 and r['tf_ratio'] <= 1.5
             and r['rho_total'] < 1e-9 and r['Omega'] > 0]

print(f"\nFavorable points (gain>=10%, TF<=1.2, structure preserved, Omega>0): "
      f"{len(favorable)}")
for r in favorable:
    print(f"  Omega={r['Omega']}, delta={r['delta']}: "
          f"gain {r['gain_pct']:+.1f}%, TF ratio {r['tf_ratio']:.2f}")

print(f"\nModerate tradeoff points (gain>=5%, TF<=1.5): {len(moderate)}")

# Honest interpretation
print("\n--- Honest interpretation ---")
if len(favorable) > 0:
    print("  V1 HAS leverage on gyroscopic systems.")
    print("  The small-space search finds improvements over PGG.")
    print("  V2 implementation is warranted.")
elif sym_rel < 0.05 and abs(zeta_range) > 0.01:
    print("  V1 has NO leverage on these tests, but pre-check shows V1's sym-proxy")
    print("  is nearly blind to the gyroscopic coupling that changes real dynamics.")
    print("  => Negative V1 result is due to wrong stability penalty, not the problem class.")
    print("  V2 should redesign the stability penalty (use alpha(A_fo) directly).")
else:
    print("  V1 has no leverage and pre-check is inconclusive.")
    print("  V2 should investigate both the penalty and the Gramian formulation.")


# ============================================================================
# Summary plot
# ============================================================================

fig, ax = plt.subplots(figsize=(9, 5.5))
for Om in Omegas_sweep:
    if Om == 0:
        continue
    rows = [r for r in results if r['Omega'] == Om]
    margins = [r['margin_opt'] for r in rows]
    ratios = [r['tf_ratio'] for r in rows]
    ax.plot(margins, ratios, 'o-', markersize=7, label=f'Ω={Om}')
    # Mark PGG baseline
    ax.plot([rows[0]['margin_PGG']], [1.0], 's', markersize=10,
             markerfacecolor='none', markeredgewidth=2)

ax.axhline(1.0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax.axhline(1.2, color='green', linestyle=':', linewidth=1, alpha=0.5,
           label='favorable cutoff')
ax.set_yscale('log')
ax.set_xlabel('Stability margin')
ax.set_ylabel('TF ratio vs PGG (log)')
ax.set_title('V2 Milestone 0: Pareto per Ω (solid PGG baseline)')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, which='both')
plt.tight_layout()
plt.savefig('notebooks/so_v2_milestone0_pareto.png', dpi=110,
             bbox_inches='tight')
plt.close(fig)
print("\nFeasibility plot saved: notebooks/so_v2_milestone0_pareto.png")

print("\nDONE")
