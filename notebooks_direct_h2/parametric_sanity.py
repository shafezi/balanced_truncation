"""
Small sanity test: does the direct-H2 method behave better than the old
proxy method in a quick parametric sweep?

Not a full parametric ROM framework — just point-wise runs at multiple
epsilon values on 1D convection-diffusion, using a fixed global factor
space (same as the prior parametric milestone).

Compares BT, old proxy, direct-H2 at each epsilon INDEPENDENTLY.

Run: python notebooks_direct_h2/parametric_sanity.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt

from src.lr_adi import run_strategy
from src.utils import truncate_factor
from src.rom import build_rom_from_adi, transfer_function_error

from src_small.convdiff_1d_problem import build_convdiff_1d_problem
from src_small.penalty_small import build_small_bt_warm_start_from_adi
from src_small.stability_experiment import optimize_XY_stability

from src_direct_h2.h2_objective import compute_fom_tf, trapezoid_weights
from src_direct_h2.direct_optimizer import (
    optimize_direct_h2, bt_warm_start,
)


TF_FREQS = np.logspace(-1, 3, 100)


def h2_rel(A, B, C, A_r, B_r, C_r, G_cache):
    from scipy import linalg as la
    weights = trapezoid_weights(TF_FREQS)
    r = A_r.shape[0]
    I_r = np.eye(r)
    err_sq = 0.0
    fom_sq = 0.0
    for i, w in enumerate(TF_FREQS):
        s = 1j * w
        G_r_i = C_r @ la.solve(s * I_r - A_r, B_r)
        E = G_cache[i] - G_r_i
        err_sq += weights[i] * float(np.sum(np.real(E * np.conj(E))))
        fom_sq += weights[i] * float(np.sum(np.real(G_cache[i] * np.conj(G_cache[i]))))
    return err_sq / max(fom_sq, 1e-30)


eps_values = np.logspace(np.log10(0.001), np.log10(0.05), 5)
c = 2.0
kk, r = 10, 5

print("Parametric sanity check: 1D conv-diff, c=2.0, varying eps")
print("Point-wise (independent) comparisons at each eps:\n")
print(f"{'eps':>8} {'method':>12} {'margin':>8} {'peak TF':>10} "
      f"{'H2 rel':>10} {'stable':>7}")
print('-' * 65)

rows = []
for eps in eps_values:
    A, B, C, _ = build_convdiff_1d_problem(grid_size=100, epsilon=eps, c=c)
    D_full = np.zeros((C.shape[0], B.shape[1]))
    adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
    adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)
    if adi_P['rank_Z'] < kk or adi_Q['rank_Z'] < kk:
        continue

    R_f = truncate_factor(adi_P['Z'], k=kk)
    S_f = truncate_factor(adi_Q['Z'], k=kk)

    G_cache = compute_fom_tf(A, B, C, D_full, TF_FREQS)

    # BT baseline
    A_r_BT, B_r_BT, C_r_BT, _, _ = build_rom_from_adi(
        A, B, C, D_full, R_f, S_f, r)
    eig_BT = np.linalg.eigvals(A_r_BT)
    margin_BT = float(-max(eig_BT.real))
    err_BT, _ = transfer_function_error(
        A, B, C, D_full, A_r_BT, B_r_BT, C_r_BT, D_full, TF_FREQS, G_cache)
    peak_BT = float(np.max(err_BT))
    h2_BT = h2_rel(A, B, C, A_r_BT, B_r_BT, C_r_BT, G_cache)
    rows.append({
        'eps': eps, 'method': 'BT',
        'margin': margin_BT, 'peak_tf': peak_BT, 'h2_rel': h2_BT,
        'stable': True,
    })
    print(f"{eps:8.4f} {'BT':>12} {margin_BT:8.4f} {peak_BT:10.4e} "
          f"{h2_BT:10.4e} {'True':>7}")

    # Old proxy
    X0, Y0 = bt_warm_start(R_f, S_f, r)
    res_proxy = optimize_XY_stability(
        R_f, S_f, A, B, C, X0.copy(), Y0.copy(),
        mu=1.0, nu=1.0, delta=2.0, maxiter=500,
    )
    eig_P = np.linalg.eigvals(res_proxy['A_r'])
    margin_P = float(-max(eig_P.real))
    err_P, _ = transfer_function_error(
        A, B, C, D_full, res_proxy['A_r'], res_proxy['B_r'], res_proxy['C_r'],
        D_full, TF_FREQS, G_cache,
    )
    peak_P = float(np.max(err_P))
    h2_P = h2_rel(A, B, C, res_proxy['A_r'], res_proxy['B_r'], res_proxy['C_r'],
                   G_cache)
    rows.append({
        'eps': eps, 'method': 'proxy',
        'margin': margin_P, 'peak_tf': peak_P, 'h2_rel': h2_P,
        'stable': bool(all(eig_P.real < 0)),
    })
    print(f"{'':>8} {'old proxy':>12} {margin_P:8.4f} {peak_P:10.4e} "
          f"{h2_P:10.4e} {str(all(eig_P.real < 0)):>7}")

    # Direct-H2
    res_D = optimize_direct_h2(A, B, C, R_f, S_f, r, TF_FREQS,
                                kappa=1.0, delta=0.5, maxiter=500)
    margin_D = res_D['margin']
    err_D, _ = transfer_function_error(
        A, B, C, D_full, res_D['A_r'], res_D['B_r'], res_D['C_r'],
        D_full, TF_FREQS, G_cache,
    )
    peak_D = float(np.max(err_D))
    h2_D = h2_rel(A, B, C, res_D['A_r'], res_D['B_r'], res_D['C_r'], G_cache)
    rows.append({
        'eps': eps, 'method': 'direct-H2',
        'margin': margin_D, 'peak_tf': peak_D, 'h2_rel': h2_D,
        'stable': res_D['stable'],
    })
    print(f"{'':>8} {'direct-H2':>12} {margin_D:8.4f} {peak_D:10.4e} "
          f"{h2_D:10.4e} {str(res_D['stable']):>7}")
    print('')


# Plot
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for method in ['BT', 'proxy', 'direct-H2']:
    sub = [r for r in rows if r['method'] == method]
    axes[0].loglog([r['eps'] for r in sub], [r['peak_tf'] for r in sub],
                    'o-', label=method, markersize=8)
    axes[1].loglog([r['eps'] for r in sub], [r['h2_rel'] for r in sub],
                    'o-', label=method, markersize=8)
axes[0].set_xlabel(r'$\epsilon$')
axes[0].set_ylabel('peak TF error')
axes[0].set_title('Peak TF vs epsilon')
axes[0].grid(True, alpha=0.3, which='both')
axes[0].legend()
axes[1].set_xlabel(r'$\epsilon$')
axes[1].set_ylabel(r'H2 rel err$^2$')
axes[1].set_title('H2 relative error vs epsilon')
axes[1].grid(True, alpha=0.3, which='both')
axes[1].legend()
plt.tight_layout()
plt.savefig('notebooks_direct_h2/parametric_sanity.png', dpi=110,
             bbox_inches='tight')
plt.close(fig)
print("Plot saved: notebooks_direct_h2/parametric_sanity.png")
print("\nDONE")
