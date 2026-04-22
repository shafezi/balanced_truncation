"""
1D convection-diffusion sanity sweep.

Three parts:
  1. Fine delta sweep at the original (eps=0.005, c=2, k=10, r=5) case.
  2. Tiny-nu continuation at delta=2.
  3. Weak-margin regime search (higher convection, smaller k, etc.).

Run with: python notebooks/experiment_1d_sanity.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt

from src.lr_adi import run_strategy
from src.utils import truncate_factor
from src.rom import transfer_function_error
from src_small.convdiff_1d_problem import build_convdiff_1d_problem
from src_small.penalty_small import build_small_bt_warm_start_from_adi
from src_small.stability_experiment import optimize_XY_stability
from src_small.balance_diagnostics import compute_balance_diagnostics


freqs = np.logspace(-1, 3, 200)


def build_bt_rom(A, B, C, Z_P, Z_Q, kk, rr):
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
            'stable': bool(all(eig.real < 0))}


def run_penalized(A, B, C, Z_P, Z_Q, kk, rr, delta, nu=1.0):
    R0, S0, X0, Y0 = build_small_bt_warm_start_from_adi(Z_P, Z_Q, k_P=kk, k_Q=kk, r=rr)
    res = optimize_XY_stability(R0, S0, A, B, C, X0.copy(), Y0.copy(),
                                  mu=1.0, nu=nu, delta=delta, maxiter=500)
    return res, R0, S0


def one_run(A, B, C, adi_P, adi_Q, kk, rr, delta, nu=1.0, bt_peak=None):
    D = np.zeros((C.shape[0], B.shape[1]))
    bt = build_bt_rom(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr)
    if bt_peak is None:
        err_bt, _ = transfer_function_error(A, B, C, D, bt['A_r'],
                                              bt['B_r'], bt['C_r'], D, freqs)
        bt_peak = np.max(err_bt)

    res, R0, S0 = run_penalized(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr, delta, nu)
    err_pen, _ = transfer_function_error(A, B, C, D, res['A_r'],
                                          res['B_r'], res['C_r'], D, freqs)
    pen_peak = np.max(err_pen)
    ratio = pen_peak / bt_peak if bt['stable'] else float('inf')
    gain = (res['stability_margin'] / bt['margin'] - 1) * 100 if bt['margin'] > 0 else float('inf')

    diag = compute_balance_diagnostics(res['U'], res['W'], R0, S0)

    verdict = ('better' if (ratio <= 1.1 and gain > 5) else
               'worse' if ratio > 2 else
               'same' if (abs(gain) <= 3 and 0.95 <= ratio <= 1.05) else
               'tradeoff')

    return {
        'bt_margin': bt['margin'], 'pen_margin': res['stability_margin'],
        'gain_pct': gain, 'bt_peak_tf': bt_peak, 'pen_peak_tf': pen_peak,
        'tf_ratio': ratio, 'biorth': diag['biorth'],
        'diag_P_rel': diag['diag_P_rel'], 'match_rel': diag['match_rel'],
        'f_small': res['f_small'], 'stable': res['stable'],
        'verdict': verdict,
    }


# ============================================================================
# PART 1: Fine delta sweep at (eps=0.005, c=2, k=10)
# ============================================================================

print("=" * 100)
print("PART 1: Fine delta sweep at eps=0.005, c=2, k=10, r=5")
print("=" * 100)

A, B, C, _ = build_convdiff_1d_problem(grid_size=100, epsilon=0.005, c=2.0)
D = np.zeros((C.shape[0], B.shape[1]))
adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)

bt = build_bt_rom(A, B, C, adi_P['Z'], adi_Q['Z'], 10, 5)
err_bt, _ = transfer_function_error(A, B, C, D, bt['A_r'], bt['B_r'], bt['C_r'], D, freqs)
bt_peak = np.max(err_bt)
print(f"BT baseline: margin = {bt['margin']:.4f}, peak TF = {bt_peak:.4e}")

print(f"\n{'delta':>6} {'margin':>8} {'gain%':>7} {'peak_TF':>10} "
      f"{'TF_ratio':>9} {'biorth':>10} {'diag_P':>8} {'match':>8} "
      f"{'f_small':>10} {'verdict':>10}")
print('-' * 95)

part1_rows = []
for delta in [0, 0.5, 1, 1.5, 2, 3]:
    r = one_run(A, B, C, adi_P, adi_Q, 10, 5, delta, nu=1.0, bt_peak=bt_peak)
    part1_rows.append({'delta': delta, **r})
    print(f"{delta:6.1f} {r['pen_margin']:8.4f} {r['gain_pct']:+6.0f}% "
          f"{r['pen_peak_tf']:10.4e} {r['tf_ratio']:9.2f} "
          f"{r['biorth']:10.2e} {r['diag_P_rel']:8.4f} "
          f"{r['match_rel']:8.4f} {r['f_small']:10.2e} {r['verdict']:>10}")


# ============================================================================
# PART 2: Tiny-nu continuation at delta=2
# ============================================================================

print("\n" + "=" * 100)
print("PART 2: nu continuation at delta=2, k=10")
print("=" * 100)

print(f"{'nu':>12} {'margin':>8} {'gain%':>7} {'peak_TF':>10} {'TF_ratio':>9} "
      f"{'f_small':>10} {'verdict':>10}")
print('-' * 80)

part2_rows = []
for nu in [0, 1e-10, 1e-8, 1e-6, 1e-4, 1.0]:
    r = one_run(A, B, C, adi_P, adi_Q, 10, 5, delta=2.0, nu=nu, bt_peak=bt_peak)
    part2_rows.append({'nu': nu, **r})
    print(f"{nu:12.1e} {r['pen_margin']:8.4f} {r['gain_pct']:+6.0f}% "
          f"{r['pen_peak_tf']:10.4e} {r['tf_ratio']:9.2f} "
          f"{r['f_small']:10.2e} {r['verdict']:>10}")


# ============================================================================
# PART 3: Weak-margin 1D regime search
# ============================================================================

print("\n" + "=" * 100)
print("PART 3: Weak-margin 1D regimes")
print("=" * 100)

weak_cases = [
    {'label': 'higher conv: eps=0.005, c=5',  'eps': 0.005, 'c': 5.0, 'k': 10},
    {'label': 'higher Pe:   eps=0.002, c=3',  'eps': 0.002, 'c': 3.0, 'k': 10},
    {'label': 'small k:     eps=0.005, c=2, k=6', 'eps': 0.005, 'c': 2.0, 'k': 6},
    {'label': 'small k hi-c: eps=0.002, c=3, k=6',  'eps': 0.002, 'c': 3.0, 'k': 6},
]

part3_rows = []
for case in weak_cases:
    print(f"\n--- {case['label']} ---")
    A2, B2, C2, _ = build_convdiff_1d_problem(
        grid_size=100, epsilon=case['eps'], c=case['c']
    )
    D2 = np.zeros((C2.shape[0], B2.shape[1]))
    adi_P2 = run_strategy('W-shift', A2, B2, tau=1e-10, jmax=250)
    adi_Q2 = run_strategy('W-shift', A2.T.tocsc(), C2.T, tau=1e-10, jmax=250)
    kk = case['k']
    if adi_P2['rank_Z'] < kk or adi_Q2['rank_Z'] < kk:
        print(f"  ADI rank too low: P={adi_P2['rank_Z']}, Q={adi_Q2['rank_Z']}")
        continue

    bt2 = build_bt_rom(A2, B2, C2, adi_P2['Z'], adi_Q2['Z'], kk, 5)
    err_bt2, _ = transfer_function_error(A2, B2, C2, D2, bt2['A_r'],
                                          bt2['B_r'], bt2['C_r'], D2, freqs)
    bt_peak2 = np.max(err_bt2)
    print(f"  BT: margin={bt2['margin']:.4f}, peak TF={bt_peak2:.4e}, stable={bt2['stable']}")

    for delta in [0, 1, 2, 3]:
        r = one_run(A2, B2, C2, adi_P2, adi_Q2, kk, 5, delta, nu=1.0, bt_peak=bt_peak2)
        part3_rows.append({
            'case': case['label'], 'k': kk, 'delta': delta, **r
        })
        print(f"    delta={delta}: margin={r['pen_margin']:.4f} "
              f"(gain {r['gain_pct']:+.0f}%), TF ratio={r['tf_ratio']:.2f}, "
              f"f_small={r['f_small']:.2e}, verdict={r['verdict']}")


# ============================================================================
# Pareto plot (Part 1 + best Part 3 weak-margin case)
# ============================================================================

fig, ax = plt.subplots(figsize=(9, 5.5))

# Part 1: (eps=0.005, c=2, k=10)
margins1 = [r['pen_margin'] for r in part1_rows]
ratios1 = [r['tf_ratio'] for r in part1_rows]
deltas1 = [r['delta'] for r in part1_rows]
ax.plot(margins1, ratios1, 'o-', color='tab:blue', markersize=8,
        label='eps=0.005, c=2, k=10 (strong BT)')
for m, r, d in zip(margins1, ratios1, deltas1):
    ax.annotate(f'δ={d}', (m, r), textcoords='offset points',
                xytext=(5, 5), fontsize=8, color='tab:blue')

# Pick most interesting weak-margin case from Part 3
by_case = {}
for row in part3_rows:
    by_case.setdefault(row['case'], []).append(row)

colors_weak = ['tab:red', 'tab:green', 'tab:purple', 'tab:orange']
for (label, rows), col in zip(by_case.items(), colors_weak):
    mm = [r['pen_margin'] for r in rows]
    rr = [min(r['tf_ratio'], 10) for r in rows]   # clip for plot readability
    dd = [r['delta'] for r in rows]
    ax.plot(mm, rr, 's-', color=col, markersize=7, label=label, alpha=0.8)

ax.axhline(1.0, color='gray', linestyle='--', linewidth=1)
ax.set_yscale('log')
ax.set_xlabel('Stability margin')
ax.set_ylabel('TF ratio vs BT (log scale, clipped at 10)')
ax.set_title('1D conv-diff Pareto: margin vs TF quality')
ax.legend(fontsize=8, loc='best')
ax.grid(True, alpha=0.3, which='both')
plt.tight_layout()
plt.savefig('notebooks/convdiff_1d_sanity_pareto.png', dpi=110)
plt.close(fig)
print("\nSaved: notebooks/convdiff_1d_sanity_pareto.png")


# ============================================================================
# Summary
# ============================================================================

print("\n" + "=" * 100)
print("SUMMARY: which 1D regimes give a favorable tradeoff?")
print("=" * 100)

all_rows = []
for r in part1_rows:
    all_rows.append({'case': 'eps=0.005,c=2,k=10', 'delta': r['delta'],
                      'bt_margin': r['bt_margin'], 'pen_margin': r['pen_margin'],
                      'gain_pct': r['gain_pct'], 'tf_ratio': r['tf_ratio'],
                      'verdict': r['verdict']})
for r in part3_rows:
    all_rows.append({'case': r['case'], 'delta': r['delta'],
                      'bt_margin': r['bt_margin'], 'pen_margin': r['pen_margin'],
                      'gain_pct': r['gain_pct'], 'tf_ratio': r['tf_ratio'],
                      'verdict': r['verdict']})

# Find favorable points (TF ratio <= 1.2 AND gain >= 10%)
favorable = [r for r in all_rows if r['tf_ratio'] <= 1.2 and r['gain_pct'] >= 10]
print(f"\nFavorable points (TF ratio <= 1.2 AND margin gain >= 10%): {len(favorable)} / {len(all_rows)}")
if favorable:
    for r in favorable:
        print(f"  {r['case']}, delta={r['delta']}: "
              f"gain {r['gain_pct']:+.0f}%, TF ratio {r['tf_ratio']:.2f}")
else:
    print("  (none)")

# Also cheap wins at delta=0
cheap_wins = [r for r in all_rows if r['delta'] == 0 and r['gain_pct'] > 5]
print(f"\nNontrivial gains at delta=0 (inactive penalty baseline): {len(cheap_wins)}")
for r in cheap_wins:
    print(f"  {r['case']}: gain {r['gain_pct']:+.0f}%, TF ratio {r['tf_ratio']:.2f}")

print("\nDONE")
