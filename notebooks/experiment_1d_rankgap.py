"""
1D rank-gap threshold experiment.

Fixes the 1D nonsymmetric conv-diff benchmark (eps=0.005, c=2, r=5) and
sweeps k over a range around r to answer: does a useful regime for the
stability-margin postprocessing appear once (k - r) is large enough?

Run with: python notebooks/experiment_1d_rankgap.py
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


def run_pen(A, B, C, Z_P, Z_Q, kk, rr, delta, nu=1.0):
    R0, S0, X0, Y0 = build_small_bt_warm_start_from_adi(
        Z_P, Z_Q, k_P=kk, k_Q=kk, r=rr
    )
    res = optimize_XY_stability(R0, S0, A, B, C, X0.copy(), Y0.copy(),
                                  mu=1.0, nu=nu, delta=delta, maxiter=500)
    return res, R0, S0


def classify(gain_pct, tf_ratio):
    if tf_ratio <= 1.10 and gain_pct >= 10:
        return "favorable"
    if tf_ratio <= 1.20 and gain_pct >= 5:
        return "tradeoff"
    if tf_ratio > 1.5:
        return "worse"
    return "same"


# ============================================================================
# Setup: 1D benchmark (eps=0.005, c=2)
# ============================================================================

eps, c = 0.005, 2.0
rr = 5
grid_size = 100

A, B, C, _ = build_convdiff_1d_problem(grid_size=grid_size, epsilon=eps, c=c)
D = np.zeros((C.shape[0], B.shape[1]))
n = A.shape[0]

print(f"1D rank-gap experiment: eps={eps}, c={c}, n={n}, r={rr}")

adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)
max_k = min(adi_P['rank_Z'], adi_Q['rank_Z'])
print(f"ADI ranks: P={adi_P['rank_Z']}, Q={adi_Q['rank_Z']}, usable k up to {max_k}")


# ============================================================================
# Sweep over k
# ============================================================================

k_values = [5, 6, 7, 8, 9, 10, 12, 15, 20, 30, 50]
k_values = [kk for kk in k_values if kk <= max_k]

delta_values = [0, 0.5, 1, 2]

print(f"\nSweeping k in {k_values}, delta in {delta_values}")

results = []

print(f"\n{'k':>3} {'gap':>3} {'BT_margin':>10} {'BT_peak_TF':>12} "
      f"{'best_delta':>10} {'best_margin':>11} {'gain%':>7} "
      f"{'TF_ratio':>9} {'biorth':>10} {'diag_P':>8} {'match':>8} {'verdict':>11}")
print('-' * 120)

for kk in k_values:
    bt = build_bt_rom(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr)
    err_bt, G_cache = transfer_function_error(
        A, B, C, D, bt['A_r'], bt['B_r'], bt['C_r'], D, freqs
    )
    bt_peak = np.max(err_bt)

    # Sweep delta, find best
    deltas_points = []
    for delta in delta_values:
        res, R0, S0 = run_pen(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr, delta)
        err_pen, _ = transfer_function_error(
            A, B, C, D, res['A_r'], res['B_r'], res['C_r'], D, freqs, G_cache
        )
        peak_tf = np.max(err_pen)
        tf_ratio = peak_tf / bt_peak if bt['stable'] else float('inf')
        gain = (res['stability_margin'] / bt['margin'] - 1) * 100 \
            if bt['margin'] > 0 else float('inf')
        diag = compute_balance_diagnostics(res['U'], res['W'], R0, S0)
        deltas_points.append({
            'delta': delta,
            'pen_margin': res['stability_margin'],
            'gain_pct': gain,
            'peak_tf': peak_tf,
            'tf_ratio': tf_ratio,
            'biorth': diag['biorth'],
            'diag_P_rel': diag['diag_P_rel'],
            'match_rel': diag['match_rel'],
            'f_small': res['f_small'],
            'stable': res['stable'],
            'verdict': classify(gain, tf_ratio),
        })

    # Pick best: first priority = favorable, then tradeoff, then lowest TF ratio
    favs = [p for p in deltas_points if p['verdict'] == 'favorable']
    if favs:
        best = max(favs, key=lambda p: p['gain_pct'])
    else:
        trs = [p for p in deltas_points if p['verdict'] == 'tradeoff']
        if trs:
            best = min(trs, key=lambda p: p['tf_ratio'])
        else:
            best = min(deltas_points, key=lambda p: p['tf_ratio'])

    verdict = classify(best['gain_pct'], best['tf_ratio'])

    row = {
        'k': kk, 'gap': kk - rr,
        'bt_margin': bt['margin'], 'bt_peak_tf': bt_peak,
        'bt_stable': bt['stable'],
        **best, 'verdict_overall': verdict,
        'all_deltas': deltas_points,
    }
    results.append(row)

    print(f"{kk:>3} {kk - rr:>3} {bt['margin']:10.4f} {bt_peak:12.4e} "
          f"{best['delta']:>10.1f} {best['pen_margin']:11.4f} "
          f"{best['gain_pct']:+6.0f}% {best['tf_ratio']:9.2f} "
          f"{best['biorth']:10.2e} {best['diag_P_rel']:8.4f} "
          f"{best['match_rel']:8.4f} {verdict:>11}")


# ============================================================================
# Plots
# ============================================================================

gaps = [r['gap'] for r in results]
best_tf_ratios = [r['tf_ratio'] for r in results]
best_margin_gains = [r['gain_pct'] for r in results]
bt_margins = [r['bt_margin'] for r in results]
bt_peaks = [r['bt_peak_tf'] for r in results]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: best TF ratio vs gap
ax = axes[0]
ax.plot(gaps, best_tf_ratios, 'o-', color='tab:blue', markersize=8)
ax.axhline(1.0, color='gray', linestyle='--', linewidth=1, label='BT quality')
ax.axhline(1.1, color='green', linestyle=':', linewidth=1, alpha=0.5,
           label='favorable cutoff')
for g, r, res in zip(gaps, best_tf_ratios, results):
    ax.annotate(res['verdict_overall'], (g, r), textcoords='offset points',
                xytext=(5, 5), fontsize=7)
ax.set_xlabel('rank gap $k - r$')
ax.set_ylabel('best TF ratio vs BT')
ax.set_yscale('log')
ax.set_title('1D: best achievable TF ratio vs rank gap')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, which='both')

# Right: best margin gain vs gap
ax = axes[1]
ax.plot(gaps, best_margin_gains, 's-', color='tab:orange', markersize=8)
ax.axhline(0, color='gray', linestyle='--', linewidth=1)
ax.set_xlabel('rank gap $k - r$')
ax.set_ylabel('best margin gain (%)')
ax.set_title('1D: best achievable margin gain vs rank gap')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('notebooks/convdiff_1d_rankgap.png', dpi=110, bbox_inches='tight')
plt.close(fig)
print("\nSaved: notebooks/convdiff_1d_rankgap.png")


# ============================================================================
# Interpretation
# ============================================================================

favorable = [r for r in results if r['verdict_overall'] == 'favorable']
tradeoff = [r for r in results if r['verdict_overall'] == 'tradeoff']
worse = [r for r in results if r['verdict_overall'] == 'worse']
same = [r for r in results if r['verdict_overall'] == 'same']

print("\n" + "=" * 100)
print("SUMMARY")
print("=" * 100)
print(f"Total k values tested: {len(results)}")
print(f"  favorable (gain>=10% AND TF<=1.1): {len(favorable)}")
print(f"  tradeoff  (gain>=5% AND TF<=1.2):  {len(tradeoff)}")
print(f"  worse     (TF>1.5):                 {len(worse)}")
print(f"  same      (everything else):        {len(same)}")

if favorable:
    print("\nFavorable k values:")
    for r in favorable:
        print(f"  k={r['k']} (gap={r['gap']}): delta={r['delta']}, "
              f"gain={r['gain_pct']:+.0f}%, TF ratio={r['tf_ratio']:.2f}")
else:
    print("\nNo favorable k found.")

# Detect threshold
print("\nThreshold analysis:")
if favorable:
    thresh = min(r['gap'] for r in favorable)
    print(f"  Favorable regime starts at gap = {thresh}")
else:
    print("  No favorable threshold found in tested range.")

print("\nDONE")
