"""
1D convection-diffusion: does the method help when r is small (BT not saturated)?

Sweeps r in {2, 3, 4, 5} and k in {r, r+1, r+3, r+5}, same benchmark as
experiment_1d_rankgap.py (eps=0.005, c=2, n=100).

Run with: python notebooks/experiment_1d_small_r.py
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


def classify(gain_pct, tf_ratio, stable):
    if not stable:
        return "unstable"
    if tf_ratio <= 1.10 and gain_pct >= 10:
        return "favorable"
    if tf_ratio <= 1.20 and gain_pct >= 5:
        return "tradeoff"
    if tf_ratio > 1.5:
        return "worse"
    return "same"


# ============================================================================
# Setup
# ============================================================================

eps, c = 0.005, 2.0
grid_size = 100

A, B, C, _ = build_convdiff_1d_problem(grid_size=grid_size, epsilon=eps, c=c)
D = np.zeros((C.shape[0], B.shape[1]))
n = A.shape[0]

print(f"1D small-r experiment: eps={eps}, c={c}, n={n}")

adi_P = run_strategy('W-shift', A, B, tau=1e-10, jmax=250)
adi_Q = run_strategy('W-shift', A.T.tocsc(), C.T, tau=1e-10, jmax=250)
max_k = min(adi_P['rank_Z'], adi_Q['rank_Z'])
print(f"ADI: P rank={adi_P['rank_Z']}, Q rank={adi_Q['rank_Z']}, max usable k={max_k}")


# ============================================================================
# Sweep (r, k)
# ============================================================================

r_values = [2, 3, 4, 5]
delta_values = [0, 0.5, 1, 2]

print(f"\n{'r':>2} {'k':>3} {'gap':>3} {'BT_margin':>10} {'BT_peak_TF':>12} "
      f"{'best_delta':>10} {'pen_margin':>10} {'gain%':>7} {'TF_ratio':>9} "
      f"{'f_small':>10} {'verdict':>11}")
print('-' * 105)

rows = []

for rr in r_values:
    k_values = [rr, rr + 1, rr + 3, rr + 5]
    for kk in k_values:
        if kk > max_k:
            continue

        bt = build_bt_rom(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr)
        err_bt, G_cache = transfer_function_error(
            A, B, C, D, bt['A_r'], bt['B_r'], bt['C_r'], D, freqs
        )
        bt_peak = np.max(err_bt)

        deltas_points = []
        for delta in delta_values:
            res, R0, S0 = run_pen(A, B, C, adi_P['Z'], adi_Q['Z'], kk, rr, delta)
            err_pen, _ = transfer_function_error(
                A, B, C, D, res['A_r'], res['B_r'], res['C_r'], D,
                freqs, G_cache,
            )
            peak_tf = np.max(err_pen)
            tf_ratio = peak_tf / bt_peak if bt['stable'] else float('inf')
            gain = (res['stability_margin'] / bt['margin'] - 1) * 100 \
                if bt['margin'] > 0 else float('inf')
            diag = compute_balance_diagnostics(res['U'], res['W'], R0, S0)
            v = classify(gain, tf_ratio, res['stable'])
            deltas_points.append({
                'delta': delta, 'pen_margin': res['stability_margin'],
                'gain_pct': gain, 'peak_tf': peak_tf, 'tf_ratio': tf_ratio,
                'biorth': diag['biorth'], 'diag_P_rel': diag['diag_P_rel'],
                'match_rel': diag['match_rel'],
                'f_small': res['f_small'], 'stable': res['stable'],
                'verdict': v,
            })

        # Pick best: favorable > tradeoff > lowest TF ratio
        favs = [p for p in deltas_points if p['verdict'] == 'favorable']
        trs = [p for p in deltas_points if p['verdict'] == 'tradeoff']
        if favs:
            best = max(favs, key=lambda p: p['gain_pct'])
        elif trs:
            best = min(trs, key=lambda p: p['tf_ratio'])
        else:
            best = min(deltas_points, key=lambda p: p['tf_ratio'])

        v_overall = classify(best['gain_pct'], best['tf_ratio'], best['stable'])
        rows.append({
            'r': rr, 'k': kk, 'gap': kk - rr,
            'bt_margin': bt['margin'], 'bt_peak_tf': bt_peak,
            'bt_stable': bt['stable'],
            **best, 'verdict_overall': v_overall,
        })

        print(f"{rr:>2} {kk:>3} {kk - rr:>3} {bt['margin']:10.4f} "
              f"{bt_peak:12.4e} {best['delta']:>10.1f} "
              f"{best['pen_margin']:10.4f} {best['gain_pct']:+6.0f}% "
              f"{best['tf_ratio']:9.2f} {best['f_small']:10.2e} "
              f"{v_overall:>11}")


# ============================================================================
# Plot
# ============================================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

colors_k = plt.cm.viridis(np.linspace(0.2, 0.9, 4))

# Left: TF ratio vs r
ax = axes[0]
for kk_offset, col in zip([0, 1, 3, 5], colors_k):
    xs, ys, vs = [], [], []
    for rr in r_values:
        row = [r for r in rows if r['r'] == rr and r['k'] == rr + kk_offset]
        if row:
            xs.append(rr)
            ys.append(row[0]['tf_ratio'])
            vs.append(row[0]['verdict_overall'])
    if xs:
        ax.plot(xs, ys, 'o-', color=col, markersize=8,
                label=f"k = r + {kk_offset}")
        for x, y, v in zip(xs, ys, vs):
            if v in ('favorable', 'tradeoff'):
                ax.annotate(v[:4], (x, y), textcoords='offset points',
                            xytext=(6, 4), fontsize=8, color=col)

ax.axhline(1.0, color='gray', linestyle='--', linewidth=1, label='BT')
ax.axhline(1.1, color='green', linestyle=':', linewidth=1, alpha=0.6,
           label='favorable cutoff')
ax.set_xlabel('reduced order r')
ax.set_ylabel('best TF ratio vs BT')
ax.set_yscale('log')
ax.set_xticks(r_values)
ax.set_title('1D: best TF ratio vs r')
ax.legend(fontsize=9, loc='best')
ax.grid(True, alpha=0.3, which='both')

# Right: margin gain vs r
ax = axes[1]
for kk_offset, col in zip([0, 1, 3, 5], colors_k):
    xs, ys = [], []
    for rr in r_values:
        row = [r for r in rows if r['r'] == rr and r['k'] == rr + kk_offset]
        if row:
            xs.append(rr)
            ys.append(row[0]['gain_pct'])
    if xs:
        ax.plot(xs, ys, 's-', color=col, markersize=8,
                label=f"k = r + {kk_offset}")

ax.axhline(0, color='gray', linestyle='--', linewidth=1)
ax.set_xlabel('reduced order r')
ax.set_ylabel('best margin gain (%)')
ax.set_xticks(r_values)
ax.set_title('1D: best margin gain vs r')
ax.legend(fontsize=9, loc='best')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('notebooks/convdiff_1d_small_r.png', dpi=110, bbox_inches='tight')
plt.close(fig)
print("\nSaved: notebooks/convdiff_1d_small_r.png")


# ============================================================================
# Summary
# ============================================================================

favorable = [r for r in rows if r['verdict_overall'] == 'favorable']
tradeoff = [r for r in rows if r['verdict_overall'] == 'tradeoff']
worse = [r for r in rows if r['verdict_overall'] == 'worse']
same = [r for r in rows if r['verdict_overall'] == 'same']

print("\n" + "=" * 100)
print("SUMMARY")
print("=" * 100)
print(f"Total (r, k) cells: {len(rows)}")
print(f"  favorable: {len(favorable)}")
print(f"  tradeoff:  {len(tradeoff)}")
print(f"  same:      {len(same)}")
print(f"  worse:     {len(worse)}")

if favorable:
    print("\nFavorable cells:")
    for r in favorable:
        print(f"  r={r['r']}, k={r['k']} (gap={r['gap']}): "
              f"delta={r['delta']}, gain={r['gain_pct']:+.0f}%, "
              f"TF ratio={r['tf_ratio']:.2f}")

if tradeoff:
    print("\nTradeoff cells:")
    for r in tradeoff:
        print(f"  r={r['r']}, k={r['k']} (gap={r['gap']}): "
              f"delta={r['delta']}, gain={r['gain_pct']:+.0f}%, "
              f"TF ratio={r['tf_ratio']:.2f}")

# BT baseline quality vs r
print("\nBT baseline quality vs r:")
for rr in r_values:
    bt_rows = [r for r in rows if r['r'] == rr]
    if bt_rows:
        tfs = [r['bt_peak_tf'] for r in bt_rows]
        margins = [r['bt_margin'] for r in bt_rows]
        print(f"  r={rr}: BT peak TF = {min(tfs):.4e} to {max(tfs):.4e}, "
              f"margin = {min(margins):.3f} to {max(margins):.3f}")

print("\nDONE")
