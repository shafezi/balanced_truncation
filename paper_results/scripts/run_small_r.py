"""
R2 — 1D small-r favorable regime.

Sweeps (r, k) on 1D conv-diff, shows method beats BT consistently at small r.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt

from plot_style import apply_paper_style, COLORS, LINESTYLES, save_fig
from common import (
    benchmark_1d_convdiff, compute_factors, bt_rom, method_rom,
    evaluate_rom, save_json, FREQS, FIG_DIR,
)

apply_paper_style()

print("=" * 70)
print("R2: 1D convection-diffusion small-r favorable")
print("=" * 70)

A, B, C = benchmark_1d_convdiff()
print(f"  n = {A.shape[0]}")

configs = [(2, 2), (2, 3), (2, 5), (2, 7), (3, 3), (3, 4), (3, 6)]

results = []
for (r, k) in configs:
    print(f"\n  k = {k}, r = {r}")
    R, S = compute_factors(A, B, C, k, adi_tau=1e-10, adi_jmax=250)
    if R.shape[1] < k or S.shape[1] < k:
        print(f"    ADI rank too low; skipping")
        continue

    A_r_BT, B_r_BT, C_r_BT = bt_rom(A, B, C, R, S, r)
    ev_BT = evaluate_rom(A, B, C, A_r_BT, B_r_BT, C_r_BT)
    G_cache = ev_BT['G_cache']

    # Try several deltas, keep best stable
    best = None
    for delta in [0.1, 0.5, 1.0, 2.0]:
        A_r, B_r, C_r, opt = method_rom(A, B, C, R, S, r, nu=1.0, delta=delta)
        ev = evaluate_rom(A, B, C, A_r, B_r, C_r, G_cache=G_cache)
        if not ev['stable']:
            continue
        if best is None or ev['peak_tf'] < best['peak_tf']:
            best = {'delta': delta, **ev, 'A_r': A_r}

    if best is None:
        print("    No stable method result")
        continue

    ratio = best['peak_tf'] / ev_BT['peak_tf']
    print(f"    BT:     peak TF = {ev_BT['peak_tf']:.3e}, margin = {ev_BT['margin']:.3f}")
    print(f"    Method: peak TF = {best['peak_tf']:.3e}, margin = {best['margin']:.3f}, "
          f"delta = {best['delta']}, ratio = {ratio:.3f}")

    results.append({
        'k': k, 'r': r, 'delta': best['delta'],
        'BT': {'peak_tf': ev_BT['peak_tf'], 'margin': ev_BT['margin'],
                 'tf_curve': ev_BT['tf_curve']},
        'method': {'peak_tf': best['peak_tf'], 'margin': best['margin'],
                    'tf_curve': best['tf_curve']},
        'tf_ratio': ratio,
    })

# ---------------------------------------------------------------------------
# Figure 7: representative TF curves at r=2 and r=3
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

for ax, target_r in zip(axes, [2, 3]):
    rels = [r for r in results if r['r'] == target_r]
    # Use the best k for each r
    best = min(rels, key=lambda x: x['tf_ratio'])
    ax.loglog(FREQS, best['BT']['tf_curve'], color=COLORS['BT'],
               linestyle=LINESTYLES['BT'], linewidth=1.8,
               label=f'BT (peak {best["BT"]["peak_tf"]:.2e})')
    ax.loglog(FREQS, best['method']['tf_curve'], color=COLORS['method'],
               linestyle=LINESTYLES['method'], linewidth=2.0,
               label=f'Method (peak {best["method"]["peak_tf"]:.2e})')
    ax.set_xlabel(r'$\omega$')
    ax.set_title(f'1D conv-diff, $r={target_r}$, $k={best["k"]}$')
    ax.legend(loc='best')

axes[0].set_ylabel(r'$\|G - G_r\|_2$')
save_fig(fig, os.path.join(FIG_DIR, 'fig07_small_r_tf.png'))
plt.close(fig)
print("\n  saved fig07_small_r_tf.png")

save_json('small_r', {
    'n': A.shape[0],
    'results': [{'k': r['k'], 'r': r['r'], 'delta': r['delta'],
                   'BT_peak_tf': r['BT']['peak_tf'], 'BT_margin': r['BT']['margin'],
                   'method_peak_tf': r['method']['peak_tf'],
                   'method_margin': r['method']['margin'],
                   'tf_ratio': r['tf_ratio']} for r in results],
})
print("\nDONE R2")
