"""
R4 — FDM1 symmetric no-op sanity case.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt

from plot_style import apply_paper_style, COLORS, LINESTYLES, save_fig
from common import (
    benchmark_fdm1, compute_factors, bt_rom, method_rom,
    evaluate_rom, save_json, FREQS, FIG_DIR,
)

apply_paper_style()

print("=" * 70)
print("R4: FDM1 symmetric no-op sanity")
print("=" * 70)

A, B, C = benchmark_fdm1()
k, r = 20, 5
R, S = compute_factors(A, B, C, k, adi_tau=1e-10, adi_jmax=250)

A_r_BT, B_r_BT, C_r_BT = bt_rom(A, B, C, R, S, r)
ev_BT = evaluate_rom(A, B, C, A_r_BT, B_r_BT, C_r_BT)
G_cache = ev_BT['G_cache']
print(f"  BT: peak TF = {ev_BT['peak_tf']:.3e}, margin = {ev_BT['margin']:.3f}")

best = None
for delta in [0.5, 2.0]:
    A_r, B_r, C_r, opt = method_rom(A, B, C, R, S, r, nu=1.0, delta=delta)
    ev = evaluate_rom(A, B, C, A_r, B_r, C_r, G_cache=G_cache)
    print(f"  delta = {delta}: peak TF = {ev['peak_tf']:.3e}, "
          f"margin = {ev['margin']:.3f}")
    if ev['stable'] and (best is None or ev['peak_tf'] < best['peak_tf']):
        best = {'delta': delta, **ev}

# ---------------------------------------------------------------------------
# Figure 9
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.loglog(FREQS, ev_BT['tf_curve'], color=COLORS['BT'],
           linestyle=LINESTYLES['BT'], linewidth=2.2,
           label=f'BT (peak {ev_BT["peak_tf"]:.2e})')
ax.loglog(FREQS, best['tf_curve'], color=COLORS['method'],
           linestyle=LINESTYLES['method'], linewidth=1.5,
           label=f'Method (peak {best["peak_tf"]:.2e})')
ax.set_xlabel(r'$\omega$')
ax.set_ylabel(r'$\|G - G_r\|_2$')
ax.set_title(r'FDM1 symmetric ($k=20$, $r=5$): no-op (curves overlap)')
ax.legend(loc='best')
save_fig(fig, os.path.join(FIG_DIR, 'fig09_fdm1_tf.png'))
plt.close(fig)
print("  saved fig09_fdm1_tf.png")

save_json('fdm1', {
    'n': A.shape[0], 'k': k, 'r': r,
    'BT': {'peak_tf': ev_BT['peak_tf'], 'margin': ev_BT['margin']},
    'method': {'delta': best['delta'], 'peak_tf': best['peak_tf'],
                 'margin': best['margin']},
    'tf_ratio': best['peak_tf'] / ev_BT['peak_tf'],
    'margin_ratio': best['margin'] / ev_BT['margin'],
})
print("\nDONE R4")
