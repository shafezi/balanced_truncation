"""
R3 — 1D saturated boundary case. Method does not improve over BT.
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
print("R3: 1D convection-diffusion saturated boundary")
print("=" * 70)

A, B, C = benchmark_1d_convdiff()
k, r = 10, 5
R, S = compute_factors(A, B, C, k, adi_tau=1e-10, adi_jmax=250)

A_r_BT, B_r_BT, C_r_BT = bt_rom(A, B, C, R, S, r)
ev_BT = evaluate_rom(A, B, C, A_r_BT, B_r_BT, C_r_BT)
G_cache = ev_BT['G_cache']
print(f"  BT: peak TF = {ev_BT['peak_tf']:.3e}, margin = {ev_BT['margin']:.3f}")

# Try several small deltas. At saturated regime the method cannot improve.
best_stable = None
sweep = []
for delta in [0.1, 0.5, 1.0, 2.0]:
    A_r, B_r, C_r, opt = method_rom(A, B, C, R, S, r, nu=1.0, delta=delta)
    ev = evaluate_rom(A, B, C, A_r, B_r, C_r, G_cache=G_cache)
    sweep.append({'delta': delta, 'peak_tf': ev['peak_tf'],
                    'margin': ev['margin'], 'stable': ev['stable'],
                    'tf_curve': ev['tf_curve']})
    print(f"  delta = {delta}: peak TF = {ev['peak_tf']:.3e}, "
          f"margin = {ev['margin']:.3f}, stable = {ev['stable']}")
    if ev['stable'] and (best_stable is None or ev['peak_tf'] < best_stable['peak_tf']):
        best_stable = {'delta': delta, 'peak_tf': ev['peak_tf'],
                        'margin': ev['margin'], 'tf_curve': ev['tf_curve']}

# ---------------------------------------------------------------------------
# Figure 8
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.loglog(FREQS, ev_BT['tf_curve'], color=COLORS['BT'],
           linestyle=LINESTYLES['BT'], linewidth=1.8,
           label=f'BT (peak {ev_BT["peak_tf"]:.2e})')
if best_stable is not None:
    ax.loglog(FREQS, best_stable['tf_curve'], color=COLORS['method'],
               linestyle=LINESTYLES['method'], linewidth=2.0,
               label=f'Method, best $\\delta$ (peak {best_stable["peak_tf"]:.2e})')
for s in sweep:
    if s['stable'] and s['delta'] not in [best_stable['delta']]:
        ax.loglog(FREQS, s['tf_curve'], color=COLORS['proxy'],
                   alpha=0.3, linewidth=1.0, linestyle=':')

ax.set_xlabel(r'$\omega$')
ax.set_ylabel(r'$\|G - G_r\|_2$')
ax.set_title(r'1D conv-diff saturated ($k=10$, $r=5$): method does not improve')
ax.legend(loc='best')
save_fig(fig, os.path.join(FIG_DIR, 'fig08_saturated_tf.png'))
plt.close(fig)
print("  saved fig08_saturated_tf.png")

save_json('saturated', {
    'n': A.shape[0], 'k': k, 'r': r,
    'BT': {'peak_tf': ev_BT['peak_tf'], 'margin': ev_BT['margin']},
    'sweep': [{'delta': s['delta'], 'peak_tf': s['peak_tf'],
                 'margin': s['margin'], 'stable': s['stable']} for s in sweep],
    'best_method_peak_tf': best_stable['peak_tf'] if best_stable else None,
    'best_method_margin': best_stable['margin'] if best_stable else None,
    'tf_ratio': (best_stable['peak_tf'] / ev_BT['peak_tf']) if best_stable else None,
})
print("\nDONE R3")
