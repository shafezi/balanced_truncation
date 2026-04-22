"""
R1 — Main positive regime. 2D nonsymmetric convection-diffusion.
k=10, r=5, under-saturated BT.

Sweeps delta to find the best-peak-TF-stable representative, then:
  - fig04: TF error curves (BT vs best method)
  - fig05: delta-sweep Pareto plot
  - fig06: eigenvalue scatter
  - fig01: teaser (single-panel version of fig04)
  - main_regime.json: raw data
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt

from plot_style import apply_paper_style, COLORS, LINESTYLES, save_fig
from common import (
    benchmark_2d_convdiff, compute_factors, bt_rom, method_rom,
    evaluate_rom, save_json, FREQS, FIG_DIR,
)

apply_paper_style()

print("=" * 70)
print("R1: 2D convection-diffusion main regime")
print("=" * 70)

A, B, C = benchmark_2d_convdiff()
k, r = 10, 5
print(f"  n = {A.shape[0]}, k = {k}, r = {r}")

print("  Computing LR-ADI factors...")
R, S = compute_factors(A, B, C, k)

# BT baseline
A_r_BT, B_r_BT, C_r_BT = bt_rom(A, B, C, R, S, r)
ev_BT = evaluate_rom(A, B, C, A_r_BT, B_r_BT, C_r_BT)
G_cache = ev_BT['G_cache']
print(f"  BT: peak TF = {ev_BT['peak_tf']:.3e}, margin = {ev_BT['margin']:.3f}")

# Delta sweep
deltas = [0.5, 1.0, 2.0, 3.0, 5.0]
sweep = []
for delta in deltas:
    A_r, B_r, C_r, opt = method_rom(A, B, C, R, S, r, nu=1.0, delta=delta)
    ev = evaluate_rom(A, B, C, A_r, B_r, C_r, G_cache=G_cache)
    sweep.append({
        'delta': delta,
        'peak_tf': ev['peak_tf'],
        'margin': ev['margin'],
        'stable': ev['stable'],
        'tf_curve': ev['tf_curve'],
        'eigenvalues': ev['eigenvalues'],
        'A_r': A_r, 'B_r': B_r, 'C_r': C_r,
    })
    print(f"  delta = {delta}: peak TF = {ev['peak_tf']:.3e}, "
          f"margin = {ev['margin']:.3f}, stable = {ev['stable']}")

# Best point: lowest peak TF among stable
stable_pts = [p for p in sweep if p['stable']]
best = min(stable_pts, key=lambda p: p['peak_tf'])
print(f"\n  Best delta = {best['delta']}: peak TF = {best['peak_tf']:.3e}")

# ---------------------------------------------------------------------------
# Figure 4: TF error curves BT vs best method
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.loglog(FREQS, ev_BT['tf_curve'], color=COLORS['BT'],
           linestyle=LINESTYLES['BT'], linewidth=1.8,
           label=f'BT (peak {ev_BT["peak_tf"]:.2e})')
ax.loglog(FREQS, best['tf_curve'], color=COLORS['method'],
           linestyle=LINESTYLES['method'], linewidth=1.8,
           label=f'Method (peak {best["peak_tf"]:.2e})')
ax.set_xlabel(r'$\omega$  [rad/s]')
ax.set_ylabel(r'$\|G(j\omega) - G_r(j\omega)\|_2$')
ax.set_title(r'2D conv-diff, $k=10$, $r=5$')
ax.legend(loc='best')
save_fig(fig, os.path.join(FIG_DIR, 'fig04_main_regime_tf.png'))
plt.close(fig)
print("  saved fig04_main_regime_tf.png")

# Figure 1 (teaser): cleaner single-panel
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.loglog(FREQS, ev_BT['tf_curve'], color=COLORS['BT'],
           linestyle=LINESTYLES['BT'], linewidth=2.0, label='Standard BT')
ax.loglog(FREQS, best['tf_curve'], color=COLORS['method'],
           linestyle=LINESTYLES['method'], linewidth=2.0, label='Small-space method')
ax.set_xlabel(r'frequency $\omega$')
ax.set_ylabel('transfer function error')
ax.legend(loc='best')
save_fig(fig, os.path.join(FIG_DIR, 'fig01_teaser_2d_tf.png'))
plt.close(fig)
print("  saved fig01_teaser_2d_tf.png")

# ---------------------------------------------------------------------------
# Figure 5: delta sweep Pareto
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 4))
margins_arr = [p['margin'] for p in sweep]
peaks_arr = [p['peak_tf'] for p in sweep]
ax.plot(margins_arr, peaks_arr, 'o-', color=COLORS['method'],
         markersize=7, label='Method ($\\delta$ sweep)')
for p in sweep:
    ax.annotate(f'$\\delta={p["delta"]}$',
                 (p['margin'], p['peak_tf']),
                 textcoords='offset points', xytext=(6, 4), fontsize=8)
ax.plot([ev_BT['margin']], [ev_BT['peak_tf']], 's',
         color=COLORS['BT'], markersize=10, label='BT')
ax.set_yscale('log')
ax.set_xlabel(r'stability margin $-\max \operatorname{Re} \lambda(A_r)$')
ax.set_ylabel('peak TF error')
ax.set_title(r'Pareto front: margin vs TF error (2D conv-diff)')
ax.legend(loc='best')
save_fig(fig, os.path.join(FIG_DIR, 'fig05_main_regime_pareto.png'))
plt.close(fig)
print("  saved fig05_main_regime_pareto.png")

# ---------------------------------------------------------------------------
# Figure 6: eigenvalues
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 4))
eig_BT = ev_BT['eigenvalues']
eig_M = best['eigenvalues']
ax.plot(eig_BT.real, eig_BT.imag, 'x', color=COLORS['BT'],
         markersize=10, markeredgewidth=2, label=f'BT (margin {ev_BT["margin"]:.2f})')
ax.plot(eig_M.real, eig_M.imag, 'o', color=COLORS['method'],
         markersize=8, label=f'Method (margin {best["margin"]:.2f})')
ax.axvline(0, color='gray', linewidth=0.5)
ax.set_xlabel(r'$\operatorname{Re}(\lambda)$')
ax.set_ylabel(r'$\operatorname{Im}(\lambda)$')
ax.set_title(r'Eigenvalues of $A_r$')
ax.legend(loc='best')
save_fig(fig, os.path.join(FIG_DIR, 'fig06_main_regime_eigs.png'))
plt.close(fig)
print("  saved fig06_main_regime_eigs.png")

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
save_json('main_regime', {
    'n': A.shape[0], 'k': k, 'r': r,
    'BT': {'peak_tf': ev_BT['peak_tf'], 'margin': ev_BT['margin']},
    'sweep': [{'delta': p['delta'], 'peak_tf': p['peak_tf'],
                 'margin': p['margin'], 'stable': p['stable']}
                for p in sweep],
    'best_delta': best['delta'],
    'best_peak_tf': best['peak_tf'],
    'best_margin': best['margin'],
    'peak_tf_ratio': best['peak_tf'] / ev_BT['peak_tf'],
    'margin_ratio': best['margin'] / ev_BT['margin'],
})
print("\nDONE R1")
