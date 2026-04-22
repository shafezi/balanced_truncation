"""
Rank-gap summary diagram. 1D conv-diff sweeping (r, k).
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt

from plot_style import apply_paper_style, COLORS, save_fig
from common import (
    benchmark_1d_convdiff, compute_factors, bt_rom, method_rom,
    evaluate_rom, save_json, FREQS, FIG_DIR, TAB_DIR,
)

apply_paper_style()

print("=" * 70)
print("Rank-gap summary")
print("=" * 70)

A, B, C = benchmark_1d_convdiff()

r_values = [2, 3, 4, 5]
results = []

for r in r_values:
    print(f"\n  r = {r}")
    for k in [r, r + 1, r + 3, r + 5]:
        R, S = compute_factors(A, B, C, k, adi_tau=1e-10, adi_jmax=250)
        if R.shape[1] < k or S.shape[1] < k:
            print(f"    k = {k}: ADI rank too low; skip")
            continue
        A_r_BT, B_r_BT, C_r_BT = bt_rom(A, B, C, R, S, r)
        ev_BT = evaluate_rom(A, B, C, A_r_BT, B_r_BT, C_r_BT)
        G_cache = ev_BT['G_cache']

        best = None
        for delta in [0.1, 0.5, 1.0]:
            A_r, B_r, C_r, opt = method_rom(A, B, C, R, S, r, nu=1.0, delta=delta)
            ev = evaluate_rom(A, B, C, A_r, B_r, C_r, G_cache=G_cache)
            if not ev['stable']:
                continue
            if best is None or ev['peak_tf'] < best['peak_tf']:
                best = {'delta': delta, **ev}
        if best is None:
            continue

        ratio = best['peak_tf'] / ev_BT['peak_tf']
        gap = k - r
        print(f"    k = {k} (gap = {gap}): BT = {ev_BT['peak_tf']:.3e}, "
              f"method = {best['peak_tf']:.3e}, ratio = {ratio:.3f}")
        results.append({
            'r': r, 'k': k, 'gap': gap,
            'BT_peak_tf': ev_BT['peak_tf'], 'BT_margin': ev_BT['margin'],
            'method_peak_tf': best['peak_tf'], 'method_margin': best['margin'],
            'tf_ratio': ratio, 'delta': best['delta'],
        })

# ---------------------------------------------------------------------------
# Figure 10
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))

colors_per_r = {2: 'tab:blue', 3: 'tab:orange', 4: 'tab:green', 5: 'tab:red'}
for r in r_values:
    gaps = [x['gap'] for x in results if x['r'] == r]
    ratios = [x['tf_ratio'] for x in results if x['r'] == r]
    if not gaps:
        continue
    ax.plot(gaps, ratios, 'o-', color=colors_per_r[r],
             markersize=8, label=f'$r = {r}$', linewidth=1.5)

ax.axhline(1.0, color='black', linestyle='--', linewidth=1, alpha=0.7,
            label='BT (no improvement)')
ax.set_xlabel(r'rank gap $k - r$')
ax.set_ylabel('peak TF ratio (method / BT)')
ax.set_title(r'Rank-gap characterization: when does the method help?')
ax.set_yscale('log')
ax.legend(loc='best')
save_fig(fig, os.path.join(FIG_DIR, 'fig10_rank_gap_summary.png'))
plt.close(fig)
print("  saved fig10_rank_gap_summary.png")

# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------
table_path = os.path.join(TAB_DIR, 'tab06_rank_gap_data.md')
with open(table_path, 'w') as f:
    f.write("# Table 6: Rank-gap sweep — peak TF ratio vs BT\n\n")
    f.write("Benchmark: 1D convection-diffusion, $\\epsilon = 0.005$, $c = 2$, $n = 100$.\n\n")
    f.write("| $r$ | $k$ | gap $(k - r)$ | BT peak TF | Method peak TF | Ratio (method/BT) |\n")
    f.write("|---:|---:|---:|---:|---:|---:|\n")
    for row in results:
        f.write(f"| {row['r']} | {row['k']} | {row['gap']} | "
                f"{row['BT_peak_tf']:.4e} | {row['method_peak_tf']:.4e} | "
                f"{row['tf_ratio']:.3f} |\n")
print("  saved tab06_rank_gap_data.md")

save_json('rank_gap', {'results': results})
print("\nDONE rank-gap")
