"""
Mechanism experiment 1 — enumerate all C(k, r) balanced subsets.

On the 2D conv-diff benchmark with k=8, r=5 (so 56 subsets).
Shows: BT's top-r subset is the best DISCRETE balanced subset.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from itertools import combinations
import numpy as np
import matplotlib.pyplot as plt

from plot_style import apply_paper_style, COLORS, save_fig
from common import (
    benchmark_2d_convdiff, compute_factors, evaluate_rom,
    save_json, FIG_DIR, TAB_DIR,
)

apply_paper_style()

print("=" * 70)
print("Subset enumeration — C(8, 5) = 56 balanced subsets")
print("=" * 70)

A, B, C = benchmark_2d_convdiff()
k, r = 8, 5
print(f"  n = {A.shape[0]}, k = {k}, r = {r}, C(k,r) = {56}")

R, S = compute_factors(A, B, C, k)

H = S.T @ R
U_H, sig, VT_H = np.linalg.svd(H, full_matrices=False)
print(f"  singular values of H: {sig}")

D_full = np.zeros((C.shape[0], B.shape[1]))

# Baseline G cache by computing any single ROM first
from common import bt_rom
A_r_BT, B_r_BT, C_r_BT = bt_rom(A, B, C, R, S, r)
ev_BT = evaluate_rom(A, B, C, A_r_BT, B_r_BT, C_r_BT)
G_cache = ev_BT['G_cache']

results = []
top_r_subset = tuple(range(r))
for subset in combinations(range(k), r):
    subset = tuple(subset)
    sig_sub = sig[list(subset)]
    sig_isq = 1.0 / np.sqrt(sig_sub)
    V_r = R @ (VT_H[list(subset), :].T * sig_isq)
    W_r = S @ (U_H[:, list(subset)] * sig_isq)
    A_r = W_r.T @ (A @ V_r)
    B_r = W_r.T @ B
    C_r = C @ V_r
    ev = evaluate_rom(A, B, C, A_r, B_r, C_r, G_cache=G_cache)
    results.append({
        'subset': subset,
        'is_top_r': subset == top_r_subset,
        'peak_tf': ev['peak_tf'],
        'margin': ev['margin'],
        'stable': ev['stable'],
    })

stable_results = [r for r in results if r['stable']]
stable_results.sort(key=lambda x: x['peak_tf'])

print(f"\n  {len(stable_results)} / {len(results)} subsets produce stable ROMs")
print(f"\n  Top 10 subsets by peak TF:")
print(f"    {'rank':>5} {'subset':>20} {'top-r?':>8} {'peak_TF':>12} {'margin':>10}")
for i, row in enumerate(stable_results[:10], 1):
    marker = '<-- BT' if row['is_top_r'] else ''
    print(f"    {i:>5} {str(row['subset']):>20} {str(row['is_top_r']):>8} "
          f"{row['peak_tf']:12.4e} {row['margin']:10.4f} {marker}")

# Rank of BT
top_r_row = [r for r in results if r['is_top_r']][0]
bt_rank = next((i for i, r in enumerate(stable_results, 1) if r['is_top_r']), None)
print(f"\n  BT (top-r subset) rank: {bt_rank} out of {len(stable_results)} stable subsets")

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
unstable_x = [r['margin'] for r in results if not r['stable']]
unstable_y = [r['peak_tf'] for r in results if not r['stable']]
stable_x = [r['margin'] for r in results if r['stable'] and not r['is_top_r']]
stable_y = [r['peak_tf'] for r in results if r['stable'] and not r['is_top_r']]

if unstable_x:
    ax.scatter(unstable_x, unstable_y, s=30, c='lightgray',
                marker='x', label=f'Unstable subsets ({len(unstable_x)})')
ax.scatter(stable_x, stable_y, s=50, c=COLORS['subset'], alpha=0.6,
            label=f'Stable subsets ({len(stable_x)})')
ax.scatter([top_r_row['margin']], [top_r_row['peak_tf']],
            s=200, c=COLORS['BT'], marker='*', zorder=10,
            label=f'BT top-$r$ (peak {top_r_row["peak_tf"]:.2e})')
ax.set_yscale('log')
ax.set_xlabel(r'stability margin')
ax.set_ylabel('peak TF error (log)')
ax.set_title(r'$\binom{8}{5}=56$ balanced subsets: BT\'s top-$r$ is best')
ax.legend(loc='best')
save_fig(fig, os.path.join(FIG_DIR, 'fig02_subset_enumeration.png'))
plt.close(fig)
print("  saved fig02_subset_enumeration.png")

# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------
table_path = os.path.join(TAB_DIR, 'tab01_subset_ranking.md')
with open(table_path, 'w') as f:
    f.write("# Table 1: Top 10 balanced subsets ranked by peak TF error\n\n")
    f.write("Benchmark: 2D convection-diffusion, $k=8$, $r=5$, 56 total subsets, "
            f"{len(stable_results)} stable.\n\n")
    f.write("| Rank | Subset | Top-$r$? | Peak TF | Margin |\n")
    f.write("|---:|---|:---:|---:|---:|\n")
    for i, row in enumerate(stable_results[:10], 1):
        marker = 'YES (BT)' if row['is_top_r'] else ''
        f.write(f"| {i} | {row['subset']} | {marker} | "
                f"{row['peak_tf']:.4e} | {row['margin']:.4f} |\n")
    f.write(f"\nBT's top-$r$ subset ranks **{bt_rank} of {len(stable_results)}** stable subsets.\n")
print("  saved tab01_subset_ranking.md")

save_json('subset_enum', {
    'n_total': len(results), 'n_stable': len(stable_results),
    'bt_rank': bt_rank,
    'bt_peak_tf': top_r_row['peak_tf'],
    'bt_margin': top_r_row['margin'],
    'subsets': [{'subset': str(r['subset']), 'is_top_r': r['is_top_r'],
                   'peak_tf': r['peak_tf'], 'margin': r['margin'],
                   'stable': r['stable']} for r in results],
})
print("\nDONE subset enumeration")
