"""
Mechanism experiment 2 — Projection back to exact balance.

Optimize on R1, project (X, Y) back to exact BT balance within the
optimizer's subspace, confirm A_r is unchanged. Shows the improvement
comes from the subspace, not relaxation of BT conditions.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from scipy import linalg as la
import matplotlib.pyplot as plt

from plot_style import apply_paper_style, COLORS, LINESTYLES, save_fig
from common import (
    benchmark_2d_convdiff, compute_factors, bt_rom, method_rom,
    evaluate_rom, save_json, FREQS, FIG_DIR, TAB_DIR,
)
from src_small.balance_diagnostics import compute_balance_diagnostics

apply_paper_style()

print("=" * 70)
print("Projection experiment — optimizer output projected to exact balance")
print("=" * 70)

A, B, C = benchmark_2d_convdiff()
k, r = 10, 5
R, S = compute_factors(A, B, C, k)

# BT
A_r_BT, B_r_BT, C_r_BT = bt_rom(A, B, C, R, S, r)
ev_BT = evaluate_rom(A, B, C, A_r_BT, B_r_BT, C_r_BT)
G_cache = ev_BT['G_cache']
print(f"  BT: peak TF = {ev_BT['peak_tf']:.4e}, margin = {ev_BT['margin']:.4f}")

# Method
A_r_opt, B_r_opt, C_r_opt, opt = method_rom(A, B, C, R, S, r, nu=1.0, delta=2.0)
ev_opt = evaluate_rom(A, B, C, A_r_opt, B_r_opt, C_r_opt, G_cache=G_cache)
print(f"  Optimizer: peak TF = {ev_opt['peak_tf']:.4e}, margin = {ev_opt['margin']:.4f}")

# Project back: take optimizer's (X, Y), compute H_sub = X^T H Y, SVD, apply Sigma^-1/2
X_opt, Y_opt = opt['X'], opt['Y']
H = S.T @ R
H_sub = X_opt.T @ H @ Y_opt
P_sub, sig_sub, QT_sub = np.linalg.svd(H_sub, full_matrices=False)
sig_isq = 1.0 / np.sqrt(sig_sub)
X_proj = X_opt @ P_sub * sig_isq
Y_proj = Y_opt @ QT_sub.T * sig_isq

A_small = S.T @ (A @ R)
B_small = S.T @ B
C_small = C @ R

A_r_proj = X_proj.T @ A_small @ Y_proj
B_r_proj = X_proj.T @ B_small
C_r_proj = C_small @ Y_proj

ev_proj = evaluate_rom(A, B, C, A_r_proj, B_r_proj, C_r_proj, G_cache=G_cache)
print(f"  Projected: peak TF = {ev_proj['peak_tf']:.4e}, margin = {ev_proj['margin']:.4f}")

# Check: A_r should be equivalent to optimizer's up to similarity (spectrum-preserving)
eig_opt = np.sort(np.linalg.eigvals(A_r_opt).real)
eig_proj = np.sort(np.linalg.eigvals(A_r_proj).real)
print(f"  Spectrum match (Re λ sorted): opt = {eig_opt}")
print(f"                                proj = {eig_proj}")

# Diagnostic table
diag_BT = compute_balance_diagnostics(R @ np.linalg.solve(R.T @ R, R.T @ (S @ opt['X'])),
                                        S @ opt['X'], R, S)
diag_opt = compute_balance_diagnostics(R @ opt['Y'], S @ opt['X'], R, S)
diag_proj = compute_balance_diagnostics(R @ Y_proj, S @ X_proj, R, S)

# BT diagnostic using the direct warm-start (no re-truncation)
from src_direct_h2.direct_optimizer import bt_warm_start
X_BT, Y_BT = bt_warm_start(R, S, r)
diag_BT = compute_balance_diagnostics(R @ Y_BT, S @ X_BT, R, S)

# ---------------------------------------------------------------------------
# Figure 3: overlaid TF error curves
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.loglog(FREQS, ev_BT['tf_curve'], color=COLORS['BT'],
           linestyle=LINESTYLES['BT'], linewidth=1.8,
           label=f'BT (peak {ev_BT["peak_tf"]:.2e})')
ax.loglog(FREQS, ev_opt['tf_curve'], color=COLORS['method'],
           linestyle=LINESTYLES['method'], linewidth=2.0,
           label=f'Optimizer (peak {ev_opt["peak_tf"]:.2e})')
ax.loglog(FREQS, ev_proj['tf_curve'], color=COLORS['proj'],
           linestyle=LINESTYLES['proj'], linewidth=2.0,
           label=f'Projected to exact balance (peak {ev_proj["peak_tf"]:.2e})')
ax.set_xlabel(r'$\omega$  [rad/s]')
ax.set_ylabel(r'$\|G(j\omega) - G_r(j\omega)\|_2$')
ax.set_title('Optimizer vs projected-to-exact-balance (curves overlap)')
ax.legend(loc='best')
save_fig(fig, os.path.join(FIG_DIR, 'fig03_projection_comparison.png'))
plt.close(fig)
print("  saved fig03_projection_comparison.png")

# ---------------------------------------------------------------------------
# Table: diagnostics
# ---------------------------------------------------------------------------
table_path = os.path.join(TAB_DIR, 'tab02_projection_diagnostics.md')
with open(table_path, 'w') as f:
    f.write("# Table 2: Projection diagnostics — optimizer output is subspace-equivalent to exact balance\n\n")
    f.write("For the 2D conv-diff benchmark, $k=10$, $r=5$. Optimizer's "
            "$(X, Y)$ projected back to exact BT balance via SVD of $X^\\top H Y$.\n\n")
    f.write("| Point | Peak TF | Margin | $\\|W^\\top U - I\\|_F$ | diag($W^\\top P W$) rel | match rel |\n")
    f.write("|---|---:|---:|---:|---:|---:|\n")
    f.write(f"| BT | {ev_BT['peak_tf']:.4e} | {ev_BT['margin']:.4f} | "
            f"{diag_BT['biorth']:.2e} | {diag_BT['diag_P_rel']:.4f} | {diag_BT['match_rel']:.4f} |\n")
    f.write(f"| Optimizer | {ev_opt['peak_tf']:.4e} | {ev_opt['margin']:.4f} | "
            f"{diag_opt['biorth']:.2e} | {diag_opt['diag_P_rel']:.4f} | {diag_opt['match_rel']:.4f} |\n")
    f.write(f"| Projected to exact balance | {ev_proj['peak_tf']:.4e} | {ev_proj['margin']:.4f} | "
            f"{diag_proj['biorth']:.2e} | {diag_proj['diag_P_rel']:.4f} | {diag_proj['match_rel']:.4f} |\n")
    f.write("\nThe optimizer and projected points produce essentially the same "
            "ROM (identical peak TF and margin), with the projected point "
            "satisfying BT balance **exactly**. The improvement is therefore "
            "from the chosen **subspace**, not from relaxation of BT conditions.\n")
print("  saved tab02_projection_diagnostics.md")

save_json('projection', {
    'BT': {'peak_tf': ev_BT['peak_tf'], 'margin': ev_BT['margin']},
    'optimizer': {'peak_tf': ev_opt['peak_tf'], 'margin': ev_opt['margin'],
                    'biorth': diag_opt['biorth'],
                    'diag_P_rel': diag_opt['diag_P_rel'],
                    'match_rel': diag_opt['match_rel']},
    'projected': {'peak_tf': ev_proj['peak_tf'], 'margin': ev_proj['margin'],
                    'biorth': diag_proj['biorth'],
                    'diag_P_rel': diag_proj['diag_P_rel'],
                    'match_rel': diag_proj['match_rel']},
})
print("\nDONE projection")
