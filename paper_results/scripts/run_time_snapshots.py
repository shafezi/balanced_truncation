"""
Produce static time-step snapshots showing how the state field evolves
for FOM, BT, and the small-space method. Used for the paper figure in
place of the movie (the movie itself goes in supplementary).

Two rows:
  Row A: 1D output-vs-time plot (y(t) of FOM, BT, method) at several times
  Row B: 2D field snapshots at several times, FOM / BT / method
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from scipy.linalg import lu_factor, lu_solve

from plot_style import apply_paper_style, COLORS, LINESTYLES, save_fig
from common import (
    benchmark_2d_convdiff, benchmark_1d_convdiff,
    compute_factors, bt_rom, method_rom, FIG_DIR,
)

apply_paper_style()


# ---------------------------------------------------------------------------
# Simulation utilities
# ---------------------------------------------------------------------------
def simulate_fom(A, B, u_func, times):
    n = A.shape[0]
    dt = times[1] - times[0]
    lu = splu((sp.eye(n, format='csc') - dt * A).tocsc())
    x = np.zeros(n)
    states = np.zeros((len(times), n))
    for i, t in enumerate(times):
        x = lu.solve(x + dt * (B @ u_func(t)))
        states[i] = x
    return states


def simulate_rom(A_r, B_r, u_func, times):
    r = A_r.shape[0]
    dt = times[1] - times[0]
    piv = lu_factor(np.eye(r) - dt * A_r)
    x = np.zeros(r)
    states = np.zeros((len(times), r))
    for i, t in enumerate(times):
        x = lu_solve(piv, x + dt * (B_r @ u_func(t)))
        states[i] = x
    return states


# ---------------------------------------------------------------------------
# 1D output-vs-time snapshots (for paper as an alternative to the movie)
# ---------------------------------------------------------------------------
print("=" * 70)
print("1D time-domain snapshots")
print("=" * 70)

from src_direct_h2.direct_optimizer import bt_warm_start as _bt_ws

A1, B1, C1 = benchmark_1d_convdiff()
R1, S1 = compute_factors(A1, B1, C1, k=10, adi_tau=1e-10, adi_jmax=250)
r = 5

# BT basis (1D)
H1 = S1.T @ R1
U_H1, sig_H1, VT_H1 = np.linalg.svd(H1, full_matrices=False)
sig_isq1 = 1.0 / np.sqrt(sig_H1[:r])
U_BT1 = R1 @ (VT_H1[:r, :].T * sig_isq1)
W_BT1 = S1 @ (U_H1[:, :r] * sig_isq1)
A_r_BT1 = W_BT1.T @ (A1 @ U_BT1)
B_r_BT1 = W_BT1.T @ B1

# Method basis (1D)
A_r_M1, B_r_M1, C_r_M1, res1 = method_rom(A1, B1, C1, R1, S1, r, nu=1.0, delta=1.0)
U_M1 = R1 @ res1['Y']

# Gaussian pulse input
t_pulse, sigma_pulse = 0.2, 0.03
def u_func1(t):
    return np.array([np.exp(-((t - t_pulse) ** 2) / (2 * sigma_pulse ** 2))])

T_end, dt = 0.8, 0.002
times = np.arange(0, T_end + dt, dt)
n1 = A1.shape[0]
x_grid = np.linspace(0, 1, n1)

print(f"  n={n1}, T={T_end}, dt={dt} ({len(times)} steps)")

print("  simulating FOM...")
x_fom = simulate_fom(A1, B1, u_func1, times)
print("  simulating BT...")
z_BT = simulate_rom(A_r_BT1, B_r_BT1, u_func1, times)
x_BT = z_BT @ U_BT1.T
print("  simulating method...")
z_M = simulate_rom(A_r_M1, B_r_M1, u_func1, times)
x_M = z_M @ U_M1.T

# Plot u(x, t_k) spatial profiles at several times
snap_times = [0.1, 0.25, 0.45, 0.7]
cmap = plt.cm.viridis
colors_t = [cmap(v) for v in np.linspace(0.15, 0.85, len(snap_times))]

fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
titles = ['FOM', 'BT ROM', 'Method']
data_list = [x_fom, x_BT, x_M]
for ax, title, data in zip(axes, titles, data_list):
    for t_s, col in zip(snap_times, colors_t):
        i = int(np.argmin(np.abs(times - t_s)))
        ax.plot(x_grid, data[i], color=col, linewidth=1.6,
                label=f't={t_s}')
    ax.set_xlabel('spatial coordinate $x$')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel(r'state $u(x, t)$')
axes[-1].legend(loc='best', fontsize=8)
fig.suptitle('1D conv-diff: spatial state profiles at snapshot times')
plt.tight_layout()
save_fig(fig, os.path.join(FIG_DIR, 'fig11_time_domain_1d.png'))
plt.close(fig)
print("  saved fig11_time_domain_1d.png")


# ---------------------------------------------------------------------------
# 2D field snapshots (3 methods × 4 time points)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("2D field snapshots")
print("=" * 70)

A2, B2, C2 = benchmark_2d_convdiff()
R2, S2 = compute_factors(A2, B2, C2, k=10)
r2 = 5

# BT bases
from src_direct_h2.direct_optimizer import bt_warm_start
X0, Y0 = bt_warm_start(R2, S2, r2)
U_BT = R2 @ Y0; W_BT = S2 @ X0
H2 = S2.T @ R2
U_H, sig_H, VT_H = np.linalg.svd(H2, full_matrices=False)
sig_isq = 1.0 / np.sqrt(sig_H[:r2])
U_BT_basis = R2 @ (VT_H[:r2, :].T * sig_isq)
W_BT_basis = S2 @ (U_H[:, :r2] * sig_isq)

A_r_BT2 = W_BT_basis.T @ (A2 @ U_BT_basis)
B_r_BT2 = W_BT_basis.T @ B2

# Method
A_r_M2, B_r_M2, C_r_M2, res2 = method_rom(A2, B2, C2, R2, S2, r2, nu=1.0, delta=2.0)
U_M = R2 @ res2['Y']
W_M = S2 @ res2['X']

# Pulse on channel 1
def u_func2(t):
    u = np.zeros(B2.shape[1])
    u[0] = np.exp(-((t - 0.3) ** 2) / (2 * 0.08 ** 2))
    return u

T2_end, dt2 = 1.5, 0.01
times2 = np.arange(0, T2_end + dt2, dt2)

print(f"  n={A2.shape[0]}, T={T2_end}, dt={dt2} ({len(times2)} steps)")

print("  simulating FOM...")
x_fom2 = simulate_fom(A2, B2, u_func2, times2)
print("  simulating BT...")
z_BT2 = simulate_rom(A_r_BT2, B_r_BT2, u_func2, times2)
x_BT2 = z_BT2 @ U_BT_basis.T
print("  simulating method...")
z_M2 = simulate_rom(A_r_M2, B_r_M2, u_func2, times2)
x_M2 = z_M2 @ U_M.T

g = 30
snap_times2 = [0.3, 0.6, 0.9, 1.2]

fig, axes = plt.subplots(3, 4, figsize=(13, 7.5))
vmax = max(np.abs(x_fom2).max(), np.abs(x_BT2).max(), np.abs(x_M2).max())

for j, t_s in enumerate(snap_times2):
    i = int(np.argmin(np.abs(times2 - t_s)))
    row_fom = x_fom2[i].reshape(g, g)
    row_BT = x_BT2[i].reshape(g, g)
    row_M = x_M2[i].reshape(g, g)

    for ax, field in zip([axes[0, j], axes[1, j], axes[2, j]],
                          [row_fom, row_BT, row_M]):
        im = ax.imshow(field, vmin=-vmax, vmax=vmax, cmap='RdBu_r',
                        origin='lower', extent=[0, 1, 0, 1])
        ax.set_xticks([]); ax.set_yticks([])
    axes[0, j].set_title(f't = {t_s:.2f}')

axes[0, 0].set_ylabel('FOM')
axes[1, 0].set_ylabel('BT ROM')
axes[2, 0].set_ylabel('Method')

plt.tight_layout()
save_fig(fig, os.path.join(FIG_DIR, 'fig12_time_snapshots_2d.png'))
plt.close(fig)
print("  saved fig12_time_snapshots_2d.png")

print("\nDONE")
