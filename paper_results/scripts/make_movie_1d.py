"""
1D spatial-profile movie analogous to the 2D field movie.

Top row:    FOM u(x,t), BT ROM u(x,t), method ROM u(x,t) (line plots).
Bottom row: info panel, |BT - FOM|(x), |method - FOM|(x).

Setup matches the paper: 1D nonsymmetric conv-diff, n=100, k=10, r=5,
Gaussian pulse input on the single input channel.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from scipy.linalg import lu_factor, lu_solve

from common import (
    benchmark_1d_convdiff, compute_factors, method_rom,
)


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


print("=" * 70)
print("Building 1D spatial-profile movie")
print("=" * 70)

A, B, C = benchmark_1d_convdiff()
n = A.shape[0]
k, r = 10, 5
x_grid = np.linspace(0, 1, n)

print(f"  n={n}, k={k}, r={r}")
print("  LR-ADI factors...")
R, S = compute_factors(A, B, C, k=k, adi_tau=1e-10, adi_jmax=250)

# BT ROM + reconstruction basis
H = S.T @ R
U_H, sig_H, VT_H = np.linalg.svd(H, full_matrices=False)
sig_isq = 1.0 / np.sqrt(sig_H[:r])
U_BT = R @ (VT_H[:r, :].T * sig_isq)
W_BT = S @ (U_H[:, :r] * sig_isq)
A_r_BT = W_BT.T @ (A @ U_BT)
B_r_BT = W_BT.T @ B
eig_BT = np.linalg.eigvals(A_r_BT)
margin_BT = float(-max(eig_BT.real))
print(f"  BT margin = {margin_BT:.3f}")

# Method ROM + reconstruction basis
A_r_M, B_r_M, C_r_M, res = method_rom(A, B, C, R, S, r, nu=1.0, delta=1.0)
U_M = R @ res['Y']
margin_M = res['stability_margin']
print(f"  Method margin = {margin_M:.3f}")

# Input: Gaussian pulse
t_pulse, sigma_pulse = 0.2, 0.03
def u_func(t):
    return np.array([np.exp(-((t - t_pulse) ** 2) / (2 * sigma_pulse ** 2))])

T_end, dt = 0.8, 0.002
times = np.arange(0, T_end + dt, dt)

print(f"  Simulating FOM ({len(times)} steps)...")
x_fom = simulate_fom(A, B, u_func, times)
print("  Simulating BT...")
z_BT = simulate_rom(A_r_BT, B_r_BT, u_func, times)
x_BT = z_BT @ U_BT.T
print("  Simulating method...")
z_M = simulate_rom(A_r_M, B_r_M, u_func, times)
x_M = z_M @ U_M.T

# Error trajectories
e_BT = np.abs(x_BT - x_fom)
e_M = np.abs(x_M - x_fom)

# Shared y-limits for each row
state_max = max(np.abs(x_fom).max(), np.abs(x_BT).max(), np.abs(x_M).max())
state_min = -state_max
err_max = max(e_BT.max(), e_M.max(), 1e-30)

# Figure layout: 2 rows, 3 cols (plus info in bottom-left)
fig = plt.figure(figsize=(13, 7))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.35, wspace=0.25)

ax_F = fig.add_subplot(gs[0, 0])
ax_B = fig.add_subplot(gs[0, 1], sharey=ax_F)
ax_N = fig.add_subplot(gs[0, 2], sharey=ax_F)
ax_info = fig.add_subplot(gs[1, 0])
ax_EB = fig.add_subplot(gs[1, 1])
ax_EN = fig.add_subplot(gs[1, 2], sharey=ax_EB)

line_F, = ax_F.plot(x_grid, x_fom[0], color='k', linewidth=1.8)
line_B, = ax_B.plot(x_grid, x_BT[0], color='C0', linewidth=1.8)
line_N, = ax_N.plot(x_grid, x_M[0], color='C1', linewidth=1.8)
line_EB, = ax_EB.plot(x_grid, e_BT[0], color='C0', linewidth=1.5)
line_EN, = ax_EN.plot(x_grid, e_M[0], color='C1', linewidth=1.5)

for ax in [ax_F, ax_B, ax_N]:
    ax.set_ylim(state_min * 1.1, state_max * 1.1)
    ax.set_xlabel('$x$')
    ax.grid(True, alpha=0.3)
ax_F.set_ylabel(r'state $u(x, t)$')
ax_F.set_title('FOM', fontsize=12)
ax_B.set_title(f'BT ROM (margin {margin_BT:.2f})', fontsize=11)
ax_N.set_title(f'Method (margin {margin_M:.2f})', fontsize=11)

for ax in [ax_EB, ax_EN]:
    ax.set_ylim(0, err_max * 1.1)
    ax.set_xlabel('$x$')
    ax.grid(True, alpha=0.3)
ax_EB.set_ylabel('absolute error')
ax_EB.set_title(r'$|u_{\mathrm{BT}} - u_{\mathrm{FOM}}|$', fontsize=11)
ax_EN.set_title(r'$|u_{\mathrm{M}} - u_{\mathrm{FOM}}|$', fontsize=11)

ax_info.axis('off')
info_text = ax_info.text(
    0.5, 0.5, '', ha='center', va='center', fontsize=10,
    transform=ax_info.transAxes,
    bbox=dict(boxstyle='round', facecolor='lightyellow',
              edgecolor='gray', alpha=0.8),
)

suptitle = fig.suptitle('', fontsize=13, y=0.98)

N = len(times)
n_frames = min(N, 120)
frame_idx = np.linspace(0, N - 1, n_frames).astype(int)


def update(fi):
    i = frame_idx[fi]
    line_F.set_ydata(x_fom[i])
    line_B.set_ydata(x_BT[i])
    line_N.set_ydata(x_M[i])
    line_EB.set_ydata(e_BT[i])
    line_EN.set_ydata(e_M[i])
    peak_eb = e_BT[:i + 1].max()
    peak_en = e_M[:i + 1].max()
    info_text.set_text(
        f"1D conv-diff (n={n})\n"
        f"$\\epsilon$=0.005, $c$=2\n"
        f"$k$={k}, $r$={r}, $\\delta$=1\n"
        f"t = {times[i]:.3f}\n"
        f"peak err BT:     {peak_eb:.2e}\n"
        f"peak err method: {peak_en:.2e}"
    )
    suptitle.set_text(
        f"1D state profile $u(x, t)$: FOM vs BT vs method | "
        f"t = {times[i]:.3f}"
    )
    return [line_F, line_B, line_N, line_EB, line_EN, info_text, suptitle]


fps = 12
out_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'movies', 'movie_1d_field.gif'
)
os.makedirs(os.path.dirname(out_path), exist_ok=True)

print(f"  Building {n_frames}-frame animation at {fps} fps...")
anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps, blit=False)
anim.save(out_path, writer=PillowWriter(fps=fps))
plt.close(fig)
print(f"  Saved: {out_path}")
print("DONE")
